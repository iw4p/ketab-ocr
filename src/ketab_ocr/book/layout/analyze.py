"""Page image in, structured page out.

1. lines      the line finder boxes every text line
2. regions    the layout detector finds pictures, tables, formulas, ornaments and text regions
3. text       Ketab OCR reads every line; lines it reads as English go to the English reader too
4. layout     rules + the detector's regions give roles, reading order and paragraph starts; the footnote separator
              rule and the watermark test adjust roles; the couplet model pairs the halves of verse lines
5. assets     picture/table crops, table cells (the table model's grid filled with our lines), captions linked to
              their picture; a picture made mostly of text
              lines (a chart of labelled boxes) keeps its lines as text, and one that covers the whole page is no
              picture at all (a scanned page the detector took for a photo)
"""

from __future__ import annotations

import re
from dataclasses import dataclass, replace

import numpy as np
from PIL import Image

from ...raised import Span, note_number, put, take
from ...spelling import spell_page
from ..geometry import Box, area, contains_center, line_height
from ..lines.boxes import WIDE_HALF
from ..lines.detect import Detections, Models, detect
from ..models.couplets import CoupletModel
from ..models.layout_detector import Region
from ..models.tables import TableModel
from ..page import Asset, Line, Page, Source
from ..roles import OUT_OF_FLOW, Role
from . import rules
from .assets import (
    ASSET_MIN_SCORE,
    SNIPPET_LINES,
    WHOLE_PAGE,
    asset_crop_box,
    covered_by_text,
    cut_out_figures,
    find_assets,
    link_captions,
    tables_seen_as_pictures,
    text_pictures,
)
from .footnotes import apply_separator_rule, notes_by_marks
from .region_order import region_order

FEW_LINES = 2  # images of this many lines or fewer skip the book rules (see _few_lines)
FIGURE_LABELS = {"picture"}  # regions text runs beside
CODE_LINE = re.compile(r"^[\x20-\x7e“”’‘]*[=()\[\]{}:;#\"'][\x20-\x7e“”’‘]*$")  # ASCII with a code symbol
STATEMENT = re.compile(  # unmistakable program statements: assignment, import, definition, return, C-style end
    r"^[\x20-\x7e“”’‘]*(\w\s*[-+*/%]?=\s*\S|^\s*(import|from|def|class|return|#include|public|private)\b|;\s*$)"
    r"[\x20-\x7e“”’‘]*$"
)
NEVER_VERSE = {Role.CODE, Role.TABLE, Role.FIGURE_TEXT, Role.PAGE_NUMBER}
# layout detector label -> role hint for the rules
REGION_ROLE = {
    "text": Role.BODY,
    "list_item": Role.BODY,
    "formula": Role.BODY,
    "code": Role.CODE,
    "section_header": Role.HEADING,
    "title": Role.HEADING,
    "page_header": Role.HEADER,
    "page_footer": Role.PAGE_NUMBER,
    "footnote": Role.FOOTNOTE,
    "caption": Role.CAPTION,
    "table": Role.TABLE,
    "picture": Role.FIGURE_TEXT,
}
PAGE_ONLY = {"page_header", "page_footer", "footnote"}  # labels that mean nothing on a region
WATERMARK_INK = (205, 235)  # faint grey print: on the hand-checked pages no real line falls in this band
DIGITS = "[0-9۰-۹٠-٩]+"
PAGE_OF = re.compile(  # 'صفحه ۵۰ از ۱۱۱', 'Page 3 of 9', '۵۰ از ۱۱۱': a page number, wherever the detector put it
    rf"^[\s\-–—]*(?:(?:صفحه|page)\s*{DIGITS}(?:\s*(?:از|of|/)\s*{DIGITS})?|{DIGITS}\s*(?:از|of)\s*{DIGITS})[\s\-–—]*$",
    re.IGNORECASE,
)


@dataclass
class AnalyzedPage:
    page: Page
    crops: dict[str, Image.Image]  # asset file name -> image


def analyze_page(models: Models, name: str, image: Image.Image, source: Source | None = None) -> AnalyzedPage:
    gray = image.convert("L")
    result = build_page(name, gray, detect(models, gray), models.couplets, source, models.tables)
    if image.mode != "L":  # pictures keep the page's colours
        colour = image.convert("RGB")
        result.crops = {a.file: colour.crop(asset_crop_box(a.box, image.size)) for a in result.page.assets}
    return result


def build_page(
    name: str,
    gray: Image.Image,
    det: Detections,
    couplets: CoupletModel,
    source: Source | None = None,
    tables: TableModel | None = None,
) -> AnalyzedPage:
    """Layout, assets and captions from the detections."""
    width, height = gray.size
    texty = text_pictures(det.regions, det.boxes, det.texts, width * height)
    figures = cut_out_figures(det.regions, width * height, det.region) - texty
    tabular = tables_seen_as_pictures(det.regions, det.boxes, det.texts) | covered_by_text(
        det.regions, det.boxes, det.texts, np.asarray(gray)
    )
    regions = [
        r
        for r in det.regions
        if not (id(r) in texty and area(r.box) >= WHOLE_PAGE * width * height) and id(r) not in tabular
    ]
    if _few_lines(det.boxes, height):  # a crop of one or two lines: no book rules, no assets, just the lines
        regions = []
        layout = _plain(det.boxes, det.texts)
        roles = layout.roles
    elif det.region:  # a form, a headline, a paragraph: no page number, header or footnotes to take out of the text
        regions = [replace(r, label="text") if r.label in PAGE_ONLY else r for r in regions]
        layout = structure(det.boxes, det.texts, regions, np.asarray(gray), couplets, region=True)
        roles = layout.roles
    else:
        layout = structure(det.boxes, det.texts, regions, np.asarray(gray), couplets)
        layout.roles = _page_numbers(layout.roles, det.texts)
        if any(det.raised):
            _marked_notes(layout, det.boxes, det.texts, det.visuals, det.raised, width, height)
        roles = layout.roles
    texts, visuals, raised = det.texts, det.visuals, det.raised or [()] * len(det.boxes)
    if det.spelling and texts:
        paragraphs = _paragraphs(layout.order, layout.starts, roles)
        texts, visuals, raised = map(list, zip(*spell_page(list(zip(texts, visuals, raised)), paragraphs)))
    lines = [
        Line(
            box=tuple(round(v) for v in b),  # type: ignore[arg-type]
            text=t,
            visual=v,
            role=r,
            start=i in layout.starts,
            reader="english" if i in det.english else "ketab",
            raised=raised[i],
        )
        for i, (b, t, v, r) in enumerate(zip(det.boxes, texts, visuals, roles))
    ]
    marked = [put(t, r) for t, r in zip(texts, raised)] if any(raised) else texts
    assets, crops, cell_order = find_assets(name, gray, regions, det.boxes, marked, texty | figures, tables, det.grids)
    order = layout.order
    for ids in cell_order:
        order = _table_in_order(order, ids)
    _clean_cells(assets)
    link_captions(assets, lines, height)
    page = Page(
        name=name,
        width=width,
        height=height,
        lines=lines,
        order=order,
        pairs=layout.pairs,
        entries=layout.entries,
        assets=assets,
        source=source,
    )
    return AnalyzedPage(page, crops)


@dataclass
class PageStructure:
    roles: list[Role]
    order: list[int]  # reading order of all lines (line indices)
    starts: set[int]  # lines that start a paragraph
    pairs: list[tuple[int, int]]  # couplet halves (right, left)
    entries: list[tuple[int, int]]  # contents rows (title, page number)


def structure(
    boxes: list[Box],
    texts: list[str],
    regions: list[Region],
    gray: np.ndarray,
    couplets: CoupletModel,
    region: bool = False,
) -> PageStructure:
    """Roles, reading order, paragraph starts and couplets from the lines, their text and the detector's regions.
    ``region``: a small part of a page (see lines/region.py), read in rows and without page numbers or footnotes."""
    height, width = gray.shape
    hints = {i: _hint(b, regions) for i, b in enumerate(boxes)}
    figures = [r.box for r in regions if r.label in FIGURE_LABELS and r.score >= ASSET_MIN_SCORE]
    base = rules.layout(boxes, texts, width, height, hints, figures, page=not region)
    if region:
        base.order = region_order(boxes, texts)
    roles = [base.roles.get(i, Role.BODY) for i in range(len(boxes))]
    if boxes and not region:
        assets = [r.box for r in regions if r.label in ("table", "picture") and r.score >= ASSET_MIN_SCORE]
        for ids in rules.split_spread(boxes, width, height) or [list(range(len(boxes)))]:  # each page on its own
            found = apply_separator_rule(
                {k: roles[i] for k, i in enumerate(ids)}, [boxes[i] for i in ids], gray, assets
            )
            for k, i in enumerate(ids):
                roles[i] = found[k]
        roles = _drop_watermarks(roles, boxes, gray)
    if boxes:
        _extend_code(roles, boxes, texts)
    pairs = _couplets(couplets.pairs(boxes, texts, width, height, regions, base), roles, base, texts)
    if region:
        pairs = [(a, b) for a, b in pairs if _halves(boxes[a], boxes[b])]
        verse = {i for pair in pairs for i in pair}
        roles = [Role.BODY if r == Role.POETRY and i not in verse else r for i, r in enumerate(roles)]
    for a, b in pairs:
        roles[a] = roles[b] = Role.POETRY
    order = _pairs_in_order(base.order, [(a, b) for a, b in pairs if _rtl(texts[a]) and _rtl(texts[b])])
    return PageStructure(roles=roles, order=order, starts=set(base.starts), pairs=pairs, entries=base.entries)


def _marked_notes(
    layout: PageStructure,
    boxes: list[Box],
    texts: list[str],
    visuals: list[str],
    raised: list[tuple[Span, ...]],
    width: int,
    height: int,
) -> None:
    """Footnotes the page layout took for running text, found by the raised numbers that refer to them."""
    paired = {i for pair in [*layout.pairs, *layout.entries] for i in pair}
    for ids in rules.split_spread(boxes, width, height) or [list(range(len(boxes)))]:  # each page on its own
        found = notes_by_marks(*([x[i] for i in ids] for x in (layout.roles, boxes, texts, visuals, raised)))
        notes = [ids[k] for k in found]
        new = {i for i in notes if layout.roles[i] != Role.FOOTNOTE}
        if not new or paired & set(notes):
            continue
        for i in new:
            layout.roles[i] = Role.FOOTNOTE
            if note_number(texts[i], raised[i], visuals[i]) is None:  # the note above goes on
                layout.starts.discard(i)
        rest = [i for i in layout.order if i not in notes]
        text = [k for k, i in enumerate(rest) if i in ids and layout.roles[i] not in OUT_OF_FLOW]
        at = text[-1] + 1 if text else 0
        layout.order = [*rest[:at], *rules.notes_order(notes, boxes, texts), *rest[at:]]


def _paragraphs(order: list[int], starts: set[int], roles: list[Role]) -> list[list[int]]:
    """The page's lines in reading order, cut where a paragraph starts or the role changes."""
    out: list[list[int]] = []
    for prev, i in zip([None, *order], order):
        if prev is None or i in starts or roles[i] != roles[prev]:
            out.append([])
        out[-1].append(i)
    return out


def _clean_cells(assets: list[Asset]) -> None:
    """Table cells are joined from the text of lines; the raised numbers in them become (row, cell, start, end)."""
    for a in assets:
        for r, row in enumerate(a.cells):
            for k, cell in enumerate(row):
                row[k], spans = take(cell)
                a.raised += [(r, k, start, end) for start, end in spans]


def _few_lines(boxes: list[Box], height: int) -> bool:
    """An image of at most FEW_LINES lines stacked one above the other (a screenshot crop, a button, a lone number), no
    taller than SNIPPET_LINES line heights. Book rules (page numbers, list marks, blocks, pictures) misread such crops:
    a lone '38' became a page number, a numbered item lost its number. Two lines side by side (a couplet) are not."""
    if not boxes or len(boxes) > FEW_LINES or height > SNIPPET_LINES * line_height(boxes):
        return False
    if len(boxes) == 2:
        (a, b) = sorted(boxes, key=lambda x: x[1])
        if b[1] < a[3] - 0.3 * (a[3] - a[1]):  # they overlap in height: side by side
            return False
    return True


def _plain(boxes: list[Box], texts: list[str] | None = None) -> PageStructure:
    """Lines top to bottom (pieces of a row right to left), all body text, one paragraph."""
    order = region_order(boxes, texts or ["آ"] * len(boxes))
    return PageStructure(roles=[Role.BODY] * len(boxes), order=order, starts={order[0]}, pairs=[], entries=[])


def _rtl(text: str | None) -> bool:
    """More Persian or Arabic letters than Latin ones: a line read right to left."""
    t = text or ""
    return len(re.findall(r"[\u0600-\u06FF]", t)) > len(re.findall(r"[A-Za-z]", t))


def _pairs_in_order(order: list[int], pairs: list[tuple[int, int]]) -> list[int]:
    """The reading order with each couplet as right half then left half, where the first of the two stood. The order
    comes from the geometric rules, which may have missed a couplet the model found (a mark between the halves, a
    left half set a little higher): those halves were ordered as two separate lines, the left one possibly first.
    Only right-to-left pairs are passed in: Latin side-by-side lines (answer options) keep the rules' order."""
    out = list(order)
    for right, left in pairs:
        if right not in out or left not in out:
            continue
        at = min(out.index(right), out.index(left))
        out = [i for i in out if i not in (right, left)]
        out[at:at] = [right, left]
    return out


def _table_in_order(order: list[int], ids: list[int]) -> list[int]:
    """The page's order with a table's lines cell by cell, where the first of them stood: a cell of several lines is
    read whole before the next cell."""
    inside = set(ids)
    at = next((k for k, i in enumerate(order) if i in inside), None)
    if at is None or len(inside & set(order)) != len(ids):
        return order
    rest = [i for i in order if i not in inside]
    return [*rest[:at], *ids, *rest[at:]]


def _extend_code(roles: list[Role], boxes: list[Box], texts: list[str]) -> None:
    """Code the detector missed: two or more stacked statements ('x = 1', 'import os', 'return y;') are a code block,
    and a line that reads like a program line (Latin letters and code symbols only) right above or below a code line
    is code too, since the detector's code box often stops a line short."""
    h = line_height(boxes)

    def stacked(i: int, j: int) -> bool:
        b, c = boxes[i], boxes[j]
        return min(b[2], c[2]) - max(b[0], c[0]) > 0 and max(b[1] - c[3], c[1] - b[3]) < 0.8 * h

    statements = [
        i
        for i, r in enumerate(roles)
        if r in (Role.BODY, Role.FOOTNOTE, Role.CAPTION) and STATEMENT.match(texts[i] or "")
    ]
    for i in statements:
        if any(stacked(i, j) for j in statements if j != i):
            roles[i] = Role.CODE
    grew = True
    while grew:
        grew = False
        code = [i for i, r in enumerate(roles) if r == Role.CODE]
        for i, r in enumerate(roles):
            if r in (Role.CODE, Role.HEADING, Role.PAGE_NUMBER, Role.HEADER) or not CODE_LINE.match(texts[i] or ""):
                continue
            if any(stacked(i, j) for j in code):
                roles[i] = Role.CODE
                grew = True


def _couplets(
    found: list[tuple[int, int]], roles: list[Role], base: rules.Layout, texts: list[str]
) -> list[tuple[int, int]]:
    """The model's couplets, minus lines that can't be verse (code, table cells, contents rows), and none at all when
    the paired rows don't rhyme (two prose columns, a word list, 'name: value' credits)."""
    in_entry = {i for e in base.entries for i in e}
    pairs = [p for p in found if not any(roles[i] in NEVER_VERSE or i in in_entry for i in p)]
    return [] if rules.is_verse(pairs, texts) is False else pairs


def _halves(a: Box, b: Box) -> bool:
    """Two boxes that can be the halves of a couplet: wide, and of one type size (not a label and its value, or a
    headline and its note)."""
    ha, hb = a[3] - a[1], b[3] - b[1]
    return min(ha, hb) >= 0.7 * max(ha, hb) and min(a[2] - a[0], b[2] - b[0]) >= WIDE_HALF * min(ha, hb)


def _hint(box: Box, regions: list[Region]) -> Role:
    hits = [r for r in regions if contains_center(r.box, box)]
    if not hits:
        return Role.BODY
    return REGION_ROLE.get(min(hits, key=lambda r: area(r.box)).label, Role.OTHER)


def _drop_watermarks(roles: list[Role], boxes: list[Box], gray: np.ndarray) -> list[Role]:
    """Faint repeated watermark text (light grey) on a page that also has dark text is not part of the book."""
    ink = [
        float(np.percentile(gray[int(b[1]) : int(b[3]), int(b[0]) : int(b[2])], 3))
        if b[3] > b[1] and b[2] > b[0]
        else 255.0
        for b in boxes
    ]
    if min(ink) >= 150:
        return roles
    lo, hi = WATERMARK_INK
    return [Role.OTHER if lo < v < hi else r for r, v in zip(roles, ink)]


def _page_numbers(roles: list[Role], texts: list[str]) -> list[Role]:
    """'صفحه N از M' is a page number wherever it sits."""
    return [Role.PAGE_NUMBER if PAGE_OF.match(t or "") else r for r, t in zip(roles, texts)]
