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
from collections.abc import Sequence
from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image

from ..ocr import KetabOCR
from . import rules
from .couplets import CoupletModel
from .english import EnglishReader, looks_english
from .footnotes import apply_separator_rule
from .geometry import Box, area, contains_center, iou, line_height
from .layout_detector import LayoutDetector, Region
from .page import Asset, Line, Page, Source
from .roles import Role
from .tables import TableModel, grid_table, table_cells
from .text_lines import TextLineDetector

ASSET_LABELS = {"picture", "table", "formula", "ornament"}
ASSET_MIN_SCORE = 0.5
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
WATERMARK_INK = (205, 235)  # faint grey print: on the hand-checked pages no real line falls in this band
# a picture is text when it holds at least TEXT_PICTURE_LINES lines of two or more Persian/Arabic words and those are
# most of its lines: org charts and scanned text are; photos, logos and circuit or graph labels (short Latin tokens,
# numbers) are not. On 376 pictures of 17 test books 7 fire, all real text; at 4 lines covers and comic panels
# would too, and at 7 lines and half, icon junk of infographics gets in.
TEXT_PICTURE_LINES = 8
TEXT_PICTURE_SHARE = 0.6
SNIPPET_LINES = 8  # an image at most this many line heights tall is a snippet, not a page
TEXT_COVER = 0.5  # ...or with line boxes over this much of its area (a line on a photo or a textured background)
TEXT_INK = 0.85  # a "picture" with this much of its ink in lines of words is text (a cut-out paragraph)
WIDE_HALF = 4  # _part_overlaps: a couplet half is at least this many line heights wide...
HALF_GAP = 0.5  # ...and the halves are this many line heights apart (a word gap is about 0.3)
GUTTER_ROWS = 4  # _gutter: a page of couplets has at least this many rows with both halves...
GUTTER_CROSS = 0.1  # ...and at most this share of its lines crossing the band between them
COUPLET_SHARE = 0.5  # _gutter: ...and couplets make up at least this share of the page's lines
JOIN_GAP = 2.5  # _verse_rows: pieces of a half-line at most this many line heights apart are one line
WHOLE_PAGE = 0.85  # a text picture covering this much of the page is the page itself
WORD = re.compile(r"[\u0621-\u064a\u0671-\u06d3\u06fa-\u06fc]{2,}")
LETTERS = re.compile(r"[^\W\d_]{2,}")  # a word of two letters or more, any script
DIGITS = "[0-9۰-۹٠-٩]+"
PAGE_OF = re.compile(  # 'صفحه ۵۰ از ۱۱۱', 'Page 3 of 9', '۵۰ از ۱۱۱': a page number, wherever the detector put it
    rf"^[\s\-–—]*(?:(?:صفحه|page)\s*{DIGITS}(?:\s*(?:از|of|/)\s*{DIGITS})?|{DIGITS}\s*(?:از|of)\s*{DIGITS})[\s\-–—]*$",
    re.IGNORECASE,
)
BARE_NUMBER = re.compile(rf"^[\s\-–—]*{DIGITS}[\s\-–—]*$")


@dataclass
class Models:
    reader: KetabOCR
    lines: TextLineDetector
    layout: LayoutDetector
    couplets: CoupletModel
    english: EnglishReader | None = None
    tables: TableModel | None = None


@dataclass
class AnalyzedPage:
    page: Page
    crops: dict[str, Image.Image]  # asset file name -> image


@dataclass
class Detections:
    """What the models see on a page, before any layout decision."""

    boxes: list[Box]
    texts: list[str]  # logical order
    visuals: list[str]  # visual order, as the reader saw the line
    english: set[int]  # lines read by the English reader
    regions: list[Region]


def analyze_page(models: Models, name: str, image: Image.Image, source: Source | None = None) -> AnalyzedPage:
    gray = image.convert("L")
    result = build_page(name, gray, detect(models, gray), models.couplets, source, models.tables)
    if image.mode != "L":  # pictures keep the page's colours
        colour = image.convert("RGB")
        result.crops = {a.file: colour.crop(asset_crop_box(a.box, image.size)) for a in result.page.assets}
    return result


def detect(models: Models, gray: Image.Image) -> Detections:
    pixels = np.asarray(gray)
    boxes = _part_overlaps(models.lines.detect(pixels), pixels)
    regions = models.layout.detect(gray.convert("RGB"))
    texts, visuals, english = _read(models, pixels, boxes)
    joined = _verse_rows(boxes, texts)
    if joined != boxes:  # a page of couplets with half-lines in pieces: read the joined lines
        boxes = joined
        texts, visuals, english = _read(models, pixels, boxes)
    return Detections(boxes, texts, visuals, english, regions)


def _part_overlaps(boxes: list[Box], gray: np.ndarray) -> list[Box]:
    """Two wide boxes side by side on one row (the halves of a couplet) that overlap a little are cut apart at the
    blank gap between them. The line finder sometimes stretches one half into the other, and the reader then reads
    the other half's last letters too ('اه' of 'راه'). Only the couplet shape counts: both boxes at least
    WIDE_HALF line heights wide and of about the same height, a gap of at least HALF_GAP line heights, and only ink
    that lies inside the other box is cut off. Small pieces, code and touching ink stay as found."""
    if len(boxes) < 2:
        return boxes
    ink = gray <= _otsu(gray)
    out = [list(b) for b in boxes]
    for i, a in enumerate(out):
        for b in out[i + 1 :]:
            left, right = (a, b) if a[0] <= b[0] else (b, a)
            hl, hr = left[3] - left[1], right[3] - right[1]
            h = min(hl, hr)
            if h <= 0 or h < 0.75 * max(hl, hr) or min(left[2] - left[0], right[2] - right[0]) < WIDE_HALF * h:
                continue
            y0, y1 = int(max(left[1], right[1])), int(min(left[3], right[3]))
            if y1 - y0 < 0.5 * h or left[2] <= right[0] or left[2] - right[0] > h:
                continue
            x0, x1 = int(max(left[0], right[0] - 3 * h)), int(min(right[2], left[2] + 3 * h))
            gap = _widest_blank(ink[y0:y1, x0:x1].any(axis=0))
            if gap is None or gap[1] - gap[0] < HALF_GAP * h:
                continue
            g0, g1 = x0 + gap[0], x0 + gap[1]
            if g0 > right[0] or g1 < left[2] - h:  # the gap is not where the two boxes meet
                continue
            left[2] = min(left[2], float(max(g0 + 1, right[0])))  # what left cedes lies inside right
            right[0] = max(right[0], float(min(g1 - 1, left[2])))  # and the other way round
    return [tuple(b) for b in out]  # type: ignore[misc]


def _verse_rows(boxes: list[Box], texts: list[str]) -> list[Box]:
    """On a page of couplets (a gutter, see _gutter, with rows that rhyme across it), the pieces of one half-line are
    joined into one box, and specks inside the gutter are dropped. Some editions space the words of a half-line so
    widely that the line finder boxes each word or two on its own; read apart, the pieces come out in the wrong
    order. A speck between the halves (a mark, a stray dot) was read as a line of its own ('،'). Pages without a
    gutter or rhyme (tables, prose columns) stay as found."""
    gutter = _gutter(boxes)
    if gutter is None or rules.is_verse(gutter[2], texts) is not True:
        return boxes
    g0, g1, _ = gutter
    h = line_height(boxes)

    def in_gutter(b: Box) -> bool:
        return g0 <= (b[0] + b[2]) / 2 <= g1 and b[2] - b[0] < 1.5 * h

    def side(b: Sequence[float]) -> str | None:  # the right or left half, None for a line across the whole gutter
        return "right" if b[0] >= g0 else "left" if b[2] <= g1 else None

    kept = [b for b in boxes if not in_gutter(b)]
    out: list[list[float]] = []
    for b in sorted(kept, key=lambda b: -b[2]):  # right to left
        for o in out:
            same_row = min(o[3], b[3]) - max(o[1], b[1]) >= 0.5 * min(o[3] - o[1], b[3] - b[1])
            same_side = side(b) is not None and side(b) == side(o)
            near = o[0] - b[2] <= JOIN_GAP * h
            alike = 0.6 <= (b[3] - b[1]) / max(1.0, o[3] - o[1]) <= 1.6
            if same_row and same_side and near and alike:
                o[0], o[1], o[3] = min(o[0], b[0]), min(o[1], b[1]), max(o[3], b[3])
                break
        else:
            out.append(list(b))
    joined = [tuple(b) for b in out]  # type: ignore[misc]
    if len(joined) == len(boxes):
        return boxes
    return sorted(joined, key=lambda b: (b[1], -b[2]))  # type: ignore[return-value]


def _gutter(boxes: list[Box]) -> tuple[float, float, list[tuple[int, int]]] | None:
    """(x0, x1, rows) of the blank band between the halves of couplets: at least GUTTER_ROWS rows with a wide box
    (WIDE_HALF line heights, not a table cell) ending right of it and another starting left of it (rows: their
    (right, left) ids), couplets making up COUPLET_SHARE of the lines, and hardly any box crossing the band.
    None when the page has no such band."""
    h = line_height(boxes)
    lines = [b for b in boxes if 0.6 * h <= b[3] - b[1] <= 1.8 * h and b[2] - b[0] >= h]
    if len(lines) < 2 * GUTTER_ROWS:
        return None
    lo, hi = min(b[0] for b in lines), max(b[2] for b in lines)
    span = hi - lo
    xs = np.arange(int(lo + 0.3 * span), int(lo + 0.7 * span))
    if not len(xs):
        return None
    cover = np.array([sum(b[0] <= x <= b[2] for b in lines) for x in xs])
    blank = cover <= GUTTER_CROSS * len(lines)
    run = _widest_blank(~blank)
    if run is None or run[1] - run[0] < 0.3 * h:
        return None
    g0, g1 = float(xs[run[0]]), float(xs[run[1] - 1])
    pairs = []
    for i, b in enumerate(boxes):
        if b not in lines or b[0] < g1:
            continue
        left = [  # a right half: the left half on its row
            k
            for k, c in enumerate(boxes)
            if c in lines and c[2] <= g0 and min(b[3], c[3]) - max(b[1], c[1]) >= 0.5 * min(b[3] - b[1], c[3] - c[1])
        ]
        if left:
            k = max(left, key=lambda k: boxes[k][2])
            if min(b[2] - b[0], boxes[k][2] - boxes[k][0]) >= WIDE_HALF * h:  # halves, not table cells
                pairs.append((i, k))
    if len(pairs) < GUTTER_ROWS or 2 * len(pairs) < COUPLET_SHARE * len(lines):
        return None
    return g0, g1, pairs


def _otsu(gray: np.ndarray) -> float:
    t, _ = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return float(t)


def _widest_blank(cols: np.ndarray) -> tuple[int, int] | None:
    """(start, end) of the longest run of False in cols, None when there is none."""
    best, start = None, None
    for k, v in enumerate([*cols.tolist(), True]):
        if not v and start is None:
            start = k
        elif v and start is not None:
            if best is None or k - start > best[1] - best[0]:
                best = (start, k)
            start = None
    return best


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
    texty = _text_pictures(det.regions, det.boxes, det.texts)
    tabular = _tables_seen_as_pictures(det.regions, det.boxes, det.texts) | _covered_by_text(
        det.regions, det.boxes, det.texts, np.asarray(gray)
    )
    regions = [
        r
        for r in det.regions
        if not (id(r) in texty and area(r.box) >= WHOLE_PAGE * width * height) and id(r) not in tabular
    ]
    layout = structure(det.boxes, det.texts, regions, np.asarray(gray), couplets)
    roles = _page_numbers(layout.roles, det.texts)
    lines = [
        Line(
            box=tuple(round(v) for v in b),  # type: ignore[arg-type]
            text=t,
            visual=v,
            role=r,
            start=i in layout.starts,
            reader="english" if i in det.english else "ketab",
        )
        for i, (b, t, v, r) in enumerate(zip(det.boxes, det.texts, det.visuals, roles))
    ]
    assets, crops = _assets(name, gray, regions, det.boxes, det.texts, texty, tables)
    _link_captions(assets, lines, height)
    page = Page(
        name=name,
        width=width,
        height=height,
        lines=lines,
        order=layout.order,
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
    boxes: list[Box], texts: list[str], regions: list[Region], gray: np.ndarray, couplets: CoupletModel
) -> PageStructure:
    """Roles, reading order, paragraph starts and couplets from the lines, their text and the detector's regions."""
    height, width = gray.shape
    hints = {i: _hint(b, regions) for i, b in enumerate(boxes)}
    figures = [r.box for r in regions if r.label in FIGURE_LABELS and r.score >= ASSET_MIN_SCORE]
    base = rules.layout(boxes, texts, width, height, hints, figures)
    roles = [base.roles.get(i, Role.BODY) for i in range(len(boxes))]
    if boxes:
        assets = [r.box for r in regions if r.label in ("table", "picture") and r.score >= ASSET_MIN_SCORE]
        for ids in rules.split_spread(boxes, width, height) or [list(range(len(boxes)))]:  # each page on its own
            found = apply_separator_rule(
                {k: roles[i] for k, i in enumerate(ids)}, [boxes[i] for i in ids], gray, assets
            )
            for k, i in enumerate(ids):
                roles[i] = found[k]
        roles = _drop_watermarks(roles, boxes, gray)
        _extend_code(roles, boxes, texts)
    pairs = _couplets(couplets.pairs(boxes, texts, width, height, regions, base), roles, base, texts)
    for a, b in pairs:
        roles[a] = roles[b] = Role.POETRY
    order = _pairs_in_order(base.order, [(a, b) for a, b in pairs if _rtl(texts[a]) and _rtl(texts[b])])
    return PageStructure(roles=roles, order=order, starts=set(base.starts), pairs=pairs, entries=base.entries)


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


def line_crop(gray: np.ndarray, b: Box) -> np.ndarray:
    """The line with a margin: 0.3 line heights left and right, 0.1 above and below. Where the image ends first
    (a line touching the edge of a cut-out image), the margin is filled with paper, as the reader saw in training."""
    height, width = gray.shape
    h = max(4.0, b[3] - b[1])
    want = (round(b[0] - 0.3 * h), round(b[1] - 0.1 * h), round(b[2] + 0.3 * h), round(b[3] + 0.1 * h))
    x0, y0, x1, y1 = max(0, want[0]), max(0, want[1]), min(width, want[2]), min(height, want[3])
    crop = gray[y0:y1, x0:x1]
    pad = (y0 - want[1], want[3] - y1, x0 - want[0], want[2] - x1)  # top, bottom, left, right
    if crop.size and any(p > 0 for p in pad):
        paper = int(np.percentile(crop, 90))
        crop = cv2.copyMakeBorder(crop, *(max(0, p) for p in pad), cv2.BORDER_CONSTANT, value=paper)
    return crop


def _read(models: Models, gray: np.ndarray, boxes: list[Box]) -> tuple[list[str], list[str], set[int]]:
    crops = [line_crop(gray, b) for b in boxes]
    reads = models.reader.recognize(crops, split=False) if crops else []  # one detected line per crop
    texts = [r.text for r in reads]
    visuals = [r.visual for r in reads]
    english: set[int] = set()
    if models.english is not None:
        for i, r in enumerate(reads):
            if looks_english(r.visual):
                text, confidence = models.english.read(crops[i])
                if text and confidence > r.confidence:
                    texts[i] = visuals[i] = text
                    english.add(i)
    return texts, visuals, english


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


def _text_pictures(regions: list[Region], boxes: list[Box], texts: list[str]) -> set[int]:
    """ids of the picture regions that are made of text lines (see TEXT_PICTURE_LINES)."""
    out = set()
    for r in regions:
        if r.label != "picture" or r.score < ASSET_MIN_SCORE:
            continue
        inside = [i for i, b in enumerate(boxes) if contains_center(r.box, b)]
        wordy = sum(len(WORD.findall(texts[i] or "")) >= 2 for i in inside)
        if wordy >= TEXT_PICTURE_LINES and wordy >= TEXT_PICTURE_SHARE * len(inside):
            out.add(id(r))
    return out


def _tables_seen_as_pictures(regions: list[Region], boxes: list[Box], texts: list[str]) -> set[int]:
    """ids of picture regions that are also found as a table and hold TEXT_PICTURE_LINES lines of words (a signed table
    of names): the table is kept, whatever the scores. A chart found both ways (numbers, Latin labels) stays a
    picture."""
    tables = [r for r in regions if r.label == "table" and r.score >= ASSET_MIN_SCORE]
    out = set()
    for r in regions:
        if r.label != "picture" or not any(iou(r.box, t.box) > 0.6 for t in tables):
            continue
        inside = [i for i, b in enumerate(boxes) if contains_center(r.box, b)]
        if sum(len(WORD.findall(texts[i] or "")) >= 2 for i in inside) >= TEXT_PICTURE_LINES:
            out.add(id(r))
    return out


def _covered_by_text(regions: list[Region], boxes: list[Box], texts: list[str], gray: np.ndarray) -> set[int]:
    """In an image of a few lines (a paragraph cut out of a page, at most SNIPPET_LINES line heights tall): ids of the
    picture and ornament regions that are text, TEXT_INK of their ink inside line boxes and most of those lines with
    words (any script), or TEXT_COVER of their area under such lines. The layout model calls such an image a picture,
    often with smaller pictures inside it. Pictures too unsure to be kept as an image are left out too, so their lines
    are not dropped as the text of a picture."""
    height, width = gray.shape
    pictures = [r for r in regions if r.label in ("picture", "ornament")]
    if not boxes or not pictures or height > SNIPPET_LINES * line_height(boxes):
        return set()  # a page: its logos, icons and stamps can hold a "line" and keep their ink inside it
    ink = gray <= cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)[0]  # <=: 0 on a black-white image
    in_lines = np.zeros_like(ink)
    for b in boxes:
        in_lines[int(max(0, b[1])) : int(np.ceil(b[3])), int(max(0, b[0])) : int(np.ceil(b[2]))] = True

    def share(r: Region) -> float:
        x0, y0 = int(max(0, r.box[0])), int(max(0, r.box[1]))
        x1, y1 = int(min(width, np.ceil(r.box[2]))), int(min(height, np.ceil(r.box[3])))
        total = int(ink[y0:y1, x0:x1].sum())
        return float((ink[y0:y1, x0:x1] & in_lines[y0:y1, x0:x1]).sum()) / total if total else 0.0

    def cover(r: Region) -> float:  # share of the region's area under line boxes
        x0, y0 = int(max(0, r.box[0])), int(max(0, r.box[1]))
        x1, y1 = int(min(width, np.ceil(r.box[2]))), int(min(height, np.ceil(r.box[3])))
        return float(in_lines[y0:y1, x0:x1].mean()) if y1 > y0 and x1 > x0 else 0.0

    def wordy(r: Region) -> bool:
        inside = [i for i, b in enumerate(boxes) if contains_center(r.box, b)]
        n = sum(bool(LETTERS.search(texts[i] or "")) for i in inside)
        return bool(inside) and n >= TEXT_PICTURE_SHARE * len(inside)

    weak = {id(r) for r in pictures if r.score < ASSET_MIN_SCORE}  # never an image: its lines must not vanish either
    text = [r for r in pictures if (share(r) >= TEXT_INK or cover(r) >= TEXT_COVER) and wordy(r)]
    if not text:
        return weak
    # a smaller picture or ornament inside one that is text, with its ink in lines, is text too (a number, a mark)
    return weak | {
        id(r)
        for r in pictures
        if any(r is t for t in text) or (share(r) >= TEXT_INK and any(_inside(r, t) for t in text))
    }


def _inside(a: Region, b: Region) -> bool:
    return (
        a.box[0] >= b.box[0] - 2 and a.box[1] >= b.box[1] - 2 and a.box[2] <= b.box[2] + 2 and a.box[3] <= b.box[3] + 2
    )


def _page_numbers(roles: list[Role], texts: list[str]) -> list[Role]:
    """'صفحه N از M' is a page number wherever it sits."""
    return [Role.PAGE_NUMBER if PAGE_OF.match(t or "") else r for r, t in zip(roles, texts)]


def _assets(
    name: str,
    gray: Image.Image,
    regions: list[Region],
    boxes: list[Box],
    texts: list[str],
    texty: frozenset[int] | set[int] = frozenset(),
    table_model: TableModel | None = None,
):
    """Crops of pictures, tables, formulas and ornaments. A region found twice (as a table and as a picture) is kept
    once, under its more confident label. ``texty``: ids of the picture regions made of text lines."""
    width, height = gray.size
    kept: list[Region] = []
    for r in sorted(
        (r for r in regions if r.label in ASSET_LABELS and r.score >= ASSET_MIN_SCORE), key=lambda r: -r.score
    ):
        if not any(iou(k.box, r.box) > 0.6 for k in kept):
            kept.append(r)
    assets: list[Asset] = []
    crops: dict[str, Image.Image] = {}
    for r in sorted(kept, key=lambda r: r.box[1]):
        x0, y0, x1, y1 = (int(v) for v in r.box)
        file = f"{name}_{len(assets):02d}_{r.label}.png"
        crops[file] = gray.crop(asset_crop_box((x0, y0, x1, y1), (width, height)))
        asset = Asset(label=r.label, box=(x0, y0, x1, y1), file=file, score=round(r.score, 3), text=id(r) in texty)
        if r.label == "table":
            inside = [i for i, b in enumerate(boxes) if contains_center(asset.box, b)]
            found = None
            if table_model is not None:
                cells = table_model.cells(np.asarray(gray), asset.box)
                found = grid_table(cells, [boxes[i] for i in inside], [texts[i] for i in inside])
            if found is not None:
                asset.cells = found.rows
                asset.spans = [[list(s) for s in row] for row in found.spans]
            else:
                asset.cells = table_cells([boxes[i] for i in inside], [texts[i] for i in inside])
        assets.append(asset)
    return assets, crops


def asset_crop_box(box: Box, size: tuple[int, int]) -> tuple[int, int, int, int]:
    """An asset's box with a 4-pixel margin, inside the page."""
    x0, y0, x1, y1 = (int(v) for v in box)
    return max(0, x0 - 4), max(0, y0 - 4), min(size[0], x1 + 4), min(size[1], y1 + 4)


def _link_captions(assets: list[Asset], lines: list[Line], height: int) -> None:
    """Each caption line goes to an asset just above or below it that overlaps it horizontally.

    A book puts the captions of one kind of asset on one side: under every picture, or over every table, or over
    every photo of a product grid. With two or more assets of a kind on the page, the side that gives more captions
    an asset wins (the nearest asset could be the next row's photo); otherwise the nearest asset does.
    """
    # a bare number is never a caption (a page number, or a stray digit of the text the detector boxed as one)
    captions = [
        i for i, line in enumerate(lines) if line.role == Role.CAPTION and not BARE_NUMBER.match(line.text or "")
    ]
    for label in sorted({a.label for a in assets} - {"ornament"}):
        targets = [k for k, a in enumerate(assets) if a.label == label]
        links = _caption_links(captions, targets, assets, lines, height, "near")
        if len(targets) >= 2:
            below = _caption_links(captions, targets, assets, lines, height, "below")
            above = _caption_links(captions, targets, assets, lines, height, "above")
            if len(below) != len(above):
                links = max(below, above, key=len)
        for i, k in links.items():
            assets[k].caption_lines.append(i)
        captions = [i for i in captions if i not in links]
    for a in assets:
        a.caption_lines.sort(key=lambda i: lines[i].box[1])


def _caption_links(captions, targets, assets, lines, height, side: str) -> dict[int, int]:
    """caption line -> asset, looking only below the assets, only above them, or on the nearer side."""
    out: dict[int, int] = {}
    slack = 0.01 * height  # a caption box may touch the asset's edge
    for i in captions:
        b = lines[i].box
        best = None
        for k in targets:
            a = assets[k].box
            under, over = b[1] - a[3], a[1] - b[3]
            gap = {"below": under, "above": over, "near": min(abs(under), abs(over))}[side]
            overlap = min(b[2], a[2]) - max(b[0], a[0])
            if overlap > 0 and -slack < gap < 0.12 * height and (best is None or gap < best[0]):
                best = (gap, k)
        if best:
            out[i] = best[1]
    return out
