"""The book as Markdown and as a Word document (.docx), from the same page chunks as the EPUB.

The renderer's XHTML uses a small fixed set of elements (paragraphs, headings, couplets, footnotes, code, tables,
figures, ornaments); they are read back into blocks and written out again. The Word file is plain WordprocessingML
written with the standard library: right-to-left paragraphs and tables, Latin runs left to right, headings that
nest like the table of contents (Word's navigation pane), couplets as a two-column table without borders.
"""

from __future__ import annotations

import io
import re
import zipfile
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from html.parser import HTMLParser
from pathlib import Path
from xml.sax.saxutils import escape as xml_escape

from PIL import Image

from ...raised import Span, markup, part, pieces
from .toc import TocEntry


class Text(str):
    """Text of a block that knows which stretches of it are raised. Used as a plain string it is just its characters."""

    raised: tuple[Span, ...] = ()
    notes: tuple[str, ...] = ()  # for each of them the id (Block.anchor) of its footnote, or ""

    @classmethod
    def of(cls, text: str, raised: Sequence[Span] = (), notes: Sequence[str] = ()) -> Text:
        out = cls(text)
        out.raised = tuple(raised)
        out.notes = tuple(notes) or ("",) * len(out.raised)
        return out


def _raised(text: str) -> tuple[Span, ...]:
    return text.raised if isinstance(text, Text) else ()


def _notes(text: str) -> tuple[str, ...]:
    return text.notes if isinstance(text, Text) else ()


@dataclass
class Block:
    kind: str  # heading, paragraph, couplet, note, code, table, figure, ornament
    text: str = ""
    parts: list[str] = field(default_factory=list)  # couplet: right half, left half
    rows: list[list[str]] = field(default_factory=list)  # table: rows of cells, right to left
    spans: list[list[tuple[int, int]]] = field(default_factory=list)  # table: (rowspan, colspan) of each cell
    src: str = ""  # figure, ornament: assets/<file>
    caption: str = ""
    anchor: str = ""  # heading, linked footnote: its id


TEXT_TAGS = {"p": "paragraph", "h3": "heading", "aside": "note", "pre": "code"}


class _Reader(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.blocks: list[Block] = []
        self.block: Block | None = None
        self.buf: list[str] | None = None
        self.raised: list[Span] = []  # in the text of buf
        self.notes: list[str] = []  # the footnote each of them links to, or ""
        self.sup = 0  # where the open <sup> starts
        self.link = ""  # the footnote of the open <a>

    def handle_starttag(self, tag: str, attrs) -> None:
        a = dict(attrs)
        if tag == "sup":
            self.sup = self._length()
            return
        if tag == "a":
            self.link = (a.get("href") or "").lstrip("#")
            return
        if tag in TEXT_TAGS or tag in ("span", "td", "figcaption", "caption"):
            self.raised, self.notes = [], []
        if tag in TEXT_TAGS and self.block is None:
            self.block, self.buf = Block(TEXT_TAGS[tag], anchor=a.get("id") or ""), []
        elif tag == "div" and a.get("class") in ("beyt", "orn"):
            self.block = Block("couplet" if a["class"] == "beyt" else "ornament")
        elif tag == "figure":
            self.block = Block("figure")
        elif tag == "table":
            self.block = Block("table")
        elif tag == "img" and self.block is not None:
            self.block.src = a.get("src") or ""
        elif tag == "tr" and self.block is not None:
            self.block.rows.append([])
            self.block.spans.append([])
        elif tag in ("span", "td", "figcaption", "caption"):
            self.buf = []
            if tag == "td" and self.block is not None and self.block.spans:
                self.block.spans[-1].append((_count(a.get("rowspan")), _count(a.get("colspan"))))

    def handle_endtag(self, tag: str) -> None:
        b = self.block
        if b is None:
            return
        if tag == "sup":
            self.raised.append((self.sup, self._length()))
            self.notes.append(self.link)
            return
        if tag == "a":
            self.link = ""
            return
        text = Text.of("".join(self.buf or []), self.raised, self.notes)
        if tag in TEXT_TAGS and b.kind == TEXT_TAGS[tag]:
            b.text = text
            self._close()
        elif tag == "span" and b.kind == "couplet":
            b.parts.append(text)
        elif tag == "td" and b.rows:
            b.rows[-1].append(text)
        elif tag in ("figcaption", "caption"):
            b.caption = text
        elif (tag == "div" and b.kind in ("couplet", "ornament")) or tag in ("figure", "table"):
            self._close()
        if tag in ("span", "td", "figcaption", "caption"):
            self.buf = None

    def handle_data(self, data: str) -> None:
        if self.buf is not None:
            self.buf.append(data)

    def _length(self) -> int:
        return sum(map(len, self.buf or []))

    def _close(self) -> None:
        if self.block is not None:
            self.blocks.append(self.block)
        self.block, self.buf = None, None


def _count(value: str | None) -> int:
    return max(1, int(value)) if value and value.isdigit() else 1


@dataclass
class Slot:
    """One position of a table's full grid."""

    text: str
    cell: int  # which cell covers it (a merged cell covers several slots)
    top: bool  # the cell's first row
    left: bool  # the cell's first column (columns counted from the right)
    rows: int  # the cell's rowspan


def grid(rows: list[list[str]], spans: list[list[tuple[int, int]]]) -> list[list[Slot]]:
    """Rows of cells with spans -> the full grid, right to left (an empty slot where no cell reaches)."""
    out: dict[tuple[int, int], Slot] = {}
    n = 0
    for r, row in enumerate(rows):
        c = 0
        for k, text in enumerate(row):
            while (r, c) in out:
                c += 1
            rowspan, colspan = spans[r][k] if r < len(spans) and k < len(spans[r]) else (1, 1)
            for dr in range(rowspan):
                for dc in range(colspan):
                    out[(r + dr, c + dc)] = Slot(text, n, dr == 0, dc == 0, rowspan)
            n += 1
            c += colspan
    if not out:
        return []
    height, width = max(r for r, _ in out) + 1, max(c for _, c in out) + 1
    blank = iter(range(n, n + height * width))
    return [[out.get((r, c)) or Slot("", next(blank), True, True, 1) for c in range(width)] for r in range(height)]


def blocks(chunks: Sequence[str]) -> list[Block]:
    reader = _Reader()
    for chunk in chunks:
        reader.feed(chunk)
    reader.close()
    return reader.blocks


def footnotes(items: Sequence[Block]) -> tuple[list[Block], dict[str, Block]]:
    """The blocks with every link that has both ends, and the linked footnotes by id. A link without its note, or a note
    without a link, becomes a plain superscript, or a plain note."""
    texts = [t for b in items if b.kind != "note" for t in (b.text, *b.parts)]
    linked = {n for t in texts for n in _notes(t)} & {b.anchor for b in items if b.kind == "note"} - {""}

    def clean(t: str) -> str:
        return Text.of(t, _raised(t), [n if n in linked else "" for n in _notes(t)]) if any(_notes(t)) else t

    out = [replace(b, text=clean(b.text), parts=[clean(t) for t in b.parts]) for b in items]
    notes = {b.anchor: b for b in out if b.kind == "note" and b.anchor in linked}
    return out, notes


def heading_levels(toc: Sequence[TocEntry]) -> dict[str, int]:
    """Heading anchor -> level (1..3) as in the table of contents; headings left out of it are level 3."""
    return {e.href.partition("#")[2]: e.level for e in toc if "#" in e.href}


# ---------------------------------------------------------------- Markdown

_MD_SPECIAL = re.compile(r"([\\`*_\[\]<>|])")
_MD_BLOCK_START = re.compile(r"^(\s*)([#>+\-=]|[0-9]+[.)])")  # Markdown counts ASCII digits only


def _md(text: str) -> str:
    def plain(t: str) -> str:
        return _MD_SPECIAL.sub(r"\\\1", re.sub(r"\s+", " ", t))

    def raised(t: str, k: int) -> str:
        return f"[^{notes[k][2:]}]" if notes[k] else f"<sup>{plain(t)}</sup>"

    notes = _notes(text)
    text = markup(text, _raised(text), plain, raised).strip()
    text = re.sub(r"^(\[\^\d+\]):", r"\1\\:", text)  # a reference at the start is not a definition
    return _MD_BLOCK_START.sub(lambda m: m.group(1) + "\\" + m.group(2), text)


def markdown(items: Sequence[Block], levels: dict[str, int] | None = None, title: str | None = None) -> str:
    levels = levels or {}
    items, notes = footnotes(items)
    out: list[str] = [f"# {_md(title)}"] if title else []
    for b in items:
        if b.kind == "heading":
            out.append("#" * (1 + levels.get(b.anchor, 3)) + " " + _md(b.text))
        elif b.kind == "paragraph":
            out.append(_md(b.text))
        elif b.kind == "couplet":  # one hemistich per line
            out.append("  \n".join(_md(p) for p in b.parts))
        elif b.kind == "note":
            out.append((f"[^{b.anchor[2:]}]: " if b.anchor in notes else "> ") + _md(b.text))
        elif b.kind == "code":
            fence = "````" if "```" in b.text else "```"
            out.append(f"{fence}\n{b.text}\n{fence}")
        elif b.kind == "table" and b.rows:  # Markdown has no merged cells: a merged cell's text is written once
            rows = [[_md(x.text) if x.top and x.left else "" for x in r] for r in grid(b.rows, b.spans)]
            width = max(len(r) for r in rows)
            table = ["| " + " | ".join(rows[0]) + " |", "|" + " --- |" * width]
            table += ["| " + " | ".join(r) + " |" for r in rows[1:]]
            out.extend(([_md(b.caption)] if b.caption else []) + ["\n".join(table)])
        elif b.kind == "figure":
            out.append(f"![{_md(str(b.caption))}]({b.src})" + (f"\n\n{_md(b.caption)}" if b.caption else ""))
        elif b.kind == "ornament":
            out.append("* * *")
    return "\n\n".join(x for x in out if x.strip()) + "\n"


def write_markdown(path: str | Path, chunks: Sequence[str], toc: Sequence[TocEntry], title: str) -> None:
    Path(path).write_text(markdown(blocks(chunks), heading_levels(toc), title), encoding="utf-8")


# ---------------------------------------------------------------- Word

XML = '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
W_NS = (
    'xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main" '
    'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
    'xmlns:wp="http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing" '
    'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
    'xmlns:pic="http://schemas.openxmlformats.org/drawingml/2006/picture"'
)
FONT = "Times New Roman"  # has Persian letters on Windows and macOS; Word substitutes if a reader prefers another
LATIN = re.compile(r"[A-Za-z](?:[A-Za-z0-9 .,:;'\"()\-–/&%+=?!]*[A-Za-z0-9)%.])?")
LATIN_SPLIT = re.compile(f"({LATIN.pattern})")
BAD_XML = re.compile("[\x00-\x08\x0b\x0c\x0e-\x1f￾￿]")
EMU_PER_PIXEL = 914400 / 200  # crops are rendered at about 200 dpi
TEXT_WIDTH_EMU = int(6.2 * 914400)  # A4 with 1-inch margins


def _x(text: str) -> str:
    return xml_escape(BAD_XML.sub("", text), {'"': "&quot;"})


def _runs(text: str, rtl: bool = True, props: str = "") -> str:
    """Runs of the text: Latin stretches left to right, the rest right to left; raised numbers as superscript, with
    their footnote if they have one."""
    spans = _raised(text)
    notes = {a: n for (a, _), n in zip(spans, _notes(text)) if n}

    def run(t: str, right_to_left: bool, up: bool = False, note: str = "") -> str:
        rpr = props + ('<w:vertAlign w:val="superscript"/>' if up else "") + ("<w:rtl/>" if right_to_left else "")
        # the number stays the printed one ("custom mark"): the note's own text starts with it too
        ref = f'<w:footnoteReference w:customMarkFollows="1" w:id="{note[2:]}"/>' if note else ""
        return f'<w:r>{f"<w:rPr>{rpr}</w:rPr>" if rpr else ""}{ref}<w:t xml:space="preserve">{_x(t)}</w:t></w:r>'

    if not rtl:
        return run(text, False)
    out, at = [], 0
    for k, t in enumerate(LATIN_SPLIT.split(text)):  # right-to-left, Latin, right-to-left, ...
        for piece, up in pieces(t, part(spans, at, at + len(t))):
            out.append(run(piece, k % 2 == 0, up is not None, notes.get(at, "") if up is not None else ""))
            at += len(piece)
    return "".join(out)


def _para(text: str, style: str | None = None, rtl: bool = True, extra: str = "") -> str:
    ppr = (f'<w:pStyle w:val="{style}"/>' if style else "") + extra
    return f"<w:p>{f'<w:pPr>{ppr}</w:pPr>' if ppr else ''}{_runs(text, rtl)}</w:p>"


SPACER = '<w:p><w:pPr><w:spacing w:after="0"/></w:pPr></w:p>'


def _cell(content: str, width: int, merge: str = "") -> str:
    return f'<w:tc><w:tcPr><w:tcW w:w="{width}" w:type="dxa"/>{merge}</w:tcPr>{content}</w:tc>'


def _table(
    rows: list[list[str]], borders: bool, cell_style: str, spans: list[list[tuple[int, int]]] | None = None
) -> str:
    """A right-to-left table; ``spans``: (rowspan, colspan) of each cell, for merged cells (gridSpan / vMerge)."""
    full = grid(rows, spans or [])
    width = max(len(r) for r in full)
    total = 9000  # twentieths of a point: the A4 text width
    col = total // width
    line = '<w:{0} w:val="single" w:sz="4" w:space="0" w:color="888888"/>'
    edges = ("top", "left", "bottom", "right", "insideH", "insideV")
    tbl_borders = "".join(line.format(e) for e in edges) if borders else ""
    columns = f'<w:gridCol w:w="{col}"/>' * width
    out = [
        f'<w:tbl><w:tblPr><w:bidiVisual/><w:tblW w:w="{total}" w:type="dxa"/><w:jc w:val="center"/>'
        f'<w:tblBorders>{tbl_borders}</w:tblBorders><w:tblLayout w:type="fixed"/></w:tblPr>'
        f"<w:tblGrid>{columns}</w:tblGrid>"
    ]
    for r in full:
        tcs = []
        c = 0
        while c < len(r):
            slot, n = r[c], 1
            while c + n < len(r) and r[c + n].cell == slot.cell:
                n += 1
            merge = (f'<w:gridSpan w:val="{n}"/>' if n > 1 else "") + (
                "" if slot.rows == 1 else '<w:vMerge w:val="restart"/>' if slot.top else "<w:vMerge/>"
            )
            tcs.append(_cell(_para(slot.text if slot.top else "", cell_style), col * n, merge))
            c += n
        out.append("<w:tr>" + "".join(tcs) + "</w:tr>")
    out.append("</w:tbl>")
    return "".join(out)


def _picture(rel: str, k: int, size: tuple[int, int], max_height: float, alt: str) -> str:
    cx, cy = size[0] * EMU_PER_PIXEL, size[1] * EMU_PER_PIXEL
    shrink = min(1.0, TEXT_WIDTH_EMU / cx, max_height * 914400 / cy)
    cx, cy = int(cx * shrink), int(cy * shrink)
    return (
        '<w:p><w:pPr><w:pStyle w:val="Figure"/></w:pPr><w:r><w:drawing>'
        f'<wp:inline distT="0" distB="0" distL="0" distR="0"><wp:extent cx="{cx}" cy="{cy}"/>'
        f'<wp:docPr id="{k}" name="Picture {k}" descr="{_x(alt)}"/>'
        '<wp:cNvGraphicFramePr><a:graphicFrameLocks noChangeAspect="1"/></wp:cNvGraphicFramePr>'
        '<a:graphic><a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/picture"><pic:pic>'
        f'<pic:nvPicPr><pic:cNvPr id="{k}" name="Picture {k}"/><pic:cNvPicPr/></pic:nvPicPr>'
        f'<pic:blipFill><a:blip r:embed="{rel}"/><a:stretch><a:fillRect/></a:stretch></pic:blipFill>'
        f'<pic:spPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="{cx}" cy="{cy}"/></a:xfrm>'
        '<a:prstGeom prst="rect"><a:avLst/></a:prstGeom></pic:spPr>'
        "</pic:pic></a:graphicData></a:graphic></wp:inline></w:drawing></w:r></w:p>"
    )


def _style(sid: str, name: str, ppr: str = "", rpr: str = "", based: str = "Normal", extra: str = "") -> str:
    base = f'<w:basedOn w:val="{based}"/>' if based else ""
    return (
        f'<w:style w:type="paragraph" w:styleId="{sid}"><w:name w:val="{name}"/>{base}{extra}<w:qFormat/>'
        f"<w:pPr>{ppr}</w:pPr><w:rPr>{rpr}</w:rPr></w:style>"
    )


def _heading_style(level: int, size: int) -> str:
    return _style(
        f"Heading{level}",
        f"heading {level}",
        f'<w:keepNext/><w:spacing w:before="360" w:after="120"/><w:outlineLvl w:val="{level - 1}"/>',
        f'<w:b/><w:bCs/><w:sz w:val="{size}"/><w:szCs w:val="{size}"/>',
        extra='<w:next w:val="Normal"/>',
    )


STYLES = (
    f"{XML}<w:styles {W_NS}>"
    "<w:docDefaults><w:rPrDefault><w:rPr>"
    f'<w:rFonts w:ascii="{FONT}" w:hAnsi="{FONT}" w:cs="{FONT}" w:eastAsia="{FONT}"/>'
    '<w:sz w:val="24"/><w:szCs w:val="28"/><w:lang w:val="en-US" w:bidi="fa-IR"/>'
    "</w:rPr></w:rPrDefault><w:pPrDefault><w:pPr>"
    '<w:bidi/><w:spacing w:after="120" w:line="360" w:lineRule="auto"/><w:jc w:val="both"/>'
    "</w:pPr></w:pPrDefault></w:docDefaults>"
    + _style("Normal", "Normal", based="", extra="").replace(
        '<w:style w:type="paragraph"', '<w:style w:type="paragraph" w:default="1"', 1
    )
    + _style("Title", "Title", '<w:spacing w:after="480"/><w:jc w:val="center"/>', '<w:b/><w:bCs/><w:szCs w:val="48"/>')
    + _heading_style(1, 40)
    + _heading_style(2, 34)
    + _heading_style(3, 30)
    + _style("Verse", "Verse", '<w:spacing w:after="0"/><w:jc w:val="center"/>')
    + _style(
        "Note",
        "Footnote",
        '<w:pBdr><w:top w:val="single" w:sz="4" w:space="4" w:color="999999"/></w:pBdr>',
        '<w:sz w:val="20"/><w:szCs w:val="22"/>',
    )
    + _style(
        "Code",
        "Code",
        '<w:shd w:val="clear" w:color="auto" w:fill="F4F4F4"/><w:bidi w:val="0"/>'
        '<w:spacing w:after="0" w:line="240" w:lineRule="auto"/><w:jc w:val="left"/>',
        '<w:rFonts w:ascii="Courier New" w:hAnsi="Courier New" w:cs="Courier New"/><w:sz w:val="20"/>',
    )
    + _style("TableText", "Table text", '<w:spacing w:after="0"/><w:jc w:val="center"/>')
    + _style("Figure", "Figure", '<w:keepNext/><w:jc w:val="center"/>')
    + _style("Caption", "caption", '<w:jc w:val="center"/>', '<w:i/><w:iCs/><w:sz w:val="20"/><w:szCs w:val="22"/>')
    + "</w:styles>"
)


def _one_reference(items: Sequence[Block]) -> None:
    """Word keeps one reference per footnote: further ones in the text are plain superscripts."""
    seen: set[str] = {""}
    for b in items:
        for t in (b.text, *b.parts):
            if any(_notes(t)):
                t.notes = tuple(n if n not in seen and not seen.add(n) else "" for n in t.notes)


def _add_footnotes(files: dict[str, str], notes: Sequence[Block]) -> None:
    """The parts of a Word file that real footnotes need."""

    def line(kind: str, k: int) -> str:
        return (
            f'<w:footnote w:type="{kind}" w:id="{k}"><w:p><w:pPr>'
            f'<w:spacing w:after="0" w:line="240" w:lineRule="auto"/>'
            f"</w:pPr><w:r><w:{kind}/></w:r></w:p></w:footnote>"
        )

    style = _style(
        "FootnoteText",
        "footnote text",
        '<w:spacing w:after="0" w:line="240" w:lineRule="auto"/>',
        '<w:sz w:val="20"/><w:szCs w:val="22"/>',
    )
    texts = "".join(f'<w:footnote w:id="{b.anchor[2:]}">{_para(b.text, "FootnoteText")}</w:footnote>' for b in notes)
    files["word/footnotes.xml"] = (
        f"{XML}<w:footnotes {W_NS}>{line('separator', -1)}{line('continuationSeparator', 0)}{texts}</w:footnotes>"
    )
    files["word/settings.xml"] = (
        f'{XML}<w:settings {W_NS}><w:footnotePr><w:footnote w:id="-1"/><w:footnote w:id="0"/></w:footnotePr>'
        "</w:settings>"
    )
    files["word/styles.xml"] = files["word/styles.xml"].replace("</w:styles>", style + "</w:styles>")
    for name in ("footnotes", "settings"):
        files["[Content_Types].xml"] = files["[Content_Types].xml"].replace(
            "</Types>",
            f'<Override PartName="/word/{name}.xml" ContentType="application/vnd.openxmlformats-officedocument.'
            f'wordprocessingml.{name}+xml"/></Types>',
        )
        files["word/_rels/document.xml.rels"] = files["word/_rels/document.xml.rels"].replace(
            "</Relationships>",
            f'<Relationship Id="rId{name.title()}" Type="http://schemas.openxmlformats.org/officeDocument/2006/'
            f'relationships/{name}" Target="{name}.xml"/></Relationships>',
        )


def docx_bytes(items: Sequence[Block], levels: dict[str, int], title: str, asset_dir: str | Path) -> bytes:
    """``asset_dir``: the folder holding ``assets/<file>`` as referenced by figures and ornaments."""
    items, notes = footnotes(items)
    _one_reference(items)
    body: list[str] = [_para(title, "Title")] if title else []
    media: dict[str, tuple[str, bytes]] = {}  # src -> (relationship id, PNG bytes)
    sizes: dict[str, tuple[int, int]] = {}
    verses: list[list[str]] = []

    def close_verses() -> None:
        if verses:
            body.append(_table(verses, borders=False, cell_style="Verse"))
            body.append(SPACER)  # Word needs a paragraph between tables
            verses.clear()

    def image(src: str) -> str | None:
        if src not in media:
            path = Path(asset_dir) / src
            if not path.is_file():
                return None
            data = path.read_bytes()
            with Image.open(io.BytesIO(data)) as im:
                sizes[src] = im.size
            media[src] = (f"rIdImg{len(media) + 1}", data)
        return media[src][0]

    for b in items:
        if b.kind != "couplet":
            close_verses()
        if b.kind == "heading":
            body.append(_para(b.text, f"Heading{levels.get(b.anchor, 3)}"))
        elif b.kind == "paragraph":
            body.append(_para(b.text))
        elif b.kind == "couplet":
            verses.append(b.parts)
        elif b.kind == "note":
            if b.anchor not in notes:  # the others stand at the foot of their Word page
                body.append(_para(b.text, "Note"))
        elif b.kind == "code":
            body.extend(_para(line, "Code", rtl=False) for line in b.text.split("\n"))
        elif b.kind == "table" and b.rows:
            if b.caption:
                body.append(_para(b.caption, "Caption"))
            body.append(_table(b.rows, borders=True, cell_style="TableText", spans=b.spans))
            body.append(SPACER)
        elif b.kind in ("figure", "ornament"):
            rel = image(b.src)
            if rel is None:
                continue
            max_height = 8.0 if b.kind == "figure" else 0.5
            body.append(_picture(rel, len(body) + 1, sizes[b.src], max_height, b.caption))
            if b.caption:
                body.append(_para(b.caption, "Caption"))
    close_verses()

    section = (
        '<w:sectPr><w:pgSz w:w="11906" w:h="16838"/>'
        '<w:pgMar w:top="1440" w:right="1440" w:bottom="1440" w:left="1440" '
        'w:header="708" w:footer="708" w:gutter="0"/>'
        "<w:bidi/></w:sectPr>"
    )
    document = f"{XML}<w:document {W_NS}><w:body>" + "".join(body) + section + "</w:body></w:document>"
    rels = "".join(
        f'<Relationship Id="{rel}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" '
        f'Target="media/image{k}.png"/>'
        for k, (rel, _) in enumerate(media.values(), 1)
    )
    modified = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    files = {
        "[Content_Types].xml": (
            XML + '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
            '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
            '<Default Extension="xml" ContentType="application/xml"/><Default Extension="png" ContentType="image/png"/>'
            '<Override PartName="/word/document.xml" '
            'ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>'
            '<Override PartName="/word/styles.xml" '
            'ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.styles+xml"/>'
            '<Override PartName="/docProps/core.xml" '
            'ContentType="application/vnd.openxmlformats-package.core-properties+xml"/></Types>'
        ),
        "_rels/.rels": (
            XML + '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/'
            'officeDocument" Target="word/document.xml"/>'
            '<Relationship Id="rId2" Type="http://schemas.openxmlformats.org/package/2006/relationships/metadata/'
            'core-properties" Target="docProps/core.xml"/></Relationships>'
        ),
        "docProps/core.xml": (
            XML
            + '<cp:coreProperties xmlns:cp="http://schemas.openxmlformats.org/package/2006/metadata/core-properties" '
            'xmlns:dc="http://purl.org/dc/elements/1.1/" xmlns:dcterms="http://purl.org/dc/terms/" '
            'xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance">'
            f"<dc:title>{_x(title)}</dc:title><dc:language>fa-IR</dc:language><dc:creator>Ketab OCR</dc:creator>"
            f'<dcterms:modified xsi:type="dcterms:W3CDTF">{modified}</dcterms:modified></cp:coreProperties>'
        ),
        "word/_rels/document.xml.rels": (
            XML + '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rIdStyles" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/'
            f'styles" Target="styles.xml"/>{rels}</Relationships>'
        ),
        "word/document.xml": document,
        "word/styles.xml": STYLES,
    }
    if notes:
        _add_footnotes(files, list(notes.values()))
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as z:
        for name, text in files.items():
            z.writestr(name, text)
        for k, (_, data) in enumerate(media.values(), 1):
            z.writestr(f"word/media/image{k}.png", data, compress_type=zipfile.ZIP_STORED)
    return buffer.getvalue()


def write_docx(
    path: str | Path, chunks: Sequence[str], toc: Sequence[TocEntry], title: str, asset_dir: str | Path
) -> None:
    Path(path).write_bytes(docx_bytes(blocks(chunks), heading_levels(toc), title, asset_dir))
