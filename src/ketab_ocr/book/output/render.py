"""Pages -> XHTML, one chunk per page.

A paragraph that runs over a page break stays one paragraph; footnotes are placed after the paragraph they
interrupt, and raised numbers in the text link to them (see notes.py). Headings are collected (text and page) for the
table of contents.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from html import escape

from ...raised import Span, markup, part
from ..geometry import contains_center, line_height
from ..layout.rules import columns
from ..page import Asset, Line, Page
from ..roles import OUT_OF_FLOW, Role
from .notes import NOTE_START, TERM_NOTE, Links, link_notes, note_parts

NUMBER_START = re.compile(r"^[0-9۰-۹٠-٩]")

CSS = (
    "body{direction:rtl;font-family:serif;line-height:1.8}"
    " .beyt{display:flex;justify-content:space-between;margin:.2em 2em} .beyt span{width:45%;text-align:center}"
    " figure{text-align:center} figure img{max-width:100%} .orn{text-align:center} .orn img{max-height:2em}"
    " aside.fn{font-size:.85em;border-top:1px solid #999}"
    " table{border-collapse:collapse;margin:auto} td{border:1px solid #888;padding:.2em .5em}"
    " pre{direction:ltr;text-align:left;background:#f4f4f4;padding:.5em;white-space:pre-wrap}"
)


RAISED_CSS = " sup{line-height:0} a.noteref{text-decoration:none}"  # added when a book has raised numbers


def stylesheet(chunks: Sequence[str]) -> str:
    return CSS + (RAISED_CSS if any("<sup>" in c for c in chunks) else "")


def to_html(text: str, raised: Sequence[Span] = (), notes: Mapping[int, str] | None = None) -> str:
    """Escaped text, raised numbers as <sup>; ``notes``: the note id of the k-th raised number, if it has one."""

    def sup(t: str, k: int) -> str:
        note = (notes or {}).get(k)
        s = f"<sup>{escape(t)}</sup>"
        return f'<a class="noteref" role="doc-noteref" href="#{note}">{s}</a>' if note else s

    return markup(text, raised, escape, sup)


def _lines_html(lines: Sequence[Line]) -> str:
    return " ".join(to_html(x.text, x.raised) for x in lines)


@dataclass
class Heading:
    text: str
    chunk: int  # index of the page chunk it is in
    anchor: str


@dataclass
class _Flow:
    """What is still open at the end of a page: the paragraph's lines and the notes that interrupted it."""

    para: list[str] = field(default_factory=list)  # XHTML of each line
    notes: list[str] = field(default_factory=list)


class BookRenderer:
    def __init__(self) -> None:
        self.headings: list[Heading] = []
        self.chunks: list[str] = []
        self._flow = _Flow()
        self._links = Links()  # of the page being written
        self._n_notes = 0  # linked so far in the book
        self._source: str | None = None

    def render(self, pages: Sequence[Page]) -> list[str]:
        for page in pages:
            source = page.source.pdf if page.source else None
            if self.chunks and source != self._source:  # a paragraph never runs from one file into the next
                self._close()
            self._source = source
            self.chunks.append(self._page(page))
        self._close()
        return self.chunks

    def _close(self) -> None:
        tail = self._flush_parts()
        if self.chunks and tail:
            self.chunks[-1] = "\n".join(part for part in (self.chunks[-1], *tail) if part)

    def _flush_parts(self) -> list[str]:
        f = self._flow
        out = ([f"<p>{' '.join(f.para)}</p>"] if f.para else []) + f.notes
        f.para, f.notes = [], []
        return out

    def _page(self, p: Page) -> str:
        out: list[str] = []
        lines = p.lines
        partner = {a: b for a, b in p.pairs} | {b: a for a, b in p.pairs}
        in_asset = {
            i
            for a in p.assets
            if a.label in ("table", "picture") and not a.text
            for i, x in enumerate(lines)
            if contains_center(a.box, x.box)
        }
        caption_of = {i: k for k, a in enumerate(p.assets) for i in a.caption_lines}
        self._links = link_notes(p, in_asset | set(caption_of), self._n_notes + 1)
        self._n_notes += len(self._links.notes)

        def html(*ids: int) -> str:
            refs = self._links.refs
            return " ".join(
                to_html(x.text, x.raised, {k: refs[i, k] for k in range(len(x.raised)) if (i, k) in refs})
                for i, x in ((i, lines[i]) for i in ids)
            )

        pending = sorted(range(len(p.assets)), key=lambda k: p.assets[k].box[1])
        done: set[int] = set()

        def flush() -> None:
            out.extend(self._flush_parts())

        code: list[str] = []  # program lines of the open <pre> block

        def close_code() -> None:
            if code:
                text = "\n".join(code)
                out.append(f"<pre>{escape(text)}</pre>")
                code.clear()

        for i in p.order:
            line = lines[i]
            if i in done or i in in_asset or i in caption_of or line.role in OUT_OF_FLOW:
                continue
            if line.role == Role.FOOTNOTE:
                self._note(i, line)
                continue
            # an asset goes in before the first line of running text below its top edge (text inside a picture,
            # its caption and the footnotes don't count)
            while pending and p.assets[pending[0]].box[1] < line.box[1]:
                close_code()
                flush()
                out.append(_asset_html(p.assets[pending.pop(0)], lines))
            if line.role == Role.CODE:
                flush()
                code.append(line.text)
                continue
            close_code()
            if line.role == Role.POETRY and i in partner:
                flush()
                a, b = i, partner[i]
                done |= {a, b}
                halves = "".join(f"<span>{html(k)}</span>" for k in (a, b))
                out.append(f'<div class="beyt">{halves}</div>')
            elif line.role == Role.HEADING:
                flush()
                heading = self._heading_ids(p, i, done)
                text = " ".join(lines[k].text for k in heading)
                anchor = f"h{len(self.headings)}"
                self.headings.append(Heading(text, len(self.chunks), anchor))
                out.append(f'<h3 id="{anchor}">{html(*heading)}</h3>')
            else:
                if line.start or line.role == Role.CAPTION:
                    flush()
                self._flow.para.append(html(i))
        close_code()
        if pending:
            flush()
            out.extend(_asset_html(p.assets[k], lines) for k in pending)
        elif not self._flow.para:
            out.extend(self._flow.notes)
            self._flow.notes = []
        return "\n".join(out)

    def _note(self, i: int, line: Line) -> None:
        """A footnote line opens a new note when it starts with a number or marker, or is indented; otherwise it
        continues the last note. A line can also hold the start of the next note ('Term .2: ...', as Latin terms are
        set in right-to-left notes). On a page with raised numbers only the number of a note counts: a line that goes on
        with a year or a page number does not open one."""
        notes = self._flow.notes
        links = self._links
        for k, (text, raised) in enumerate(note_parts(line)):
            if links.opens is None or text.lstrip()[:1] == "*":
                opens = NOTE_START.match(text) or TERM_NOTE.match(text)
            else:
                opens = (i, k) in links.opens
            if k == 0 and notes and not line.start and not opens:
                notes[-1] = notes[-1][: -len("</aside>")] + " " + to_html(text, raised) + "</aside>"
            else:
                cut = len(text) - len(text.lstrip())
                stripped = text.strip()
                raised = part(raised, cut, cut + len(stripped))
                target = f' role="doc-footnote" id="{links.notes[i, k]}"' if (i, k) in links.notes else ""
                notes.append(f'<aside class="fn"{target}>{to_html(stripped, raised)}</aside>')

    @staticmethod
    def _heading_ids(p: Page, i: int, done: set[int]) -> list[int]:
        """A heading that wraps onto the next line is one heading."""
        line = p.lines[i]
        out = [i]
        for j in p.order[p.order.index(i) + 1 :]:
            nxt = p.lines[j]
            h = line.box[3] - line.box[1]
            if (
                nxt.role != Role.HEADING
                or j in done
                or NUMBER_START.match(nxt.text.strip())
                or not -0.5 * h <= nxt.box[1] - line.box[3] < 0.8 * h
            ):
                break
            out.append(j)
            done.add(j)
            line = nxt
        return out


def _asset_html(a: Asset, lines: list[Line]) -> str:
    caption = _lines_html([lines[i] for i in a.caption_lines])
    alt = escape(" ".join(lines[i].text for i in a.caption_lines) or ("" if a.text else _words_inside(a, lines)))
    if a.label == "table" and a.cells:
        raised: dict[tuple[int, int], list[Span]] = {}
        for r, k, start, end in a.raised:
            raised.setdefault((r, k), []).append((start, end))
        rows = "".join(
            "<tr>"
            + "".join(f"<td{_span(a.spans, r, k)}>{to_html(c, raised.get((r, k), ()))}</td>" for k, c in enumerate(row))
            + "</tr>"
            for r, row in enumerate(a.cells)
        )
        return f"<table>{f'<caption>{caption}</caption>' if caption else ''}{rows}</table>"
    if a.label == "ornament":
        return f'<div class="orn"><img src="assets/{a.file}" alt=""/></div>'
    figcaption = f"<figcaption>{caption}</figcaption>" if caption else ""
    figure = f'<figure><img src="assets/{a.file}" alt="{alt}"/>{figcaption}</figure>'
    return "\n".join([figure, *(f"<p>{t}</p>" for t in _figure_text(a, lines))]) if a.text else figure


def _span(spans: list[list[list[int]]], r: int, k: int) -> str:
    """rowspan/colspan attributes of cell k in row r (none for a 1x1 cell)."""
    if r >= len(spans) or k >= len(spans[r]):
        return ""
    rowspan, colspan = spans[r][k]
    return (f' rowspan="{rowspan}"' if rowspan > 1 else "") + (f' colspan="{colspan}"' if colspan > 1 else "")


def _words_inside(a: Asset, lines: list[Line]) -> str:
    """What a picture without a caption says (the labels of a chart), for its alt text."""
    if a.label != "picture":
        return ""
    inside = [x for x in lines if x.role == Role.FIGURE_TEXT and contains_center(a.box, x.box)]
    inside = [x.text for x in inside if re.search(r"[^\W\d_]{2,}", x.text)]
    return " / ".join(inside)


def _figure_text(a: Asset, lines: list[Line]) -> list[str]:
    """The labels of a text picture (an org chart's boxes): columns right to left, each top to bottom, one paragraph
    per box (lines that touch and overlap), as XHTML."""
    ids = [
        i
        for i, x in enumerate(lines)
        if x.role == Role.FIGURE_TEXT and i not in a.caption_lines and contains_center(a.box, x.box)
    ]
    boxes = [x.box for x in lines]
    hm = line_height([boxes[i] for i in ids])
    out: list[list[Line]] = []
    for col in columns(ids, boxes, hm):
        prev = None
        for i in sorted(col, key=lambda i: boxes[i][1]):
            b = boxes[i]
            joined = prev is not None and b[1] - prev[3] < 0.6 * hm and min(b[2], prev[2]) > max(b[0], prev[0])
            if joined:
                out[-1].append(lines[i])
            else:
                out.append([lines[i]])
            prev = b
    # not a lone letter or mark from the drawing
    return [_lines_html(box) for box in out if re.search(r"\w{2,}", " ".join(x.text for x in box))]
