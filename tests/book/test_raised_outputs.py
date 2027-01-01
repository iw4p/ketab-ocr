"""Raised numbers in every output of a book, from synthetic lines (no models). ^ stands for the reader's marker."""

import io
import json
import re
import zipfile
from html.parser import HTMLParser
from xml.etree import ElementTree

import numpy as np
import pikepdf
import pytest
from PIL import Image

from ketab_ocr.bidi import visual_label
from ketab_ocr.book.convert import build_outputs, load_pages
from ketab_ocr.book.layout.analyze import build_page
from ketab_ocr.book.lines.detect import Detections, Models, detect
from ketab_ocr.book.models.layout_detector import Region
from ketab_ocr.book.output.export import blocks, docx_bytes, markdown
from ketab_ocr.book.output.render import BookRenderer
from ketab_ocr.book.page import Asset, Line, Page, Source
from ketab_ocr.book.roles import Role
from ketab_ocr.ocr import Recognition
from ketab_ocr.raised import MARKER, take

W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"


def line(marked, y, role=Role.BODY, start=True, x0=100, x1=900):
    text, raised = take(marked.replace("^", MARKER))
    return Line((x0, y, x1, y + 20), text, visual_label(text), role, start, raised=raised)


def page(*lines, name="a", pairs=(), assets=(), source=None):
    return Page(name, 1000, 1400, list(lines), list(range(len(lines))), list(pairs), list(assets), source)


def everything():
    """A page with a raised number in every kind of text."""
    lines = [
        line("سرآغاز^۱", 50, Role.HEADING),
        line("متن^(۲) و Smith^3 said <b>", 100),
        line("ادامه^[۴]", 130, start=False),
        line("مصراع یک^۵", 200, Role.POETRY, x0=550),
        line("مصراع دو^۶", 200, Role.POETRY, x1=450),
        line("شکل^۷ یک", 620, Role.CAPTION),
        line("یادداشت با^۸ شماره", 1300, Role.FOOTNOTE),
    ]
    pic = Asset("picture", (100, 300, 900, 600), "a_00_picture.png", 0.9, caption_lines=[5])
    cells = [["نام۹", "سن"], ["علی", "۳۰"]]
    table = Asset("table", (100, 700, 900, 900), "a_01_table.png", 0.9, cells=cells, raised=[(0, 0, 3, 4)])
    return page(*lines, pairs=[(3, 4)], assets=[pic, table])


RAISED = ["۱", "(۲)", "3", "[۴]", "۵", "۶", "۷", "۹", "۸"]


def without(p):
    """The same page from a reader that marks nothing."""
    q = Page.from_dict(p.to_dict())
    for x in [*q.lines, *q.assets]:
        x.raised = type(x.raised)()
    return q


class Characters(HTMLParser):
    def __init__(self, html):
        super().__init__()
        self.text = ""
        self.feed(html)

    def handle_data(self, data):
        self.text += data


def test_html_epub_markdown():
    (html,) = BookRenderer().render([everything()])
    assert sorted(re.findall("<sup>(.*?)</sup>", html)) == sorted(RAISED)
    assert "<p>متن<sup>(۲)</sup> و Smith<sup>3</sup> said &lt;b&gt; ادامه<sup>[۴]</sup></p>" in html
    assert 'alt="شکل۷ یک"' in html and "<td>نام<sup>۹</sup></td>" in html
    (plain,) = BookRenderer().render([without(everything())])
    assert Characters(html).text == Characters(plain).text and "<sup>" not in plain
    md = markdown(blocks([html]))
    assert "متن<sup>(۲)</sup> و Smith<sup>3</sup> said \\<b\\> ادامه<sup>\\[۴\\]</sup>" in md
    assert "![شکل۷ یک](assets/a_00_picture.png)\n\nشکل<sup>۷</sup> یک" in md and "| نام<sup>۹</sup> | سن |" in md
    assert re.sub("</?sup>", "", md) == markdown(blocks([plain]))


def test_word_superscript_runs():
    def runs(p):
        (html,) = BookRenderer().render([p])
        with zipfile.ZipFile(io.BytesIO(docx_bytes(blocks([html]), {}, "", "."))) as z:
            doc = ElementTree.fromstring(z.read("word/document.xml"))
        return [
            (r.findtext(f"{W}t"), [e.tag.replace(W, "") for e in r.findall(f"{W}rPr/*")]) for r in doc.iter(f"{W}r")
        ]

    got = runs(everything())
    up = [t for t, props in got if "vertAlign" in props]
    assert sorted(up) == sorted(x for x in RAISED if x != "۷")  # the picture's file is missing: Word leaves it out
    assert ("3", ["vertAlign"]) in got and ("(۲)", ["vertAlign", "rtl"]) in got  # in the direction of the text around
    assert "".join(t for t, _ in got) == "".join(t for t, _ in runs(without(everything())))


def test_marker_is_in_no_file(tmp_path):
    (tmp_path / "assets").mkdir()
    (tmp_path / "pages").mkdir()
    Image.new("RGB", (80, 30)).save(tmp_path / "assets" / "a_00_picture.png")
    Image.new("L", (1000, 1400), 255).save(tmp_path / "scan.pdf", resolution=72)
    p = everything()
    p.source = Source(str(tmp_path / "scan.pdf"), 0, 1.0, False, True)
    (tmp_path / "pages" / "a.json").write_text(json.dumps(p.to_dict(), ensure_ascii=False), encoding="utf-8")
    assert load_pages(tmp_path) == [p]
    result = build_outputs(load_pages(tmp_path), tmp_path, "کتاب")
    data = [f.read_bytes() for f in tmp_path.rglob("*") if f.is_file() and f.suffix not in (".epub", ".docx", ".pdf")]
    for f in (result.epub, result.docx):
        with zipfile.ZipFile(f) as z:
            data += [z.read(n) for n in z.namelist()]
            for n in z.namelist():
                if n.endswith((".xhtml", ".xml", ".rels", ".opf")):
                    ElementTree.fromstring(z.read(n))
    with pikepdf.Pdf.open(result.searchable_pdf) as pdf:
        layer = pdf.pages[0].Contents
        data += [x.read_bytes() for x in (layer if isinstance(layer, pikepdf.Array) else [layer])]
    assert len(data) > 15
    for d in data:
        assert MARKER.encode() not in d and b"E0F1" not in d.upper()
    assert "sup{line-height:0}" in result.html.read_text(encoding="utf-8")


def test_nothing_new_for_a_reader_without_the_marker():
    p = without(everything())
    d = p.to_dict()
    assert all("raised" not in x for x in [*d["lines"], *d["assets"]])
    assert Page.from_dict(d) == p


class FakeReader:
    spelling = False

    def __init__(self, marked):
        self.marked = marked

    def recognize(self, crops, split=True, **_):
        out = []
        for m, _ in zip(self.marked, crops):
            text, raised = take(m.replace("^", MARKER))
            out.append(Recognition(text, visual_label(text) if "ا" in text else text, 0.5, raised))
        return out


class Fixed:
    """Stands in for the line finder, the layout detector, the English reader and the couplet model."""

    def __init__(self, found):
        self.found = found

    def detect(self, _):
        return self.found

    def read(self, _):
        return self.found

    def pairs(self, *_):
        return []


def test_from_the_reader_to_the_page():
    boxes = [(100.0, 100 + 40 * k, 900.0, 130.0 + 40 * k) for k in range(6)]
    marked = ["یک کتاب^۱", "کتاب", "The book of Smith^2 here", "کتاب", "نام^۳", "کتاب"]
    regions = [Region("table", (90, 250, 910, 300), 0.9)]
    english = Fixed(("The book of Smlth2 here", 0.9))
    models = Models(FakeReader(marked), Fixed(boxes), Fixed(regions), Fixed(None), english)
    gray = Image.fromarray(np.full((1400, 1000), 255, np.uint8))
    det = detect(models, gray)
    assert det.english == {2} and det.raised == [((7, 8),), (), ((17, 18),), (), ((3, 4),), ()]
    p = build_page("a", gray, det, models.couplets).page
    assert [x.raised for x in p.lines] == det.raised and p.assets[0].cells == [["نام۳"]]
    assert p.assets[0].raised == [(0, 0, 3, 4)]
    old = Detections(det.boxes, det.texts, det.visuals, det.english, det.regions)  # as callers built it before
    assert all(x.raised == () for x in build_page("a", gray, old, models.couplets).page.lines)


@pytest.mark.parametrize("marked, html", [("Limoge .۲: شهر^۳ فرانسه", 1), ("متن^۱ Limoge .۲: شهر^۳", 2)])
def test_notes_cut_inside_a_line_keep_their_raised_numbers(marked, html):
    (out,) = BookRenderer().render([page(line(marked, 1300, Role.FOOTNOTE))])
    assert out.count("<aside") == html and "شهر<sup>۳</sup>" in out
    assert Characters(out).text.split() == marked.replace("^", "").split()
