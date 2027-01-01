"""From the reader's raw output to every file the package writes: the marker of raised numbers (U+E0F1) is in none of
them, in no spelling of it, and the spaces of a line are the reader's. The models are stand-ins; the rest is the real
pipeline."""

import json
import re
import zipfile
from types import SimpleNamespace
from xml.etree import ElementTree

import numpy as np
import pikepdf
import pytest
from PIL import Image, ImageDraw

from ketab_ocr import cli
from ketab_ocr.bidi import visual_label
from ketab_ocr.book.convert import convert
from ketab_ocr.book.lines.detect import Models
from ketab_ocr.book.models.layout_detector import Region
from ketab_ocr.ocr import KetabOCR
from ketab_ocr.raised import MARKER, take, to_visual

FORMS = [MARKER.encode(), MARKER.encode("utf-16-be"), MARKER.encode("utf-16-le"), b"e0f1", b"&#57585", b"&#xe0f1"]
W, H = 1000, 1400
PAGE = [  # what each line says (^: the marker), where it is, what the layout model calls it
    ("سرآغاز^۱", (300, 60, 700, 100), "section_header"),
    ("متن^(۲) و Smith^3 ، باز .", (100, 160, 900, 190), "text"),  # with the gaps the page prints
    ("ادامه ^ متن^^۲ ^", (100, 200, 900, 230), "text"),  # stray markers
    ("نیم‌فاصله^[۴] و ( باز ) ؛ ۳ : ۵", (100, 240, 900, 270), "text"),
    ("خانه^۵", (600, 420, 880, 450), "table"),
    ("سطر^۶", (120, 420, 400, 450), "table"),
    ("شکل^۱ یک", (300, 820, 700, 850), "caption"),
    ("درون^۲", (300, 700, 500, 730), "picture"),
    ("۱. یکم^۷ ، ص ۵", (100, 1200, 900, 1225), "footnote"),
    ("^(۲) دوم", (100, 1235, 900, 1260), "footnote"),
]


def visual(marked):
    """The left-to-right string a reader that marks raised numbers would write; stray markers stay where they are."""
    text, spans = take(marked.replace("^", MARKER))
    plain = visual_label(text)
    out = to_visual(text, plain, spans)
    return out if out.count(MARKER) == marked.count("^") else MARKER + out.replace(" ", f" {MARKER}", 1) + MARKER


class Session:
    """An ONNX session that reads the lines numbered in ``queue``, whatever the images show."""

    def __init__(self, lines):
        self.lines = lines
        self.alphabet = sorted({c for v in lines for c in v})
        self.queue = []

    def get_modelmeta(self):
        return SimpleNamespace(custom_metadata_map={"alphabet": json.dumps(self.alphabet), "version": "test"})

    def run(self, _, inputs):
        rows = [self.lines[self.queue.pop(0)] for _ in inputs["widths"]]
        ids = [[k for c in v for k in (self.alphabet.index(c) + 1, 0)] for v in rows]
        out = np.full((len(rows), max(map(len, ids)), len(self.alphabet) + 1), -20.0, np.float32)
        out[:, :, 0] = -1.0
        for r, line in enumerate(ids):
            out[r, np.arange(len(line)), line] = 0.0
        return out, np.array([len(x) for x in ids])


class Finder:
    detect = find = staticmethod(lambda gray: [b for _, b, _ in PAGE])


class Layout:
    @staticmethod
    def detect(image):
        whole = {"table": (90, 400, 910, 470), "picture": (100, 520, 900, 800)}
        lines = [Region(label, box, 0.9) for _, box, label in PAGE if label not in whole]
        return lines + [Region(label, box, 0.95) for label, box in whole.items()]


class Couplets:
    @staticmethod
    def pairs(*_):
        return []


@pytest.fixture
def models(monkeypatch):
    session = Session([visual(t) for t, _, _ in PAGE])
    monkeypatch.setattr("ketab_ocr.ocr.session", lambda *_: session)
    reader = KetabOCR("model.onnx")
    monkeypatch.setattr("ketab_ocr.ocr._batches", lambda inputs: [[i] for i in range(len(inputs))])
    recognize = reader.recognize

    def in_order(crops, **kwargs):
        crops = list(crops)
        session.queue = list(range(len(PAGE))) if len(crops) == len(PAGE) else [0] * len(crops)
        return recognize(crops, **kwargs)

    reader.recognize = in_order
    return Models(reader, Finder(), Layout(), Couplets())


def scan(path):
    image = Image.new("RGB", (W, H), "white")
    draw = ImageDraw.Draw(image)
    for _, (x0, y0, x1, y1), _ in PAGE:
        for x in range(x0, x1, 12):
            draw.rectangle((x, y0 + 4, x + 5, y1 - 4), fill="black")
    draw.ellipse((150, 540, 850, 690), fill="navy")
    image.save(path, resolution=100)
    return path


def contents(folder):
    """(name, bytes) of every file, archives and PDF streams unpacked."""
    for f in sorted(folder.rglob("*")):
        if f.is_dir():
            continue
        yield str(f), str(f).encode()
        if f.suffix in (".epub", ".docx"):
            with zipfile.ZipFile(f) as z:
                yield from ((f"{f.name}/{n}", z.read(n)) for n in z.namelist())
        elif f.suffix == ".pdf":
            with pikepdf.Pdf.open(f) as pdf:
                for k, x in enumerate(pdf.objects):
                    if isinstance(x, pikepdf.Stream) and x.get("/Subtype") != "/Image" and "/Length1" not in x:
                        yield f"{f.name}/{k}", x.read_bytes()
        elif f.suffix not in (".jpg", ".png"):
            yield f.name, f.read_bytes()


def test_no_file_holds_the_marker(models, tmp_path):
    result = convert(scan(tmp_path / "in.pdf"), tmp_path / "out", title="کتاب", models=models)
    assert result.searchable_pdf and sum(len(x.raised) for x in result.pages[0].lines) >= 8
    seen = dict(contents(tmp_path / "out"))
    kinds = {"epub", "docx", "md", "html", "json", "pdf"}
    assert kinds <= {k for name in seen for k in kinds if f".{k}" in name}
    for name, data in seen.items():
        assert not [f for f in FORMS if f in (data if len(f) < 3 or f[0] > 127 else data.lower())], name
    epub = "".join(d.decode() for n, d in seen.items() if n.startswith("book.epub/") and n.endswith(".xhtml"))
    assert 'epub:type="noteref"' in epub and 'epub:type="footnote"' in epub and "<sup>[۴]</sup>" in epub
    word = ElementTree.fromstring(seen["book.docx/word/document.xml"])
    assert any(e.tag.endswith("vertAlign") for e in word.iter()) and "book.docx/word/footnotes.xml" in seen
    assert re.search(r"\[\^1\]", seen["book.md"].decode())


def test_the_spaces_are_the_readers(models, tmp_path):
    """No step puts a space in or takes one out, also not before punctuation or inside brackets."""
    result = convert(scan(tmp_path / "in.pdf"), tmp_path / "out", title="کتاب", models=models)
    html = re.sub(r"<[^>]*>", "", result.html.read_text(encoding="utf-8"))
    pages = json.loads(next((tmp_path / "out" / "pages").glob("*.json")).read_text(encoding="utf-8"))
    for k in (1, 3, 8):
        text = PAGE[k][0].replace("^", "")
        assert pages["lines"][k]["text"] == text and text in html


@pytest.mark.parametrize("flag", [[], ["--mark-raised"], ["--spelling"]])
def test_command_line(monkeypatch, capsys, tmp_path, flag):
    session = Session([visual(PAGE[1][0])])
    session.queue = [0]
    monkeypatch.setattr("ketab_ocr.ocr.session", lambda *_: session)
    Image.new("L", (300, 40), 255).save(tmp_path / "a.png")
    assert cli.main([str(tmp_path / "a.png"), "--model", "m.onnx", "--no-crop", *flag]) == 0
    out = capsys.readouterr().out
    assert MARKER not in out and out.strip() == PAGE[1][0].replace("^", "^" if "--mark-raised" in flag else "")
