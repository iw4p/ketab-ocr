"""Two dashes, as printed: "-" (short) and "–" (long). Neither becomes the other in any output."""

import io
import re
import zipfile

import pytest
from test_raised import IMAGE, reader

from ketab_ocr.bidi import logical_from_visual, visual_label
from ketab_ocr.book.layout.rules import _by_note_number, contents_rows
from ketab_ocr.book.output.export import blocks, docx_bytes, markdown
from ketab_ocr.book.output.render import BookRenderer
from ketab_ocr.book.output.searchable_pdf import _runs
from ketab_ocr.book.output.toc import BARE_NUMBER
from ketab_ocr.book.page import Line, Page
from ketab_ocr.raised import from_visual
from ketab_ocr.spelling import letters

TEXTS = ["کتاب – نامه - سال", "– آغاز", "۱۲–۱۵ و ۱۲-۱۵", "Smith – Jones, 1990–1995", "پایان –"]


@pytest.mark.parametrize("text", TEXTS)
def test_order_and_spelling_keep_the_dashes(text):
    assert logical_from_visual(visual_label(text, 0 if text[0] == "S" else 1)) == text
    assert from_visual(visual_label(text))[0].count("–") == text.count("–")
    for arabic in (False, True):
        assert re.findall("[-–]", letters(text, arabic)) == re.findall("[-–]", text)


def test_reader_and_book_outputs(monkeypatch):
    assert reader(monkeypatch, "باتک – ۱۲-۱۵").read(IMAGE, crop=False) == "۱۲-۱۵ – کتاب"
    lines = [
        Line((100, 100 + 40 * k, 900, 130 + 40 * k), t, visual_label(t, 0 if t[0] == "S" else 1), start=True)
        for k, t in enumerate(TEXTS)
    ]
    page = Page("a", 1000, 1400, lines, list(range(len(lines))), [], [])
    (html,) = BookRenderer().render([page])
    items = blocks([html])
    with zipfile.ZipFile(io.BytesIO(docx_bytes(items, {}, "", "."))) as z:
        word = "".join(re.findall("<w:t [^>]*>(.*?)</w:t>", z.read("word/document.xml").decode()))
    layer = "".join(t for _, t in _runs(page, [0, 0, 1000, 1400], 1.0))
    for out in (html, markdown(items), word, layer):
        assert out.count("–") == sum(t.count("–") for t in TEXTS)


def test_a_latin_phrase_with_a_long_dash_is_one_run_in_word():
    (html,) = BookRenderer().render(
        [Page("a", 1000, 1400, [Line((0, 0, 9, 9), "کتاب Smith – Jones 1990–1995", "")], [0], [], [])]
    )
    with zipfile.ZipFile(io.BytesIO(docx_bytes(blocks([html]), {}, "", "."))) as z:
        assert ">Smith – Jones 1990–1995<" in z.read("word/document.xml").decode()  # else Word shows Jones before Smith


def test_layout_rules_know_the_long_dash():
    boxes = [b for k in range(3) for b in ((500, 40 * k, 900, 40 * k + 30), (100, 40 * k, 200, 40 * k + 30))]
    texts = ["فصل یک", "––– ۱۲", "فصل دو", "––– ۲۰", "فصل سه", "––– ۳۱"]
    assert contents_rows(range(6), boxes, texts, 30) == [(0, 1), (2, 3), (4, 5)]
    assert _by_note_number([0, 1], ["۲– دوم", "۱– یکم"]) == [1, 0]
    assert BARE_NUMBER.fullmatch("۲–")
