"""From printed shapes to the spelling of the passage's language. Sentences are made up."""

import numpy as np
import pytest
from PIL import Image
from test_raised import IMAGE, LETTERS, FakeSession

from ketab_ocr import KetabOCR
from ketab_ocr.bidi import visual_label
from ketab_ocr.book.layout.analyze import build_page
from ketab_ocr.book.lines.detect import Detections
from ketab_ocr.raised import MARKER, take
from ketab_ocr.spelling import language, letters, spell, spell_page, spell_passage

ARABIC = "ذهب الولد إلی المدرسة فی الصباح"  # as the reader writes it when the final ye has no dots
PERSIAN = "این کتاب را از خانه به مدرسه برد"


def lines(*texts):
    return [(t, visual_label(t), raised) for t, raised in (take(x.replace("^", MARKER)) for x in texts)]


@pytest.mark.parametrize(
    "text, found",
    [
        (ARABIC, "ar"),
        ("كَتَبَ الرَّجُلُ رِسَالَةً", "ar"),  # vowels do not hide the words
        (PERSIAN, "fa"),
        ("می‌رود", "fa"),
        ("او از دار الکتب این را گرفت", "fa"),  # an Arabic name in a Persian sentence
        ("علي", None),
        ("علی بن حسین، علی محمدی، ابن سینا، علی احمدی", None),  # names say nothing
        ("بالای کالای البته", None),
        ("۱۲ - ۱۵", None),
        ("The end", None),
        ("", None),
    ],
)
def test_language(text, found):
    assert language(text) == found


def test_letters_of_a_persian_passage():
    assert letters("علي و كتاب ٤٥٦", False) == "علی و کتاب ۴۵۶"


@pytest.mark.parametrize(
    "shape, arabic",
    [
        ("کتاب", "كتاب"),
        ("بیت", "بيت"),  # inside a word
        ("علي", "علي"),  # two dots printed
        ("علی", "على"),  # none printed
        ("علیٰ", "علىٰ"),
        ("شيء", "شيء"),
        ("علیّ بن", "علىّ بن"),
        ("یکتب، إلی.", "يكتب، إلى."),
    ],
)
def test_letters_of_an_arabic_passage(shape, arabic):
    assert letters(shape, True) == arabic


def test_digits_keep_their_place_on_the_page():
    ((text, visual, raised),) = spell_passage(lines("فی الصفحة ۱۲^(۳) من الکتاب"))
    assert text == "فى الصفحة ١٢(٣) من الكتاب" and text[raised[0][0] : raised[0][1]] == "(٣)"
    assert visual == visual_label(text)
    # printed "۵-۳", left to right: Persian digits read 5-3, Arabic digits (a right-to-left range) 3-5
    text, visual, _ = spell("۵-۳ ص", "ص ۵-۳", (), True)
    assert visual == "ص ٥-٣" and visual_label(text) == visual


def test_visual_follows_the_text():
    for passage in ([ARABIC, "قال (علی) بن"], [PERSIAN, "علي (كتاب) ٤"]):
        for text, visual, _ in spell_passage(lines(*passage)):
            assert visual == visual_label(text)
    broken = ("علي", "??", ())  # an order that cannot be traced: the page's own reading stays
    assert spell(*broken, False) == ("علی", "??", ())


def test_a_page_of_two_languages():
    page = lines("علي", PERSIAN, "علي", ARABIC, "علي", "فصل علي", "۱۲")
    out = [t for t, _, _ in spell_page(page, [[0, 1, 2, 3, 4], [5]])]
    # an unclear line goes with the clear one before it, the first one with the one after it
    assert out[:5] == ["علی", PERSIAN, "علی", letters(ARABIC, True), "علي"]
    assert out[5:] == ["فصل علی", "۱۲"]  # nothing clear in the paragraph, nor on the page: Persian
    book = lines(ARABIC, ARABIC, "باب یکون", "۱۲")  # a short heading and a page number follow the page
    assert [t for t, _, _ in spell_page(book, [[0, 1], [2]])][2:] == ["باب يكون", "١٢"]


def reader(monkeypatch, text, extra="يكةإأ٤٥٦ذصةخسقطحج", **kwargs):
    alphabet = sorted(set(LETTERS) | set(extra))
    monkeypatch.setattr("ketab_ocr.ocr.session", lambda *_: FakeSession(visual_label(text), alphabet))
    return KetabOCR("model.onnx", **kwargs)


def test_off_by_default_and_can_be_switched_on(monkeypatch):
    printed = "كتاب علي ٤٥٦"
    assert reader(monkeypatch, printed, spelling=True).read(IMAGE, crop=False) == "کتاب علی ۴۵۶"
    assert reader(monkeypatch, printed).read(IMAGE, crop=False) == printed
    (r,) = reader(monkeypatch, printed, spelling=True).recognize([IMAGE], crop=False, spelling=False)
    assert r.text == printed
    assert reader(monkeypatch, "من البیت إلی", spelling=True).read(IMAGE, crop=False) == "من البيت إلى"


def test_older_readers_are_left_alone(monkeypatch):
    old = reader(monkeypatch, "من البیت إلی", extra="إ", spelling=True)  # no dotted ye in the alphabet
    assert not old.spelling and old.read(IMAGE, crop=False) == "من البیت إلی"


def test_in_a_book_page():
    texts = [PERSIAN, "نام علي", ARABIC, ARABIC, ARABIC]
    boxes = [(100.0, 100 + 40 * k, 900.0, 130.0 + 40 * k) for k in range(5)]
    gray = Image.fromarray(np.full((1400, 1000), 255, np.uint8))
    couplets = type("None", (), {"pairs": lambda *_: []})()
    det = Detections(boxes, texts, [visual_label(t) for t in texts], set(), [], spelling=True)
    p = build_page("a", gray, det, couplets).page
    assert [x.text for x in p.lines] == [PERSIAN, "نام علی", *[letters(ARABIC, True)] * 3]
    assert all(x.visual == visual_label(x.text) for x in p.lines)
    det.spelling = False
    assert [x.text for x in build_page("a", gray, det, couplets).page.lines] == texts
