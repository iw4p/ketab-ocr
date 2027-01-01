"""Raised note numbers: the reader's marker becomes spans of a clean text. No model needed: a fake session "reads" a
given left-to-right string."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from ketab_ocr import KetabOCR
from ketab_ocr.bidi import logical_from_visual, visual_label
from ketab_ocr.raised import MARKER, carry, from_visual, markup, part, put, take, to_visual

LETTERS = sorted(set("ابپتدرسشعفکلمنهوی 0123456789۰۱۲۳۴۵۶۷۸۹abcdew()[]«»،.,:–-*"))
IMAGE = np.full((40, 400), 255, np.uint8)


class FakeSession:
    """An ONNX session whose every line reads as ``visual``; the alphabet is in its metadata, as in a real model."""

    def __init__(self, visual, alphabet, classes=None):
        self.alphabet, self.classes = alphabet, classes or len(alphabet) + 1
        self.ids = [k for c in visual for k in (alphabet.index(c) + 1, 0)]

    def get_modelmeta(self):
        return SimpleNamespace(custom_metadata_map={"alphabet": json.dumps(self.alphabet), "version": "test"})

    def run(self, _, inputs):
        n = len(inputs["widths"])
        out = np.full((n, len(self.ids), self.classes), -20.0, np.float32)
        out[:, np.arange(len(self.ids)), self.ids] = 0.0
        return out, np.full(n, len(self.ids))


def reader(monkeypatch, visual, size=251, **kwargs):
    """A reader of ``size`` characters: the test's letters, fillers, and in the 251 one the marker, last."""
    fill = [chr(0x4E00 + k) for k in range(250 - len(LETTERS))]
    alphabet = LETTERS + fill + ([MARKER] if size == 251 else [])
    assert len(alphabet) == size
    monkeypatch.setattr(
        "ketab_ocr.ocr.session", lambda *_: FakeSession(visual.replace("^", MARKER), alphabet, **kwargs)
    )
    return KetabOCR("model.onnx")


# label (logical order) and what the reader is trained to read (left to right); ^ stands for the marker
CASES = [
    ("کلمه^۱۲ بعد", "دعب ^۱۲هملک", ["۱۲"]),
    ("کلمه^(۱۲) بعد", "دعب ^(۱۲)هملک", ["(۱۲)"]),
    ("کلمه^[۲] بعد", "دعب ^[۲]هملک", ["[۲]"]),
    ("کلمه ^۳) ب", "ب ^(۳ هملک", ["۳)"]),
    ("(کلمه^۳) ب", "ب (^۳هملک)", ["۳"]),  # the bracket belongs to the sentence
    ("کلمه^۳، ب", "ب ،^۳هملک", ["۳"]),
    ("ا^۱ ب^[۲۳] پ", "پ ^[۲۳]ب ^۱ا", ["۱", "[۲۳]"]),
    ("^۳ متن", "نتم ^۳", ["۳"]),
    ("a word^12, b", "a word^12, b", ["12"]),
    ("^۳", "^۳", ["۳"]),
]


@pytest.mark.parametrize("label, visual, runs", CASES)
def test_display_order_to_text(label, visual, runs):
    text, plain, spans = from_visual(visual.replace("^", MARKER))
    assert text == label.replace("^", "") and plain == visual.replace("^", "")
    assert [text[a:b] for a, b in spans] == runs
    assert put(text, spans, "^") == label
    assert take(label.replace("^", MARKER)) == (text, spans)
    assert to_visual(text, plain, spans) == visual.replace("^", MARKER)


@pytest.mark.parametrize("size", [250, 251])
def test_alphabet_of_either_size(monkeypatch, size):
    ocr = reader(monkeypatch, "دعب ۱۲هملک", size)
    assert len(ocr.alphabet) == size and ocr.read(IMAGE, crop=False) == "کلمه۱۲ بعد"


def test_wrong_alphabet_is_refused(monkeypatch):
    with pytest.raises(ValueError, match="252 classes.*250 characters"):
        reader(monkeypatch, "ا", 250, classes=252).read(IMAGE, crop=False)


def test_plain_text_by_default_and_a_caret_on_request(monkeypatch):
    ocr = reader(monkeypatch, "دعب ^(۱۲)هملک")
    assert ocr.read(IMAGE, crop=False) == "کلمه(۱۲) بعد"
    assert ocr.read(IMAGE, crop=False, mark_raised=True) == "کلمه^(۱۲) بعد"
    (r,) = ocr.recognize([IMAGE], crop=False)
    assert r.raised == ((4, 8),) and r.visual == "دعب (۱۲)هملک" and r.confidence == pytest.approx(1.0)


def test_lines_of_one_image_keep_their_raised_numbers(monkeypatch):
    page = np.full((160, 400), 255, np.uint8)
    for x in range(40, 360, 4):  # strokes 2 px wide, mostly paper (as text is)
        page[20:50, x : x + 2] = page[100:130, x : x + 2] = 0
    (r,) = reader(monkeypatch, "دعب ^۱۲هملک").recognize([page])
    assert r.text == "کلمه۱۲ بعد\nکلمه۱۲ بعد" and [r.text[a:b] for a, b in r.raised] == ["۱۲", "۱۲"]


@pytest.mark.parametrize(
    "visual", ["^", "ab^", "^ab", "^دعب", "دعب^", "دع^ب", "^^۳هملک", "(^۳^", "^ ۳ ب", "^*هملک", "۱^۲", " ^ "]
)
def test_a_stray_marker_changes_nothing_else(visual):
    text, plain, spans = from_visual(visual.replace("^", MARKER))
    bare = visual.replace("^", "").strip()
    assert (text, plain) == (logical_from_visual(bare).strip(), bare)
    assert all(text[a:b].strip("()[]").isdigit() for a, b in spans)


def test_random_lines_never_lose_or_gain_a_character():
    rnd = np.random.default_rng(7)
    chars = [*LETTERS, *[MARKER] * 12]
    for _ in range(3000):
        visual = "".join(rnd.choice(chars, size=rnd.integers(1, 24)))
        text, plain, spans = from_visual(visual)
        bare = visual.replace(MARKER, "")
        assert MARKER not in text + plain
        assert plain == bare.strip() and text == logical_from_visual(plain).strip()
        assert list(spans) == sorted(spans) and all(0 <= a < b <= len(text) for a, b in spans)


def test_labels_survive_the_way_there_and_back():
    rnd = np.random.default_rng(8)
    words = ["کتاب", "نامه", "ایران", "سال", "abc", "–", "۱۴۰۲", "(متن)", "«نقل»"]
    runs = ["۳", "۱۲", "(۴)", "[۵]", "7"]
    lost = 0
    for _ in range(2000):
        w = [str(x) for x in rnd.choice(words, size=rnd.integers(2, 7))]
        k = rnd.integers(len(w))
        if not w[k][-1].isalpha():
            continue
        w[k] += MARKER + str(rnd.choice(runs))
        text, spans = take(" ".join(w))
        visual = visual_label(text)
        if logical_from_visual(visual) != text:  # two texts with one picture (a number beside a Latin word)
            continue
        lost += from_visual(to_visual(text, visual, spans)) != (text, visual, spans)
    assert lost == 0


def test_helpers():
    assert part([(2, 4), (8, 9)], 3, 9) == ((0, 1), (5, 6))
    assert carry("word3 and 3", [(4, 5)], "Word3 and 3") == ((4, 5),)
    assert carry("word3", [(4, 5)], "word33") == () and carry("word3", [(4, 5)], "word") == ()
    assert markup("a3<", [(1, 2)], lambda t: t.upper(), lambda t, k: f"<{t}:{k}>") == "A<3:0><"
