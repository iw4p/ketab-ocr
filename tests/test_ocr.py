from pathlib import Path

import numpy as np
import pytest

from ketab_ocr import KetabOCR
from ketab_ocr.ocr import LINE_HEIGHT, preprocess, trim_margins

DATA = Path(__file__).parent / "data"
ASSETS = Path(__file__).parent.parent / "assets"


def test_trim_cuts_only_oversized_margins():
    page = np.full((300, 600), 255, np.uint8)
    page[100:120, 200:400] = 0  # 20 px high "text"
    trimmed = trim_margins(page)
    assert trimmed.shape == (20 + 2 * 12, 200 + 2 * 30)
    assert trim_margins(trimmed).shape == trimmed.shape  # normal margins are kept


def test_blank_image_is_left_alone():
    blank = np.full((40, 100), 255, np.uint8)
    assert trim_margins(blank) is blank


def test_preprocess_shape_and_range():
    x = preprocess(DATA / "line.png")
    assert x.shape[0] == LINE_HEIGHT and x.dtype == np.float32
    assert x.min() >= 0.0 and x.max() <= 1.0


@pytest.fixture(scope="module")
def ocr():
    try:
        return KetabOCR.from_hub()
    except Exception as e:  # no network or no access to the model repo
        pytest.skip(f"model not available: {e}")


def test_read(ocr):
    assert ocr.read(DATA / "line.png") == "کتاب خواندن بهترین راه برای یادگیری است."


def test_read_many_keeps_order(ocr):
    texts = ocr.read_many([DATA / "line_numbers.png", DATA / "line.png"])
    assert texts == ["این کتاب در سال ۱۴۰۲ با قیمت ۲۵۰٬۰۰۰ تومان چاپ شد.", "کتاب خواندن بهترین راه برای یادگیری است."]


@pytest.mark.parametrize(
    "name, text",
    [
        ("example_1.png", "کتاب خواندن بهترین راه برای یادگیری است."),
        ("example_2.png", "این کتاب در سال ۱۴۰۲ با قیمت ۲۵۰٬۰۰۰ تومان چاپ شد."),
        ("example_3.png", "نسخهٔ جدید Python 3.13 را نصب کنید (رایگان است)."),
    ],
)
def test_readme_examples(ocr, name, text):
    assert ocr.read(ASSETS / name) == text
