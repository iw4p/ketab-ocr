import numpy as np
from PIL import Image

from ketab_ocr.book.layout import rules
from ketab_ocr.book.layout.analyze import build_page
from ketab_ocr.book.layout.region_order import region_order
from ketab_ocr.book.lines.detect import Detections
from ketab_ocr.book.models.layout_detector import Region
from ketab_ocr.book.roles import Role


class NoCouplets:
    def pairs(self, *args):
        return []


def page_of(boxes, texts, regions, size, region=True):
    det = Detections(boxes, texts, texts, set(), regions, region=region)
    return build_page("p", Image.fromarray(np.full(size, 255, np.uint8)), det, NoCouplets()).page


def test_a_label_then_its_value():
    boxes = [(300, 10, 400, 30), (300, 50, 400, 70), (300, 90, 400, 110), (10, 12, 60, 32), (10, 52, 60, 72)]
    assert region_order(boxes, ["مبلغ", "مالیات", "جمع", "۱۲", "۷"]) == [0, 3, 1, 4, 2]


def test_a_latin_row_is_read_left_to_right():
    boxes = [(300, 10, 400, 30), (10, 10, 100, 30)]
    assert region_order(boxes, ["Cancel", "Save"]) == [1, 0]
    assert region_order(boxes, ["Cancel", "ذخیره"]) == [0, 1]


def test_a_note_beside_a_headline_comes_after_the_whole_headline():
    boxes = [(100, 0, 500, 60), (100, 70, 500, 130), (520, 10, 640, 34), (520, 40, 640, 64), (520, 70, 640, 94)]
    assert region_order(boxes, ["آ"] * 5) == [0, 1, 2, 3, 4]


def test_columns_of_running_text_are_read_one_after_the_other():
    right = [(320, 30 * k, 600, 30 * k + 24) for k in range(5)]
    left = [(0, 30 * k, 280, 30 * k + 24) for k in range(5)]
    assert region_order(left + right, ["متن روان"] * 10) == [5, 6, 7, 8, 9, 0, 1, 2, 3, 4]


def test_numbers_and_headers_of_a_region_are_text():
    boxes = [(300, 10, 400, 30), (10, 10, 60, 30), (300, 50, 400, 70), (300, 90, 400, 110), (10, 90, 60, 110)]
    header = Region("page_header", (0, 0, 420, 35), 0.9)
    page = page_of(boxes, ["مبلغ", "۱۲", "مالیات", "جمع", "۷"], [header], (120, 420))
    assert {line.role for line in page.lines} == {Role.BODY} and page.order == [0, 1, 2, 3, 4]


def test_values_of_a_bill_on_a_page_are_read_with_their_labels_and_are_no_page_numbers():
    boxes, texts = [], []
    for k in range(5):
        boxes += [(600, 100 + 60 * k, 900, 130 + 60 * k), (100, 100 + 60 * k, 180, 130 + 60 * k)]
        texts += ["مبلغ قابل پرداخت", "۱۲۳"]
    out = rules.layout(boxes, texts, 1000, 1400)
    assert out.order == list(range(10)) and set(out.roles.values()) == {Role.BODY}
    alone = rules.layout([*boxes[::2], (480, 1300, 520, 1330)], [*texts[::2], "۱۲"], 1000, 1400)
    assert alone.roles[5] == Role.PAGE_NUMBER  # a real page number still is one
