from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image, ImageDraw

from ketab_ocr.book.lines.detect import Models, detect
from ketab_ocr.book.lines.region import (
    is_form,
    is_region,
    join_pieces,
    left_out,
    look_again,
    region_lines,
    without_rules,
    zero_fields,
)
from ketab_ocr.book.models.layout_detector import Region
from ketab_ocr.ocr import Recognition


def paper(size, *black):
    im = Image.new("L", size, 235)
    d = ImageDraw.Draw(im)
    for b in black:
        d.rectangle(b, fill=20)
    return np.asarray(im)


def words(x0, x1, y, h=20):
    """Ink like a line of words: upright strokes with gaps of a third of the height."""
    return [(x, y, x + 6, y + h) for x in range(x0, x1 - 6, 12)]


def fake_models(find, confidence=0.9, text="متن"):
    class Reader:
        spelling = False

        def recognize(self, crops, split=True, spelling=True):
            return [Recognition(text, text, confidence, ()) for _ in crops]

    layout = SimpleNamespace(detect=lambda image: [])
    return Models(Reader(), SimpleNamespace(detect=find, find=find), layout, None)


def test_a_few_lines_are_a_region_and_a_page_is_not():
    line = [(10, 10, 400, 40)]
    assert is_region((50, 420), line)
    assert is_region((800, 300), line)  # a narrow strip: a bill, a newspaper column
    assert not is_region((1400, 1000), line)
    assert not is_region((800, 600), line)  # as wide as a book page


def test_pieces_of_a_line_are_joined():
    gray = paper((300, 40), *words(20, 280, 10))
    boxes = [(18, 8, 140, 32), (152, 8, 282, 32)]
    ink, walls = without_rules(gray < 128, 24)
    assert join_pieces(boxes, ink, walls) == [(18, 8, 282, 32)]


def test_buttons_with_a_rule_or_a_wide_gap_between_them_are_not_joined():
    boxes = [(18, 18, 140, 42), (152, 18, 282, 42)]
    ink, walls = without_rules(paper((300, 60), *words(20, 138, 20), *words(154, 280, 20), (145, 5, 146, 55)) < 128, 24)
    assert len(join_pieces(boxes, ink, walls)) == 2
    far = [(18, 18, 140, 42), (190, 18, 282, 42)]
    assert len(join_pieces(far, np.zeros((60, 300), bool), np.zeros((60, 300), bool))) == 2
    table = [(0, 0, 300, 60)]
    assert len(join_pieces(boxes, np.zeros((60, 300), bool), np.zeros((60, 300), bool), table)) == 2  # two cells


def test_two_lines_one_above_the_other_are_not_joined():
    boxes = [(18, 8, 282, 32), (18, 36, 282, 60)]
    assert join_pieces(boxes, np.zeros((70, 300), bool), np.zeros((70, 300), bool)) == boxes


def test_left_out_number_is_found_and_a_tick_box_is_not():
    gray = paper((400, 40), *words(150, 390, 10), (40, 12, 48, 28), (54, 12, 60, 28))
    found = left_out(gray < 128, [(148.0, 8.0, 392.0, 32.0)])
    assert found == [(40, 12, 61, 29)]
    im = Image.fromarray(paper((400, 40), *words(150, 390, 10)))
    ImageDraw.Draw(im).rectangle((40, 10, 60, 30), outline=20, width=2)
    assert left_out(np.asarray(im) < 128, [(148.0, 8.0, 392.0, 32.0)]) == []


def test_the_second_look_has_margins_and_its_boxes_come_back_in_place():
    gray = paper((200, 30), *words(20, 180, 5))
    seen = []

    def find(image):
        seen.append(image)
        ys, xs = np.nonzero(image < 128)
        return [(xs.min(), ys.min(), xs.max() + 1, ys.max() + 1)]

    [box] = look_again(find, gray, [(18, 3, 182, 27)])
    assert seen[0].shape[0] > gray.shape[0] and (seen[0][:30] > 200).all()
    assert box == pytest.approx((20, 5, 171, 26), abs=2)
    assert look_again(lambda image: [], gray, [(18, 3, 182, 27)]) == [(18, 3, 182, 27)]  # nothing: the first look stays


def test_an_unsure_reading_of_left_out_ink_is_dropped():
    gray = Image.fromarray(paper((400, 40), *words(150, 390, 10), (40, 12, 48, 28), (54, 12, 60, 28)))

    def find(image):
        k = image.shape[1] / 400 if image.shape[0] == 40 else None
        return [(148.0, 8.0, 392.0, 32.0)] if k else []

    assert len(detect(fake_models(find), gray).boxes) == 2
    assert len(detect(fake_models(find, confidence=0.3), gray).boxes) == 1


def test_a_page_is_read_with_the_boxes_of_the_line_finder():
    page = paper((1000, 1400), *words(100, 900, 200), (50, 210, 60, 225))
    boxes = [(98.0, 198.0, 902.0, 222.0)]
    assert detect(fake_models(lambda image: list(boxes)), Image.fromarray(page)).boxes == boxes
    assert len(region_lines(page, boxes)[0]) == 2  # what a region would have added


def test_regions_are_taken_from_the_layout_model():
    models = fake_models(lambda image: [(18.0, 3.0, 182.0, 27.0)])
    models.layout.detect = lambda image: [Region("text", (0, 0, 200, 30), 0.9)]
    assert detect(models, Image.fromarray(paper((200, 30), *words(20, 180, 5)))).regions[0].label == "text"


def test_an_image_with_ink_is_never_read_as_empty_when_the_reader_is_sure():
    gray = Image.fromarray(paper((200, 70), *words(20, 180, 5), *words(60, 180, 40)))
    det = detect(fake_models(lambda image: []), gray)
    assert [tuple(map(round, b)) for b in det.boxes] == [(20, 5, 171, 26), (60, 40, 175, 61)]
    assert detect(fake_models(lambda image: [], confidence=0.55), gray).boxes == []


def test_a_blank_image_and_a_page_of_dirt_stay_empty():
    assert detect(fake_models(lambda image: []), Image.new("L", (300, 60), 240)).boxes == []
    dirt = paper((300, 400), *[(20, y, 60, y + 10) for y in range(5, 390, 25)])
    assert detect(fake_models(lambda image: []), Image.fromarray(dirt)).boxes == []


def form(zero=True):
    """Four labels with numbers on the left; the third number is a zero, a dot."""
    marks, boxes, texts = [], [], []
    for k, number in enumerate(("۱۲۰", "۳۵", "۰", "۷۸۹")):
        y = 10 + 40 * k
        marks += words(200, 290, y)
        boxes.append((198.0, y - 2.0, 292.0, y + 24.0))
        texts.append("مبلغ")
        if number != "۰":
            marks += words(20, 60, y)
            boxes.append((18.0, y - 2.0, 60.0, y + 24.0))
            texts.append(number)
        elif zero:
            marks.append((36, y + 9, 40, y + 13))
    return paper((300, 170), *marks), boxes, texts


def test_a_lone_dot_in_the_column_of_numbers_is_a_zero():
    gray, boxes, texts = form()
    [(box, replaced)] = zero_fields(gray, boxes, texts)
    assert (box[0], box[2]) == (36, 41) and replaced is None
    assert zero_fields(gray, [*boxes, (35.0, 88.0, 42.0, 114.0)], [*texts, "*"])[0][1] == len(boxes)  # misread
    gray, boxes, texts = form(zero=False)
    assert zero_fields(gray, boxes, texts) == []  # an empty field stays empty
    assert zero_fields(form()[0], boxes[:1], texts[:1]) == []  # no column of numbers: a dot is a dot


def test_a_form_is_narrow():
    _, boxes, texts = form()
    assert is_form((170, 300), boxes, texts)
    assert not is_form((170, 600), boxes, texts)  # a contents page
    assert not is_form((170, 300), boxes, ["متن"] * len(boxes))


def test_a_line_over_an_upright_rule_of_a_table_is_cut_there():
    gray = paper((300, 80), *words(20, 138, 30), *words(160, 280, 30), (148, 0, 149, 80))
    lines, _ = region_lines(gray, [(18.0, 28.0, 282.0, 52.0)])
    assert [(round(b[0]), round(b[2])) for b in lines] == [(20, 135), (160, 275)]
