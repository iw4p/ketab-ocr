"""Small images of a few lines cut out of a page (snippets): lines that touch, lines at the image edge, and the layout
model calling the whole snippet a picture."""

import numpy as np

from ketab_ocr.book.analyze import _covered_by_text, line_crop
from ketab_ocr.book.layout_detector import Region
from ketab_ocr.book.text_lines import TextLineDetector
from ketab_ocr.ocr import finder_rows, line_crops


def lines_image(rows, width=300, height=None):
    """White image with black strokes where the text rows are: (top, bottom, left, right)."""
    img = np.full((height or max(r[1] for r in rows), width), 255, np.uint8)
    for top, bottom, left, right in rows:
        for x in range(left, right - 1, 4):  # strokes 2 px wide, mostly paper (as text is)
            img[top:bottom, x : x + 2] = 0
    return img


def test_touching_lines_are_split_where_the_finder_sees_two():
    img = lines_image([(0, 20, 20, 300), (20, 40, 120, 300)])  # no blank row between the lines
    assert len(line_crops(img)) == 1  # blank rows alone see one line
    finder = lambda g: [(20, 0, 300, 23), (120, 17, 300, 40)]  # noqa: E731  the finder's boxes overlap a little
    crops = line_crops(img, finder=finder)
    assert len(crops) == 2
    assert len(line_crops(img, split=False, finder=finder)) == 1
    bits = lambda g: [(30, 0, 60, 14), (200, 9, 230, 25)]  # noqa: E731  two small bits of one line at two heights
    assert len(line_crops(lines_image([(0, 25, 20, 300)]), finder=bits)) == 1


def test_specks_and_marks_do_not_make_rows():
    ink = lines_image([(5, 40, 10, 290)], height=45) == 0
    boxes = [(10, 5, 290, 40), (150, 20, 156, 26), (200, 2, 210, 9)]  # a line, a speck in it, a mark above it
    assert finder_rows(boxes, ink) == [(5, 40)]


def test_a_cut_off_neighbour_at_the_edge_is_not_a_row():
    ink = lines_image([(0, 6, 10, 290), (12, 40, 10, 290)], height=40) == 0
    assert finder_rows([(10, 0, 290, 6), (10, 12, 290, 40)], ink) == [(12, 40)]


def test_a_line_at_the_edge_gets_a_paper_margin():
    img = np.full((20, 100), 255, np.uint8)
    img[:, ::4] = 0  # strokes from edge to edge
    crop = line_crop(img, (0, 0, 100, 20))
    assert crop.shape == (24, 112)  # 0.1 line heights above and below, 0.3 left and right
    assert crop[:2].min() == 255 and crop[:, :6].min() == 255 and crop[2:-2, 6:-6].min() == 0


def test_a_snippet_called_a_picture_is_text_but_a_page_logo_is_not():
    snippet = lines_image([(2, 20, 40, 298), (24, 42, 150, 298)], height=44)
    boxes = [(38, 1, 299, 21), (148, 23, 299, 43)]
    texts = ["این یک خط است", "خط دوم"]
    whole, part = Region("picture", (0, 0, 300, 44), 0.9), Region("picture", (148, 22, 300, 44), 0.6)
    assert _covered_by_text([whole, part], boxes, texts, snippet) == {id(whole), id(part)}
    assert not _covered_by_text([whole], boxes, ["۱۲", "--"], snippet)  # no words: keep the picture

    page = np.full((1400, 1000), 255, np.uint8)
    page[100:180, 450:530] = 0  # a logo the line finder takes for a line
    logo = Region("picture", (440, 90, 540, 190), 0.9)
    page_boxes = [(450, 100, 530, 180)] + [(100, 300 + 40 * k, 900, 330 + 40 * k) for k in range(20)]
    page_texts = ["لوگو را"] + ["متن صفحه"] * 20
    assert not _covered_by_text([logo], page_boxes, page_texts, page)


def test_small_images_are_enlarged_with_a_margin_for_the_finder():
    seen = []

    class Fake(TextLineDetector):
        def __init__(self):
            pass

        def _detect(self, gray):
            seen.append(gray.shape)
            return [(0.0, 0.0, gray.shape[1], gray.shape[0])]  # the whole input, margin included

    boxes = Fake().detect(np.full((30, 200), 255, np.uint8))
    assert seen[0][0] == 160  # (30 + 2 * 8) * 160 / 46
    assert boxes == [(0.0, 0.0, 200.0, 30.0)]  # back in the image's own pixels, the margin cut off
    seen.clear()
    Fake().detect(np.full((400, 300), 255, np.uint8))
    assert seen == [(400, 300)]  # a page is left as it is
