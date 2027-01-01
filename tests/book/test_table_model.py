import io
import zipfile

import numpy as np

from ketab_ocr.book.layout.analyze import _table_in_order
from ketab_ocr.book.lines.boxes import split_at_cells
from ketab_ocr.book.models.tables import Cell, _decode, grid_table
from ketab_ocr.book.output.export import blocks, docx_bytes, grid, markdown
from ketab_ocr.book.output.render import BookRenderer
from ketab_ocr.book.page import Asset, Line, Page
from ketab_ocr.book.roles import Role

TOKENS = ["sos", "<tr>", "<td", "</tr>", "</td>", ">", ' colspan="2"', ' rowspan="2"', "<td></td>", "eos"]


def decode(seq, boxes):
    probs = np.zeros((len(seq) + 1, len(TOKENS)), np.float32)
    for k, t in enumerate([*seq, "eos"]):
        probs[k, TOKENS.index(t)] = 1
    return _decode(TOKENS, probs, np.array([*boxes, [0, 0, 0, 0]], np.float32), 100.0, 10.0, 20.0)


def test_structure_tokens_become_cells_with_spans_on_the_grid():
    # row 0: one cell over two columns; row 1: a cell over two rows, then a plain cell; row 2: a plain cell beside it
    seq = ["<tr>", "<td", ' colspan="2"', ">", "</td>", "</tr>"]
    seq += ["<tr>", "<td", ' rowspan="2"', ">", "</td>", "<td></td>", "</tr>", "<tr>", "<td></td>", "</tr>"]
    box = {k: [0.1, 0.1, 0.5, 0.2] for k in range(len(seq))}
    cells = decode(seq, [box[k] for k in range(len(seq))])
    assert [(c.row, c.col, c.rowspan, c.colspan) for c in cells] == [
        (0, 0, 1, 2),
        (1, 0, 2, 1),
        (1, 1, 1, 1),
        (2, 1, 1, 1),
    ]
    assert cells[0].box == (20.0, 30.0, 60.0, 40.0)  # fractions of the square input, scaled and moved onto the page


def test_lines_go_to_the_cell_they_overlap_most_and_rows_read_right_to_left():
    cells = [Cell((0, 0, 100, 50), 0, 0), Cell((100, 0, 200, 50), 0, 1), Cell((0, 50, 200, 100), 1, 0, 1, 2)]
    boxes = [(10, 10, 90, 40), (110, 10, 190, 40), (95, 60, 160, 90), (40, 60, 90, 90)]
    texts = ["چپ", "راست", "پایین اول", "پایین دوم"]
    table = grid_table(cells, boxes, texts)
    assert table.rows == [["راست", "چپ"], ["پایین اول پایین دوم"]]
    assert table.spans == [[(1, 1), (1, 1)], [(1, 2)]]
    assert grid_table(cells[:1], boxes, texts) is None  # one cell is no grid: fall back to text positions


def table_page():
    asset = Asset("table", (100, 100, 900, 400), "t.png", 0.9, cells=[["سال", "ارقام"], ["۱۴۰۳", "۱۰", "۲۰"]])
    asset.spans = [[[1, 1], [1, 2]], [[1, 1], [1, 1], [1, 1]]]
    lines = [Line(box=(100, 50, 900, 80), text="مقدمه", visual="مقدمه", role=Role.BODY, start=True)]
    return Page("p", 1000, 1400, lines, [0], [], [asset])


def test_merged_cells_in_xhtml_markdown_and_word():
    chunk = BookRenderer().render([table_page()])[0]
    assert '<td colspan="2">ارقام</td>' in chunk
    b = [x for x in blocks([chunk]) if x.kind == "table"][0]
    assert [[(s.text, s.top and s.left) for s in r] for r in grid(b.rows, b.spans)] == [
        [("سال", True), ("ارقام", True), ("ارقام", False)],
        [("۱۴۰۳", True), ("۱۰", True), ("۲۰", True)],
    ]
    assert "| سال | ارقام |  |" in markdown([b])
    xml = zipfile.ZipFile(io.BytesIO(docx_bytes([b], {}, "t", "."))).read("word/document.xml").decode()
    assert '<w:gridSpan w:val="2"/>' in xml and xml.count("<w:tc>") == 5


def test_a_cell_over_two_rows_is_one_merged_word_cell():
    xml_rows = grid([["الف", "ب"], ["ج"]], [[(2, 1), (1, 1)], [(1, 1)]])
    assert [[(s.text, s.top) for s in r] for r in xml_rows] == [
        [("الف", True), ("ب", True)],
        [("الف", False), ("ج", True)],
    ]


def test_a_line_over_two_cells_is_cut_in_the_blank_between_them():
    gray = np.full((60, 400), 240, np.uint8)
    gray[20:40, 20:170:3] = gray[20:40, 230:380:3] = 20
    cells = [Cell((0, 0, 195, 60), 0, 0), Cell((195, 0, 400, 60), 0, 1)]
    left, right = split_at_cells([(18, 18, 382, 42)], {(0, 0, 400, 60): cells}, gray)
    assert left[0] == 18 and right[2] == 382 and 165 <= left[2] <= 200 <= right[0] <= 232
    gray[20:40, 20:380:3] = 20  # no blank between them: the cells of the table model are wrong here
    assert split_at_cells([(18, 18, 382, 42)], {(0, 0, 400, 60): cells}, gray) == [(18, 18, 382, 42)]


def test_a_cell_of_two_lines_is_read_whole_before_the_next_cell():
    cells = [Cell((0, 0, 100, 60), 0, 0), Cell((100, 0, 200, 60), 0, 1)]
    boxes = [(110, 5, 190, 25), (10, 5, 90, 25), (110, 30, 190, 50), (10, 30, 90, 50)]
    found = grid_table(cells, boxes, ["ب۱", "الف۱", "ب۲", "الف۲"])
    assert found.rows == [["ب۱ ب۲", "الف۱ الف۲"]] and found.order == [0, 2, 1, 3]  # right to left, as before
    assert _table_in_order([9, 0, 1, 2, 3, 8], [0, 2, 1, 3]) == [9, 0, 2, 1, 3, 8]
    assert _table_in_order([9, 0, 8], [0, 2]) == [9, 0, 8]  # a line of the table is out of the page's order: left alone


def test_brackets_and_white_letters_on_a_dark_cell_are_not_cut_wrongly():
    cells = {(0, 0, 400, 60): [Cell((0, 0, 195, 60), 0, 0), Cell((195, 0, 400, 60), 0, 1)]}
    gray = np.full((60, 400), 240, np.uint8)
    gray[20:40, 150:154] = gray[20:40, 220:224] = 20  # an empty pair of brackets
    assert split_at_cells([(148, 18, 226, 42)], cells, gray) == [(148, 18, 226, 42)]
    dark = np.full((60, 400), 240, np.uint8)
    dark[:, 100:300] = 60
    dark[20:40, 110:290:3] = 250
    assert split_at_cells([(105, 18, 295, 42)], cells, dark) == [(105, 18, 295, 42)]
