"""Footnotes the page layout took for running text, found by the raised numbers above. ^ stands for the marker."""

import pytest

from ketab_ocr.bidi import logical_from_visual, visual_label
from ketab_ocr.book.layout.analyze import PageStructure, _marked_notes
from ketab_ocr.book.layout.footnotes import notes_by_marks
from ketab_ocr.book.roles import Role
from ketab_ocr.raised import MARKER, note_number, take

B, N, H, P = Role.BODY, Role.FOOTNOTE, Role.HEADING, Role.PAGE_NUMBER
TEXT = [("متن^۱ و", 100, B), ("ادامه", 140, B), ("باز^۲", 180, B), ("پایان", 220, B)]


def lines(*items, size=30):
    """(marked text, top, role[, height]) -> what `notes_by_marks` takes."""
    texts, raised = zip(*(take(t.replace("^", MARKER)) for t, *_ in items))
    boxes = [(100, y, 900, y + (h[0] if h else size)) for _, y, _, *h in items]
    return [r for _, _, r, *_ in items], boxes, list(texts), [visual_label(t) for t in texts], list(raised)


def test_notes_below_a_gap():
    items = [*TEXT, ("۱. یکم", 320, B, 26), ("ادامه", 350, B, 26), ("۲. دوم", 380, B, 26), ("۷", 440, P)]
    assert notes_by_marks(*lines(*items)) == [4, 5, 6]


@pytest.mark.parametrize("roles", [(N, B, N), (B, B, N), (N, N, B)])
def test_notes_the_layout_found_in_part(roles):
    items = [*TEXT, *((t, y, r, 26) for t, y, r in zip(["۱. یکم", "ادامه", "۲. دوم"], (320, 350, 380), roles))]
    assert notes_by_marks(*lines(*items)) == [4, 5, 6]


@pytest.mark.parametrize(
    "below",
    [
        [("۱. یکم", 260, B), ("۲. دوم", 300, B)],  # a list in the text: no gap above it
        [("۱. یکم", 320, B, 40), ("ادامه", 370, B, 40)],  # larger than the text
        [("۱. یکم", 320, H), ("ادامه", 360, B)],  # a heading
        [("۱. یکم", 320, B), ("ادامه^۳ متن", 360, B)],  # the text goes on
        [("۵. یکم", 320, B), ("۶. دوم", 360, B)],  # numbers the text does not have
        [("۱. یکم", 320, B), ("۷. دوم", 360, B), ("۸. سوم", 400, B)],  # most numbers are not in the text
        [("یکم", 320, B), ("دوم", 360, B)],  # no numbers
    ],
)
def test_running_text_stays(below):
    assert notes_by_marks(*lines(*TEXT, *below)) == []


def test_only_the_lowest_gap():
    items = [*TEXT, ("۱. فهرست", 320, B), ("متن", 360, B), ("متن", 400, B), ("۲. دوم", 500, B, 26)]
    assert notes_by_marks(*lines(*items)) == [7]


def test_a_page_without_marks_is_left_alone():
    roles, boxes, texts, visuals, raised = lines(*TEXT, ("۱. یکم", 320, B, 26))
    assert notes_by_marks(roles, boxes, texts, visuals, [()] * 5) == [] and notes_by_marks([], [], [], [], []) == []


def test_order_and_starts():
    """Two notes side by side, read right first; the page number stays last; a line that goes on is not a new note."""
    roles, boxes, texts, visuals, raised = lines(
        *TEXT, ("۲. دوم", 318, B, 26), ("۱. یکم", 320, B, 26), ("ادامه", 350, B, 26), ("۷", 440, P)
    )
    boxes[4], boxes[5] = (100, 318, 400, 344), (600, 320, 900, 346)
    s = PageStructure(roles, [0, 1, 2, 3, 4, 5, 6, 7], {0, 4, 5, 6}, [], [])
    _marked_notes(s, boxes, texts, visuals, raised, 1000, 1400)
    assert s.roles[4:] == [N, N, N, P] and s.starts == {0, 4, 5}
    assert s.order[:4] == [0, 1, 2, 3] and s.order[-1] == 7 and s.order.index(5) < s.order.index(4)
    couplet = PageStructure(lines(*TEXT, ("۱. یکم", 320, B))[0], [0, 1, 2, 3, 4], {0}, [(3, 4)], [])
    _marked_notes(couplet, *lines(*TEXT, ("۱. یکم", 320, B))[1:], 1000, 1400)
    assert couplet.roles[4] == B  # half of a couplet is no note


def test_note_number():
    for text, n in [
        ("۳. متن", 3),
        ("(12) متن", 12),
        ("۳- متن", 3),
        ("۳-۵", None),
        ("متن ۳.", None),
        ("۱۳۵۶. متن", None),
    ]:
        assert note_number(text) == n
    assert note_number(*take(f"{MARKER}۳ متن")) == 3 and note_number(*take(f"متن{MARKER}۳")) is None


def test_note_number_beside_a_latin_word():
    """Printed '۱. IV، ۵، و.': the logical text of that picture starts with the 5."""
    visual = ".و ،۵ ،IV .۱"
    text = logical_from_visual(visual)
    assert note_number(text) != 1 and note_number(text, (), visual) == 1
    assert note_number("۲.۵ متن", (), visual_label("۲.۵ متن")) != 5
    assert note_number("3. Book, p. 28", (), "3. Book, p. 28") == 3
    assert note_number("Term -۹۷", (), "Term -۹۷") == 97 and note_number("Term 5-۹۷", (), "Term 5-۹۷") is None
