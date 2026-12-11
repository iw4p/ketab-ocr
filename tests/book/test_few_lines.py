from ketab_ocr.book.layout.analyze import _few_lines, _plain
from ketab_ocr.book.layout.assets import text_pictures
from ketab_ocr.book.models.layout_detector import Region
from ketab_ocr.book.roles import Role


def test_one_or_two_stacked_lines_skip_the_book_rules():
    assert _few_lines([(10, 5, 60, 35)], 40)  # a lone '38'
    assert _few_lines([(10, 5, 400, 30), (40, 35, 400, 60)], 70)  # a numbered item over two lines
    assert not _few_lines([(10, 5, 190, 30), (210, 5, 400, 30)], 40)  # couplet halves side by side
    assert not _few_lines([(0, i * 30, 400, i * 30 + 25) for i in range(3)], 100)  # three lines
    assert not _few_lines([(10, 5, 400, 30)], 2000)  # one line on a tall page


def test_plain_reads_top_to_bottom_as_body():
    s = _plain([(0, 40, 100, 60), (0, 5, 100, 30)])
    assert s.order == [1, 0] and s.roles == [Role.BODY, Role.BODY] and s.starts == {1} and not s.pairs


def test_whole_image_picture_with_words_is_text():
    pic = Region("picture", (0, 0, 400, 40), 0.9)
    assert text_pictures([pic], [(10, 5, 390, 35)], ["ذخیره و جدید انصراف"], 400 * 40) == {id(pic)}
    assert text_pictures([pic], [(10, 5, 390, 35)], ["38"], 400 * 40) == set()  # no word: stays a picture
    assert text_pictures([pic], [(10, 5, 390, 35)], ["ذخیره و جدید"], 4000 * 400) == set()  # small part of a page
