"""Raised numbers linked to the footnotes of their page. ^ stands for the reader's marker."""

import io
import random
import re
import zipfile
from collections import Counter
from xml.etree import ElementTree

import pytest

from ketab_ocr.book.convert import build_outputs
from ketab_ocr.book.output.export import blocks, docx_bytes, markdown
from ketab_ocr.book.output.render import BookRenderer
from ketab_ocr.book.roles import Role
from ketab_ocr.raised import MARKER

from .test_raised_outputs import Characters, W, line, page, without

NOTE = Role.FOOTNOTE


def html(*pages):
    return "\n".join(BookRenderer().render(pages))


def links(out):
    """[(printed number, first word after the number in its note)] of every linked number."""
    notes = dict(re.findall(r'<aside class="fn" role="doc-footnote" id="(fn\d+)">(.*?)</aside>', out))
    refs = re.findall(r'<a class="noteref" role="doc-noteref" href="#(fn\d+)"><sup>(.*?)</sup></a>', out)
    assert {n for n, _ in refs} == set(notes)
    return [(shown, re.sub(r"<.*?>|[^ء-يپچژکگی ]", "", notes[n]).split()[0]) for n, shown in refs]


def word(out):
    """(paragraph texts, {id: note text}, ids referred to, in order)"""
    with zipfile.ZipFile(io.BytesIO(docx_bytes(blocks([out]), {}, "", "."))) as z:
        parts = {n: ElementTree.fromstring(z.read(n)) for n in z.namelist() if n.endswith((".xml", ".rels"))}
    text = lambda e: "".join(t.text for t in e.iter(f"{W}t"))  # noqa: E731
    doc = parts["word/document.xml"]
    refs = [r.get(f"{W}id") for r in doc.iter(f"{W}footnoteReference")]
    found = parts.get("word/footnotes.xml")
    notes = {} if found is None else {f.get(f"{W}id"): text(f) for f in found if not f.get(f"{W}type")}
    assert ("word/settings.xml" in parts) == (found is not None)
    return [text(p) for p in doc.iter(f"{W}p")], notes, refs


def test_a_number_and_its_note():
    p = page(
        line("متن^۱ و Smith^(۲) اینجا", 100),
        line("۱. یکم", 1300, NOTE),
        line("ادامه", 1330, NOTE, start=False),
        line("(۲) دوم", 1360, NOTE, start=False),
    )
    out = html(p)
    assert links(out) == [("۱", "یکم"), ("(۲)", "دوم")] and "۱. یکم ادامه</aside>" in out
    md = markdown(blocks([out]))
    assert md == "متن[^1] و Smith[^2] اینجا\n\n[^1]: ۱. یکم ادامه\n\n[^2]: (۲) دوم\n"
    paragraphs, notes, refs = word(out)
    assert paragraphs == ["متن۱ و Smith(۲) اینجا"] and refs == ["1", "2"]
    assert notes == {"1": "۱. یکم ادامه", "2": "(۲) دوم"}


@pytest.mark.parametrize(
    "note",
    [
        "۳. سوم",
        "۳- سوم",
        "۳– سوم",
        "۳) سوم",
        "[۳] سوم",
        "^۳ سوم",
        "^(۳) سوم",
        "٣. سوم",
        "3. سوم",
        "۳ سوم",
        "Paris .۳: سوم",
        "Paris :۳، سوم",
    ],
)
def test_ways_to_number_a_note(note):
    assert links(html(page(line("متن^۳", 100), line(note, 1300, NOTE)))) == [("۳", "سوم")]


@pytest.mark.parametrize(
    "body, notes",
    [
        ("متن^۲", ["۱. یکم"]),  # no such note
        ("متن", ["۱. یکم^۲"]),  # raised numbers only in the note
        ("متن^۱", ["۱. یکم", "۱. باز"]),  # two notes with the number
        ("متن^۱", ["یکم"]),  # the note's number was not read
        ("متن ۱۰^۲ و m^2 و km^2", ["۲. دوم"]),  # powers and units
        ("متن^۳", ["۳-۵ سوم"]),  # a range of pages
        ("متن^۱", ["۱۳۵۶. سال"]),  # a year
    ],
)
def test_no_match_is_a_plain_superscript(body, notes):
    p = page(line(body, 100), *(line(n, 1300 + 30 * k, NOTE) for k, n in enumerate(notes)))
    out = html(p)
    assert "noteref" not in out and "id=" not in out and out.count("<sup>") == (body + "".join(notes)).count("^")
    assert Characters(out).text == Characters(html(without(p))).text
    md, (_, footnotes, refs) = markdown(blocks([out])), word(out)
    assert "[^" not in md and len(re.findall("^> ", md, re.M)) == len(notes) and not footnotes and not refs


def test_a_note_that_goes_on_with_a_number_stays_one_note():
    notes = ["۱. رک: کتاب، ص", "۱۳۵۶ همان", "۲ سطر بعد", "۲. دوم"]
    lines = [line(n, 1300 + 30 * k, NOTE, start=k == 0) for k, n in enumerate(notes)]
    out = html(page(line("متن^۱ و^۲", 100), *lines))
    assert out.count("<aside") == 2 and links(out) == [("۱", "رک"), ("۲", "دوم")]
    old = html(without(page(line("متن^۱ و^۲", 100), *lines)))  # a reader without marks: as before
    assert old.count("<aside") == 4


def test_two_pages_of_a_spread_number_their_notes_apart():
    right = [line("راست^۱", 100), line("۱. یکم", 1300, NOTE)]
    left = [line("چپ^۱", 100), line("۱. باز", 1300, NOTE)]
    assert links(html(page(*right, *left))) == [("۱", "یکم"), ("۱", "باز")]
    assert links(html(page(right[0], left[0], left[1]))) == [("۱", "باز"), ("۱", "باز")]  # one block of notes


def test_a_note_met_twice():
    out = html(page(line("متن^۱ و باز^۱", 100), line("۱. یکم", 1300, NOTE)))
    assert links(out) == [("۱", "یکم")] * 2 and markdown(blocks([out])).count("[^1]") == 3
    paragraphs, notes, refs = word(out)
    assert refs == ["1"] and paragraphs == ["متن۱ و باز۱"]  # Word: one reference, the other a superscript


def test_verse_and_headings_link_captions_and_code_do_not():
    lines = [
        line("سرآغاز^۱", 50, Role.HEADING),
        line("مصراع یک^۲", 200, Role.POETRY, x0=550),
        line("مصراع دو^۳", 200, Role.POETRY, x1=450),
        line("شرح^۴", 500, Role.CAPTION),
        *(line(f"{n}. یادداشت", 1300 + k, NOTE) for k, n in enumerate("۱۲۳۴")),
    ]
    renderer = BookRenderer()
    (out,) = renderer.render([page(*lines, pairs=[(1, 2)])])
    assert [n for n, _ in links(out)] == ["۱", "۲", "۳"] and renderer.headings[0].text == "سرآغاز۱"
    assert len(word(out)[1]) == 3


def test_markdown_reference_at_the_start_is_not_a_definition():
    out = html(page(line("^۱: متن", 100), line("۱. یکم", 1300, NOTE)))
    assert markdown(blocks([out])).startswith("[^1]\\: متن\n")


def test_epub_link_to_a_note_in_the_next_file(tmp_path):
    one = page(line("متن^۱", 100), line("۱. یکم", 1300, NOTE), name="a")
    two = page(line("ادامه^۱.", 100, start=False), line("۱. دیگر", 1300, NOTE), name="b")
    three = page(line("سرآغاز^۱", 50, Role.HEADING), line("باز", 90), line("۱. سوم", 1300, NOTE), name="c")
    four = page(line("پایان", 100, start=False), name="d")
    result = build_outputs([one, two, three, four], _folder(tmp_path), "t")
    with zipfile.ZipFile(result.epub) as z:
        files = {n[6:]: z.read(n).decode() for n in z.namelist() if n.startswith("OEBPS/p")}
    ids = {}
    for name, text in files.items():
        root = ElementTree.fromstring(text)  # well-formed, epub: declared
        ids |= {(name, e.get("id")): e for e in root.iter() if e.get("id")}
    n = 0
    for name, text in files.items():
        for a in ElementTree.fromstring(text).iter("{http://www.w3.org/1999/xhtml}a"):
            file, _, note = a.get("href").partition("#")
            target = ids[file or name, note]
            assert a.get("{http://www.idpf.org/2007/ops}type") == "noteref"
            assert target.get("{http://www.idpf.org/2007/ops}type") == "footnote"
            n += 1
    assert n == 3 and 'href="p0003.xhtml#fn3"' in files["p0002.xhtml"]  # its note waits for the open paragraph
    assert "epub:type" not in result.html.read_text(encoding="utf-8")


def _folder(path):
    (path / "assets").mkdir()
    (path / "pages").mkdir()
    return path


def test_no_text_is_lost_or_doubled_whatever_the_numbers():
    rnd = random.Random(5)
    words = ["کتاب", "نامه", "Smith", "سال", "m", "۱۴", "(متن)", "–", "*"]
    num = lambda: rnd.choice(["۱", "۲", "۳", "(۲)", "[۳]", "4", "۱۳۵۶"])  # noqa: E731
    linked = 0
    squeeze = lambda t: Counter(re.sub(r"\s", "", t))  # noqa: E731
    for _ in range(400):
        pages = []
        for name in "ab":
            lines = []
            for k in range(rnd.randint(1, 5)):
                text = " ".join(rnd.choice(words) + rnd.choice(["", "", "^" + num()]) for _ in range(rnd.randint(1, 5)))
                role = rnd.choice([Role.BODY, Role.BODY, Role.HEADING, Role.POETRY])
                lines.append(line(text, 100 + 40 * k, role, start=rnd.random() < 0.4))
            for k in range(rnd.randint(0, 4)):
                head = rnd.choice(["", "^"]) + num() + rnd.choice([". ", " ", "- "]) if rnd.random() < 0.8 else ""
                lines.append(line(f"{head}یادداشت {rnd.choice(words)}", 1200 + 40 * k, NOTE, start=rnd.random() < 0.3))
            pages.append(page(*lines, name=name))
        out, plain = html(*pages), html(*map(without, pages))
        assert MARKER not in out and squeeze(Characters(out).text) == squeeze(Characters(plain).text)
        linked += len(links(out))
        paragraphs, notes, refs = word(out)
        assert len(refs) == len(set(refs)) and set(refs) == set(notes)
        assert squeeze("".join(paragraphs) + "".join(notes.values())) == squeeze("".join(word(plain)[0]))
        md = markdown(blocks([out]))
        assert set(re.findall(r"^\[\^(\d+)\]: ", md, re.M)) == set(re.findall(r"\[\^(\d+)\](?!: )", md))
    assert linked > 200


@pytest.mark.parametrize(
    "marks, notes, linked",
    [
        ("۱۲۳۲", "۱۲۳۴", "۱۲۳"),  # the last one was a 4, misread
        ("۱۱۳", "۱۲۳", "۱۳"),
        ("۱۳۳", "۱۲۳", "۱"),  # which 3 is right is not known
        ("۱۲۲", "۱۲", "۱۲۲"),  # every note has its number: the second 2 refers to the note again
    ],
)
def test_a_misread_number_links_nowhere(marks, notes, linked):
    body = [line(f"متن^{n}", 100 + 40 * k) for k, n in enumerate(marks)]
    out = html(page(*body, *(line(f"{n}. یادداشت", 1200 + 30 * k, NOTE) for k, n in enumerate(notes))))
    assert "".join(n for n, _ in links(out)) == linked and out.count("<sup>") == len(marks)
