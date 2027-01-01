"""Which raised number of a page belongs to which footnote.

A raised number in the running text is linked to the footnote of the same page that starts with that number. A number
that has no such note, or more than one, is not linked: it is written as a plain superscript, and the note as a plain
note. Nothing here changes a text; the renderer only learns which places to link.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Collection, Sequence
from dataclasses import dataclass, field

from ...raised import Span, note_number, part, value
from ..page import Line, Page
from ..roles import OUT_OF_FLOW, Role

D = "0-9۰-۹٠-٩"
NOTE_START = re.compile(rf"^[\(\[]?[{D}*]")
TERM_NOTE = re.compile(rf"^[^.:]{{1,40}}\.\s*([{D}]{{1,3}})\s*:")  # "Limoge .۲: ...": a Latin term's note
NOTE_INSIDE = re.compile(rf"\s(?=[^\s.:]{{2,40}}\s?\.\s*[{D}]{{1,3}}\s*:)")  # "... Limoge .۲: ..." starts a new note
LATIN_NOTE = re.compile(
    rf"^\s*[A-Za-z][^.:]{{0,40}}:\s*([{D}]{{1,3}})\s*[،,]"
)  # "Limoge :۲، ...": printed "۲: Limoge، ..."
BARE = re.compile(rf"^\s*([{D}]{{1,3}})(?=\s)")  # "۳ text"
POWER = re.compile(rf"(?:[{D}]|(?<![A-Za-z])[A-Za-z]{{1,2}})$")  # 10^3, m^2, km^2: no note number
FLOW = {Role.BODY, Role.HEADING, Role.POETRY}
Place = tuple[int, int]  # line, and which raised number or which part of it


@dataclass
class Links:
    refs: dict[Place, str] = field(default_factory=dict)  # (line, k-th raised number) -> note id
    notes: dict[Place, str] = field(default_factory=dict)  # (line, part) -> note id
    opens: set[Place] | None = (
        None  # the parts that start a note; None: by their first character (no marks on the page)
    )


def note_parts(line: Line) -> list[tuple[str, tuple[Span, ...]]]:
    """A footnote line cut where another note starts inside it: (text, its raised numbers)."""
    cuts = [m.span() for m in NOTE_INSIDE.finditer(line.text)]
    starts, ends = [0, *(b for _, b in cuts)], [*(a for a, _ in cuts), len(line.text)]
    return [(line.text[a:b], part(line.raised, a, b)) for a, b in zip(starts, ends) if line.text[a:b].strip()]


def link_notes(page: Page, skip: Collection[int], first: int) -> Links:
    """``skip``: lines the renderer does not write as running text (in a table, a caption); ids count from ``first``."""
    if not any(x.raised for x in page.lines):
        return Links()
    links = Links(opens=set())
    sections = _sections(page, skip)
    if sum(bool(notes) for _, notes in sections) <= 1:  # one block of notes: it serves the whole page
        sections = [([i for flow, _ in sections for i in flow], [i for _, notes in sections for i in notes])]
    for flow, notes in sections:
        met: list[tuple[int, Place]] = []  # the raised numbers, in reading order
        for i in flow:
            for k, (a, b) in enumerate(page.lines[i].raised):
                run = page.lines[i].text[a:b]
                if run[0] in "([" or not POWER.search(page.lines[i].text[:a]):
                    met.append((value(run), (i, k)))
        numbers = _numbers([page.lines[i] for i in notes], notes, {n for n, _ in met})
        links.opens |= set(numbers)
        if set(numbers.values()) - {n for n, _ in met}:
            met = _sure(met)
        refs: dict[int, list[Place]] = {}
        for n, at in met:
            refs.setdefault(n, []).append(at)
        count = Counter(numbers.values())
        for place, n in numbers.items():
            if n in refs and count[n] == 1:
                links.notes[place] = f"fn{first + len(links.notes)}"
                links.refs.update(dict.fromkeys(refs[n], links.notes[place]))
    return links


def _sure(met: list[tuple[int, Place]]) -> list[tuple[int, Place]]:
    """For a page with a note nobody refers to: a number met twice may be that note's number, misread the other time. Of
    such a number only the place that follows the number before it is kept (1, 2, 3, 2 with four notes: the first 2)."""
    count = Counter(n for n, _ in met)
    before = [n - 1 for n, _ in met[:1]] + [n for n, _ in met]
    return [(n, at) for (n, at), m in zip(met, before) if count[n] == 1 or m == n - 1]


def _sections(page: Page, skip: Collection[int]) -> list[tuple[list[int], list[int]]]:
    """The page's lines in reading order as (running text, the footnotes after it): one, or two on a two-page spread."""
    out: list[tuple[list[int], list[int]]] = [([], [])]
    for i in page.order:
        role = page.lines[i].role
        if i in skip or role in OUT_OF_FLOW:
            continue
        if role == Role.FOOTNOTE:
            out[-1][1].append(i)
        elif role in FLOW:
            if out[-1][1]:
                out.append(([], []))
            out[-1][0].append(i)
    return out


def _numbers(lines: Sequence[Line], ids: Sequence[int], refs: Collection[int]) -> dict[Place, int]:
    """The parts of footnote lines that start with the number of a note. A bare number ("۳ text") is one only when the
    text refers to it and no other note has it: it could as well be a sentence going on."""
    out: dict[Place, int] = {}
    bare: list[tuple[Place, int]] = []
    for i, line in zip(ids, lines):
        for k, (text, raised) in enumerate(note_parts(line)):
            place = (i, k)
            n = note_number(text, raised, "" if k else line.visual)
            if n is not None:
                out[place] = n
            elif raised and not text[: raised[0][0]].strip():
                continue  # a raised year
            elif m := TERM_NOTE.match(text) or LATIN_NOTE.match(text):
                out[place] = int(m[1])
            elif m := BARE.match(text):
                bare.append((place, int(m.group(1))))
    for place, n in bare:
        if n in refs and n not in out.values():
            out[place] = n
    return out
