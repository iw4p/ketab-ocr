"""Footnotes from the separator rule: the short horizontal line printed above a page's footnotes.

A line becomes a footnote when it lies wholly below the lowest rule that has text both above and below it, and it
is no taller than the body text. When most lines under the rule pass that test, the rest are footnotes too (a taller
Latin word or a bigger digit pushes a real footnote over the height limit). On the held-out hand-checked pages this
raises footnote F1 from 73 to 79.

On a page where the reader marked raised numbers, `notes_by_marks` also finds the notes those numbers refer to.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np

from ...raised import Span, note_number, value
from ..geometry import Box
from ..roles import OUT_OF_FLOW, Role

MAX_HEIGHT = 0.92  # a footnote line is at most this tall, relative to the body text
NOTE_GAP = 1.5  # notes found by their numbers: at least this far below the text, in line distances of the text
NOTE_HEIGHT = 1.05  # and not in larger type than it
TEXT = {Role.BODY, Role.POETRY, Role.HEADING}
NOTES = TEXT | {Role.CAPTION, Role.FOOTNOTE}  # what the layout may have called a note


def separator_rules(gray: np.ndarray, min_frac: float = 0.08, max_frac: float = 0.5) -> list[tuple[int, int, float]]:
    """Thin dark horizontal runs in the lower 60% of the page -> [(x0, x1, y)]."""
    height, width = gray.shape
    dark = gray < 128
    out = []
    y = int(height * 0.4)
    while y < height - 2:
        row = dark[y]
        if row.sum() >= min_frac * width:
            edges = np.diff(np.concatenate([[0], row.astype(np.int8), [0]]))
            starts, ends = np.where(edges == 1)[0], np.where(edges == -1)[0]
            k = int(np.argmax(ends - starts))
            x0, x1 = int(starts[k]), int(ends[k])
            if min_frac * width <= x1 - x0 <= max_frac * width:
                thick = 1
                while y + thick < height and dark[y + thick, x0:x1].mean() > 0.8:
                    thick += 1
                above = dark[max(0, y - 4) : y - 1, x0:x1].mean() if y > 4 else 0.0
                below = dark[y + thick + 1 : y + thick + 4, x0:x1].mean() if y + thick + 4 < height else 0.0
                # thin, with little ink just above and below: a rule, not a line of text; and free-standing, not the
                # edge of a table or a frame (those meet vertical strokes at their ends)
                if (
                    thick <= max(3, height // 400)
                    and above < 0.15
                    and below < 0.15
                    and row[x0:x1].mean() > 0.9
                    and max(_stroke(dark, x0, y, thick), _stroke(dark, x1 - 1, y, thick)) < 0.01 * height
                ):
                    out.append((x0, x1, y + thick / 2))
                    y += thick + 2
                    continue
        y += 1
    return out


def _stroke(dark: np.ndarray, x: int, y: int, thick: int) -> int:
    """Longest vertical dark run leaving the rule at column x (+-2 px), up or down."""
    height, width = dark.shape
    best = 0
    for col in range(max(0, x - 2), min(width, x + 3)):
        up = dark[:y, col][::-1]
        down = dark[y + thick :, col]
        best = max(best, _run(up), _run(down))
    return best


def _run(column: np.ndarray) -> int:
    off = np.flatnonzero(~column)
    return int(off[0]) if off.size else len(column)


def apply_separator_rule(
    roles: Mapping[int, Role],
    boxes: Sequence[Sequence[float]],
    gray: np.ndarray,
    regions: Sequence[Sequence[float]] = (),
) -> dict[int, Role]:
    """``regions``: table and picture boxes; a rule inside one is part of it, not a footnote separator."""
    out = dict(roles)
    if not boxes:
        return out
    pad = 0.01 * gray.shape[0]
    left, right = min(b[0] for b in boxes), max(b[2] for b in boxes)
    found = [  # rules over these lines (one page of a spread), outside tables and pictures
        (x0, x1, y)
        for x0, x1, y in separator_rules(gray)
        if left - pad <= (x0 + x1) / 2 <= right + pad
        and not any(r[0] - pad <= (x0 + x1) / 2 <= r[2] + pad and r[1] - pad <= y <= r[3] + pad for r in regions)
    ]
    if not found or not boxes:
        return out
    heights = sorted(b[3] - b[1] for i, b in enumerate(boxes) if roles.get(i) in (Role.BODY, Role.POETRY))
    heights = heights or sorted(b[3] - b[1] for b in boxes)
    body_height = heights[len(heights) // 2]
    rule_y = None
    for _, _, y in sorted(found, key=lambda r: -r[2]):
        above = [i for i, b in enumerate(boxes) if b[3] < y and roles.get(i) in (Role.BODY, Role.POETRY, Role.HEADING)]
        below = [i for i, b in enumerate(boxes) if b[1] > y]
        if above and below and len(below) < 0.6 * len(boxes):
            rule_y = y
            break
    if rule_y is None:
        return out
    below = [i for i, b in enumerate(boxes) if b[1] > rule_y]
    for i in below:
        b = boxes[i]
        if (
            roles.get(i) in (Role.BODY, Role.OTHER, Role.HEADING, Role.CAPTION)
            and b[3] - b[1] <= MAX_HEIGHT * body_height
        ):
            out[i] = Role.FOOTNOTE
    if sum(out[i] == Role.FOOTNOTE for i in below) >= 0.5 * len(below):
        for i in below:
            if out.get(i) in (Role.BODY, Role.OTHER, Role.CAPTION):
                out[i] = Role.FOOTNOTE
    return out


def notes_by_marks(
    roles: Sequence[Role],
    boxes: Sequence[Box],
    texts: Sequence[str],
    visuals: Sequence[str],
    raised: Sequence[Sequence[Span]],
) -> list[int]:
    """The lines (of one page) that are footnotes because raised numbers in the text above refer to them, top to bottom;
    none on a page without raised numbers. The notes start at a line numbered with one of those numbers, which stands
    clearly below the text or is a footnote already; they go on to the foot of the page. No line is taken when the text
    goes on down there (it has raised numbers of its own), when it is set larger than the text, or when most numbers
    down there are not in the text."""
    if not any(raised):
        return []
    ids = sorted((i for i, r in enumerate(roles) if r not in OUT_OF_FLOW), key=lambda i: boxes[i][1])
    numbers = {i: n for i in ids if (n := note_number(texts[i], raised[i], visuals[i])) is not None}
    marks = {i: {value(texts[i][a:b]) for a, b in raised[i]} for i in ids}
    inner = {i for i in ids if any(texts[i][:a].strip() for a, _ in raised[i])}  # a mark that is not the line's number

    def height(at: Sequence[int]) -> float:
        return float(np.median([boxes[i][3] - boxes[i][1] for i in at]))

    found: list[int] = []
    gap = False
    for k in range(len(ids) - 1, 0, -1):  # from the foot of the page up: the lowest gap is the one above the notes
        i, tail = ids[k], ids[k:]
        above = [j for j in ids[:k] if roles[j] in TEXT]
        refs = {n for j in above for n in marks[j]}
        if numbers.get(i) not in refs or any(roles[j] not in NOTES for j in tail):
            continue
        steps = [boxes[b][1] - boxes[a][1] for a, b in zip(above, above[1:])]
        apart = bool(steps) and boxes[i][1] - boxes[ids[k - 1]][1] >= NOTE_GAP * float(np.median(steps))
        if roles[i] == Role.FOOTNOTE:  # lines between and under footnotes, unless they are most of what is there
            if not apart and 2 * sum(roles[j] == Role.FOOTNOTE or j in found for j in tail) < len(tail):
                continue
        elif gap or not apart or roles[i] != Role.BODY or len(above) < 3:
            continue
        there = [numbers[j] for j in tail if j in numbers]
        if (
            2 * sum(n in refs for n in there) >= len(there)
            and height(tail) <= NOTE_HEIGHT * height(above)
            and not any(j in inner and roles[j] != Role.FOOTNOTE for j in tail)
        ):
            found, gap = tail, gap or roles[i] != Role.FOOTNOTE
    return found
