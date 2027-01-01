"""Reading order of a region: a few lines, a form, a row of buttons, a headline with its note (not a whole page).

A region has no page number, header or footnotes. Its rows are read top to bottom, each row right to left (left to right
when it is Latin): a label, then the value beside it. Two exceptions: columns of running text are read one after the
other, and small print stacked beside a headline is read after the headline.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

import numpy as np

from ..geometry import Box, line_height
from .rules import DIGITS_ONLY, FULL_WIDTH, _rtl, columns

HEADLINE = 1.3  # lines stacked beside a line of type at least this many times their height: a note beside a headline
HEADLINE_ONE = 1.6  # the same for a single line beside a headline of several lines
COLUMN_LINES = 4  # a column of running text has at least this many lines...
COLUMN_WIDTH = 6  # ...most of them at least this many line heights wide


def region_order(boxes: Sequence[Box], texts: Sequence[str]) -> list[int]:
    ids = list(range(len(boxes)))
    if len(ids) < 2:
        return ids
    after = _beside_headline(boxes)
    rest = [i for i in ids if i not in after]
    out: list[int] = []
    for i in _blocks(rest, boxes, texts):
        out.append(i)
        out += _blocks([k for k in after if after[k] == i], boxes, texts)
    return out + [i for i in ids if i not in out]  # a note beside a line that is itself part of a note


def _blocks(ids: list[int], boxes: Sequence[Box], texts: Sequence[str]) -> list[int]:
    if len(ids) < 2:
        return ids
    cols = columns(ids, boxes, line_height([boxes[i] for i in ids]))
    if len(cols) > 1 and all(_running_text(c, boxes, texts) for c in cols):
        if not any(_rtl(texts[i]) for i in ids):
            cols = cols[::-1]
        return [i for c in cols for i in _rows_in_order(c, boxes, texts)]
    return _rows_in_order(ids, boxes, texts)


def _rows_in_order(ids: list[int], boxes: Sequence[Box], texts: Sequence[str]) -> list[int]:
    out: list[int] = []
    for row in _rows(ids, boxes):
        ltr = not any(_rtl(texts[i]) for i in row) and any(re.search("[A-Za-z]", texts[i] or "") for i in row)
        out += sorted(row, key=lambda i: boxes[i][0] if ltr else -boxes[i][2])
    return out


def _rows(ids: list[int], boxes: Sequence[Box]) -> list[list[int]]:
    """Lines side by side: each shares half its height with the row's tallest line."""
    out: list[list[int]] = []
    for i in sorted(ids, key=lambda i: boxes[i][1] - boxes[i][3]):  # tallest first
        b = boxes[i]
        for row in out:
            a = boxes[row[0]]
            shared = min(a[3], b[3]) - max(a[1], b[1])
            beside = all(min(b[2], boxes[k][2]) - max(b[0], boxes[k][0]) < 0.5 * (b[3] - b[1]) for k in row)
            if shared >= 0.5 * (b[3] - b[1]) and beside:
                row.append(i)
                break
        else:
            out.append([i])
    return sorted(out, key=lambda row: np.mean([boxes[i][1] + boxes[i][3] for i in row]))


def _running_text(col: list[int], boxes: Sequence[Box], texts: Sequence[str]) -> bool:
    if len(col) < COLUMN_LINES or sum(bool(DIGITS_ONLY.match(texts[i] or "0")) for i in col) > 0.3 * len(col):
        return False
    w = float(np.median([boxes[i][2] - boxes[i][0] for i in col]))
    span = max(boxes[i][2] for i in col) - min(boxes[i][0] for i in col)
    return w >= FULL_WIDTH * span and w >= COLUMN_WIDTH * line_height([boxes[i] for i in col])


def _beside_headline(boxes: Sequence[Box]) -> dict[int, int]:
    """small line -> the last line of the headline it stands beside. A headline is one or more stacked lines of type at
    least HEADLINE times the height of the small print; the note is two or more stacked small lines, or one beside a
    headline of several lines."""
    height = [b[3] - b[1] for b in boxes]
    out: dict[int, int] = {}
    if len(boxes) < 3:
        return out
    tall = max(height)
    big = [i for i, h in enumerate(height) if h >= tall / 1.5]
    small = [i for i, h in enumerate(height) if h * HEADLINE <= min(height[k] for k in big)]

    def stacks(ids: list[int], reach: float) -> list[list[int]]:
        """Groups of lines one above the other: sharing half their width, less than ``reach`` line heights apart."""
        groups: list[list[int]] = []
        for i in sorted(ids, key=lambda i: boxes[i][1]):
            near = [g for g in groups if any(_stacked(boxes[i], boxes[k], reach) for k in g)]
            groups = [g for g in groups if g not in near] + [[i, *(k for g in near for k in g)]]
        return groups

    for headline in stacks(big, 0.8):
        top, bottom = min(boxes[i][1] for i in headline), max(boxes[i][3] for i in headline)
        for note in stacks(small, 1.5):
            beside = [
                i
                for i in note
                if top <= (boxes[i][1] + boxes[i][3]) / 2 <= bottom
                and all(
                    boxes[i][0] >= boxes[k][2] - 0.5 * height[i] or boxes[i][2] <= boxes[k][0] + 0.5 * height[i]
                    for k in headline
                    if boxes[k][1] <= (boxes[i][1] + boxes[i][3]) / 2 <= boxes[k][3]
                )
            ]
            sizes = min(height[k] for k in headline) / max([height[i] for i in beside] or [1.0])
            if len(beside) < 2 and (not beside or len(headline) < 2 or sizes < HEADLINE_ONE):
                continue
            out.update(dict.fromkeys(note, max(headline, key=lambda k: boxes[k][3])))
    return out


def _stacked(a: Box, b: Box, reach: float) -> bool:
    shared = min(a[2], b[2]) - max(a[0], b[0])
    gap = max(a[1], b[1]) - min(a[3], b[3])
    return shared >= 0.5 * min(a[2] - a[0], b[2] - b[0]) and gap <= reach * min(a[3] - a[1], b[3] - b[1])
