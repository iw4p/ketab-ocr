"""Fixing the line finder's boxes before reading: two halves of a couplet overlapping a little, a widely spaced
half-line found in pieces, specks between the halves."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import cv2
import numpy as np

from ..geometry import Box, contains_center, line_height
from ..layout import rules
from ..models.tables import Cell
from .region import without_rules

WIDE_HALF = 4  # part_overlaps: a couplet half is at least this many line heights wide...
HALF_GAP = 0.5  # ...and the halves are this many line heights apart (a word gap is about 0.3)
GUTTER_ROWS = 4  # _gutter: a page of couplets has at least this many rows with both halves...
GUTTER_CROSS = 0.1  # ...and at most this share of its lines crossing the band between them
CELL_BLANK = 0.5  # split_at_cells: a gap between two cells is at least this many line heights, or holds a rule
CELL_INK = 0.3  # ...and each side of a cut has ink at least this many line heights across
COUPLET_SHARE = 0.5  # _gutter: ...and couplets make up at least this share of the page's lines
JOIN_GAP = 2.5  # verse_rows: pieces of a half-line at most this many line heights apart are one line


def part_overlaps(boxes: list[Box], gray: np.ndarray) -> list[Box]:
    """Two wide boxes side by side on one row (the halves of a couplet) that overlap a little are cut apart at the
    blank gap between them. The line finder sometimes stretches one half into the other, and the reader then reads
    the other half's last letters too ('اه' of 'راه'). Only the couplet shape counts: both boxes at least
    WIDE_HALF line heights wide and of about the same height, a gap of at least HALF_GAP line heights, and only ink
    that lies inside the other box is cut off. Small pieces, code and touching ink stay as found."""
    if len(boxes) < 2:
        return boxes
    ink = gray <= _otsu(gray)
    out = [list(b) for b in boxes]
    for i, a in enumerate(out):
        for b in out[i + 1 :]:
            left, right = (a, b) if a[0] <= b[0] else (b, a)
            hl, hr = left[3] - left[1], right[3] - right[1]
            h = min(hl, hr)
            if h <= 0 or h < 0.75 * max(hl, hr) or min(left[2] - left[0], right[2] - right[0]) < WIDE_HALF * h:
                continue
            y0, y1 = int(max(left[1], right[1])), int(min(left[3], right[3]))
            if y1 - y0 < 0.5 * h or left[2] <= right[0] or left[2] - right[0] > h:
                continue
            x0, x1 = int(max(left[0], right[0] - 3 * h)), int(min(right[2], left[2] + 3 * h))
            gap = _widest_blank(ink[y0:y1, x0:x1].any(axis=0))
            if gap is None or gap[1] - gap[0] < HALF_GAP * h:
                continue
            g0, g1 = x0 + gap[0], x0 + gap[1]
            if g0 > right[0] or g1 < left[2] - h:  # the gap is not where the two boxes meet
                continue
            left[2] = min(left[2], float(max(g0 + 1, right[0])))  # what left cedes lies inside right
            right[0] = max(right[0], float(min(g1 - 1, left[2])))  # and the other way round
    return [tuple(b) for b in out]  # type: ignore[misc]


def split_at_cells(boxes: list[Box], grids: Mapping[Box, Sequence[Cell]], gray: np.ndarray) -> list[Box]:
    """A found line that runs over two or more cells of a table is cut at the borders between them. The table model says
    where a border is about; the cut is made in the blank gap nearest to it, if that gap is wide (CELL_BLANK line
    heights) or holds an upright rule. Without such a gap the line stays whole, and no cut leaves a mere bracket or
    speck (CELL_INK) on its own."""
    out = list(boxes)
    for table, cells in grids.items():
        inside = [b for b in out if contains_center(table, b)]
        if len(cells) < 2 or not inside:
            continue
        x0, y0, x1, y1 = (max(0, int(v)) for v in table)
        ink = gray[y0:y1, x0:x1]
        if ink.size == 0:
            continue
        h = line_height(inside)
        dark = ink <= _otsu(ink)
        text, walls = without_rules(dark, h)
        for b in inside:
            cuts: list[tuple[float, float]] = []
            cy = (b[1] + b[3]) / 2
            top, bottom = int(max(b[1] - y0, 0)), int(b[3] - y0)
            start, end = int(max(b[0] - x0, 0)), int(b[2] - x0)
            inverted = dark[top:bottom, start:end].mean() > 0.5  # white letters on a dark cell
            cols = (~dark if inverted else text)[top:bottom].any(axis=0)
            row = sorted((c for c in cells if c.box[1] <= cy <= c.box[3]), key=lambda c: c.box[0])
            for left, right in zip(row, row[1:]):
                border = (left.box[2] + right.box[0]) / 2
                if not b[0] + 0.3 * h < border < b[2] - 0.3 * h:
                    continue
                lo, hi = int(max(b[0] - x0, border - x0 - h)), int(min(b[2] - x0, border - x0 + h))
                gap = _widest_blank(cols[lo:hi])
                if gap is None:
                    continue
                g0, g1 = lo + gap[0], lo + gap[1]
                ruled = walls[top:bottom, max(0, g0 - 1) : g1 + 1].any(axis=1).mean() > 0.6
                since = int(cuts[-1][1] - x0) if cuts else start
                if min(_extent(cols[since:g0]), _extent(cols[g1:end])) < CELL_INK * h:
                    continue
                if g1 - g0 >= CELL_BLANK * h or (ruled and g1 > g0):
                    cuts.append((float(g0 + x0), float(g1 + x0)))
            if cuts:
                k = out.index(b)
                starts, ends = [b[0], *(c[1] for c in cuts)], [*(c[0] for c in cuts), b[2]]
                out[k : k + 1] = [(s, b[1], e, b[3]) for s, e in zip(starts, ends)]
    return out


def verse_rows(boxes: list[Box], texts: list[str]) -> list[Box]:
    """On a page of couplets (a gutter, see _gutter, with rows that rhyme across it), the pieces of one half-line are
    joined into one box, and specks inside the gutter are dropped. Some editions space the words of a half-line so
    widely that the line finder boxes each word or two on its own; read apart, the pieces come out in the wrong
    order. A speck between the halves (a mark, a stray dot) was read as a line of its own ('،'). Pages without a
    gutter or rhyme (tables, prose columns) stay as found."""
    gutter = _gutter(boxes)
    if gutter is None or rules.is_verse(gutter[2], texts) is not True:
        return boxes
    g0, g1, _ = gutter
    h = line_height(boxes)

    def in_gutter(b: Box) -> bool:
        return g0 <= (b[0] + b[2]) / 2 <= g1 and b[2] - b[0] < 1.5 * h

    def side(b: Sequence[float]) -> str | None:  # the right or left half, None for a line across the whole gutter
        return "right" if b[0] >= g0 else "left" if b[2] <= g1 else None

    kept = [b for b in boxes if not in_gutter(b)]
    out: list[list[float]] = []
    for b in sorted(kept, key=lambda b: -b[2]):  # right to left
        for o in out:
            same_row = min(o[3], b[3]) - max(o[1], b[1]) >= 0.5 * min(o[3] - o[1], b[3] - b[1])
            same_side = side(b) is not None and side(b) == side(o)
            near = o[0] - b[2] <= JOIN_GAP * h
            alike = 0.6 <= (b[3] - b[1]) / max(1.0, o[3] - o[1]) <= 1.6
            if same_row and same_side and near and alike:
                o[0], o[1], o[3] = min(o[0], b[0]), min(o[1], b[1]), max(o[3], b[3])
                break
        else:
            out.append(list(b))
    joined = [tuple(b) for b in out]  # type: ignore[misc]
    if len(joined) == len(boxes):
        return boxes
    return sorted(joined, key=lambda b: (b[1], -b[2]))  # type: ignore[return-value]


def _gutter(boxes: list[Box]) -> tuple[float, float, list[tuple[int, int]]] | None:
    """(x0, x1, rows) of the blank band between the halves of couplets: at least GUTTER_ROWS rows with a wide box
    (WIDE_HALF line heights, not a table cell) ending right of it and another starting left of it (rows: their
    (right, left) ids), couplets making up COUPLET_SHARE of the lines, and hardly any box crossing the band.
    None when the page has no such band."""
    h = line_height(boxes)
    lines = [b for b in boxes if 0.6 * h <= b[3] - b[1] <= 1.8 * h and b[2] - b[0] >= h]
    if len(lines) < 2 * GUTTER_ROWS:
        return None
    lo, hi = min(b[0] for b in lines), max(b[2] for b in lines)
    span = hi - lo
    xs = np.arange(int(lo + 0.3 * span), int(lo + 0.7 * span))
    if not len(xs):
        return None
    cover = np.array([sum(b[0] <= x <= b[2] for b in lines) for x in xs])
    blank = cover <= GUTTER_CROSS * len(lines)
    run = _widest_blank(~blank)
    if run is None or run[1] - run[0] < 0.3 * h:
        return None
    g0, g1 = float(xs[run[0]]), float(xs[run[1] - 1])
    pairs = []
    for i, b in enumerate(boxes):
        if b not in lines or b[0] < g1:
            continue
        left = [  # a right half: the left half on its row
            k
            for k, c in enumerate(boxes)
            if c in lines and c[2] <= g0 and min(b[3], c[3]) - max(b[1], c[1]) >= 0.5 * min(b[3] - b[1], c[3] - c[1])
        ]
        if left:
            k = max(left, key=lambda k: boxes[k][2])
            if min(b[2] - b[0], boxes[k][2] - boxes[k][0]) >= WIDE_HALF * h:  # halves, not table cells
                pairs.append((i, k))
    if len(pairs) < GUTTER_ROWS or 2 * len(pairs) < COUPLET_SHARE * len(lines):
        return None
    return g0, g1, pairs


def _otsu(gray: np.ndarray) -> float:
    t, _ = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return float(t)


def _extent(cols: np.ndarray) -> int:
    """From the first True to the last, in pixels."""
    at = np.flatnonzero(cols)
    return int(at[-1] + 1 - at[0]) if len(at) else 0


def _widest_blank(cols: np.ndarray) -> tuple[int, int] | None:
    """(start, end) of the longest run of False in cols, None when there is none."""
    best, start = None, None
    for k, v in enumerate([*cols.tolist(), True]):
        if not v and start is None:
            start = k
        elif v and start is not None:
            if best is None or k - start > best[1] - best[0]:
                best = (start, k)
            start = None
    return best
