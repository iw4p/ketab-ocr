"""Small images cut out of a page or a screen: one line, a few lines, a row of buttons, a form (a region, not a page).

The line finder is trained on whole pages. On a region it can return nothing, find a line in pieces, or miss a lone
number in a field. Here the ink itself is the second opinion: pieces of one printed line are joined, and ink the finder
left out becomes a line of its own (kept only when the reader is sure of it, see detect.py). Pages are never touched.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence

import cv2
import numpy as np

from ...ocr import normalize_contrast, text_bands, text_ink
from ..geometry import Box, contains_center, line_height
from ..layout.rules import value_rows

REGION_LINES = 14  # an image at most this many line heights tall is a region...
STRIP_LINES = 32  # ...and so is a strip up to this tall...
STRIP_WIDTH = 12  # ...and at most this many line heights wide (a bill, a newspaper column; book pages are wider)
FORM_SHARE = 0.5  # a form: at least this share of its lines are labels with their numbers...
FORM_WIDTH = 16  # ...and it is at most this many line heights wide (a contents page is wider)
TYPE = 32  # pixels: the letter height at which a region is shown to the line finder...
PAPER = 32  # ...with this many pixels of blank paper around it (it was trained on pages, which have margins)
MAX_ZOOM = 4.0  # enlarged at most this much
BOX_TO_TYPE = 1.5  # the finder's boxes are about this many times as tall as the letters
MAX_BANDS = 6  # where the finder saw nothing, at most this many rows of ink are read as lines
JOIN_GAP = 1.0  # pieces of one row at most this many line heights apart are one line
CELL_GAP = 0.3  # the same inside a table, where the next piece is usually the next cell
SHORT_GAP = 0.3  # the same for a piece much lower than the other (a short word)
ALIKE = 0.6  # pieces: the lower one is at least this share of the taller one's height
WALL_RUNS_ON = 1.3  # an upright rule that cuts a box is at least this many times as tall
FAINT = 0.35  # zero_fields: ink is at least this share of the way from paper to black
ZERO_MOST = 0.4  # ...a zero is at most this many line heights across...
ZERO_READ = 0.3  # ...or this many where the reader read a digit
SMALL_MARK = 0.6  # a box lower than this share of its row (a lone zero, a dash) is read with the row's height
UNSURE = 0.5  # a line of left-out ink is kept from this reader confidence up...
UNSURE_ALONE = 0.6  # ...and from this one when the finder found nothing at all
NUMBER = re.compile(r"^[\d\s,.٫٬،/:٪%()\-–]*\d[\d\s,.٫٬،/:٪%()\-–]*$")


def is_region(size: tuple[int, int], boxes: Sequence[Box]) -> bool:
    """``size``: (height, width) of the image. An image without any found line may be a region: see region_lines."""
    height, width = size
    if not boxes:
        return True
    h = line_height(boxes)
    return height <= REGION_LINES * h or (height <= STRIP_LINES * h and width <= STRIP_WIDTH * h)


def is_form(size: tuple[int, int], boxes: list[Box], texts: list[str]) -> bool:
    """A bill or form a little too wide for is_region: most of its rows are a label with a number beside it."""
    h = line_height(boxes)
    if not boxes or size[0] > STRIP_LINES * h or size[1] > FORM_WIDTH * h:
        return False
    return 2 * len(value_rows(range(len(boxes)), boxes, texts, h)) >= FORM_SHARE * len(boxes)


def look_again(find: Callable[[np.ndarray], list[Box]], gray: np.ndarray, boxes: list[Box]) -> list[Box]:
    """The line finder's second look at a region, now made to look like part of a page: letters of a page's size, blank
    paper around them. The first look (``boxes``) tells how tall the letters are; without it the rows of ink do."""
    height, width = gray.shape
    if boxes:
        letters = line_height(boxes) / BOX_TO_TYPE
    else:
        bands = [b - a for a, b in text_bands(region_ink(gray))]
        if not bands:
            return boxes
        letters = float(np.median(bands))
    scale = min(MAX_ZOOM, TYPE / max(1.0, letters))
    size = (max(8, round(width * scale)), max(8, round(height * scale)))
    image = cv2.resize(gray, size, interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
    paper = int(np.median(np.concatenate([image[0], image[-1], image[:, 0], image[:, -1]])))
    image = cv2.copyMakeBorder(image, PAPER, PAPER, PAPER, PAPER, cv2.BORDER_CONSTANT, value=paper)
    sx, sy = width / size[0], height / size[1]
    out = []
    for b in find(image):
        x0, y0 = max(0.0, (b[0] - PAPER) * sx), max(0.0, (b[1] - PAPER) * sy)
        x1, y1 = min(float(width), (b[2] - PAPER) * sx), min(float(height), (b[3] - PAPER) * sy)
        if x1 - x0 >= 2 and y1 - y0 >= 2:
            out.append((x0, y0, x1, y1))
    return out or boxes


def region_lines(gray: np.ndarray, boxes: list[Box], tables: Sequence[Box] = ()) -> tuple[list[Box], set[int]]:
    """(lines, indices of the lines made of ink the finder left out). ``tables``: table boxes of the layout model."""
    if not boxes:
        extra = _bands(region_ink(gray))
        return extra, set(range(len(extra)))
    ink, walls = _ink_and_walls(gray, line_height(boxes))
    boxes = _split_at_walls(boxes, ink, walls)
    kept = join_pieces(boxes, ink, walls, tables)
    extra = left_out(ink, kept)
    lines = _row_height([*kept, *extra])
    return lines, set(range(len(kept), len(lines)))


def region_ink(gray: np.ndarray, h: float | None = None) -> np.ndarray:
    """The text ink of a small image: no ruling lines, frames or fields' borders. ``h``: line height, if known."""
    return _ink_and_walls(gray, h)[0]


def _ink_and_walls(gray: np.ndarray, h: float | None = None) -> tuple[np.ndarray, np.ndarray]:
    g = normalize_contrast(gray)
    if min(g.shape) < 4 or int(g.max()) - int(g.min()) < 25:
        return np.zeros(g.shape, bool), np.zeros(g.shape, bool)
    ink, _ = text_ink(g)
    return without_rules(ink, h or min(g.shape[0], 60))


def without_rules(ink: np.ndarray, h: float) -> tuple[np.ndarray, np.ndarray]:
    """(ink without straight thin lines, the upright ones): across, at least 4 line heights long; down, at least 1.3 (an
    alef is shorter)."""
    m = ink.astype(np.uint8)
    out = ink.copy()
    walls = np.zeros_like(ink)
    thin = max(1, round(0.2 * h))
    for kernel, across in (((1, max(12, round(4 * h))), True), ((max(8, round(1.3 * h)), 1), False)):
        lines = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones(kernel, np.uint8))
        n, labels, stats, _ = cv2.connectedComponentsWithStats(lines, connectivity=8)
        for k in range(1, n):
            if stats[k, cv2.CC_STAT_HEIGHT if across else cv2.CC_STAT_WIDTH] <= thin:
                out[labels == k] = False
                if not across:
                    walls[labels == k] = True
    return out, walls


def _bands(ink: np.ndarray) -> list[Box]:
    """Rows of ink as lines, for an image the finder found nothing in. None when there are many (a page of dirt, a
    drawing) or the rows are only a few pixels tall."""
    bands = [(a, b) for a, b in text_bands(ink) if b - a >= 5]
    out: list[Box] = []
    if len(bands) <= MAX_BANDS:
        for top, bottom in bands:
            cols = np.flatnonzero(ink[top:bottom].any(axis=0))
            if len(cols) and cols[-1] + 1 - cols[0] >= 5:
                out.append((float(cols[0]), float(top), float(cols[-1] + 1), float(bottom)))
    return out


def join_pieces(boxes: list[Box], ink: np.ndarray, walls: np.ndarray, tables: Sequence[Box] = ()) -> list[Box]:
    """Pieces of one printed line, side by side on one row and close together, as one box. Not across an upright rule,
    and not when the joined box would take in a third line."""
    out = [list(b) for b in boxes]
    bands = text_bands(ink)
    h = line_height(boxes)

    def band(b: Sequence[float]) -> int | None:
        """The row of ink the box stands in, when that row is one line tall."""
        cy = (b[1] + b[3]) / 2
        k = next((k for k, (top, bottom) in enumerate(bands) if top <= cy <= bottom), None)
        return k if k is not None and bands[k][1] - bands[k][0] <= 1.3 * max(h, b[3] - b[1]) else None

    def one_line(a: Sequence[float], b: Sequence[float]) -> bool:
        low, tall = sorted((a[3] - a[1], b[3] - b[1]))
        if low <= 0:
            return False
        if min(a[3], b[3]) - max(a[1], b[1]) < 0.6 * low:
            return False
        near = JOIN_GAP
        if any(contains_center(t, a) and contains_center(t, b) for t in tables):
            near = CELL_GAP
        if low < ALIKE * tall:  # a short word of a big headline, or small print beside it
            if band(a) is None or band(a) != band(b):
                return False
            near = min(near, SHORT_GAP)
        x0, x1 = min(a[2], b[2]), max(a[0], b[0])
        if x1 - x0 > near * tall:
            return False
        if x1 > x0:
            y0, y1 = int(max(a[1], b[1])), int(min(a[3], b[3]))
            if walls[y0:y1, int(x0) : int(np.ceil(x1))].any(axis=1).mean() > 0.6:
                return False
        both = (min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3]))
        return not any(c is not a and c is not b and contains_center(both, c) for c in out)

    again = True
    while again:
        again = False
        for i, a in enumerate(out):
            for k in range(i + 1, len(out)):
                b = out[k]
                if one_line(a, b):
                    out[i] = [min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])]
                    del out[k]
                    again = True
                    break
            if again:
                break
    return [tuple(b) for b in out]  # type: ignore[misc]


def _split_at_walls(boxes: list[Box], ink: np.ndarray, walls: np.ndarray) -> list[Box]:
    """A box that runs across an upright rule with text on both sides (two cells, two buttons) is cut there."""
    out: list[Box] = []
    for b in boxes:
        x0, x1 = int(b[0]), int(np.ceil(b[2]))
        y0, y1 = int(max(0, b[1])), int(np.ceil(b[3]))
        more = round(0.4 * (y1 - y0))  # a rule of a table goes on in the next row; the side of a tick box does not
        cols = walls[max(0, y0 - more) : y1 + more, x0:x1].sum(axis=0) >= WALL_RUNS_ON * (y1 - y0)
        text = ink[y0:y1, x0:x1].any(axis=0)
        cuts = [x0]
        k = 0
        while k < len(cols):
            if cols[k] and text[cuts[-1] - x0 : k].any() and text[k:].any():
                cuts.append(x0 + k)
            k += 1
        ends = [*cuts[1:], x1]
        parts = []
        for s, e in zip(cuts, ends):
            at = np.flatnonzero(text[s - x0 : e - x0])
            if len(at):
                parts.append((float(s + at[0]), b[1], float(s + at[-1] + 1), b[3]))
        out += parts if len(parts) > 1 else [b]
    return out


def left_out(ink: np.ndarray, boxes: list[Box]) -> list[Box]:
    """Ink outside every box, as lines: on the row of a found line any mark counts (a lone digit, a zero in a field);
    elsewhere it must be nearly as tall as a line. Tick boxes and frames do not count."""
    free = ink.copy()
    h = line_height(boxes)
    for b in boxes:
        m = 0.15 * (b[3] - b[1])
        rows = slice(int(max(0, b[1] - m)), int(np.ceil(b[3] + m)))
        free[rows, int(max(0, b[0] - 2 * m)) : int(np.ceil(b[2] + 2 * m))] = False
    k = max(1, round(0.5 * h))
    grown = cv2.dilate(free.astype(np.uint8), np.ones((max(1, k // 3), 2 * k + 1), np.uint8))
    n, labels = cv2.connectedComponents(grown, connectivity=8)
    found: list[Box] = []
    for c in range(1, n):
        part = (labels == c) & free
        ys, xs = np.nonzero(part)
        if not len(ys):
            continue
        x0, y0, x1, y1 = float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)
        if max(x1 - x0, y1 - y0) < 0.15 * h or y1 - y0 > 2.5 * h:
            continue  # a speck; a picture
        if _hollow_box(part[int(y0) : int(y1), int(x0) : int(x1)]):
            continue
        cy = (y0 + y1) / 2
        if y1 - y0 >= 0.5 * h or any(b[1] <= cy <= b[3] for b in boxes):
            found.append((x0, y0, x1, y1))
    return found


def _hollow_box(m: np.ndarray) -> bool:
    """A square frame: ink along all four sides, little inside."""
    height, width = m.shape
    if min(height, width) < 5 or not 0.6 <= width / height <= 1.7:
        return False
    e = max(1, round(0.15 * min(height, width)))
    sides = (m[:e].any(axis=0), m[-e:].any(axis=0), m[:, :e].any(axis=1), m[:, -e:].any(axis=1))
    return min(s.mean() for s in sides) >= 0.75 and m[2 * e : -2 * e, 2 * e : -2 * e].mean() < 0.35


def _row_height(boxes: list[Box]) -> list[Box]:
    """A box much lower than the line beside it (a zero is a dot, a dash is a stroke) takes that line's top and bottom:
    cut out by itself, the reader sees a blot."""
    out = []
    usual = line_height(boxes)
    for b in boxes:
        h = b[3] - b[1]
        cy = (b[1] + b[3]) / 2
        row = [a for a in boxes if a[1] < cy < a[3] and h < SMALL_MARK * (a[3] - a[1]) <= SMALL_MARK * 1.4 * usual]
        if row and b[2] - b[0] <= min(0.8 * usual, 2 * h):
            a = min(row, key=lambda a: max(a[0] - b[2], b[0] - a[2]))
            b = (b[0], min(b[1], a[1]), b[2], max(b[3], a[3]))
        out.append(b)
    return out


def zero_fields(gray: np.ndarray, boxes: list[Box], texts: list[str]) -> list[tuple[Box, int | None]]:
    """Fields of a form that hold only a zero. The Persian zero is a dot: too small for the line finder and left_out,
    and alone in a field nothing tells the reader what it is ('*', '.', '۵'). It is known by its place: on the row of a
    label with nothing else beside it, in the column where other labels have their numbers, one compact mark halfway up.
    -> [(box, index of the found box it replaces, or None)]"""

    def mark(i: int) -> bool:
        return len(texts[i].strip()) <= 1 and boxes[i][2] - boxes[i][0] <= h

    h = line_height(boxes) if boxes else 0.0
    numbers = [b for i, b in enumerate(boxes) if NUMBER.match(texts[i] or "") and not mark(i)]
    dark, paper = np.percentile(gray, (0.3, 75))
    if len(numbers) < 2 or paper - dark < 25:
        return []
    ink = gray < paper - FAINT * (paper - dark)  # so small a dot is grey, not black
    x0, x1 = int(max(0, min(b[0] for b in numbers) - 0.3 * h)), int(max(b[2] for b in numbers) + 0.3 * h)
    out: list[tuple[Box, int | None]] = []
    for i, b in enumerate(boxes):
        cy = (b[1] + b[3]) / 2
        row = [k for k, a in enumerate(boxes) if k != i and a[1] < cy < a[3]]
        if b[0] < x1 or b in numbers or len(row) > 1 or not all(mark(k) and boxes[k][0] < x1 for k in row):
            continue
        top, bottom = int(max(0, b[1])), int(np.ceil(b[3]))
        n, _, stats, centers = cv2.connectedComponentsWithStats(ink[top:bottom, x0:x1].astype(np.uint8), connectivity=8)
        if n != 2:  # nothing, or dust
            continue
        x, _, w, tall, _ = stats[1]
        small, big = sorted((w, tall))
        most = ZERO_READ if row and texts[row[0]].strip().isalnum() else ZERO_MOST  # what the reader took for a digit
        if small >= max(2, 0.5 * big) and big <= most * h and 0.2 <= centers[1][1] / (bottom - top) <= 0.8:
            out.append(((float(x0 + x), b[1], float(x0 + x + w), b[3]), row[0] if row else None))
    return out
