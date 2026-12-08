"""Table text -> rows of cells (right to left)."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def table_cells(boxes: Sequence[Sequence[float]], texts: Sequence[str]) -> list[list[str]]:
    """Lines inside a table -> rows (by height) x columns (by empty vertical bands) -> [[cell text]], right to left.

    A line joins the current row when it sits within 0.7 line heights of the row and its column is still empty there;
    two lines in one column and row (a wrapped cell) open a new row.
    """
    if not boxes:
        return []
    hm = float(np.median([b[3] - b[1] for b in boxes]))
    edges = _column_edges(boxes, hm)
    n_cols = len(edges) - 1
    rows: list[dict] = []
    for i in sorted(range(len(boxes)), key=lambda i: (boxes[i][1] + boxes[i][3]) / 2):
        cy = (boxes[i][1] + boxes[i][3]) / 2
        col = _column(boxes[i], edges)
        if rows and cy - rows[-1]["cy"] < 0.7 * hm and all(_column(boxes[j], edges) != col for j in rows[-1]["ids"]):
            rows[-1]["ids"].append(i)
        else:
            rows.append({"cy": cy, "ids": [i]})
    out = []
    for row in rows:
        cells = [""] * n_cols
        for i in sorted(row["ids"], key=lambda i: boxes[i][1]):
            c = _column(boxes[i], edges)
            cells[c] = f"{cells[c]} {texts[i]}".strip()
        out.append(cells[::-1])
    return out


def _column_edges(boxes, hm: float) -> list[float]:
    """Column borders: the middles of empty vertical bands wider than 0.6 line heights."""
    x0 = min(b[0] for b in boxes)
    x1 = max(b[2] for b in boxes)
    cover = np.zeros(int(x1 - x0) + 2, int)
    for b in boxes:
        cover[int(b[0] - x0) : int(b[2] - x0) + 1] += 1
    cuts, run = [], 0
    for x, c in enumerate(cover):
        if c == 0:
            run += 1
            continue
        if run > 0.6 * hm:
            cuts.append(x0 + x - run / 2)
        run = 0
    return [x0 - 1, *cuts, x1 + 1]


def _column(box, edges: list[float]) -> int:
    cx = (box[0] + box[2]) / 2
    k = next((k for k in range(len(edges) - 1) if edges[k] <= cx <= edges[k + 1]), 0)
    return max(0, min(len(edges) - 2, k))
