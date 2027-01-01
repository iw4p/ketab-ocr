"""Find every line on a page and read it (Ketab OCR, and the English reader for English lines)."""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np
from PIL import Image

from ...ocr import KetabOCR
from ...raised import Span, carry
from ..geometry import Box
from ..models.couplets import CoupletModel
from ..models.english import EnglishReader, looks_english
from ..models.layout_detector import LayoutDetector, Region
from ..models.tables import Cell, TableModel
from ..models.text_lines import TextLineDetector
from .boxes import part_overlaps, split_at_cells, verse_rows
from .region import UNSURE, UNSURE_ALONE, is_form, is_region, look_again, region_lines, zero_fields

TABLE_SCORE = 0.5  # surer than this, the layout model's table is one (as for the assets)


@dataclass
class Models:
    reader: KetabOCR
    lines: TextLineDetector
    layout: LayoutDetector
    couplets: CoupletModel
    english: EnglishReader | None = None
    tables: TableModel | None = None


@dataclass
class Detections:
    """What the models see on a page, before any layout decision."""

    boxes: list[Box]
    texts: list[str]  # logical order
    visuals: list[str]  # visual order, as the reader saw the line
    english: set[int]  # lines read by the English reader
    regions: list[Region]
    raised: list[tuple[Span, ...]] = field(default_factory=list)  # raised numbers of each text (empty: none anywhere)
    spelling: bool = False  # the texts are by printed shape: give each passage its spelling
    grids: dict[Box, list[Cell]] = field(default_factory=dict)  # the table model's cells, by table box
    region: bool = False  # a small part of a page (see region.py), not a page


def detect(models: Models, gray: Image.Image) -> Detections:
    pixels = np.asarray(gray)
    boxes = part_overlaps(models.lines.detect(pixels), pixels)
    regions = models.layout.detect(gray.convert("RGB"))
    region = is_region(pixels.shape, boxes)
    if region:
        boxes = look_again(models.lines.find, pixels, boxes)
    tables = [r.box for r in regions if r.label == "table" and r.score >= TABLE_SCORE]
    grids = _grids(models, pixels, tables)
    boxes = split_at_cells(boxes, grids, pixels)
    if region:
        boxes, reads = _region(models, pixels, boxes, tables)
    else:
        reads = _read(models, pixels, boxes)
        if is_form(pixels.shape, boxes, reads.texts):
            region = True
            boxes, reads = _region(models, pixels, boxes, tables)
    joined = verse_rows(boxes, reads.texts)
    if joined != boxes:  # a page of couplets with half-lines in pieces: read the joined lines
        boxes = joined
        reads = _read(models, pixels, boxes)
    return Detections(
        boxes,
        reads.texts,
        reads.visuals,
        reads.english,
        regions,
        reads.raised,
        models.reader.spelling,
        grids,
        region and bool(boxes),
    )


def _region(models: Models, gray: np.ndarray, boxes: list[Box], tables: list[Box]) -> tuple[list[Box], _Reads]:
    """The lines of a region, with what the line finder left out. Ink it left out is text only when the reader is sure
    (an icon, a tick box, a stamp is not)."""
    found, added = region_lines(gray, boxes, tables)
    reads = _read(models, gray, found)
    least = UNSURE if boxes else UNSURE_ALONE
    keep = [i for i in range(len(found)) if i not in added or (reads.texts[i] and reads.sure[i] >= least)]
    found, reads = [found[i] for i in keep], reads.pick(keep)
    zeros = zero_fields(gray, found, reads.texts)
    replaced = {k for _, k in zeros}
    keep = [i for i in range(len(found)) if i not in replaced]
    found, reads = [found[i] for i in keep], reads.pick(keep)
    for b, _ in zeros:
        found.append(b)
        reads.add("۰")
    return found, reads


def _grids(models: Models, gray: np.ndarray, tables: list[Box]) -> dict[Box, list[Cell]]:
    if models.tables is None:
        return {}
    whole = [tuple(int(v) for v in b) for b in tables]  # as the assets have them
    return {b: models.tables.cells(gray, b) for b in whole}  # type: ignore[misc]


def line_crop(gray: np.ndarray, b: Box) -> np.ndarray:
    """The line with a margin: 0.3 line heights left and right, 0.1 above and below. Where the image ends first
    (a line touching the edge of a cut-out image), the margin is filled with paper, as the reader saw in training."""
    height, width = gray.shape
    h = max(4.0, b[3] - b[1])
    want = (round(b[0] - 0.3 * h), round(b[1] - 0.1 * h), round(b[2] + 0.3 * h), round(b[3] + 0.1 * h))
    x0, y0, x1, y1 = max(0, want[0]), max(0, want[1]), min(width, want[2]), min(height, want[3])
    crop = gray[y0:y1, x0:x1]
    pad = (y0 - want[1], want[3] - y1, x0 - want[0], want[2] - x1)  # top, bottom, left, right
    if crop.size and any(p > 0 for p in pad):
        paper = int(np.percentile(crop, 90))
        crop = cv2.copyMakeBorder(crop, *(max(0, p) for p in pad), cv2.BORDER_CONSTANT, value=paper)
    return crop


@dataclass
class _Reads:
    """What the readers made of a list of line boxes."""

    texts: list[str]
    visuals: list[str]
    english: set[int]
    raised: list[tuple[Span, ...]]
    sure: list[float]  # the reader's confidence

    def add(self, text: str) -> None:
        self.texts.append(text)
        self.visuals.append(text)
        self.raised.append(())
        self.sure.append(1.0)

    def pick(self, ids: list[int]) -> _Reads:
        return _Reads(
            [self.texts[i] for i in ids],
            [self.visuals[i] for i in ids],
            {k for k, i in enumerate(ids) if i in self.english},
            [self.raised[i] for i in ids],
            [self.sure[i] for i in ids],
        )


def _read(models: Models, gray: np.ndarray, boxes: list[Box]) -> _Reads:
    crops = [line_crop(gray, b) for b in boxes]
    reads = models.reader.recognize(crops, split=False, spelling=False) if crops else []  # one line per crop
    texts = [r.text for r in reads]
    visuals = [r.visual for r in reads]
    raised = [r.raised for r in reads]
    sure = [r.confidence for r in reads]
    english: set[int] = set()
    if models.english is not None:
        for i, r in enumerate(reads):
            if looks_english(r.visual):
                text, confidence = models.english.read(crops[i])
                if text and confidence > r.confidence:
                    raised[i] = carry(texts[i], raised[i], text)
                    texts[i] = visuals[i] = text
                    sure[i] = confidence
                    english.add(i)
    return _Reads(texts, visuals, english, raised, sure)
