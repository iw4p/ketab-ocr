"""Line recognizer: image of one printed text line in, Persian text out."""

from __future__ import annotations

import json
import os
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import TypeAlias

import cv2
import numpy as np
from PIL import Image

from ._onnx import session
from .bidi import logical_from_visual

HUB_REPO = "iw4p/ketab-ocr"
DEFAULT_VERSION = "v7"
LINE_HEIGHT = 48  # used when a model does not say which line height it reads
MAX_WIDTH = 1600  # longer lines are squeezed to this width
BATCH_PIXELS = 64 * 1024
PAD_RIGHT = 16  # blank columns after each line, as the model saw in training

ImageLike: TypeAlias = str | Path | Image.Image | np.ndarray


@dataclass(frozen=True)
class Recognition:
    text: str  # logical (reading) order
    visual: str  # left-to-right as printed
    confidence: float  # mean over the letters of the model's probability for each letter (0 when nothing was read)


class KetabOCR:
    """Persian OCR for printed text lines.

    >>> ocr = KetabOCR.from_hub()          # downloads the default model once, then uses the cache
    >>> ocr.read("line.png")
    """

    def __init__(self, model_path: str | Path, threads: int | None = None):
        self.session = session(model_path, threads)
        meta = self.session.get_modelmeta().custom_metadata_map
        self.alphabet = json.loads(meta["alphabet"])
        self.version = meta.get("version", "unknown")
        self.line_height = int(meta.get("line_height", LINE_HEIGHT))

    @classmethod
    def from_hub(cls, version: str = DEFAULT_VERSION, repo_id: str = HUB_REPO, **kwargs) -> KetabOCR:
        """Load a model version (e.g. "v7", "v3") from the Hugging Face Hub."""
        from huggingface_hub import hf_hub_download

        return cls(hf_hub_download(repo_id, f"models/{version}.onnx"), **kwargs)

    def read(self, image: ImageLike, crop: bool = True) -> str:
        """Read one text line. `image` is a path, a PIL image or a numpy array."""
        return self.read_many([image], crop=crop)[0]

    def read_many(self, images: Iterable[ImageLike], crop: bool = True) -> list[str]:
        """Read many text lines; lines of similar width are batched together."""
        return [r.text for r in self.recognize(images, crop=crop)]

    def recognize(self, images: Iterable[ImageLike], crop: bool = True) -> list[Recognition]:
        """Like `read_many`, with the left-to-right string and a confidence for each line."""
        inputs = [preprocess(image, crop, self.line_height) for image in images]
        results: list[Recognition] = [Recognition("", "", 0.0)] * len(inputs)
        for batch in _batches(inputs):
            width = _round_up(max(inputs[i].shape[1] for i in batch) + PAD_RIGHT, 4)
            x = np.zeros((len(batch), 1, self.line_height, width), np.float32)
            for row, i in enumerate(batch):
                x[row, 0, :, : inputs[i].shape[1]] = inputs[i]
            widths = np.array([inputs[i].shape[1] for i in batch], np.int64)
            logprobs, lengths = self.session.run(None, {"image": x, "widths": widths})
            for row, i in enumerate(batch):
                visual, confidences = self._decode(logprobs[row, : lengths[row]])
                visual = visual.strip()
                confidence = float(np.mean(confidences)) if confidences else 0.0
                results[i] = Recognition(logical_from_visual(visual).strip(), visual, confidence)
        return results

    def _decode(self, logprobs: np.ndarray) -> tuple[str, list[float]]:
        """Greedy CTC decoding (class 0 is the blank) -> left-to-right string and each letter's peak probability."""
        best = logprobs.argmax(-1)
        probs = np.exp(logprobs.max(-1))
        chars: list[str] = []
        confidences: list[float] = []
        previous = 0
        for k, p in zip(best, probs):
            if k != 0 and k != previous:
                chars.append(self.alphabet[k - 1])
                confidences.append(float(p))
            elif k != 0:
                confidences[-1] = max(confidences[-1], float(p))
            previous = k
        return "".join(chars), confidences


def preprocess(image: ImageLike, crop: bool = True, line_height: int = LINE_HEIGHT) -> np.ndarray:
    """Grayscale, cut oversized margins, scale to `line_height`; ink is 1, paper is 0."""
    gray = to_gray(image)
    if crop:
        gray = trim_margins(gray)
    h, w = gray.shape
    new_width = max(8, min(MAX_WIDTH, round(w * line_height / h)))
    resized = cv2.resize(gray, (new_width, line_height), interpolation=cv2.INTER_AREA)
    return 1.0 - resized.astype(np.float32) / 255.0


def to_gray(image: ImageLike) -> np.ndarray:
    if isinstance(image, (str, os.PathLike)):
        image = Image.open(image)
    if isinstance(image, np.ndarray):
        if image.ndim == 2:
            return image.astype(np.uint8)
        image = Image.fromarray(image[..., :3].astype(np.uint8))
    return np.asarray(image.convert("L"))


def trim_margins(gray: np.ndarray, vertical: float = 0.6, horizontal: float = 1.5) -> np.ndarray:
    """Cut blank margins larger than `vertical` / `horizontal` times the text height.

    The model was trained on lines cropped close to the text; very wide margins hurt it,
    normal ones do not, so normal margins are left as they are.
    """
    lo, hi = int(gray.min()), int(gray.max())
    if hi - lo < 40:  # blank or no contrast
        return gray
    ink = gray < (lo + hi) / 2
    rows, cols = np.flatnonzero(ink.any(axis=1)), np.flatnonzero(ink.any(axis=0))
    top, bottom, left, right = rows[0], rows[-1] + 1, cols[0], cols[-1] + 1
    text_height = bottom - top
    pad_v = max(2, int(round(vertical * text_height)))
    pad_h = max(2, int(round(horizontal * text_height)))
    return gray[max(0, top - pad_v) : bottom + pad_v, max(0, left - pad_h) : right + pad_h]


def _batches(inputs: list[np.ndarray]) -> Iterable[list[int]]:
    """Indices grouped by similar width, each group at most BATCH_PIXELS wide in total."""
    order = sorted(range(len(inputs)), key=lambda i: inputs[i].shape[1])
    start = 0
    while start < len(order):
        end = start + 1
        while end < len(order) and (end - start + 1) * inputs[order[end]].shape[1] <= BATCH_PIXELS:
            end += 1
        yield order[start:end]
        start = end


def _round_up(n: int, multiple: int) -> int:
    return -(-n // multiple) * multiple
