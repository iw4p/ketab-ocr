"""Page images from a PDF (any pages) or from image files."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

import pypdfium2 as pdfium
import pypdfium2.raw as pdfium_c
from PIL import Image

from .page import Source

DPI = 200
MAX_SIDE = 2200  # pixels: enough for small print, keeps big pages fast
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}


@dataclass
class PageImage:
    name: str
    image: Image.Image
    source: Source | None


def iter_pages(path: str | Path, pages: Sequence[int] | None = None) -> Iterator[PageImage]:
    """``pages``: 1-based page numbers of a PDF to convert (all when None)."""
    path = Path(path)
    if path.suffix.lower() == ".pdf":
        yield from _pdf_pages(path, pages)
    elif path.suffix.lower() in IMAGE_SUFFIXES:
        yield PageImage(path.stem, Image.open(path).convert("L"), None)
    else:
        raise ValueError(f"not a PDF or an image: {path}")


def _pdf_pages(path: Path, pages: Sequence[int] | None) -> Iterator[PageImage]:
    pdf = pdfium.PdfDocument(path)
    try:
        numbers = pages or range(1, len(pdf) + 1)
        for number in numbers:
            if not 1 <= number <= len(pdf):
                raise ValueError(f"{path.name} has {len(pdf)} pages, no page {number}")
            page = pdf[number - 1]
            width, height = page.get_size()
            scale = min(DPI / 72, MAX_SIDE / max(width, height))
            scan = _is_scan(page, width * height)
            # a scan's text layer, if it has one, is someone's old OCR: it does not count as text
            has_text = not scan and page.get_textpage().count_chars() > 20
            image = page.render(scale=scale).to_pil().convert("L")
            yield PageImage(
                f"{path.stem[:30]}_p{number:04d}", image, Source(str(path), number - 1, scale, has_text, scan)
            )
    finally:
        pdf.close()


def _is_scan(page: pdfium.PdfPage, page_area: float) -> bool:
    """A scanned page is one image covering (nearly) all of it."""
    for obj in page.get_objects(filter=[pdfium_c.FPDF_PAGEOBJ_IMAGE], max_depth=3):
        x0, y0, x1, y1 = obj.get_bounds()
        if (x1 - x0) * (y1 - y0) >= 0.8 * page_area:
            return True
    return False


def parse_page_range(spec: str) -> list[int]:
    """'1-5,8,10-12' -> [1, 2, 3, 4, 5, 8, 10, 11, 12]"""
    out: list[int] = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        first, _, last = part.partition("-")
        a, b = int(first), int(last or first)
        if a < 1 or b < a:
            raise ValueError(f"bad page range: {part}")
        out.extend(range(a, b + 1))
    return out
