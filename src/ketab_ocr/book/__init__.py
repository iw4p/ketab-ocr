"""Whole pages and books: PDF or page images -> EPUB, HTML and searchable PDF.

>>> from ketab_ocr.book import convert
>>> convert("book.pdf", "out/")          # out/book.epub, out/book.html, out/searchable.pdf
"""

from .convert import Result, build_outputs, convert, load_models, load_pages
from .page import Asset, Line, Page
from .roles import Role

__all__ = ["Asset", "Line", "Page", "Result", "Role", "build_outputs", "convert", "load_models", "load_pages"]
