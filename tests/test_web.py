import pytest

from ketab_ocr.web import _validate_upload_names


def test_upload_names_are_safe_and_keep_persian_stems():
    assert _validate_upload_names([r"C:\Users\me\کتاب نایاب.PDF"]) == [
        "upload_001_کتاب_نایاب.pdf",
    ]
    assert _validate_upload_names(["page 1.png"]) == [
        "upload_001_page_1.png",
    ]


def test_uploads_reject_mixed_pdf_and_page_images():
    with pytest.raises(ValueError, match="جدا"):
        _validate_upload_names(["book.pdf", "page.png"])


def test_uploads_reject_unsupported_files():
    with pytest.raises(ValueError, match="پشتیبانی"):
        _validate_upload_names(["book.docx"])
