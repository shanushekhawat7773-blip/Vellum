"""PyMuPDF PDF validation, text extraction, scanned/broken detection, and page rendering."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pymupdf  # PyMuPDF

PDF_MAGIC_BYTES = b"%PDF-"
MIN_AVG_CHARS_FOR_TEXT_PDF = 30


class PDFValidationError(ValueError):
    """Raised when an uploaded file fails PDF validation or cannot be parsed."""

    def __init__(self, message: str, code: str = "PDF_INVALID") -> None:
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class ExtractedPage:
    """Text extracted from a single 1-indexed PDF page."""

    page_number: int
    text: str
    char_count: int
    is_low_text: bool


@dataclass(frozen=True)
class ParsedPDF:
    """Structured result of parsing an entire PDF document."""

    page_count: int
    pages: list[ExtractedPage]
    total_chars: int
    avg_chars_per_page: float
    is_likely_scanned: bool


def validate_pdf_bytes(data: bytes, filename: str, max_upload_mb: int) -> None:
    """Validate file extension, size limit, and `%PDF-` magic header."""
    if not filename.lower().endswith(".pdf"):
        raise PDFValidationError("Only PDF files (.pdf) are supported.", code="INVALID_FILE_TYPE")
    if not data:
        raise PDFValidationError("The uploaded file is empty.", code="EMPTY_FILE")

    max_bytes = max_upload_mb * 1024 * 1024
    if len(data) > max_bytes:
        raise PDFValidationError(
            f"File exceeds the {max_upload_mb} MB upload limit.",
            code="FILE_TOO_LARGE",
        )

    if not data[:1024].lstrip().startswith(PDF_MAGIC_BYTES):
        raise PDFValidationError(
            "File content is not a valid PDF document.",
            code="INVALID_PDF_HEADER",
        )


def _normalize_page_text(raw: str) -> str:
    """Normalize line endings and strip null bytes while preserving character offsets."""
    cleaned = raw.replace("\r\n", "\n").replace("\r", "\n").replace("\x00", "")
    return cleaned.strip()


def parse_pdf(path: Path, max_pages: int) -> ParsedPDF:
    """Extract text from every page of a PDF, detecting encrypted, broken, or scanned files."""
    try:
        raw_bytes = path.read_bytes()
        doc = pymupdf.open(stream=raw_bytes, filetype="pdf")
    except (pymupdf.FileDataError, RuntimeError, ValueError, OSError) as exc:
        raise PDFValidationError(
            "This PDF appears corrupted or unreadable. Try re-exporting it and uploading again.",
            code="PDF_CORRUPTED",
        ) from exc

    try:
        if doc.needs_pass:
            raise PDFValidationError(
                "This PDF is password-protected. Please remove the password before uploading.",
                code="PDF_ENCRYPTED",
            )

        page_count = doc.page_count
        if page_count == 0:
            raise PDFValidationError("This PDF contains zero pages.", code="PDF_EMPTY")

        if page_count > max_pages:
            raise PDFValidationError(
                f"This PDF has {page_count} pages, exceeding the limit of {max_pages} pages.",
                code="PDF_TOO_MANY_PAGES",
            )

        pages: list[ExtractedPage] = []
        total_chars = 0
        for index in range(page_count):
            raw_text = doc.load_page(index).get_text("text")
            normalized = _normalize_page_text(raw_text)
            char_count = len(normalized)
            total_chars += char_count
            pages.append(
                ExtractedPage(
                    page_number=index + 1,
                    text=normalized,
                    char_count=char_count,
                    is_low_text=char_count < MIN_AVG_CHARS_FOR_TEXT_PDF,
                )
            )

        avg_chars = total_chars / page_count
        is_likely_scanned = avg_chars < MIN_AVG_CHARS_FOR_TEXT_PDF
        return ParsedPDF(
            page_count=page_count,
            pages=pages,
            total_chars=total_chars,
            avg_chars_per_page=round(avg_chars, 2),
            is_likely_scanned=is_likely_scanned,
        )
    finally:
        doc.close()


def extract_single_page(path: Path, page_number: int) -> tuple[ExtractedPage, int]:
    """Extract only one 1-indexed page (fast path for the citation Source Viewer).

    Returns `(extracted_page, total_page_count)`.
    """
    try:
        doc = pymupdf.open(stream=path.read_bytes(), filetype="pdf")
    except (pymupdf.FileDataError, RuntimeError, ValueError, OSError) as exc:
        raise PDFValidationError("Unable to open PDF for reading.", code="PDF_CORRUPTED") from exc

    try:
        page_count = doc.page_count
        if page_number < 1 or page_number > page_count:
            raise PDFValidationError(f"Page {page_number} is out of range.", code="PAGE_OUT_OF_RANGE")
        raw_text = doc.load_page(page_number - 1).get_text("text")
        normalized = _normalize_page_text(raw_text)
        char_count = len(normalized)
        return (
            ExtractedPage(
                page_number=page_number,
                text=normalized,
                char_count=char_count,
                is_low_text=char_count < MIN_AVG_CHARS_FOR_TEXT_PDF,
            ),
            page_count,
        )
    finally:
        doc.close()


def render_page_png(path: Path, page_number: int, zoom: float = 1.5) -> bytes:
    """Render a 1-indexed PDF page to PNG bytes for visual inspection."""
    try:
        doc = pymupdf.open(stream=path.read_bytes(), filetype="pdf")
    except (pymupdf.FileDataError, RuntimeError, ValueError, OSError) as exc:
        raise PDFValidationError("Unable to open PDF for rendering.", code="PDF_CORRUPTED") from exc

    try:
        if page_number < 1 or page_number > doc.page_count:
            raise PDFValidationError(f"Page {page_number} is out of range.", code="PAGE_OUT_OF_RANGE")
        page = doc.load_page(page_number - 1)
        matrix = pymupdf.Matrix(zoom, zoom)
        pixmap = page.get_pixmap(matrix=matrix, alpha=False)
        return pixmap.tobytes("png")
    finally:
        doc.close()
