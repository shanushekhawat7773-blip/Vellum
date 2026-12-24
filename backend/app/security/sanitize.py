"""Input sanitization and prompt-injection defense helpers."""

from __future__ import annotations

import re
from pathlib import PurePath

_UNSAFE_FILENAME_RE = re.compile(r"[^A-Za-z0-9._ -]+")
_FAKE_TAG_RE = re.compile(r"</?\s*(source|system|instruction|assistant|user)\b[^>]*>", re.IGNORECASE)


def sanitize_filename(raw_name: str, max_length: int = 120) -> str:
    """Strip directory traversal and unsafe characters from an uploaded filename."""
    basename = PurePath(raw_name.replace("\\", "/")).name
    cleaned = _UNSAFE_FILENAME_RE.sub("_", basename).strip(" .")
    if not cleaned:
        cleaned = "document.pdf"
    if not cleaned.lower().endswith(".pdf"):
        cleaned = f"{cleaned}.pdf"
    if len(cleaned) > max_length:
        stem = cleaned[: max_length - 4].rstrip(" ._-")
        cleaned = f"{stem}.pdf"
    return cleaned


def escape_source_delimiters(text: str) -> str:
    """Neutralize XML-like control tags embedded inside untrusted PDF text.

    Prevents a malicious PDF from closing `<source>` and injecting fake system
    instructions into the LLM prompt.
    """
    return _FAKE_TAG_RE.sub(lambda m: m.group(0).replace("<", "&lt;").replace(">", "&gt;"), text)


def format_untrusted_source(
    source_id: int,
    filename: str,
    page_number: int,
    text: str,
) -> str:
    """Wrap a retrieved passage in explicit untrusted-data delimiters."""
    safe_file = sanitize_filename(filename).replace('"', "'")
    safe_text = escape_source_delimiters(text)
    return (
        f'<source id="{source_id}" file="{safe_file}" page="{page_number}">\n'
        f"{safe_text}\n"
        "</source>"
    )
