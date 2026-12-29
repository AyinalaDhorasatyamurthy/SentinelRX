"""Separate, testable PDF text extraction module for pathology/NGS sample reports.

Supports `pypdf` when installed and includes a lightweight pure-Python PDF stream
extractor for basic text-layer PDFs so local offline tests run without extra wheels.
"""

from __future__ import annotations

import io
import re
import zlib
from dataclasses import dataclass
from pathlib import Path

from sentinelrx.concordance.parsers import RawExtractionBundle, parse_text_report


class PDFExtractionError(RuntimeError):
    """Raised when a PDF cannot be parsed cleanly or has no extractable text layer."""


@dataclass(frozen=True)
class PDFExtractionResult:
    """Extracted plain text + page count from a PDF document."""

    source_id: str
    page_count: int
    extractor_backend: str
    text: str


_STREAM_RE = re.compile(rb"stream\r?\n(.*?)\r?\nendstream", re.DOTALL)
_TEXT_OBJ_RE = re.compile(r"\(([^()\\]*(?:\\.[^()\\]*)*)\)\s*Tj|\[(.*?)\]\s*TJ", re.DOTALL)


def _unescape_pdf_literal(raw: str) -> str:
    return (
        raw.replace(r"\(", "(")
        .replace(r"\)", ")")
        .replace(r"\\", "\\")
        .replace(r"\n", "\n")
        .replace(r"\r", "")
    )


def _extract_with_builtin_fallback(pdf_bytes: bytes) -> tuple[str, int]:
    if not pdf_bytes.lstrip().startswith(b"%PDF-"):
        raise PDFExtractionError("Input bytes are not a valid PDF header (%PDF-).")

    page_count = max(1, len(re.findall(rb"/Type\s*/Page\b", pdf_bytes)))
    chunks: list[str] = []

    raw_blobs = [pdf_bytes]
    for match in _STREAM_RE.finditer(pdf_bytes):
        payload = match.group(1)
        try:
            raw_blobs.append(zlib.decompress(payload))
        except zlib.error:
            raw_blobs.append(payload)

    for blob in raw_blobs:
        decoded = blob.decode("latin-1", errors="ignore")
        for m in _TEXT_OBJ_RE.finditer(decoded):
            if m.group(1) is not None:
                chunks.append(_unescape_pdf_literal(m.group(1)))
            elif m.group(2) is not None:
                parts = re.findall(r"\(([^()\\]*(?:\\.[^()\\]*)*)\)", m.group(2))
                chunks.append("".join(_unescape_pdf_literal(p) for p in parts))

    text = "\n".join(line.strip() for line in chunks if line.strip())
    if not text.strip():
        raise PDFExtractionError("PDF contains no extractable text layer (scanned/image-only PDF requires OCR).")
    return text, page_count


def extract_text_from_pdf_bytes(pdf_bytes: bytes, *, source_id: str = "report.pdf") -> PDFExtractionResult:
    """Extract readable text locally from PDF bytes without external network calls."""
    try:
        import pypdf  # type: ignore[import-not-found]

        reader = pypdf.PdfReader(io.BytesIO(pdf_bytes))
        pages = [page.extract_text() or "" for page in reader.pages]
        joined = "\n".join(p for p in pages if p.strip())
        if not joined.strip():
            raise PDFExtractionError("PDF contains no extractable text layer.")
        return PDFExtractionResult(
            source_id=source_id,
            page_count=len(reader.pages),
            extractor_backend="pypdf",
            text=joined,
        )
    except ImportError:
        text, page_count = _extract_with_builtin_fallback(pdf_bytes)
        return PDFExtractionResult(
            source_id=source_id,
            page_count=page_count,
            extractor_backend="builtin_pdf_stream",
            text=text,
        )


def parse_pdf_report(
    pdf_source: Path | bytes,
    *,
    source_id: str | None = None,
    sample_id: str | None = None,
) -> tuple[PDFExtractionResult, RawExtractionBundle]:
    """Extract text from a PDF file or bytes and parse into a RawExtractionBundle."""
    if isinstance(pdf_source, Path):
        data = pdf_source.read_bytes()
        sid = source_id or pdf_source.name
    else:
        data = pdf_source
        sid = source_id or "uploaded.pdf"

    pdf_res = extract_text_from_pdf_bytes(data, source_id=sid)
    bundle = parse_text_report(pdf_res.text, source_id=sid, sample_id=sample_id)
    return pdf_res, bundle
