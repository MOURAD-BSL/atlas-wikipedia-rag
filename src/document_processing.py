"""Validated extraction adapters for the document formats Atlas accepts."""

from __future__ import annotations

import csv
import io
import re
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from . import config
from .config import MAX_UPLOAD_BYTES

IMAGE_FORMATS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}
SUPPORTED_FORMATS = {".txt", ".md", ".csv", ".pdf", ".docx", ".xlsx", *IMAGE_FORMATS}
MAX_EXTRACTED_CHARACTERS = 1_000_000
MAX_PDF_PAGES = 250
MAX_TABLE_ROWS = 10_000
MAX_TABLE_COLUMNS = 100
MAX_ARCHIVE_ENTRIES = 10_000
MAX_ARCHIVE_UNCOMPRESSED_BYTES = 100 * 1024 * 1024


def get_ocr_engine():
    """Build the optional local OCR adapter lazily."""
    from .ocr import TesseractOCR

    return TesseractOCR()


class DocumentProcessingError(ValueError):
    """A file is invalid, unsupported, unsafe, or cannot be extracted."""


class CapabilityUnavailable(DocumentProcessingError):
    """An optional parser is unavailable in the current environment."""


@dataclass(frozen=True)
class ParsedUpload:
    filename: str
    title: str
    source_type: str
    text: str
    metadata: dict[str, Any]


def _safe_filename(filename: str) -> str:
    if not isinstance(filename, str):
        raise DocumentProcessingError("The uploaded file has no valid filename.")
    basename = filename.replace("\\", "/").split("/")[-1]
    basename = "".join(char for char in basename if char >= " " and char != "\x7f").strip()
    if not basename or basename in {".", ".."}:
        raise DocumentProcessingError("The uploaded file has no valid filename.")
    if len(basename) > 255:
        raise DocumentProcessingError("Filenames must be 255 characters or fewer.")
    return basename


def create_extracted_text_upload(
    filename: str,
    text: str,
    source_type: str,
    metadata: dict[str, Any] | None = None,
) -> ParsedUpload:
    """Build a validated source record when a modality provider extracted text."""
    safe_name = _safe_filename(filename)
    extension = Path(safe_name).suffix.casefold()
    valid_audio_source = source_type == "audio_transcript" and extension == ".wav"
    valid_video_source = source_type == "video_analysis" and extension in {".mp4", ".webm"}
    if not (valid_audio_source or valid_video_source):
        raise DocumentProcessingError("Unsupported extracted-text source type.")
    if not isinstance(text, str) or not text.strip():
        raise DocumentProcessingError(f"No readable text was found in {safe_name}.")
    if not isinstance(metadata, dict):
        raise DocumentProcessingError("Extracted source metadata must be an object.")
    bounded = _bounded_text(text, safe_name)
    return ParsedUpload(
        filename=safe_name,
        title=Path(safe_name).stem[:500] or safe_name,
        source_type=source_type,
        text=bounded,
        metadata=dict(metadata),
    )


def _decode_text(payload: bytes, label: str) -> str:
    try:
        text = payload.decode("utf-8-sig")
    except UnicodeDecodeError as error:
        raise DocumentProcessingError(f"{label} must use UTF-8 text encoding.") from error
    if "\x00" in text:
        raise DocumentProcessingError(f"{label} contains binary data, not plain UTF-8 text.")
    if not text.strip():
        raise DocumentProcessingError(f"{label} contains no text.")
    return text


def _bounded_text(text: str, filename: str) -> str:
    if not text.strip():
        raise DocumentProcessingError(f"No readable text was found in {filename}.")
    if len(text) > MAX_EXTRACTED_CHARACTERS:
        raise DocumentProcessingError(
            f"Extracted text exceeds the {MAX_EXTRACTED_CHARACTERS:,}-character limit. Split the file and upload smaller parts."
        )
    return text.strip()


def _archive_members(payload: bytes, extension: str) -> zipfile.ZipFile:
    try:
        archive = zipfile.ZipFile(io.BytesIO(payload))
        members = archive.infolist()
    except (zipfile.BadZipFile, OSError) as error:
        raise DocumentProcessingError(f"The {extension[1:].upper()} file is not a valid Office document.") from error
    if len(members) > MAX_ARCHIVE_ENTRIES:
        archive.close()
        raise DocumentProcessingError("The Office document contains too many internal files.")
    if sum(member.file_size for member in members) > MAX_ARCHIVE_UNCOMPRESSED_BYTES:
        archive.close()
        raise DocumentProcessingError("The Office document expands beyond the allowed size limit.")
    if any(".." in Path(member.filename).parts or member.filename.startswith(("/", "\\")) for member in members):
        archive.close()
        raise DocumentProcessingError("The Office document contains an unsafe internal path.")
    required_member = "word/document.xml" if extension == ".docx" else "xl/workbook.xml"
    if required_member not in archive.namelist():
        archive.close()
        raise DocumentProcessingError(f"The uploaded file is not a valid {extension[1:].upper()} document.")
    return archive


def _parse_csv(payload: bytes, filename: str) -> tuple[str, dict[str, Any]]:
    raw = _decode_text(payload, filename)
    sample = raw[:8192]
    try:
        dialect = csv.Sniffer().sniff(sample, delimiters=",;\t|")
    except csv.Error:
        dialect = csv.excel
    rows = csv.reader(io.StringIO(raw, newline=""), dialect)
    header = next(rows, [])
    if not header:
        raise DocumentProcessingError(f"{filename} has no header row.")
    if len(header) > MAX_TABLE_COLUMNS:
        raise DocumentProcessingError(f"{filename} has more than {MAX_TABLE_COLUMNS} columns.")
    columns = [str(value).strip() or f"Column {i + 1}" for i, value in enumerate(header)]
    lines = [f"Dataset: {filename}", "Columns: " + " | ".join(columns)]
    row_count = 0
    for row_count, values in enumerate(rows, start=1):
        if row_count > MAX_TABLE_ROWS:
            raise DocumentProcessingError(f"{filename} has more than {MAX_TABLE_ROWS:,} data rows.")
        padded = (values + [""] * len(columns))[: len(columns)]
        cells = [re.sub(r"\s+", " ", str(value)).strip().replace("|", "\\|") for value in padded]
        if any(cells):
            lines.append(f"Row {row_count}: " + " | ".join(f"{key}={value}" for key, value in zip(columns, cells)))
    text = _bounded_text("\n".join(lines), filename)
    return text, {"rows": row_count, "columns": len(columns), "table_count": 1}


def _parse_docx(payload: bytes, filename: str) -> tuple[str, dict[str, Any]]:
    archive = _archive_members(payload, ".docx")
    archive.close()
    try:
        from docx import Document
        from docx.table import Table
        from docx.text.paragraph import Paragraph
    except ImportError as error:  # pragma: no cover - exercised in dependency-light installs
        raise CapabilityUnavailable("DOCX support requires python-docx. Install the project requirements and retry.") from error
    try:
        document = Document(io.BytesIO(payload))
        blocks: list[str] = []
        table_count = 0
        for block in document.iter_inner_content():
            if isinstance(block, Paragraph):
                value = block.text.strip()
                if value:
                    style = str(getattr(block.style, "name", ""))
                    blocks.append(f"# {value}" if style.casefold().startswith("heading") else value)
            elif isinstance(block, Table):
                table_count += 1
                for row_index, row in enumerate(block.rows, start=1):
                    cells = [re.sub(r"\s+", " ", cell.text).strip() for cell in row.cells]
                    if any(cells):
                        blocks.append(f"Table {table_count}, row {row_index}: " + " | ".join(cells))
    except Exception as error:
        raise DocumentProcessingError(f"Could not read {filename} as a DOCX document.") from error
    text = _bounded_text("\n".join(blocks), filename)
    return text, {"table_count": table_count}


def _parse_xlsx(payload: bytes, filename: str) -> tuple[str, dict[str, Any]]:
    archive = _archive_members(payload, ".xlsx")
    archive.close()
    try:
        from openpyxl import load_workbook
    except ImportError as error:  # pragma: no cover - exercised in dependency-light installs
        raise CapabilityUnavailable("XLSX support requires openpyxl. Install the project requirements and retry.") from error
    try:
        workbook = load_workbook(io.BytesIO(payload), read_only=True, data_only=True)
    except Exception as error:
        raise DocumentProcessingError(f"Could not read {filename} as an XLSX workbook.") from error

    lines: list[str] = [f"Spreadsheet: {filename}"]
    row_count = 0
    try:
        if len(workbook.worksheets) > 50:
            raise DocumentProcessingError("The workbook has more than 50 worksheets.")
        sheet_count = len(workbook.worksheets)
        total_characters = len(lines[0])
        for worksheet in workbook.worksheets:
            if worksheet.max_row is not None and worksheet.max_row > MAX_TABLE_ROWS + 1:
                raise DocumentProcessingError(
                    f"Worksheet '{worksheet.title}' has more than {MAX_TABLE_ROWS:,} rows."
                )
            lines.append(f"\nWorksheet: {worksheet.title}")
            total_characters += len(lines[-1])
            column_names: list[str] | None = None
            for row_index, values in enumerate(
                worksheet.iter_rows(max_row=MAX_TABLE_ROWS + 1, max_col=MAX_TABLE_COLUMNS + 1, values_only=True),
                start=1,
            ):
                cells = ["" if value is None else re.sub(r"\s+", " ", str(value)).strip() for value in values]
                if not any(cells):
                    continue
                if row_index > MAX_TABLE_ROWS + 1:
                    raise DocumentProcessingError(
                        f"Worksheet '{worksheet.title}' has more than {MAX_TABLE_ROWS:,} rows."
                    )
                if len(cells) > MAX_TABLE_COLUMNS and any(cells[MAX_TABLE_COLUMNS:]):
                    raise DocumentProcessingError(
                        f"Worksheet '{worksheet.title}' has more than {MAX_TABLE_COLUMNS} columns."
                    )
                cells = cells[:MAX_TABLE_COLUMNS]
                if column_names is None:
                    column_names = [value or f"Column {index + 1}" for index, value in enumerate(cells)]
                    line = "Columns: " + " | ".join(column_names)
                else:
                    row_count += 1
                    line = f"Row {row_index - 1}: " + " | ".join(
                        f"{column}={value}" for column, value in zip(column_names, cells)
                    )
                lines.append(line)
                total_characters += len(line)
                if total_characters > MAX_EXTRACTED_CHARACTERS:
                    raise DocumentProcessingError(
                        f"Extracted text exceeds the {MAX_EXTRACTED_CHARACTERS:,}-character limit."
                    )
    finally:
        workbook.close()
    text = _bounded_text("\n".join(lines), filename)
    return text, {"rows": row_count, "sheet_count": sheet_count}


def _parse_pdf(payload: bytes, filename: str) -> tuple[str, dict[str, Any]]:
    if not payload.startswith(b"%PDF-"):
        raise DocumentProcessingError(f"{filename} is not a valid PDF file.")
    try:
        from pypdf import PdfReader
    except ImportError as error:  # pragma: no cover - exercised in dependency-light installs
        raise CapabilityUnavailable("PDF support requires pypdf. Install the project requirements and retry.") from error
    try:
        document = PdfReader(io.BytesIO(payload), strict=False)
    except Exception as error:
        raise DocumentProcessingError(f"Could not open {filename} as a PDF document.") from error
    if document.is_encrypted:
        raise DocumentProcessingError("Password-protected PDFs are not supported.")
    try:
        page_count = len(document.pages)
        if page_count > MAX_PDF_PAGES:
            raise DocumentProcessingError(f"PDFs are limited to {MAX_PDF_PAGES} pages.")
        pages: dict[int, str] = {}
        scanned_pages: list[int] = []
        for page_number, page in enumerate(document.pages, start=1):
            page_text = (page.extract_text(extraction_mode="layout") or "").strip()
            if page_text:
                pages[page_number] = f"Page {page_number}\n{page_text}"
            else:
                scanned_pages.append(page_number)
        ocr_page_count = 0
        if scanned_pages:
            if len(scanned_pages) > config.ATLAS_OCR_MAX_PAGES:
                raise DocumentProcessingError(
                    f"This PDF has {len(scanned_pages)} scanned pages. OCR is limited to "
                    f"{config.ATLAS_OCR_MAX_PAGES} pages per upload; split the file and retry."
                )
            scanned_text = _ocr_pdf_pages(payload, scanned_pages, filename)
            pages.update(scanned_text)
            ocr_page_count = len(scanned_text)
        text = "\n\n".join(pages[page_number] for page_number in sorted(pages))
        if not text.strip():
            raise DocumentProcessingError(f"No readable text was found in {filename}, including after OCR.")
    except DocumentProcessingError:
        raise
    except Exception as error:
        raise DocumentProcessingError(f"Could not extract selectable text from {filename}.") from error
    return _bounded_text(text, filename), {
        "page_count": page_count, "table_count": 0, "ocr_page_count": ocr_page_count,
    }


def _ocr_pdf_pages(payload: bytes, page_numbers: list[int], filename: str) -> dict[int, str]:
    """Render only text-empty PDF pages under pixel, page, and time limits."""
    engine = get_ocr_engine()
    engine.ensure_available()
    try:
        import pypdfium2 as pdfium
    except ImportError as error:  # pragma: no cover - dependency-light installs
        raise CapabilityUnavailable(
            "Scanned PDF OCR needs pypdfium2. Install the project requirements and retry."
        ) from error

    import math
    import time

    started = time.monotonic()
    output: dict[int, str] = {}
    document = None
    try:
        document = pdfium.PdfDocument(payload)
        for page_number in page_numbers:
            elapsed = time.monotonic() - started
            remaining = config.ATLAS_OCR_TOTAL_TIMEOUT_SECONDS - elapsed
            if remaining <= 0:
                raise DocumentProcessingError(
                    "Scanned PDF OCR exceeded its total time limit. Split the file and retry."
                )
            page = document[page_number - 1]
            bitmap = None
            try:
                width_points, height_points = page.get_size()
                if width_points <= 0 or height_points <= 0:
                    raise DocumentProcessingError(f"Scanned page {page_number} has invalid dimensions.")
                scale = min(
                    config.ATLAS_OCR_RENDER_SCALE,
                    math.sqrt(config.ATLAS_IMAGE_MAX_PIXELS / (width_points * height_points)),
                )
                if scale < 0.1:
                    raise DocumentProcessingError(f"Scanned page {page_number} is too large to render safely.")
                bitmap = page.render(scale=scale)
                image = bitmap.to_pil()
                page_text = engine.recognize(
                    image, timeout_seconds=min(config.ATLAS_OCR_PAGE_TIMEOUT_SECONDS, remaining),
                )
                if page_text:
                    output[page_number] = f"Page {page_number}\n{page_text}"
            finally:
                if bitmap is not None and hasattr(bitmap, "close"):
                    bitmap.close()
                if hasattr(page, "close"):
                    page.close()
    except (CapabilityUnavailable, DocumentProcessingError):
        raise
    except Exception as error:
        raise DocumentProcessingError(f"Could not render scanned pages in {filename} for OCR.") from error
    finally:
        if document is not None and hasattr(document, "close"):
            document.close()
    return output


def _parse_image(payload: bytes, filename: str) -> tuple[str, dict[str, Any]]:
    from .image_processing import decode_image

    image, _ = decode_image(payload, filename)
    engine = get_ocr_engine()
    text = engine.recognize(image)
    bounded = _bounded_text(text, filename)
    return bounded, {
        "width": image.width,
        "height": image.height,
        "ocr_language": engine.languages,
        "ocr_engine": "tesseract",
    }


def parse_upload(filename: str, payload: bytes, max_bytes: int = MAX_UPLOAD_BYTES) -> ParsedUpload:
    """Validate and extract an upload without writing the uploaded path to disk."""
    safe_name = _safe_filename(filename)
    extension = Path(safe_name).suffix.casefold()
    if extension not in SUPPORTED_FORMATS:
        allowed = ", ".join(sorted(SUPPORTED_FORMATS))
        raise DocumentProcessingError(f"Unsupported file type '{extension or '(none)'}'. Supported types: {allowed}.")
    if not isinstance(payload, bytes):
        raise DocumentProcessingError("The upload must be provided as bytes.")
    if not payload:
        raise DocumentProcessingError(f"{safe_name} is empty.")
    if len(payload) > max_bytes:
        limit = f"{max_bytes // (1024 * 1024)} MB" if max_bytes >= 1024 * 1024 else f"{max_bytes:,} bytes"
        raise DocumentProcessingError(f"Files must be {limit} or smaller.")

    metadata: dict[str, Any] = {"size_bytes": len(payload)}
    if extension in {".txt", ".md"}:
        text = _bounded_text(_decode_text(payload, safe_name), safe_name)
        source_type = "markdown" if extension == ".md" else "text"
    elif extension == ".csv":
        text, parsed_metadata = _parse_csv(payload, safe_name)
        metadata.update(parsed_metadata)
        source_type = "csv"
    elif extension in IMAGE_FORMATS:
        text, parsed_metadata = _parse_image(payload, safe_name)
        metadata.update(parsed_metadata)
        source_type = "image_ocr"
    elif extension == ".pdf":
        text, parsed_metadata = _parse_pdf(payload, safe_name)
        metadata.update(parsed_metadata)
        source_type = "pdf"
    elif extension == ".docx":
        text, parsed_metadata = _parse_docx(payload, safe_name)
        metadata.update(parsed_metadata)
        source_type = "docx"
    else:
        text, parsed_metadata = _parse_xlsx(payload, safe_name)
        metadata.update(parsed_metadata)
        source_type = "xlsx"

    metadata["character_count"] = len(text)
    return ParsedUpload(
        filename=safe_name,
        title=Path(safe_name).stem[:500] or safe_name,
        source_type=source_type,
        text=text,
        metadata=metadata,
    )
