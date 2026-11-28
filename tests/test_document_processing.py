from io import BytesIO

import pytest

from src.document_processing import DocumentProcessingError, parse_upload


def _text_pdf() -> bytes:
    stream = b"BT /F1 12 Tf 72 200 Td (Atlas evidence from a PDF page.) Tj ET"
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 300] "
        b"/Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        b"<< /Length " + str(len(stream)).encode("ascii") + b" >>\nstream\n" + stream + b"\nendstream",
    ]
    output = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for index, content in enumerate(objects, start=1):
        offsets.append(len(output))
        output.extend(f"{index} 0 obj\n".encode("ascii"))
        output.extend(content + b"\nendobj\n")
    xref_offset = len(output)
    output.extend(f"xref\n0 {len(offsets)}\n0000000000 65535 f \n".encode("ascii"))
    for offset in offsets[1:]:
        output.extend(f"{offset:010d} 00000 n \n".encode("ascii"))
    output.extend(
        f"trailer\n<< /Size {len(offsets)} /Root 1 0 R >>\nstartxref\n{xref_offset}\n%%EOF\n".encode("ascii")
    )
    return bytes(output)


def test_text_markdown_and_csv_are_extracted_with_metadata():
    text = parse_upload("notes.txt", b"First line.\nSecond line.")
    markdown = parse_upload("paper.md", b"# Findings\nUseful result.")
    csv = parse_upload("sales.csv", b"product,revenue\nAtlas,42\n")

    assert text.text == "First line.\nSecond line."
    assert markdown.source_type == "markdown"
    assert csv.metadata["rows"] == 1
    assert "product=Atlas" in csv.text
    assert "revenue=42" in csv.text


def test_pdf_docx_and_xlsx_extract_selectable_content():
    from docx import Document
    from openpyxl import Workbook

    docx_bytes = BytesIO()
    word = Document()
    word.add_heading("Research summary", level=1)
    word.add_paragraph("The experiment improved retrieval quality.")
    table = word.add_table(rows=2, cols=2)
    table.cell(0, 0).text = "Metric"
    table.cell(0, 1).text = "Score"
    table.cell(1, 0).text = "Recall"
    table.cell(1, 1).text = "0.9"
    word.save(docx_bytes)

    xlsx_bytes = BytesIO()
    workbook = Workbook()
    sheet = workbook.active
    sheet.title = "Results"
    sheet.append(["Metric", "Score"])
    sheet.append(["Recall", 0.9])
    workbook.save(xlsx_bytes)

    pdf_result = parse_upload("paper.pdf", _text_pdf())
    docx_result = parse_upload("paper.docx", docx_bytes.getvalue())
    xlsx_result = parse_upload("results.xlsx", xlsx_bytes.getvalue())

    assert "Atlas evidence" in pdf_result.text
    assert pdf_result.metadata["page_count"] == 1
    assert "Research summary" in docx_result.text
    assert "Table 1, row 2" in docx_result.text
    assert "Metric=Recall" in xlsx_result.text
    assert "Score=0.9" in xlsx_result.text
    assert xlsx_result.metadata["sheet_count"] == 1


def test_unsupported_empty_oversize_and_scanned_files_are_rejected():
    from pypdf import PdfWriter
    from src.document_processing import CapabilityUnavailable

    with pytest.raises(DocumentProcessingError, match="Unsupported file type"):
        parse_upload("archive.zip", b"contents")
    with pytest.raises(DocumentProcessingError, match="empty"):
        parse_upload("empty.md", b"")
    with pytest.raises(DocumentProcessingError, match="16 bytes"):
        parse_upload("too-large.txt", b"x" * 32, max_bytes=16)

    image_pdf = PdfWriter()
    image_pdf.add_blank_page(width=300, height=300)
    image_bytes = BytesIO()
    image_pdf.write(image_bytes)
    payload = image_bytes.getvalue()
    with pytest.raises(CapabilityUnavailable, match="OCR needs"):
        parse_upload("scan.pdf", payload)


def test_image_ocr_ingests_extracted_text_into_the_document_pipeline(monkeypatch):
    from PIL import Image
    import src.document_processing as processing

    image_bytes = BytesIO()
    Image.new("RGB", (320, 160), "white").save(image_bytes, format="PNG")

    class FakeOCR:
        languages = "eng"

        def recognize(self, image, timeout_seconds=None):
            assert image.size == (320, 160)
            return "A neural network diagram with three layers."

    monkeypatch.setattr(processing, "get_ocr_engine", lambda: FakeOCR())
    parsed = parse_upload("diagram.png", image_bytes.getvalue())

    assert parsed.source_type == "image_ocr"
    assert parsed.text == "A neural network diagram with three layers."
    assert parsed.metadata["width"] == 320
    assert parsed.metadata["height"] == 160
    assert parsed.metadata["ocr_engine"] == "tesseract"


def test_image_upload_rejects_mismatched_extension_and_oversized_pixels(monkeypatch):
    from PIL import Image
    from src import config

    image_bytes = BytesIO()
    Image.new("RGB", (20, 20), "white").save(image_bytes, format="PNG")
    payload = image_bytes.getvalue()
    with pytest.raises(DocumentProcessingError, match="extension does not match"):
        parse_upload("not-an-image.jpg", payload)

    monkeypatch.setattr(config, "ATLAS_IMAGE_MAX_PIXELS", 100)
    with pytest.raises(DocumentProcessingError, match="limited to 100 pixels"):
        parse_upload("large.png", payload)


def test_scanned_pdf_page_is_rendered_and_ocr_text_is_indexable(monkeypatch):
    from pypdf import PdfReader, PdfWriter
    import src.document_processing as processing

    writer = PdfWriter()
    writer.add_blank_page(width=300, height=300)
    selectable_pdf = PdfReader(BytesIO(_text_pdf()))
    writer.add_page(selectable_pdf.pages[0])
    buffer = BytesIO()
    writer.write(buffer)

    class FakeOCR:
        languages = "eng"

        def ensure_available(self):
            pass

        def recognize(self, image, timeout_seconds=None):
            assert image.width > 0 and image.height > 0
            assert timeout_seconds is not None
            return "Scanned first page title and abstract."

    monkeypatch.setattr(processing, "get_ocr_engine", lambda: FakeOCR())
    parsed = parse_upload("scan.pdf", buffer.getvalue())

    assert "Scanned first page title and abstract" in parsed.text
    assert parsed.text.index("Page 1") < parsed.text.index("Page 2")
    assert "Atlas evidence from a PDF page." in parsed.text
    assert parsed.metadata["page_count"] == 2
    assert parsed.metadata["ocr_page_count"] == 1


def test_filename_paths_are_reduced_to_a_safe_basename():
    parsed = parse_upload(r"C:\\private\\research.txt", b"safe content")

    assert parsed.filename == "research.txt"
