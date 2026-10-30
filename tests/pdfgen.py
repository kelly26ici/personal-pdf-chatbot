"""Build tiny valid PDFs with real text for tests.

Using pypdf's ``PdfWriter`` cannot create extractable text (blank pages only),
so the loader tests write minimal single-font PDFs instead. This keeps the
test suite free of binary fixtures.
"""

from __future__ import annotations

from pathlib import Path

_FONT = b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"


def _escape(text: str) -> bytes:
    return text.replace("\\", r"\\").replace("(", r"\(").replace(")", r"\)").encode("latin-1")


def _content_stream(lines: list[str]) -> bytes:
    parts = [b"BT", b"/F1 12 Tf", b"72 720 Td"]
    for line in lines:
        parts.append(b"(" + _escape(line) + b") Tj")
        parts.append(b"0 -14 Td")
    parts.append(b"ET")
    return b"\n".join(parts) + b"\n"


def write_pdf(path: Path, pages: list[str]) -> Path:
    """Write a PDF with one text page per entry in ``pages``."""
    objects: list[bytes] = []
    page_ids = [3 + 2 * index for index in range(len(pages))]
    font_id = 3 + 2 * len(pages)

    objects.append(b"<< /Type /Catalog /Pages 2 0 R >>")
    kids = " ".join(f"{i} 0 R" for i in page_ids)
    objects.append(f"<< /Type /Pages /Kids [{kids}] /Count {len(page_ids)} >>".encode())

    for index, page_id in enumerate(page_ids):
        stream = _content_stream([line for line in pages[index].splitlines() if line] or [""])
        objects.append(
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents {page_id + 1} 0 R "
            f"/Resources << /Font << /F1 {font_id} 0 R >> >> >>".encode()
        )
        objects.append(
            f"<< /Length {len(stream)} >>\nstream\n".encode() + stream + b"endstream"
        )

    objects.append(_FONT)

    output = bytearray(b"%PDF-1.4\n")
    offsets: list[int] = []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(output))
        output += f"{number} 0 obj\n".encode() + body + b"\nendobj\n"

    xref_offset = len(output)
    output += b"xref\n0 " + str(len(objects) + 1).encode() + b"\n"
    output += b"0000000000 65535 f \n"
    for offset in offsets:
        output += f"{offset:010d} 00000 n \n".encode()
    output += b"trailer\n<< /Size " + str(len(objects) + 1).encode() + b" /Root 1 0 R >>\n"
    output += b"startxref\n" + str(xref_offset).encode() + b"\n%EOF\n"

    path.write_bytes(bytes(output))
    return path
