"""Shared test helpers. make_pdf builds a tiny real PDF by hand, so tests need no extra PDF library."""
import pytest


def make_pdf(pages: list[list[str]]) -> bytes:
    """A minimal valid PDF: one Helvetica text line per string, each list = one page."""
    objs = ["<< /Type /Catalog /Pages 2 0 R >>", None, "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"]
    kids = []
    for lines in pages:
        ops = ["BT", "/F1 11 Tf", "14 TL", "50 780 Td"]
        for ln in lines:
            safe = ln.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
            ops.append(f"({safe}) Tj T*")
        ops.append("ET")
        stream = "\n".join(ops)
        objs.append(f"<< /Length {len(stream.encode('latin-1'))} >>\nstream\n{stream}\nendstream")
        content_no = len(objs)
        objs.append(f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 842] /Contents {content_no} 0 R "
                    "/Resources << /Font << /F1 3 0 R >> >> >>")
        kids.append(f"{len(objs)} 0 R")
    objs[1] = f"<< /Type /Pages /Kids [{' '.join(kids)}] /Count {len(kids)} >>"

    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for i, body in enumerate(objs, start=1):
        offsets.append(len(out))
        out += f"{i} 0 obj\n{body}\nendobj\n".encode("latin-1")
    xref = len(out)
    out += f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode("latin-1")
    for off in offsets:
        out += f"{off:010d} 00000 n \n".encode("latin-1")
    out += f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode("latin-1")
    return bytes(out)


@pytest.fixture
def fixture_pdf(tmp_path):
    """3 pages, each with the same header and a page-number footer; page 2 has no body text."""
    pages = [
        ["THE GAZETTE OF INDIA EXTRAORDINARY", "Complaints must be answered by the bank within thirty days.", "1"],
        ["THE GAZETTE OF INDIA EXTRAORDINARY", "2"],
        ["THE GAZETTE OF INDIA EXTRAORDINARY", "A customer may approach the Ombudsman if the reply is not satisfactory.",
         "Commission.", "3"],
    ]
    path = tmp_path / "Test_Scheme_2026.pdf"
    path.write_bytes(make_pdf(pages))
    return path
