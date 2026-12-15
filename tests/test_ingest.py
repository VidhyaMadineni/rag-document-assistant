from ragdoc import ingest
from ragdoc.config import CHUNK_SIZE


def test_fixture_pdf_reads_three_pages(fixture_pdf):
    pages = ingest.read_pdf_pages(fixture_pdf)
    assert len(pages) == 3
    assert "thirty days" in pages[0]


def test_headers_and_page_numbers_removed_content_kept(fixture_pdf):
    chunks = ingest.chunk_document(fixture_pdf.name, ingest.read_pdf_pages(fixture_pdf))
    text = " ".join(c["text"] for c in chunks)
    assert "GAZETTE" not in text
    assert "thirty days" in text and "Ombudsman" in text


def test_repeated_line_in_the_middle_of_pages_is_kept():
    body = ["line one", "line two", "line three", "Commission.", "line five", "line six", "line seven"]
    pages = ["HEADER\n" + "\n".join(body) + f"\n{n}" for n in range(1, 6)]
    repeated = ingest.find_repeated_lines(pages)
    assert "HEADER" in repeated and "Commission." not in repeated
    assert "Commission." in ingest.clean_page(pages[0], repeated)


def test_empty_page_gives_no_chunk_and_pages_are_cited(fixture_pdf):
    chunks = ingest.chunk_document(fixture_pdf.name, ingest.read_pdf_pages(fixture_pdf))
    assert [c["page"] for c in chunks] == [1, 3]
    assert chunks[0]["doc"] == "Test_Scheme_2026.pdf"
    assert chunks[0]["title"] == "Test Scheme 2026"
    assert chunks[0]["id"] == "Test_Scheme_2026-p1-c0"


def test_long_page_split_with_size_limit_and_unique_ids():
    sentence = "The bank shall display the grievance redress policy on its website. "
    pages = [sentence * 60, sentence * 5]
    chunks = ingest.chunk_document("Long.pdf", pages)
    assert len(chunks) > 3
    assert all(len(c["text"]) <= CHUNK_SIZE for c in chunks)
    assert len({c["id"] for c in chunks}) == len(chunks)


def test_page_furniture_rules():
    repeated = ingest.find_repeated_lines(["Page 1 of 3\nalpha", "Page 2 of 3\nbeta", "Page 3 of 3\ngamma"])
    assert "Page # of #" in repeated
    assert ingest.clean_page("Page 2 of 3\nbeta\n- 2 -", repeated) == "beta"
    assert ingest.clean_page("भारतीय रिज़र्व बैंक\nRESERVE BANK OF INDIA", set()) == "RESERVE BANK OF INDIA"
    assert ingest.clean_page("Chapter I ……………… 3\nName: ______________", set()) == "Chapter I ... 3\nName: ____"


def test_jsonl_round_trip(tmp_path, fixture_pdf):
    chunks = ingest.chunk_document(fixture_pdf.name, ingest.read_pdf_pages(fixture_pdf))
    path = tmp_path / "chunks.jsonl"
    ingest.write_chunks(chunks, path)
    assert ingest.read_chunks(path) == chunks
