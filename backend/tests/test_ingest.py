import numpy as np
import psycopg
import pymupdf
import pytest

from backend.rag import ingest
from backend.rag.store import TABLE_NAME, add_chunks, count_chunks, delete_all, embed_texts, get_chunks, query_chunks


def make_pdf(path, pages):
    document = pymupdf.open()
    for text in pages:
        page = document.new_page()
        page.insert_textbox(pymupdf.Rect(40, 40, 550, 800), text, fontsize=10)
    document.save(path)
    document.close()
    return str(path)


def long_text(topic, sentences=40):
    return " ".join(f"This sentence number {i} is about {topic}." for i in range(sentences))


@pytest.fixture(autouse=True)
def clean_collection():
    delete_all()
    yield


def test_uses_test_table():
    assert TABLE_NAME == "chunks_test"


def test_make_paper_id_is_deterministic_and_content_based(tmp_path):
    a = make_pdf(tmp_path / "a.pdf", [long_text("cats")])
    a_copy = make_pdf(tmp_path / "a_copy.pdf", [long_text("cats")])
    b = make_pdf(tmp_path / "b.pdf", [long_text("dogs")])

    assert ingest.make_paper_id(a) == ingest.make_paper_id(a)
    assert len(ingest.make_paper_id(a)) == 12
    assert ingest.make_paper_id(a) != ingest.make_paper_id(b)
    assert ingest.make_paper_id(a_copy) != ingest.make_paper_id(b)


def test_upload_paper_id_depends_on_owner(tmp_path):
    pdf = make_pdf(tmp_path / "a.pdf", [long_text("cats")])

    assert ingest.make_paper_id(pdf, "public") == ingest.make_paper_id(pdf)  # library IDs unchanged
    assert ingest.make_paper_id(pdf, "u1") not in (ingest.make_paper_id(pdf), ingest.make_paper_id(pdf, "u2"))


def test_extract_page_chunks_sizes_and_page_numbers(tmp_path):
    pdf = make_pdf(tmp_path / "two.pdf", [long_text("cats"), long_text("dogs")])
    chunks = ingest.extract_page_chunks(pdf)

    assert chunks
    assert {page for page, _ in chunks} == {1, 2}  # 1-indexed
    for _, text in chunks:
        assert ingest.MIN_CHUNK_LENGTH <= len(text) <= ingest.CHUNK_SIZE
    assert all("cats" in t for p, t in chunks if p == 1)
    assert all("dogs" in t for p, t in chunks if p == 2)


def test_short_text_yields_no_chunks(tmp_path):
    pdf = make_pdf(tmp_path / "short.pdf", ["Too short."])
    assert ingest.extract_page_chunks(pdf) == []


def test_ingest_stores_chunks_with_metadata(tmp_path):
    pdf = make_pdf(tmp_path / "p.pdf", [long_text("cats"), long_text("dogs")])
    expected = len(ingest.extract_page_chunks(pdf))

    paper_id = ingest.ingest_pdf(pdf, "Cats and Dogs", source="upload", owner_id="u1")

    assert count_chunks() == expected
    for chunk in get_chunks(paper_id):
        metadata = chunk["metadata"]
        assert metadata["title"] == "Cats and Dogs"
        assert metadata["source"] == "upload"
        assert metadata["owner_id"] == "u1"
        assert metadata["page"] in (1, 2)


def test_ingest_twice_is_skipped(tmp_path):
    pdf = make_pdf(tmp_path / "p.pdf", [long_text("cats")])
    ingest.ingest_pdf(pdf, "Cats")
    count = count_chunks()

    ingest.ingest_pdf(pdf, "Cats again, different title")

    assert count_chunks() == count


def test_pdf_without_text_does_not_crash(tmp_path):
    pdf = make_pdf(tmp_path / "blank.pdf", [""])
    assert ingest.ingest_pdf(pdf, "Blank") is None
    assert count_chunks() == 0


def test_embeddings_shape_and_similarity():
    vectors = embed_texts([
        "A cat sat on the mat.",
        "A kitten is resting on the rug.",
        "Quarterly revenue grew by twelve percent.",
    ])
    assert len(vectors) == 3 and len(vectors[0]) == 384
    similar = np.dot(vectors[0], vectors[1])
    unrelated = np.dot(vectors[0], vectors[2])
    assert similar > unrelated


def test_query_finds_the_right_paper(tmp_path):
    cats = ingest.ingest_pdf(make_pdf(tmp_path / "c.pdf", [long_text("feline cats and whiskers")]), "Cats")
    finance = ingest.ingest_pdf(make_pdf(tmp_path / "f.pdf", [long_text("stock market investing")]), "Finance")

    top = query_chunks(embed_texts(["stock market investing"])[0], n_results=1)[0]

    assert top["metadata"]["paper_id"] == finance
    assert top["metadata"]["paper_id"] != cats


def test_query_filters_by_owner(tmp_path):
    ingest.ingest_pdf(make_pdf(tmp_path / "u.pdf", [long_text("private notes")]), "Mine", source="upload", owner_id="u1")

    assert query_chunks(embed_texts(["private notes"])[0], owner_ids=("public",)) == []
    assert query_chunks(embed_texts(["private notes"])[0], owner_ids=("u1",))


def test_add_chunks_strips_nul_bytes():
    add_chunks(["nul_0"], ["bad\x00text"], [{"paper_id": "nul", "title": "T\x00itle", "page": 1}], embed_texts(["bad text"]))

    chunk = get_chunks("nul")[0]
    assert chunk["content"] == "badtext"
    assert chunk["metadata"]["title"] == "Title"


def test_reconnects_after_dropped_connection(monkeypatch):
    from backend.rag import store

    # Stand-in for a connection the server has closed: psycopg only notices when you use it
    class DroppedConnection:
        closed = False

        def execute(self, *args, **kwargs):
            raise psycopg.OperationalError("the connection is closed")

        def close(self):
            pass

    monkeypatch.setattr(store, "_conn", DroppedConnection())
    assert count_chunks() == 0  # reconnected and retried instead of raising
    assert not isinstance(store._conn, DroppedConnection)
