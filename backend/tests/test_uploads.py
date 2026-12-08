import pymupdf
import pytest

from backend.rag import uploads
from backend.rag.store import add_chunks, delete_all, embed_texts, get_chunks, query_chunks
from backend.tests.test_ingest import long_text, make_pdf


@pytest.fixture(autouse=True)
def clean_collection():
    delete_all()
    yield


def pdf_bytes(tmp_path, pages, name="p.pdf"):
    return open(make_pdf(tmp_path / name, pages), "rb").read()


# --- Parsing and metadata helpers ------------------------------------------------------------

@pytest.mark.parametrize("text, expected", [
    ("2412.01208", "2412.01208"),
    ("  2412.01208v3 ", "2412.01208"),
    ("arXiv:1706.03762", "1706.03762"),
    ("https://arxiv.org/abs/1706.03762v7", "1706.03762"),
    ("https://arxiv.org/pdf/2412.01208v2.pdf", "2412.01208"),
    ("hep-th/9901001", "hep-th/9901001"),
    ("https://arxiv.org/abs/math.AG/0309136v1", "math.AG/0309136"),
    ("attention is all you need", None),
    ("12345", None),
    ("", None),
])
def test_parse_arxiv_id(text, expected):
    assert uploads.parse_arxiv_id(text) == expected


def test_field_for_category():
    assert uploads.field_for_category("cs.CL") == "Computer Science"      # a library category
    assert uploads.field_for_category("cs.NI") == "Computer Science"      # same archive, not in the library
    assert uploads.field_for_category("hep-ph") == "Physics"
    assert uploads.field_for_category("astro-ph.HE") == "Astrophysics"
    assert uploads.field_for_category("unknown.XX") is None


def test_suggest_title_uses_metadata_or_file_name(tmp_path):
    path = make_pdf(tmp_path / "x.pdf", [long_text("cats")])
    document = pymupdf.open(path)
    document.set_metadata({"title": "A Study of Cats"})
    titled = document.tobytes()
    document.set_metadata({"title": "untitled"})
    placeholder = document.tobytes()

    assert uploads.suggest_title(titled, "whatever.pdf") == "A Study of Cats"
    assert uploads.suggest_title(placeholder, "my_cat_paper.pdf") == "my cat paper"
    assert uploads.suggest_title(b"not a pdf", "notes-v2.pdf") == "notes v2"


# --- Adding PDFs -----------------------------------------------------------------------------

def test_add_pdf_stores_private_upload_with_metadata(tmp_path):
    paper_id = uploads.add_pdf(pdf_bytes(tmp_path, [long_text("cats")]), " Cats ", "u1", field="Physics", year=2021)

    chunks = get_chunks(paper_id)
    assert chunks
    metadata = chunks[0]["metadata"]
    assert (metadata["title"], metadata["source"], metadata["owner_id"]) == ("Cats", "upload", "u1")
    assert (metadata["field"], metadata["year"]) == ("Physics", 2021)
    assert uploads.list_uploads("u1") == [{"paper_id": paper_id, "title": "Cats", "chunks": len(chunks),
                                           "arxiv_id": None, "field": "Physics", "year": 2021}]


def test_unknown_field_and_year_are_left_out(tmp_path):
    paper_id = uploads.add_pdf(pdf_bytes(tmp_path, [long_text("cats")]), "Cats", "u1")
    metadata = get_chunks(paper_id)[0]["metadata"]
    assert "field" not in metadata and "year" not in metadata


def test_same_pdf_twice_is_rejected_but_another_user_can_add_it(tmp_path):
    data = pdf_bytes(tmp_path, [long_text("cats")])
    first = uploads.add_pdf(data, "Cats", "u1")
    with pytest.raises(uploads.UploadError, match="already added"):
        uploads.add_pdf(data, "Cats", "u1")

    # Before paper IDs included the owner, this was silently skipped and u2 could never search the paper
    second = uploads.add_pdf(data, "Cats", "u2")
    assert second != first
    assert query_chunks(embed_texts(["cats"])[0], owner_ids=("u2",))


@pytest.mark.parametrize("make_data, message", [
    (lambda tmp_path: b"plain text, not a pdf", "couldn't be opened"),
    (lambda tmp_path: pdf_bytes(tmp_path, [""]), "No text could be read"),
    (lambda tmp_path: pdf_bytes(tmp_path, [long_text("x")] * 3), "limit is 2"),
])
def test_add_pdf_rejects_bad_files(tmp_path, monkeypatch, make_data, message):
    monkeypatch.setattr(uploads, "MAX_PAGES", 2)
    with pytest.raises(uploads.UploadError, match=message):
        uploads.add_pdf(make_data(tmp_path), "Bad", "u1")
    assert uploads.list_uploads("u1") == []


def test_add_pdf_requires_a_title(tmp_path):
    with pytest.raises(uploads.UploadError, match="title"):
        uploads.add_pdf(pdf_bytes(tmp_path, [long_text("cats")]), "   ", "u1")


def test_upload_limit(tmp_path, monkeypatch):
    monkeypatch.setattr(uploads, "MAX_UPLOADS_PER_USER", 1)
    uploads.add_pdf(pdf_bytes(tmp_path, [long_text("cats")], "a.pdf"), "Cats", "u1")
    with pytest.raises(uploads.UploadError, match="up to 1 papers"):
        uploads.add_pdf(pdf_bytes(tmp_path, [long_text("dogs")], "b.pdf"), "Dogs", "u1")
    uploads.add_pdf(pdf_bytes(tmp_path, [long_text("dogs")], "b.pdf"), "Dogs", "u2")  # per user


def test_delete_upload_only_removes_the_owners_paper(tmp_path):
    paper_id = uploads.add_pdf(pdf_bytes(tmp_path, [long_text("cats")]), "Cats", "u1")

    assert uploads.delete_upload(paper_id, "u2") is False
    assert get_chunks(paper_id)
    assert uploads.delete_upload(paper_id, "u1") is True
    assert get_chunks(paper_id) == []


# --- Adding by arXiv ID ----------------------------------------------------------------------

@pytest.fixture
def fake_arxiv(tmp_path, monkeypatch):
    calls = []

    def fetch_metadata(arxiv_id):
        calls.append(arxiv_id)
        if arxiv_id == "9999.99999":
            return None
        return {"arxiv_id": arxiv_id, "title": "Neural Cats", "year": 2019, "category": "cs.NI",
                "pdf_url": f"https://arxiv.org/pdf/{arxiv_id}"}

    monkeypatch.setattr(uploads, "fetch_arxiv_metadata", fetch_metadata)
    monkeypatch.setattr(uploads, "fetch_pdf", lambda url: pdf_bytes(tmp_path, [long_text("neural cats")]))
    return calls


def test_add_arxiv_paper_uses_arxiv_metadata(fake_arxiv):
    result = uploads.add_arxiv_paper("https://arxiv.org/abs/2101.00001v2", "u1")

    assert result == {"status": "added", "title": "Neural Cats"}
    [paper] = uploads.list_uploads("u1")
    assert (paper["arxiv_id"], paper["field"], paper["year"]) == ("2101.00001", "Computer Science", 2019)

    with pytest.raises(uploads.UploadError, match="already added"):
        uploads.add_arxiv_paper("2101.00001", "u1")


def test_add_arxiv_paper_already_in_library(fake_arxiv):
    add_chunks(["lib_0"], ["text"], [{"paper_id": "lib", "title": "Library copy", "page": 1, "source": "library",
                                      "arxiv_id": "2101.00001"}], embed_texts(["text"]))

    assert uploads.add_arxiv_paper("2101.00001", "u1") == {"status": "in_library", "title": "Library copy"}
    assert fake_arxiv == []  # nothing downloaded
    assert uploads.list_uploads("u1") == []


def test_add_arxiv_paper_errors(fake_arxiv):
    with pytest.raises(uploads.UploadError, match="doesn't look like"):
        uploads.add_arxiv_paper("not an id", "u1")
    with pytest.raises(uploads.UploadError, match="no paper"):
        uploads.add_arxiv_paper("9999.99999", "u1")


# --- Search filters --------------------------------------------------------------------------

def test_uploads_without_field_or_year_pass_those_filters(tmp_path):
    unknown = uploads.add_pdf(pdf_bytes(tmp_path, [long_text("cats")], "a.pdf"), "Unknown", "u1")
    tagged = uploads.add_pdf(pdf_bytes(tmp_path, [long_text("cats")] * 2, "b.pdf"), "Tagged", "u1",
                             field="Physics", year=2018)
    vector = embed_texts(["cats"])[0]

    def found(**filters):
        return {row["metadata"]["paper_id"] for row in query_chunks(vector, n_results=10, owner_ids=("u1",), **filters)}

    assert found(fields=["Economics"]) == {unknown}             # tagged Physics: filtered out
    assert found(fields=["Physics"]) == {unknown, tagged}
    assert found(year_range=(2020, None)) == {unknown}          # tagged 2018: filtered out
    assert found(year_range=(2017, 2019)) == {unknown, tagged}
