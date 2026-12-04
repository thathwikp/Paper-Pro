import pytest

from backend.rag import build_library
from backend.scripts import download_papers


def test_plan_cells_covers_every_field_category_and_year():
    cells = build_library.plan_cells()
    expected = sum(len(c) for c in build_library.CATEGORIES.values()) * len(build_library.YEARS)

    assert len(cells) == expected
    assert len(set(cells)) == len(cells)
    assert {field for field, _, _ in cells} == set(build_library.CATEGORIES)
    assert {year for _, _, year in cells} == set(build_library.YEARS)


def test_make_query_filters_category_and_year():
    query = build_library.make_query("cs.CL", 2022)
    assert query == "cat:cs.CL AND submittedDate:[202201010000 TO 202212312359]"


def test_strip_version():
    assert download_papers.strip_version("2506.06962v3") == "2506.06962"
    assert download_papers.strip_version("2506.06962") == "2506.06962"


def test_fetch_pdf_rejects_non_pdf(monkeypatch):
    class FakeResponse:
        content = b"<html>Rate exceeded</html>"
        def raise_for_status(self):
            pass

    monkeypatch.setattr(download_papers.requests, "get", lambda *a, **k: FakeResponse())
    with pytest.raises(ValueError):
        download_papers.fetch_pdf("https://arxiv.org/pdf/x")


def test_extra_metadata_is_stored(tmp_path):
    import pymupdf
    from backend.rag import ingest
    from backend.rag.store import delete_paper, get_chunks

    document = pymupdf.open()
    page = document.new_page()
    page.insert_textbox(pymupdf.Rect(40, 40, 550, 800), "Galaxies form in dark matter halos. " * 30, fontsize=10)
    pdf = tmp_path / "g.pdf"
    document.save(pdf)

    paper_id = ingest.ingest_pdf(str(pdf), "Galaxies", extra_metadata={"field": "Astrophysics", "year": 2024})

    metadata = get_chunks(paper_id)[0]["metadata"]
    assert metadata["field"] == "Astrophysics" and metadata["year"] == 2024
    delete_paper(paper_id)


def test_split_evenly_spreads_remainder():
    quotas = build_library.split_evenly(7, ["a", "b", "c"])
    assert quotas == {"a": 3, "b": 2, "c": 2}
    assert build_library.split_evenly(2, ["a", "b", "c"]) == {"a": 1, "b": 1}
    assert build_library.split_evenly(0, ["a"]) == {}


def test_group_deficits_fill_each_field_year_to_target():
    existing = {("Statistics", 2018): 4, ("Statistics", 2020): 12}
    deficits = build_library.group_deficits(existing, target=5, years=[2018, 2020])

    assert deficits[("Statistics", 2018)] == 10 - 4
    assert deficits[("Statistics", 2020)] == 0  # already over target: never negative
    n_cs = len(build_library.CATEGORIES["Computer Science"])
    assert deficits[("Computer Science", 2018)] == 5 * n_cs


def test_download_papers_skips_known_ids(monkeypatch, tmp_path):
    class FakeResult:
        def __init__(self, short_id):
            self.short_id = short_id
            self.title = f"Paper {short_id}"
            self.authors = []
            self.published = type("D", (), {"year": 2020})()
            self.primary_category = "cs.AI"
            self.summary = ""
            self.pdf_url = f"https://arxiv.org/pdf/{short_id}"

        def get_short_id(self):
            return self.short_id

    class FakeClient:
        def __init__(self, **kwargs):
            pass

        def results(self, search, offset=0):
            return iter([FakeResult(f"2001.0000{i}v1") for i in range(1, 8)])

    downloaded = []
    monkeypatch.setattr(download_papers.arxiv, "Client", FakeClient)
    monkeypatch.setattr(download_papers, "fetch_pdf", lambda url: downloaded.append(url) or b"%PDF")
    monkeypatch.setattr(download_papers.time, "sleep", lambda s: None)
    monkeypatch.setattr(download_papers, "PDF_DIR", tmp_path)
    monkeypatch.setattr(download_papers, "MANIFEST_PATH", tmp_path / "manifest.json")

    papers = download_papers.download_papers("q", max_results=2, skip_ids={"2001.00001", "2001.00002"})

    assert [p["arxiv_id"] for p in papers] == ["2001.00003", "2001.00004"]
    assert len(downloaded) == 2  # skipped IDs were never downloaded


def test_search_with_backoff_waits_out_rate_limit():
    import arxiv

    calls, waits = [], []

    def flaky_search(**kwargs):
        calls.append(kwargs)
        if len(calls) < 3:
            raise arxiv.HTTPError("https://export.arxiv.org/api/query", 0, 429)
        return ["paper"]

    result = build_library.search_with_backoff(flaky_search, waits=(1, 2, 3), sleep=waits.append, query="q")
    assert result == ["paper"]
    assert waits == [1, 2]
    assert calls[0] == {"query": "q"}


def test_search_with_backoff_gives_up_and_passes_other_errors():
    import arxiv

    def always_429(**kwargs):
        raise arxiv.HTTPError("u", 0, 429)

    with pytest.raises(build_library.RateLimitedError):
        build_library.search_with_backoff(always_429, waits=(1,), sleep=lambda s: None)

    def not_found(**kwargs):
        raise arxiv.HTTPError("u", 0, 400)

    with pytest.raises(arxiv.HTTPError):  # not a rate limit: no waiting
        build_library.search_with_backoff(not_found, waits=(1,), sleep=lambda s: pytest.fail("slept"))
