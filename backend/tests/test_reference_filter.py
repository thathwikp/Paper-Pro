import json
from pathlib import Path

import pymupdf
import pytest

from backend.rag.ingest import REFERENCE_SCORE_THRESHOLD, ingest_pdf, is_reference_chunk, reference_score
from backend.rag.retrieve import retrieve
from backend.rag.store import add_chunks, delete_all, embed_texts, get_chunks
from backend.scripts.backfill_reference_flags import apply_flags, load_chunks

# Real chunks from the library (see the "source" field in the file)
FIXTURE = json.loads((Path(__file__).parent / "data" / "reference_chunks.json").read_text(encoding="utf-8"))
REFERENCES = FIXTURE["references"]
PARAGRAPHS = FIXTURE["paragraphs_with_citations"]


# --- Detector (no database) ---

@pytest.mark.parametrize("chunk", REFERENCES, ids=[c["id"] for c in REFERENCES])
def test_bibliography_chunks_are_flagged(chunk):
    assert is_reference_chunk(chunk["text"])


@pytest.mark.parametrize("chunk", PARAGRAPHS, ids=[c["id"] for c in PARAGRAPHS])
def test_paragraphs_with_citations_are_not_flagged(chunk):
    assert not is_reference_chunk(chunk["text"])


def test_clear_margin_between_references_and_prose():
    # Not just on the right side of the threshold: far from it, so small tweaks won't flip them
    assert min(reference_score(c["text"]) for c in REFERENCES) > 2 * REFERENCE_SCORE_THRESHOLD
    assert max(reference_score(c["text"]) for c in PARAGRAPHS) < REFERENCE_SCORE_THRESHOLD / 2


def test_author_year_reference_style_is_flagged():
    text = ("Jurado, K., Ludvigson, S. C., & Ng, S. (2015). Measuring uncertainty. American Economic Review, "
            "105(3), 1177-1216.\nKargin, V. (2015). On estimation in volatility models. Journal of Financial "
            "Econometrics, 13(2):245-270.\nMartin, R. A. (2021). PyPortfolioOpt: Portfolio optimization in Python. "
            "Journal of Open Source Software, 6(61):3066.\nSesia, M., Katsevich, E., Bates, S., Candes, E., and "
            "Sabatti, C. (2020). Multi-resolution localization of causal variants. PNAS, 117(40):24117-24126.")
    assert is_reference_chunk(text)


def test_plain_prose_scores_zero():
    assert reference_score("The model is trained on noisy images and evaluated on a held-out test set.") == 0


# --- Database: filtering, ingest tagging, backfill ---

STAR_TEXT = "Stars form when clouds of hydrogen gas collapse under gravity and ignite nuclear fusion."
# A bibliography about stars: topically close to the question but contains no answer
STAR_REFERENCES = (
    "[1] A. B. Smith and C. D. Jones, Star formation in molecular clouds, Astrophys. J. 812, 45 (2015).\n"
    "[2] E. F. Lee, Nuclear fusion ignition in protostars, Mon. Not. R. Astron. Soc. 455, 1201 (2016).\n"
    "[3] G. H. Kim, Gravitational collapse of hydrogen clouds, Phys. Rev. D 98, 043509 (2018).\n"
    "[4] I. J. Park, Stellar ignition, Astron. Astrophys. 610, A12 (2018). doi:10.1051/0004-6361/201731"
)
QUESTION = "How do stars ignite?"


@pytest.fixture(autouse=True)
def library():
    delete_all()
    texts = [STAR_TEXT, STAR_REFERENCES]
    metadata = [{"paper_id": "stars", "title": "On stars", "page": page, "source": "library"} for page in (1, 9)]
    add_chunks(["stars_0", "stars_1"], texts, metadata, embed_texts(texts))
    yield


def flag_references_in_test_table():
    chunks = load_chunks()
    apply_flags({c[0] for c in chunks if is_reference_chunk(c[3])}, {c[0] for c in chunks if c[4]})


def test_unflagged_chunks_are_still_searched():
    # Before any flags exist, nothing is hidden
    assert {r.chunk_id for r in retrieve(QUESTION, k=5)} == {"stars_0", "stars_1"}


def test_backfill_flags_reference_chunk_and_search_skips_it():
    flag_references_in_test_table()

    assert [r.chunk_id for r in retrieve(QUESTION, k=5)] == ["stars_0"]
    assert {r.chunk_id for r in retrieve(QUESTION, k=5, include_references=True)} == {"stars_0", "stars_1"}
    assert {r.chunk_id for r in retrieve(QUESTION, k=5, rerank=True)} == {"stars_0"}


def test_backfill_can_be_undone_with_a_higher_threshold():
    flag_references_in_test_table()
    apply_flags(set(), {"stars_1"})  # e.g. re-run with a threshold nothing reaches

    stored = {c["id"]: c["metadata"] for c in get_chunks("stars")}
    assert "is_reference" not in stored["stars_1"]
    assert len(retrieve(QUESTION, k=5)) == 2


def test_ingest_tags_reference_pages(tmp_path):
    path = tmp_path / "paper.pdf"
    document = pymupdf.open()
    prose = " ".join(f"Sentence {i} explains how volcanic eruptions are driven by magma pressure." for i in range(12))
    for text in (prose, STAR_REFERENCES):
        document.new_page().insert_textbox(pymupdf.Rect(40, 40, 550, 800), text, fontsize=10)
    document.save(path)
    document.close()

    paper_id = ingest_pdf(str(path), title="Volcanoes")
    flags = {c["metadata"]["page"]: c["metadata"]["is_reference"] for c in get_chunks(paper_id)}

    assert flags == {1: False, 2: True}
