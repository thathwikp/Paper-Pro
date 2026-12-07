import pytest

from backend.rag.retrieve import RetrievedChunk, chunk_index, merge_overlapping, retrieve, select_diverse
from backend.rag.store import add_chunks, delete_all, embed_texts

# Three tiny "papers" on clearly different topics
TEXTS = {
    "cats": "Cats are small domesticated felines that purr, hunt mice and sleep most of the day.",
    "stars": "Stars form when clouds of hydrogen gas collapse under gravity and ignite nuclear fusion.",
    "bonds": "Bond prices fall when interest rates rise, because existing coupons become less attractive.",
}
FIELDS = {"cats": "Quantitative Biology", "stars": "Astrophysics", "bonds": "Economics"}
YEARS = {"cats": 2018, "stars": 2022, "bonds": 2024}

# A 4-chunk paper whose consecutive chunks overlap by 30 chars, like the real splitter output.
# Year 2020 and its topic keep it out of the single-chunk tests above.
VOLCANO_PIECES = [
    "Volcanoes erupt when molten magma rises through cracks in the crust of the Earth. ",
    "Pressure in the magma chamber builds as dissolved gases expand near the surface. ",
    "Explosive eruptions eject towering ash columns high into the stratosphere. ",
    "Lava flows cool into basalt rock and slowly build up new land over centuries. ",
]
OVERLAP = 30
VOLCANO_CHUNKS = [VOLCANO_PIECES[0]] + [
    VOLCANO_PIECES[i - 1][-OVERLAP:] + VOLCANO_PIECES[i] for i in range(1, len(VOLCANO_PIECES))
]
VOLCANO_QUERY = "volcanic eruptions, magma and lava"


@pytest.fixture(autouse=True)
def library():
    delete_all()
    ids = [f"{topic}_0" for topic in TEXTS]
    metadata = [
        {"paper_id": topic, "title": f"On {topic}", "page": 1, "source": "library", "arxiv_id": f"0000.{i}",
         "field": FIELDS[topic], "year": YEARS[topic]}
        for i, topic in enumerate(TEXTS)
    ]
    add_chunks(ids, list(TEXTS.values()), metadata, embed_texts(list(TEXTS.values())))

    volcano_ids = [f"volcano_{i}" for i in range(len(VOLCANO_CHUNKS))]
    volcano_metadata = [
        {"paper_id": "volcano", "title": "On volcanoes", "page": 1, "source": "library",
         "field": "Physics", "year": 2020}
    ] * len(VOLCANO_CHUNKS)
    add_chunks(volcano_ids, VOLCANO_CHUNKS, volcano_metadata, embed_texts(VOLCANO_CHUNKS))
    yield


def test_returns_most_relevant_chunk_first():
    results = retrieve("How do stars ignite?", k=3)

    assert [r.paper_id for r in results][0] == "stars"
    assert all(isinstance(r, RetrievedChunk) for r in results)


def test_scores_are_similarities_sorted_best_first():
    results = retrieve("Why do bond prices drop when rates go up?", k=3)
    scores = [r.score for r in results]

    assert scores == sorted(scores, reverse=True)
    assert -1 <= scores[-1] <= scores[0] <= 1


def test_respects_k_and_owner_filter():
    assert len(retrieve("cats", k=2)) == 2
    assert retrieve("cats", k=3, owner_ids=("someone_else",)) == []


def test_citation_and_metadata():
    top = retrieve("purring felines", k=1)[0]

    assert top.citation() == "On cats (arXiv:0000.0), p. 1"
    assert top.metadata["arxiv_id"] == "0000.0"
    assert "paper_id" not in top.metadata  # promoted to its own field


def test_field_filter():
    # "stars" would win without the filter; with it, only the Economics paper may come back
    results = retrieve("How do stars ignite?", k=3, fields=["Economics"])
    assert [r.paper_id for r in results] == ["bonds"]

    both = retrieve("How do stars ignite?", k=3, fields=["Economics", "Astrophysics"])
    assert {r.paper_id for r in both} == {"stars", "bonds"}


def test_year_range_filter_is_inclusive_and_open_ended():
    assert {r.paper_id for r in retrieve("science", k=3, year_range=(2022, 2024))} == {"stars", "bonds"}
    assert {r.paper_id for r in retrieve("science", k=3, year_range=(None, 2018))} == {"cats"}
    assert {r.paper_id for r in retrieve("science", k=3, year_range=(2023, None))} == {"bonds"}


def test_paper_ids_filter_combined_with_other_filters():
    assert [r.paper_id for r in retrieve("science", k=3, paper_ids=["cats", "stars"], fields=["Astrophysics"])] == ["stars"]
    assert retrieve("science", k=3, paper_ids=["cats"], year_range=(2020, None)) == []


def test_iterative_scan_is_enabled():
    from backend.rag.store import get_connection

    # Without this, HNSW + a selective filter can silently return fewer than k rows
    assert get_connection().execute("show hnsw.iterative_scan").fetchone()[0] == "relaxed_order"


# --- Step 4: diversity and context expansion ---

def fake_chunk(paper_id, index, score):
    return RetrievedChunk(f"{paper_id}_{index}", paper_id, f"On {paper_id}", 1, "text", score)


def test_chunk_index():
    assert chunk_index("96b433e430eb_14") == 14


def test_select_diverse_caps_chunks_per_paper_and_keeps_score_order():
    candidates = [fake_chunk("a", 0, 0.9), fake_chunk("a", 5, 0.8), fake_chunk("a", 9, 0.7),
                  fake_chunk("b", 0, 0.6), fake_chunk("c", 0, 0.5)]
    chosen = select_diverse(candidates, k=3, max_per_paper=1)

    assert [c.chunk_id for c in chosen] == ["a_0", "b_0", "c_0"]


def test_select_diverse_backfills_when_too_few_papers():
    candidates = [fake_chunk("a", i, 0.9 - i / 10) for i in range(0, 10, 3)]  # one paper only
    chosen = select_diverse(candidates, k=3, max_per_paper=1)

    assert [c.chunk_id for c in chosen] == ["a_0", "a_3", "a_6"]  # best skipped chunks fill the slots


def test_select_diverse_puts_backfill_after_other_papers():
    # a_1 scores higher than b_0, but it was only taken as backfill, so it must stay below b_0
    candidates = [fake_chunk("a", 0, 0.9), fake_chunk("a", 1, 0.8), fake_chunk("b", 0, 0.5)]
    chosen = select_diverse(candidates, k=3, max_per_paper=1)

    assert [c.chunk_id for c in chosen] == ["a_0", "b_0", "a_1"]


def test_select_diverse_skips_neighbours_of_selected_chunks():
    candidates = [fake_chunk("a", 5, 0.9), fake_chunk("a", 6, 0.8), fake_chunk("a", 4, 0.7),
                  fake_chunk("a", 7, 0.6), fake_chunk("b", 5, 0.5)]
    chosen = select_diverse(candidates, k=3, skip_within=1)

    # a_6 and a_4 are inside a_5's +-1 window; a_7 and b_5 are not
    assert [c.chunk_id for c in chosen] == ["a_5", "a_7", "b_5"]


def test_merge_overlapping():
    assert merge_overlapping("the quick brown fox jumps over", "fox jumps over the lazy dog",
                             min_overlap=5) == "the quick brown fox jumps over the lazy dog"
    assert merge_overlapping("first part.", "second part.") == "first part.\nsecond part."  # no overlap
    assert merge_overlapping("a long sentence here", "sentence") == "a long sentence here"  # contained


def test_max_per_paper_returns_distinct_papers():
    uncapped = retrieve(VOLCANO_QUERY, k=3)
    capped = retrieve(VOLCANO_QUERY, k=3, max_per_paper=1)

    assert [r.paper_id for r in uncapped] == ["volcano"] * 3
    assert capped[0].paper_id == "volcano"
    assert len({r.paper_id for r in capped}) == 3


def test_cap_backfills_when_filtered_to_one_paper():
    results = retrieve(VOLCANO_QUERY, k=3, paper_ids=["volcano"], max_per_paper=1)
    assert [r.paper_id for r in results] == ["volcano"] * 3


def test_expand_neighbors_stitches_context_without_repeating_overlap():
    top = retrieve("ash columns reaching the stratosphere", k=1, paper_ids=["volcano"], expand_neighbors=1)[0]

    assert top.chunk_id == "volcano_2"
    assert top.content == VOLCANO_CHUNKS[2]  # the matched chunk is unchanged
    # chunks 1, 2, 3 stitched together; each overlap appears once
    assert top.context == VOLCANO_PIECES[0][-OVERLAP:] + "".join(VOLCANO_PIECES[1:])


def test_expand_neighbors_skips_adjacent_results():
    results = retrieve(VOLCANO_QUERY, k=2, paper_ids=["volcano"], expand_neighbors=1)
    first, second = (chunk_index(r.chunk_id) for r in results)

    assert abs(first - second) > 1  # an adjacent chunk would already be inside the other's context


def test_context_equals_content_without_expansion():
    assert all(r.context == r.content for r in retrieve(VOLCANO_QUERY, k=3))


# --- Step 5: reranking ---

def test_rerank_scores_candidates_and_still_returns_k():
    plain = retrieve(VOLCANO_QUERY, k=2)
    reranked = retrieve(VOLCANO_QUERY, k=2, rerank=True)

    assert all(r.rerank_score is None for r in plain)
    assert len(reranked) == 2
    assert all(r.rerank_score is not None for r in reranked)


# --- Step 6: relevance gate ---

OFF_TOPIC = "How do I fix a leaking kitchen faucet?"


def test_cosine_gate_returns_nothing_when_best_match_is_weak():
    assert retrieve(OFF_TOPIC, k=3, min_cosine=0.5) == []
    assert [r.paper_id for r in retrieve("How do stars ignite?", k=1, min_cosine=0.5)] == ["stars"]


def test_rerank_gate_returns_nothing_for_off_topic_question():
    assert retrieve(OFF_TOPIC, k=3, rerank=True, min_rerank_score=0.0) == []
    # an answerable question still gets its full k results, weak ones included
    assert len(retrieve("How do stars ignite?", k=3, rerank=True, min_rerank_score=0.0)) == 3


def test_combined_gate_keeps_question_if_either_model_is_confident():
    # min_cosine=-1 is always met, so the off-topic question survives even though the cross-encoder rejects it
    assert retrieve(OFF_TOPIC, k=3, rerank=True, min_rerank_score=0.0, min_cosine=-1.0) != []
    # both thresholds out of reach: rejected
    assert retrieve(OFF_TOPIC, k=3, rerank=True, min_rerank_score=0.0, min_cosine=0.99) == []


def test_rerank_gate_needs_rerank():
    with pytest.raises(ValueError):
        retrieve("How do stars ignite?", min_rerank_score=0.0)


def test_candidate_pool_does_not_grow_with_k(monkeypatch):
    from backend.rag import retrieve as retrieve_module

    requested = []
    real_query = retrieve_module.query_chunks
    monkeypatch.setattr(retrieve_module, "query_chunks",
                        lambda *args, **kwargs: requested.append(kwargs["n_results"]) or real_query(*args, **kwargs))

    for k in (3, 5, 10):
        retrieve("How do stars ignite?", k=k, rerank=True, max_per_paper=2, expand_neighbors=1)
    retrieve("How do stars ignite?", k=80, max_per_paper=2)  # k above the pool: fetch k
    retrieve("How do stars ignite?", k=3)  # plain dense search: no over-fetching

    pool = retrieve_module.CANDIDATE_POOL
    assert requested == [pool, pool, pool, 80, 3]


def test_rerank_combines_with_filters():
    results = retrieve("How do stars ignite?", k=3, rerank=True, fields=["Economics"])
    assert [r.paper_id for r in results] == ["bonds"]
