from types import SimpleNamespace

import pytest

from backend.scripts.eval_retrieval import first_correct_rank, load_questions, summarize


def chunks(*paper_ids):
    return [SimpleNamespace(paper_id=paper_id) for paper_id in paper_ids]


def test_first_correct_rank():
    results = chunks("a", "b", "c", "b")
    assert first_correct_rank(results, lambda c: c.paper_id == "b") == 2
    assert first_correct_rank(results, lambda c: c.paper_id == "z") is None


def test_summarize_hit_rates_and_mrr():
    # ranks: 1st, 2nd, 5th, not found
    summary = summarize([1, 2, 5, None], k=5)

    assert summary["hit@1"] == 0.25
    assert summary["hit@3"] == 0.5
    assert summary["hit@5"] == 0.75
    assert "hit@10" not in summary  # can't measure hit@10 with only 5 results
    assert summary["mrr"] == pytest.approx((1 + 0.5 + 0.2 + 0) / 4)


def test_question_file_is_well_formed():
    questions = load_questions()
    answerable = [q for q in questions if q["type"] != "unanswerable"]
    unanswerable = [q for q in questions if q["type"] == "unanswerable"]
    assert len(answerable) >= 30 and len(unanswerable) >= 10
    for item in answerable:
        assert item["question"] and item["paper_ids"] and item["type"] in {"detail", "topic", "casual"}
    for item in unanswerable:
        # nothing in the library answers these, so there is no correct paper
        assert item["question"] and item["paper_ids"] == [] and item["difficulty"] in {"clear", "near_miss"}
