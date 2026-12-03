import numpy as np
import pytest

from backend.rag import rerank as rerank_module
from backend.rag.rerank import _zscore, rerank
from backend.rag.retrieve import RetrievedChunk


def chunk(name, cosine):
    return RetrievedChunk(f"{name}_0", name, f"On {name}", 1, f"text about {name}", cosine)


class FakeCrossEncoder:
    """Stands in for the real model: returns preset scores, so blending can be tested exactly."""
    def __init__(self, scores):
        self.scores = scores

    def predict(self, pairs):
        return np.array([self.scores[content] for _, content in pairs])


@pytest.fixture
def fake_model(monkeypatch):
    def install(scores):
        monkeypatch.setattr(rerank_module, "_get_model", lambda: FakeCrossEncoder(scores))
    return install


def test_zscore():
    assert np.allclose(_zscore([1, 2, 3]), [-1.2247, 0, 1.2247], atol=1e-4)
    assert list(_zscore([5.0])) == [0.0]  # one value: no spread, no division by zero


def test_weight_one_is_pure_cross_encoder_order(fake_model):
    fake_model({"text about a": -5.0, "text about b": 1.0, "text about c": 8.0})
    chunks = [chunk("a", 0.9), chunk("b", 0.8), chunk("c", 0.7)]

    assert [c.paper_id for c in rerank("q", chunks, weight=1.0)] == ["c", "b", "a"]


def test_weight_zero_keeps_dense_order_but_records_scores(fake_model):
    fake_model({"text about a": -5.0, "text about b": 1.0, "text about c": 8.0})
    result = rerank("q", [chunk("a", 0.9), chunk("b", 0.8), chunk("c", 0.7)], weight=0.0)

    assert [c.paper_id for c in result] == ["a", "b", "c"]
    assert [c.rerank_score for c in result] == [-5.0, 1.0, 8.0]
    assert [c.score for c in result] == [0.9, 0.8, 0.7]  # cosine similarity is untouched


def test_blend_lets_a_strong_cross_encoder_score_overturn_a_small_cosine_gap(fake_model):
    # a and b are nearly tied on cosine; the cross-encoder strongly prefers b
    fake_model({"text about a": -3.0, "text about b": 6.0, "text about c": -4.0})
    chunks = [chunk("a", 0.71), chunk("b", 0.70), chunk("c", 0.40)]

    assert [c.paper_id for c in rerank("q", chunks, weight=0.3)][0] == "b"


def test_rerank_empty_list():
    assert rerank("q", []) == []


def test_real_cross_encoder_prefers_the_answering_passage():
    question = "At what temperature does water boil at sea level?"
    answer = "At sea level, pure water boils at 100 degrees Celsius (212 degrees Fahrenheit)."
    topical = "Water is a molecule made of two hydrogen atoms and one oxygen atom."
    candidates = [RetrievedChunk("topical_0", "topical", "", 1, topical, 0.8),
                  RetrievedChunk("answer_0", "answer", "", 1, answer, 0.8)]

    result = rerank(question, candidates, weight=1.0)

    assert result[0].paper_id == "answer"
    assert result[0].rerank_score > result[1].rerank_score
