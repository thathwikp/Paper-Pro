# Re-orders retrieved chunks with a cross-encoder, a slower but more accurate relevance model
#
# Bi-encoder vs cross-encoder:
#   - The embedding model (bi-encoder, all-MiniLM-L6-v2) turns the question and each chunk into
#     vectors SEPARATELY. Chunk vectors can be computed once at ingest time and searched in
#     milliseconds, but the question and chunk never "see" each other: the model has to compress a
#     whole chunk into 384 numbers before knowing what will be asked.
#   - A cross-encoder reads the question and ONE chunk TOGETHER as a single input and outputs a
#     relevance score. Every word of the question can attend to every word of the chunk, so it is
#     much better at telling "answers the question" from "is about the same topic". But nothing can
#     be precomputed: scoring means one model run per (question, chunk) pair, at query time.
# So we use both: the fast bi-encoder narrows 25k chunks to ~30 candidates, then the cross-encoder
# re-orders just those ("retrieve, then rerank").
#
# ms-marco-MiniLM-L-6-v2 was trained on MS MARCO (Bing queries + the passages that answered them).
# Its scores are raw logits: higher = more relevant, but the scale is arbitrary (roughly -11 to +10)
# and they are NOT probabilities or cosine similarities, so don't compare them with .score.
#
# Why we BLEND instead of trusting the cross-encoder alone: on our eval it strongly prefers chunks
# that repeat the question's words, which on arXiv means the title/abstract chunk on page 1.
# Alone it found the right paper every time and put the answer passage in the top 5 more often,
# but pushed the exact passage off rank 1. Blending with the dense score kept the top-5 gain and
# also improved rank 1 (see the Step 5 notebook section and docs/issues_log.md).
from functools import lru_cache

import numpy as np

RERANK_MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"

# Share of the final ordering that comes from the cross-encoder (the rest is dense cosine).
# 1.0 = cross-encoder only, 0.0 = dense order unchanged. 0.3 was best on our eval set, but that set
# has only 14 page-labelled questions (one question = 0.07 in page hit@1), so treat it as a rough choice
RERANK_WEIGHT = 0.3


# Loaded on first use (and only once), so code that never reranks doesn't pay the ~5 s load time
@lru_cache(maxsize=1)
def _get_model():
    from sentence_transformers import CrossEncoder
    return CrossEncoder(RERANK_MODEL_NAME)


# Standardise scores within one query: subtract the mean, divide by the spread.
# The two models score on different scales (cosine ~0-1, cross-encoder ~-11..+10), so they must be
# put on a common scale before they can be added. With a single chunk every z-score is 0
def _zscore(values):
    values = np.asarray(values, dtype=float)
    spread = values.std()
    return (values - values.mean()) / spread if spread > 0 else np.zeros_like(values)


# Score every chunk against the question and return them best-first by the blended score.
# The cosine similarity stays in .score; the raw cross-encoder score goes in .rerank_score
def rerank(question, chunks, weight=RERANK_WEIGHT):
    if not chunks:
        return []
    # The model reads at most 512 tokens per pair (question + chunk); our ~1000-char chunks fit
    cross_scores = _get_model().predict([(question, chunk.content) for chunk in chunks])
    for chunk, score in zip(chunks, cross_scores):
        chunk.rerank_score = float(score)

    blended = weight * _zscore(cross_scores) + (1 - weight) * _zscore([chunk.score for chunk in chunks])
    order = np.argsort(-blended, kind="stable")  # ties keep the dense order
    return [chunks[i] for i in order]
