# Measures retrieval quality on a fixed set of questions with known answer papers
# Usage (from project root): python -m backend.scripts.eval_retrieval [--k 10] [--label baseline] [--show-misses]
#                             [--filter-by-field] [--max-per-paper N] [--expand N] [--rerank [--rerank-weight W]] [--candidate-pool N]
#
# Metrics (paper-level: a question counts as answered if ANY chunk from a correct paper is retrieved):
#   hit@k  share of questions whose correct paper appears in the top k results
#   MRR    mean reciprocal rank: average of 1/rank of the first correct result (0 if not found).
#          Rank 1 -> 1.0, rank 2 -> 0.5, rank 5 -> 0.2. Rewards putting the right paper near the top
# Stricter page-level metrics: "detail" questions also list the page the answer came from
# ("pages": [[paper_id, page], ...]); a page hit needs a chunk from that exact page.
# This matters for generation later, where the LLM needs the actual passage, not just the paper
# Diversity: papers@5 = average number of distinct papers in the top 5 (what max_per_paper buys)
# Relevance gate (Step 6): "unanswerable" questions (nothing in the library answers them) should get
# NO results. Ranking metrics use only the answerable questions, so they stay comparable with earlier
# runs; an answerable question that gets no results counts as not found.
#   reject_rate   share of unanswerable questions correctly given no results (higher is better),
#                 also split into clearly off-topic ("clear") and same-field "near_miss" questions
#   reject_covered_topic  "covered_topic" questions: the library has a related paper that doesn't answer
#                 the specific question (e.g. a CRISPR paper, but not about human embryos). A passage-level
#                 gate can't tell these apart, so they are reported separately and kept out of reject_rate
#   false_reject  share of answerable questions wrongly given no results (lower is better)
#
# Question sets: retrieval_questions.jsonl is the current pool (v2: 60 answerable questions, covering
# the 1,485-paper library). retrieval_questions_v1.jsonl is the original 40-question pool, kept unchanged
# so old runs can be reproduced (--questions v1). Each run records its set in the question_set column
import argparse
import csv
import json
import statistics
import time
from datetime import datetime
from pathlib import Path

EVAL_DIR = Path(__file__).resolve().parents[1] / "eval"
QUESTION_SETS = {"v2": EVAL_DIR / "retrieval_questions.jsonl", "v1": EVAL_DIR / "retrieval_questions_v1.jsonl"}
CURRENT_QUESTION_SET = "v2"
QUESTIONS_PATH = QUESTION_SETS[CURRENT_QUESTION_SET]
RESULTS_PATH = EVAL_DIR / "results.csv"
HIT_KS = (1, 3, 5, 10)


def load_questions(path=QUESTIONS_PATH):
    with open(path, encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


# Rank (1-based) of the first result matching is_correct, or None if none was retrieved
def first_correct_rank(results, is_correct):
    for rank, chunk in enumerate(results, start=1):
        if is_correct(chunk):
            return rank
    return None


def summarize(ranks, k, prefix=""):
    summary = {f"{prefix}hit@{n}": sum(r is not None and r <= n for r in ranks) / len(ranks)
               for n in HIT_KS if n <= k}
    summary[f"{prefix}mrr"] = statistics.mean(1 / r if r else 0 for r in ranks)
    return summary


def print_row(name, summary, n):
    print(f"  {name:8} " + "  ".join(f"{metric} {value:.3f}" for metric, value in summary.items()) + f"  (n={n})")


def evaluate(k=10, label="", show_misses=False, save=True, filter_by_field=False,
             question_set=CURRENT_QUESTION_SET, **retrieve_kwargs):
    from backend.rag.retrieve import retrieve  # imported late: loads the embedding model

    all_questions = load_questions(QUESTION_SETS[question_set])
    print(f"Question set {question_set} ({QUESTION_SETS[question_set].name})")
    questions = [q for q in all_questions if q["type"] in ("detail", "topic")]
    unanswerable = [q for q in all_questions if q["type"] == "unanswerable"]
    # Answerable questions phrased like a user would ("does your pupil get bigger when you think hard?").
    # Only used to check the gate doesn't reject them; kept out of the ranking metrics for comparability
    casual = [q for q in all_questions if q["type"] == "casual"]
    ranks, page_ranks, latencies, misses = [], [], [], []
    distinct_papers, context_chars = [], []
    false_rejects, wrongly_answered = [], []

    def run(item):
        start = time.perf_counter()
        # filter_by_field simulates a user restricting the search to the question's field
        use_field = filter_by_field and item["field"]
        kwargs = {**retrieve_kwargs, "fields": [item["field"]]} if use_field else retrieve_kwargs
        results = retrieve(item["question"], k=k, **kwargs)
        latencies.append(time.perf_counter() - start)
        return results

    for item in questions:
        results = run(item)
        if not results:
            false_rejects.append(item)  # the gate said "not in the library" for an answerable question

        distinct_papers.append(len({chunk.paper_id for chunk in results[:5]}))
        context_chars.append(statistics.mean(len(chunk.context) for chunk in results) if results else 0)

        papers = set(item["paper_ids"])
        rank = first_correct_rank(results, lambda chunk: chunk.paper_id in papers)
        ranks.append(rank)

        page_rank = None
        if "pages" in item:
            pages = {tuple(pair) for pair in item["pages"]}
            page_rank = first_correct_rank(results, lambda chunk: (chunk.paper_id, chunk.page) in pages)
            page_ranks.append(page_rank)

        if rank != 1 or ("pages" in item and page_rank != 1):
            misses.append((item, rank, page_rank, results))

    # Paper-level overall and by question type, then page-level for detail questions
    summary = summarize(ranks, k)
    print(f"\n{len(questions)} questions, k={k}  {label}")
    print("Paper level:")
    print_row("overall", summary, len(ranks))
    for kind in sorted({q["type"] for q in questions}):
        kind_ranks = [r for r, q in zip(ranks, questions) if q["type"] == kind]
        print_row(kind, summarize(kind_ranks, k), len(kind_ranks))
    if page_ranks:
        page_summary = summarize(page_ranks, k, prefix="page_")
        summary.update(page_summary)
        print("Page level (detail questions):")
        print_row("overall", page_summary, len(page_ranks))
    summary["papers@5"] = statistics.mean(distinct_papers)
    print(f"Diversity: papers@5 {summary['papers@5']:.2f}   "
          f"avg context {statistics.mean(context_chars):.0f} chars/result")

    # Unanswerable questions: the right answer is no results at all
    rejected = {"clear": [], "near_miss": [], "covered_topic": []}
    for item in unanswerable:
        results = run(item)
        rejected[item["difficulty"]].append(not results)
        if results:
            wrongly_answered.append((item, results))
    casual_rejects, casual_ranks = [], []
    for item in casual:
        results = run(item)
        if not results:
            casual_rejects.append(item)
        papers = set(item["paper_ids"])
        casual_ranks.append(first_correct_rank(results, lambda chunk: chunk.paper_id in papers))
    if unanswerable:
        summary["reject_rate"] = statistics.mean(rejected["clear"] + rejected["near_miss"])
        summary["reject_clear"] = statistics.mean(rejected["clear"])
        summary["reject_near_miss"] = statistics.mean(rejected["near_miss"])
        covered_note = ""
        if rejected["covered_topic"]:
            summary["reject_covered_topic"] = statistics.mean(rejected["covered_topic"])
            covered_note = (f"; covered topic {summary['reject_covered_topic']:.0%} "
                            f"of {len(rejected['covered_topic'])}, not in the rate")
        summary["false_reject"] = len(false_rejects) / len(questions)
        scored = len(rejected["clear"]) + len(rejected["near_miss"])
        print(f"Relevance gate: rejected {summary['reject_rate']:.0%} of {scored} unanswerable "
              f"(clear {summary['reject_clear']:.0%}, near miss {summary['reject_near_miss']:.0%}{covered_note}); "
              f"wrongly rejected {len(false_rejects)}/{len(questions)} answerable")
    if casual:
        summary["false_reject_casual"] = len(casual_rejects) / len(casual)
        summary["casual_hit@5"] = statistics.mean(r is not None and r <= 5 for r in casual_ranks)
        print(f"Casual phrasing: wrongly rejected {len(casual_rejects)}/{len(casual)}, "
              f"right paper in top 5 for {summary['casual_hit@5']:.0%}")
    false_rejects += casual_rejects
    print(f"Median latency {statistics.median(latencies) * 1000:.0f} ms")

    if show_misses:
        for item in false_rejects:
            print(f"\n  [WRONGLY REJECTED] {item['question']}")
        gated = retrieve_kwargs.get("min_cosine") is not None or retrieve_kwargs.get("min_rerank_score") is not None
        for item, results in (wrongly_answered if gated else []):
            best_rr = max((c.rerank_score for c in results if c.rerank_score is not None), default=None)
            rr_note = f"  rr {best_rr:.2f}" if best_rr is not None else ""
            print(f"\n  [UNANSWERABLE BUT NOT REJECTED, {item['difficulty']}] {item['question']}")
            print(f"      best cos {max(c.score for c in results):.3f}{rr_note}  {results[0].title[:70]}")
        print("\nNot ranked first (paper rank / page rank):")
        for item, rank, page_rank, results in misses:
            page_note = f" / page {page_rank or 'not found'}" if "pages" in item else ""
            print(f"\n  [paper {rank or 'not found'}{page_note}] {item['question']}")
            for chunk in results[:3]:
                rerank_note = f" rr {chunk.rerank_score:6.2f}" if chunk.rerank_score is not None else ""
                print(f"      {chunk.score:.3f}{rerank_note}  p{chunk.page:<3} {chunk.title[:70]}")

    # Append to a CSV so every step's numbers can be compared later
    if save:
        append_result({
            "timestamp": datetime.now().isoformat(timespec="seconds"), "label": label,
            "question_set": question_set, "k": k,
            "n": len(questions), **{name: f"{value:.3f}" for name, value in summary.items()},
            "median_ms": f"{statistics.median(latencies) * 1000:.0f}",
            "avg_context_chars": f"{statistics.mean(context_chars):.0f}",
            # settings, so each row says how it was produced
            "filter_by_field": filter_by_field,
            "max_per_paper": retrieve_kwargs.get("max_per_paper"),
            "expand": retrieve_kwargs.get("expand_neighbors", 0),
            "rerank": retrieve_kwargs.get("rerank", False),
            # candidates fetched for reranking / the cap (older rows used rerank_candidates or 10 x k instead)
            "candidate_pool": (retrieve_kwargs["candidate_pool"]
                               if retrieve_kwargs.get("rerank") or retrieve_kwargs.get("max_per_paper") is not None
                               or retrieve_kwargs.get("expand_neighbors", 0) > 0 else ""),
            "rerank_weight": retrieve_kwargs["rerank_weight"] if retrieve_kwargs.get("rerank") else "",
            "min_cosine": "" if retrieve_kwargs.get("min_cosine") is None else retrieve_kwargs["min_cosine"],
            "min_rerank_score": ("" if retrieve_kwargs.get("min_rerank_score") is None
                                 else retrieve_kwargs["min_rerank_score"]),
        })
    return summary


# Add one run to results.csv. Rewrites the (small) file so new metric columns can be added
# later without losing earlier runs; old rows get blanks in columns they didn't have
def append_result(row, path=RESULTS_PATH):
    rows = []
    if path.exists():
        with open(path, newline="", encoding="utf-8") as file:
            rows = list(csv.DictReader(file))
    columns = list(dict.fromkeys([*(rows[0].keys() if rows else []), *row.keys()]))
    rows.append(row)
    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=columns, restval="")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--k", type=int, default=10, help="number of chunks to retrieve per question")
    parser.add_argument("--label", default="", help="name for this run in results.csv, e.g. 'baseline'")
    parser.add_argument("--show-misses", action="store_true", help="print questions not answered at rank 1")
    parser.add_argument("--filter-by-field", action="store_true",
                        help="restrict each question to its own field (simulates a field filter in the UI)")
    parser.add_argument("--max-per-paper", type=int, help="at most N chunks per paper (default: no cap)")
    parser.add_argument("--expand", type=int, default=0, help="attach N neighbouring chunks on each side")
    parser.add_argument("--rerank", action="store_true", help="re-order candidates with the cross-encoder")
    parser.add_argument("--candidate-pool", type=int, default=50,
                        help="dense-search candidates to rerank / choose from when reranking or capping")
    parser.add_argument("--rerank-weight", type=float, default=0.3,
                        help="share of the order from the cross-encoder (1.0 = cross-encoder only)")
    parser.add_argument("--min-cosine", type=float, help="relevance gate on the best cosine, e.g. 0.5")
    parser.add_argument("--min-rerank-score", type=float,
                        help="relevance gate on the best cross-encoder score, e.g. 0 (needs --rerank)")
    parser.add_argument("--no-save", action="store_true", help="don't append to results.csv")
    parser.add_argument("--questions", choices=sorted(QUESTION_SETS), default=CURRENT_QUESTION_SET,
                        help="question set: v2 (current, 60 answerable) or v1 (original 40)")
    args = parser.parse_args()
    evaluate(args.k, args.label, args.show_misses, save=not args.no_save, filter_by_field=args.filter_by_field,
             question_set=args.questions,
             max_per_paper=args.max_per_paper, expand_neighbors=args.expand,
             rerank=args.rerank, candidate_pool=args.candidate_pool,
             rerank_weight=args.rerank_weight, min_cosine=args.min_cosine, min_rerank_score=args.min_rerank_score)
