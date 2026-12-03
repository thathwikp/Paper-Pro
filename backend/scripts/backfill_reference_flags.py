# Tags bibliography chunks already in the database with metadata.is_reference = true, so search
# skips them (new PDFs are tagged by ingest_pdf itself).
#
# Usage (from project root):
#   python -m backend.scripts.backfill_reference_flags                  # dry run: counts + random sample
#   python -m backend.scripts.backfill_reference_flags --threshold 15   # try another threshold
#   python -m backend.scripts.backfill_reference_flags --apply          # write the flags
#
# Re-running with a different threshold is safe: chunks that are no longer flagged get the key removed
import argparse
import random
from collections import Counter

from psycopg import sql

from backend.rag.ingest import REFERENCE_SCORE_THRESHOLD, reference_score
from backend.rag.store import TABLE_NAME, _retry_on_disconnect, _table, get_connection


@_retry_on_disconnect
def load_chunks():
    query = sql.SQL("select id, paper_id, page, content, coalesce((metadata->>'is_reference')::boolean, false) "
                    "from {table}").format(table=_table)
    return get_connection().execute(query).fetchall()


def show_summary(chunks, scores, flagged_ids, threshold, sample_size, seed):
    total, papers = len(chunks), {c[1] for c in chunks}
    print(f"Table '{TABLE_NAME}': {total} chunks from {len(papers)} papers, threshold {threshold}")
    print(f"Flagged as references: {len(flagged_ids)} ({len(flagged_ids) / total:.1%})")

    per_paper = Counter(chunk_id.rsplit("_", 1)[0] for chunk_id in flagged_ids)
    print(f"Papers with no flagged chunk: {len(papers - set(per_paper))}  "
          f"(papers without a reference list, or styles the detector misses)")

    print("\nScore distribution (number of chunks):")
    bands = [(-999, 0), (0, 4), (4, 8), (8, 12), (12, 16), (16, 20), (20, 30), (30, 999)]
    for low, high in bands:
        count = sum(low <= s < high for s in scores.values())
        marker = "  <- flagged" if low >= threshold else ""
        print(f"  {max(low, -99):>4} to {min(high, 999):<4} {count:6}{marker}")

    rng = random.Random(seed)
    by_id = {c[0]: c for c in chunks}
    for label, ids in [("FLAGGED", sorted(flagged_ids)),
                       ("NOT flagged, just below threshold", sorted(i for i, s in scores.items()
                                                                     if threshold - 4 <= s < threshold))]:
        print(f"\n=== Random sample: {label} ===")
        for chunk_id in rng.sample(ids, min(sample_size, len(ids))):
            _, _, page, content, _ = by_id[chunk_id]
            preview = " ".join(content.split())[:160]
            print(f"  [{scores[chunk_id]:5.1f}] {chunk_id} p{page}: {preview}")


@_retry_on_disconnect
def apply_flags(flagged_ids, previously_flagged):
    connection = get_connection()
    to_set = sorted(flagged_ids - previously_flagged)
    to_clear = sorted(previously_flagged - flagged_ids)
    with connection.transaction():
        connection.execute(
            sql.SQL("update {table} set metadata = metadata || '{{\"is_reference\": true}}'::jsonb "
                    "where id = any(%s)").format(table=_table), (to_set,))
        connection.execute(
            sql.SQL("update {table} set metadata = metadata - 'is_reference' where id = any(%s)").format(table=_table),
            (to_clear,))
    print(f"\nApplied: {len(to_set)} newly flagged, {len(to_clear)} unflagged, "
          f"{len(flagged_ids & previously_flagged)} unchanged")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--threshold", type=float, default=REFERENCE_SCORE_THRESHOLD)
    parser.add_argument("--sample", type=int, default=15, help="chunks to show per sample")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--apply", action="store_true", help="write the flags (default is a dry run)")
    args = parser.parse_args()

    chunks = load_chunks()
    scores = {chunk_id: reference_score(content) for chunk_id, _, _, content, _ in chunks}
    flagged = {chunk_id for chunk_id, score in scores.items() if score >= args.threshold}
    show_summary(chunks, scores, flagged, args.threshold, args.sample, args.seed)

    if args.apply:
        apply_flags(flagged, {c[0] for c in chunks if c[4]})
    else:
        print("\nDry run: nothing was written. Re-run with --apply to save these flags.")
