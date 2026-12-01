# Prints statistics about the paper library stored in Supabase
# Usage (from project root): python -m backend.scripts.corpus_stats
# Connects directly instead of importing backend.rag.store, so the embedding model isn't loaded
import os
from pathlib import Path

import psycopg
from dotenv import load_dotenv
from psycopg import sql

PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")
TABLE = sql.Identifier(os.environ.get("PAPERPRO_TABLE", "chunks"))


def corpus_stats():
    conn = psycopg.connect(os.environ["PAPERPRO_DATABASE_URL"], prepare_threshold=None)

    def run(query):
        return conn.execute(sql.SQL(query).format(table=TABLE)).fetchall()

    chunks, papers, pages, characters, categories = run(
        "select count(*), count(distinct paper_id), count(distinct (paper_id, page)),"
        " coalesce(sum(length(content)), 0), count(distinct metadata->>'category') from {table}"
    )[0]
    print(f"Chunks: {chunks}")
    print(f"Papers: {papers}")
    print(f"Pages: {pages}")
    print(f"Characters: {characters}")
    print(f"Distinct categories: {categories}")

    if papers:
        mean, median, low, high = run(
            "select avg(n), percentile_cont(0.5) within group (order by n), min(n), max(n)"
            " from (select count(*) as n from {table} group by paper_id) per_paper"
        )[0]
        print(f"Chunks per paper: mean {mean:.1f}, median {median:g}, min {low}, max {high}")

    # One row per paper, so papers aren't counted once per chunk
    per_paper = "(select distinct on (paper_id) paper_id, metadata from {table}) papers"
    print("\nPapers per field:")
    for field, count in run(f"select metadata->>'field', count(*) from {per_paper} group by 1 order by 2 desc"):
        print(f"  {str(field):25} {count}")

    print("\nPapers per year:")
    for year, count in run(f"select metadata->>'year', count(*) from {per_paper} group by 1 order by 1"):
        print(f"  {year}  {count}")

    conn.close()


if __name__ == "__main__":
    corpus_stats()
