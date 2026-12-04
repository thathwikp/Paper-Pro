# One-time migration: store embeddings as halfvec (16-bit) instead of vector (32-bit), halving the size
# of the embeddings and their HNSW index. Run once per table; tables already on halfvec are skipped.
# Usage (from project root): python -m backend.scripts.migrate_to_halfvec [--tables chunks chunks_test] [--dry-run]
#
# Order matters for disk space on a database that is already near its quota:
#   1. drop the HNSW index (frees its space at once)
#   2. ALTER COLUMN ... TYPE halfvec, which rewrites the table into a compact copy (no bloat left behind)
#   3. rebuild the HNSW index on the halfvec column
# Steps 1 and 2 share a transaction, so a failure leaves the table as it was. Retrieval is unavailable
# while the index rebuilds (a few minutes).
# Connects directly instead of importing backend.rag.store, so the embedding model isn't loaded
import argparse
import os
import time
from pathlib import Path

import psycopg
from dotenv import load_dotenv
from psycopg import sql

PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")
DIM = 384


def size(conn, table):
    return conn.execute("select pg_size_pretty(pg_total_relation_size(%s::regclass))", (table,)).fetchone()[0]


def embedding_type(conn, table):
    row = conn.execute(
        "select format_type(atttypid, atttypmod) from pg_attribute"
        " where attrelid = %s::regclass and attname = 'embedding'", (table,)
    ).fetchone()
    return row[0] if row else None


def migrate(conn, table, dry_run=False):
    current = embedding_type(conn, table)
    if current is None:
        print(f"{table}: no such table or no embedding column, skipping")
        return
    print(f"{table}: {current}, {size(conn, table)}")
    if dry_run:
        return

    ident, index = sql.Identifier(table), sql.Identifier(f"{table}_embedding_idx")
    if not current.startswith("halfvec"):
        start = time.time()
        with conn.transaction():
            conn.execute(sql.SQL("drop index if exists {}").format(index))
            conn.execute(sql.SQL("alter table {t} alter column embedding type halfvec({d}) using embedding::halfvec({d})")
                         .format(t=ident, d=sql.Literal(DIM)))
        print(f"  converted in {time.time() - start:.0f}s, now {size(conn, table)} without the vector index")

    # "if not exists": re-running after a failed index build only builds the missing index
    start = time.time()
    conn.execute(sql.SQL("create index if not exists {i} on {t} using hnsw (embedding halfvec_cosine_ops)")
                 .format(i=index, t=ident))
    conn.execute(sql.SQL("vacuum analyze {}").format(ident))
    print(f"  index rebuilt in {time.time() - start:.0f}s, now {size(conn, table)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--tables", nargs="+", default=[os.environ.get("PAPERPRO_TABLE", "chunks"), "chunks_test"])
    parser.add_argument("--dry-run", action="store_true", help="only show current types and sizes")
    args = parser.parse_args()

    conn = psycopg.connect(os.environ["PAPERPRO_DATABASE_URL"], autocommit=True, prepare_threshold=None)
    conn.execute("set statement_timeout = 0")  # the rewrite and index build take minutes, not the 2 min default
    # Keep the HNSW build to one process and the default memory: on Supabase free, raising
    # maintenance_work_mem to 256MB failed with "could not resize shared memory segment" (DiskFull).
    # With 32MB the build for ~119k chunks took about 5.5 minutes
    conn.execute("set max_parallel_maintenance_workers = 0")

    db_size = "select pg_size_pretty(pg_database_size(current_database()))"
    print(f"Database before: {conn.execute(db_size).fetchone()[0]}")
    for table in args.tables:
        migrate(conn, table, args.dry_run)
    print(f"Database after: {conn.execute(db_size).fetchone()[0]}")
    conn.close()
