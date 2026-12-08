# Sets up the embedding model and the Supabase (Postgres + pgvector) vector store
import functools
import os
from pathlib import Path

import numpy as np
import psycopg
from dotenv import load_dotenv
from pgvector.psycopg import register_vector
from psycopg import sql
from psycopg.types.json import Jsonb
from sentence_transformers import SentenceTransformer

# Anchor paths to project root
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
load_dotenv(PROJECT_ROOT / ".env")

DATABASE_URL = os.environ.get("PAPERPRO_DATABASE_URL")
TABLE_NAME = os.environ.get("PAPERPRO_TABLE", "chunks")
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
EMBEDDING_DIM = 384
# Embeddings are stored as halfvec (16-bit floats): half the size of vector (32-bit) in both the table and
# the HNSW index, which keeps the database under Supabase's free 0.5 GB (569 MB -> 387 MB for 1,485 papers).
# Retrieval eval didn't drop (hit@1 0.90 -> 0.95, likely from the freshly rebuilt index, not the precision)
# Migrate an older vector table with backend/scripts/migrate_to_halfvec.py

# Metadata keys stored in their own columns; everything else goes into the jsonb `metadata` column
COLUMN_KEYS = ("paper_id", "title", "page", "source", "owner_id")

if not DATABASE_URL:
    raise RuntimeError("PAPERPRO_DATABASE_URL is not set. Copy .env.example to .env and fill it in.")

# Load the embedding model
embedding_model = SentenceTransformer(EMBEDDING_MODEL_NAME)

_table = sql.Identifier(TABLE_NAME)

# Database connection. Supabase closes connections that sit idle (e.g. a notebook left open),
# so it is opened through get_connection() and reopened whenever it has been closed
_conn = None


def _connect():
    connection = psycopg.connect(
        DATABASE_URL, autocommit=True, prepare_threshold=None,
        # TCP keepalives make idle connections less likely to be dropped
        keepalives=1, keepalives_idle=30, keepalives_interval=10, keepalives_count=3,
    )
    connection.execute("create extension if not exists vector")
    # HNSW applies WHERE filters AFTER collecting its ~40 nearest candidates (hnsw.ef_search), so a
    # selective filter (e.g. one field) can silently return fewer than k rows, or none. Iterative scan
    # (pgvector >= 0.8) keeps searching until k rows pass the filter. relaxed_order is faster but may
    # return rows slightly out of order, so query_chunks re-sorts by distance
    connection.execute("set hnsw.iterative_scan = relaxed_order")
    register_vector(connection)
    return connection


def get_connection():
    global _conn
    if _conn is None or _conn.closed:
        _conn = _connect()
    return _conn


# Decorator: if the connection dropped, reconnect and run the function once more.
# Safe because every write here is idempotent (inserts skip existing IDs, deletes can repeat)
def _retry_on_disconnect(function):
    @functools.wraps(function)
    def wrapper(*args, **kwargs):
        global _conn
        try:
            return function(*args, **kwargs)
        except psycopg.OperationalError:
            if _conn is not None:
                _conn.close()
            _conn = None
            return function(*args, **kwargs)
    return wrapper


# Create the table and indexes if needed. Mirrors backend/db/schema.sql, with a configurable table name
@_retry_on_disconnect
def _ensure_schema():
    def index(suffix):
        return sql.Identifier(f"{TABLE_NAME}_{suffix}")

    statements = [
        sql.SQL(
            "create table if not exists {table} ("
            " id text primary key, paper_id text not null, title text, page int,"
            " source text not null, owner_id text not null default 'public',"
            " content text not null, embedding halfvec({dim}) not null,"
            " metadata jsonb not null default '{{}}'::jsonb)"
        ).format(table=_table, dim=sql.Literal(EMBEDDING_DIM)),
        sql.SQL("create index if not exists {i} on {table} (paper_id)").format(i=index("paper_id_idx"), table=_table),
        sql.SQL("create index if not exists {i} on {table} (owner_id)").format(i=index("owner_idx"), table=_table),
        sql.SQL("create index if not exists {i} on {table} using hnsw (embedding halfvec_cosine_ops)").format(
            i=index("embedding_idx"), table=_table),
        sql.SQL("alter table {table} enable row level security").format(table=_table),
    ]
    for statement in statements:
        get_connection().execute(statement)


_ensure_schema()


# Turn list of strings into a list of vectors
def embed_texts(texts):
    vectors = embedding_model.encode(texts, normalize_embeddings=True)
    return vectors.tolist()


# Postgres text/jsonb can't store NUL (0x00) bytes, which some PDFs produce during text extraction
def _strip_nul(value):
    return value.replace("\x00", "") if isinstance(value, str) else value


def _split_metadata(metadata):
    metadata = {key: _strip_nul(value) for key, value in metadata.items()}
    columns = {key: metadata.get(key) for key in COLUMN_KEYS}
    columns["owner_id"] = columns["owner_id"] or "public"
    extra = {key: value for key, value in metadata.items() if key not in COLUMN_KEYS}
    return columns, extra


def _row_to_dict(row):
    chunk_id, paper_id, title, page, source, owner_id, content, extra, *rest = row
    result = {
        "id": chunk_id,
        "content": content,
        "metadata": {
            "paper_id": paper_id, "title": title, "page": page,
            "source": source, "owner_id": owner_id, **(extra or {}),
        },
    }
    if rest:
        result["distance"] = rest[0]
    return result


_SELECT_COLUMNS = sql.SQL("id, paper_id, title, page, source, owner_id, content, metadata")


# Insert chunks. Existing IDs are skipped, so re-running is safe
@_retry_on_disconnect
def add_chunks(ids, texts, metadatas, embeddings):
    rows = []
    for chunk_id, text, metadata, embedding in zip(ids, texts, metadatas, embeddings):
        columns, extra = _split_metadata(metadata or {})
        rows.append((
            chunk_id, columns["paper_id"], columns["title"], columns["page"],
            columns["source"] or "library", columns["owner_id"], _strip_nul(text),
            np.asarray(embedding, dtype=np.float32), Jsonb(extra),
        ))
    query = sql.SQL(
        "insert into {table} (id, paper_id, title, page, source, owner_id, content, embedding, metadata) "
        "values (%s, %s, %s, %s, %s, %s, %s, %s::halfvec, %s) on conflict (id) do nothing"
    ).format(table=_table)
    conn = get_connection()
    with conn.transaction(), conn.cursor() as cursor:
        cursor.executemany(query, rows)


@_retry_on_disconnect
def paper_exists(paper_id):
    query = sql.SQL("select 1 from {table} where paper_id = %s limit 1").format(table=_table)
    return get_connection().execute(query, (paper_id,)).fetchone() is not None


@_retry_on_disconnect
def count_chunks():
    return get_connection().execute(sql.SQL("select count(*) from {table}").format(table=_table)).fetchone()[0]


# arXiv IDs of every library paper already stored, so a top-up run can skip them before downloading
@_retry_on_disconnect
def library_arxiv_ids():
    query = sql.SQL(
        "select distinct metadata->>'arxiv_id' from {table}"
        " where source = 'library' and metadata ? 'arxiv_id'"
    ).format(table=_table)
    return {row[0] for row in get_connection().execute(query).fetchall()}


# Number of library papers per (field, year), counting each paper once rather than once per chunk
@_retry_on_disconnect
def count_library_papers():
    query = sql.SQL(
        "select metadata->>'field', (metadata->>'year')::int, count(*)"
        " from (select distinct on (paper_id) metadata from {table} where source = 'library') papers"
        " where metadata ? 'field' and metadata ? 'year'"
        " group by 1, 2"
    ).format(table=_table)
    return {(field, year): count for field, year, count in get_connection().execute(query).fetchall()}


@_retry_on_disconnect
def get_chunks(paper_id):
    query = sql.SQL("select {cols} from {table} where paper_id = %s order by id").format(
        cols=_SELECT_COLUMNS, table=_table)
    return [_row_to_dict(row) for row in get_connection().execute(query, (paper_id,)).fetchall()]


# Fetch specific chunks by ID in ONE query, as {id: row}. IDs that don't exist are simply missing.
# Used for context expansion: one round trip for every neighbour instead of one query per chunk
@_retry_on_disconnect
def get_chunks_by_ids(chunk_ids):
    if not chunk_ids:
        return {}
    query = sql.SQL("select {cols} from {table} where id = any(%s)").format(cols=_SELECT_COLUMNS, table=_table)
    rows = get_connection().execute(query, (list(chunk_ids),)).fetchall()
    return {row[0]: _row_to_dict(row) for row in rows}


# Build a WHERE clause from optional filters. Each filter left as None is skipped.
# Bibliography chunks (metadata.is_reference, set by ingest / backfill_reference_flags) are excluded
# unless include_references=True. Chunks without the key count as normal text
def _filter_clause(owner_ids=None, fields=None, year_range=None, paper_ids=None, include_references=False):
    conditions, params = [], []
    if not include_references:
        conditions.append(sql.SQL("coalesce((metadata->>'is_reference')::boolean, false) = false"))
    if owner_ids is not None:
        conditions.append(sql.SQL("owner_id = any(%s)"))
        params.append(list(owner_ids))
    # A user's upload may have no field or year (they answered "not sure"). It passes that filter instead of
    # disappearing from search as soon as the user narrows the fields or years
    def unless_unknown_upload(key, condition):
        return sql.SQL("(({condition}) or (source = 'upload' and not metadata ? {key}))").format(
            condition=condition, key=sql.Literal(key))

    if fields is not None:
        conditions.append(unless_unknown_upload("field", sql.SQL("metadata->>'field' = any(%s)")))
        params.append(list(fields))
    if paper_ids is not None:
        conditions.append(sql.SQL("paper_id = any(%s)"))
        params.append(list(paper_ids))
    if year_range is not None:
        # Inclusive (start, end); either side may be None for an open range
        start, end = year_range
        bounds = []
        if start is not None:
            bounds.append(sql.SQL("(metadata->>'year')::int >= %s"))
            params.append(start)
        if end is not None:
            bounds.append(sql.SQL("(metadata->>'year')::int <= %s"))
            params.append(end)
        if bounds:
            conditions.append(unless_unknown_upload("year", sql.SQL(" and ").join(bounds)))
    if not conditions:
        return sql.SQL(""), params
    return sql.SQL("where ") + sql.SQL(" and ").join(conditions), params


# Nearest chunks by cosine distance, best first. owner_ids=None searches every owner.
# Optional filters: fields (e.g. ["Economics"]), year_range (e.g. (2020, None)), paper_ids.
# Reference-list chunks are skipped unless include_references=True
@_retry_on_disconnect
def query_chunks(query_embedding, n_results=5, owner_ids=("public",), fields=None, year_range=None,
                 paper_ids=None, include_references=False):
    vector = np.asarray(query_embedding, dtype=np.float32)
    where, filter_params = _filter_clause(owner_ids, fields, year_range, paper_ids, include_references)
    # The inner query uses the HNSW index (possibly slightly out of order with relaxed iterative scan);
    # the outer query re-sorts the k rows exactly. "materialized" stops Postgres merging the two
    query = sql.SQL(
        "with nearest as materialized ("
        " select {cols}, embedding <=> %s::halfvec as distance from {table} {where}"
        " order by distance limit %s"
        ") select * from nearest order by distance"
    ).format(cols=_SELECT_COLUMNS, table=_table, where=where)
    params = [vector, *filter_params, n_results]
    return [_row_to_dict(row) for row in get_connection().execute(query, params).fetchall()]


# --- User uploads ----------------------------------------------------------------------------

# One row per paper a user has added: {paper_id, title, chunks, arxiv_id, field, year}, sorted by title
@_retry_on_disconnect
def list_uploads(owner_id):
    query = sql.SQL(
        "select paper_id, min(title), count(*), (array_agg(metadata))[1] from {table}"
        " where owner_id = %s and source = 'upload' group by paper_id order by min(title)"
    ).format(table=_table)
    return [
        {"paper_id": paper_id, "title": title, "chunks": chunks, "arxiv_id": metadata.get("arxiv_id"),
         "field": metadata.get("field"), "year": metadata.get("year")}
        for paper_id, title, chunks, metadata in get_connection().execute(query, (owner_id,)).fetchall()
    ]


# Delete one of a user's uploads. The owner check stops a user deleting library papers or someone else's
@_retry_on_disconnect
def delete_upload(paper_id, owner_id):
    query = sql.SQL("delete from {table} where paper_id = %s and owner_id = %s and source = 'upload'").format(
        table=_table)
    return get_connection().execute(query, (paper_id, owner_id)).rowcount > 0


# Title of a paper with this arXiv ID that one of these owners can already search, or None
@_retry_on_disconnect
def find_arxiv_paper(arxiv_id, owner_ids):
    query = sql.SQL(
        "select title, owner_id from {table} where metadata->>'arxiv_id' = %s and owner_id = any(%s) limit 1"
    ).format(table=_table)
    row = get_connection().execute(query, (arxiv_id, list(owner_ids))).fetchone()
    return None if row is None else {"title": row[0], "owner_id": row[1]}


@_retry_on_disconnect
def delete_paper(paper_id):
    get_connection().execute(sql.SQL("delete from {table} where paper_id = %s").format(table=_table), (paper_id,))


@_retry_on_disconnect
def delete_all():
    get_connection().execute(sql.SQL("delete from {table}").format(table=_table))
