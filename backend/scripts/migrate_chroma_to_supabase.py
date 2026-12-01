# One-time copy of the local Chroma DB (data/chroma_db) into Supabase. No re-embedding.
# Safe to re-run: chunks whose IDs already exist are skipped.
# Usage (from project root): python -m backend.scripts.migrate_chroma_to_supabase [--chroma-path PATH]
import argparse
import random
import time
from pathlib import Path

# Heavy imports (chromadb, torch via backend.rag.store) are deferred so progress shows up immediately
PROJECT_ROOT = Path(__file__).resolve().parents[2]
PAGE_SIZE = 500


def migrate(chroma_path):
    print("Loading embedding model and connecting to Supabase (first run can take 1-2 min)...", flush=True)
    start = time.time()
    import chromadb
    from backend.rag import store
    print(f"Ready in {time.time() - start:.0f}s", flush=True)

    client = chromadb.PersistentClient(path=str(chroma_path))
    collection = client.get_collection("papers")
    total = collection.count()
    print(f"Chroma '{chroma_path}' holds {total} chunks. Copying to table '{store.TABLE_NAME}'...", flush=True)

    start = time.time()
    for offset in range(0, total, PAGE_SIZE):
        page = collection.get(
            include=["documents", "metadatas", "embeddings"],
            limit=PAGE_SIZE,
            offset=offset,
        )
        store.add_chunks(page["ids"], page["documents"], page["metadatas"], page["embeddings"])
        print(f"  {min(offset + PAGE_SIZE, total)}/{total}  ({time.time() - start:.0f}s)", flush=True)

    stored = store.count_chunks()
    print(f"\nChroma: {total} chunks, Supabase: {stored} chunks", flush=True)
    if stored < total:
        raise SystemExit("Supabase has fewer chunks than Chroma. Something went wrong.")

    # Spot check: a chunk's own embedding should find itself as the nearest neighbour
    if total:
        sample = collection.get(include=["embeddings"], limit=1, offset=random.randrange(total))
        top = store.query_chunks(sample["embeddings"][0], n_results=1, owner_ids=None)[0]
        ok = top["id"] == sample["ids"][0]
        print(f"Spot check on {sample['ids'][0]}: {'PASS' if ok else 'FAIL (top hit ' + top['id'] + ')'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--chroma-path", type=Path, default=PROJECT_ROOT / "data" / "chroma_db")
    args = parser.parse_args()
    migrate(args.chroma_path)
