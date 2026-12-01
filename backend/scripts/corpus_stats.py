# Prints statistics about the paper library stored in the local Chroma DB (data/chroma_db)
# Usage (from project root): python -m backend.scripts.corpus_stats [--chroma-path PATH]
import argparse
import statistics
from collections import Counter, defaultdict
from pathlib import Path

import chromadb

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PAGE_SIZE = 5000


def corpus_stats(chroma_path):
    collection = chromadb.PersistentClient(path=str(chroma_path)).get_collection("papers")
    total = collection.count()

    metadatas, documents = [], []
    for offset in range(0, total, PAGE_SIZE):
        page = collection.get(include=["metadatas", "documents"], limit=PAGE_SIZE, offset=offset)
        metadatas += page["metadatas"]
        documents += page["documents"]

    chunks_per_paper = defaultdict(int)
    for metadata in metadatas:
        chunks_per_paper[metadata["paper_id"]] += 1
    papers = {metadata["paper_id"]: metadata for metadata in metadatas}
    counts = list(chunks_per_paper.values())

    print(f"Chunks: {total}")
    print(f"Papers: {len(papers)}")
    if counts:
        print(f"Chunks per paper: mean {statistics.mean(counts):.1f}, median {statistics.median(counts):g}, "
              f"min {min(counts)}, max {max(counts)}")
    print(f"Pages: {len({(m['paper_id'], m['page']) for m in metadatas})}")
    print(f"Characters: {sum(map(len, documents))}")
    print(f"Distinct categories: {len({m.get('category') for m in papers.values()})}")

    print("\nPapers per field:")
    for field, count in Counter(m.get("field") for m in papers.values()).most_common():
        print(f"  {str(field):25} {count}")

    print("\nPapers per year:")
    for year, count in sorted(Counter(m.get("year") for m in papers.values()).items(), key=lambda item: str(item[0])):
        print(f"  {year}  {count}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--chroma-path", type=Path, default=PROJECT_ROOT / "data" / "chroma_db")
    args = parser.parse_args()
    corpus_stats(args.chroma_path)
