# Builds the paper library: samples arXiv across many fields and years, then ingests the PDFs
# Usage (from project root): python -m backend.rag.build_library [--dry-run] [--limit N]
# Top up to an even N papers per (category, year): python -m backend.rag.build_library --target-per-cell 5 [--dry-run]
import argparse
import random
import time
from collections import Counter

import arxiv

# Field -> arXiv categories. Edit freely to change what the library covers
CATEGORIES = {
    "Computer Science": ["cs.AI", "cs.CL", "cs.CV", "cs.LG", "cs.CR", "cs.DC", "cs.HC", "cs.RO"],
    "Mathematics": ["math.PR", "math.NT", "math.CO", "math.AP"],
    "Statistics": ["stat.ML", "stat.ME"],
    "Physics": ["physics.optics", "physics.bio-ph", "physics.ao-ph", "physics.soc-ph", "quant-ph", "hep-th"],
    "Astrophysics": ["astro-ph.GA", "astro-ph.CO"],
    "Condensed Matter": ["cond-mat.mes-hall", "cond-mat.mtrl-sci"],
    "Quantitative Biology": ["q-bio.NC", "q-bio.GN", "q-bio.PE"],
    "Economics": ["econ.GN", "econ.EM"],
    "Quantitative Finance": ["q-fin.ST", "q-fin.PM"],
    "Electrical Engineering": ["eess.SP", "eess.IV"],
}
YEARS = list(range(2017, 2026))  # 2017-2025
PAPERS_PER_CELL = 2     # Papers per (category, year) pair
MAX_RANDOM_OFFSET = 200
TOP_UP_PASSES = 3        # Rounds per (field, year) before giving up on a shortfall
# arXiv answers HTTP 429 (Too Many Requests) when it throttles a client. Wait this long (seconds) before
# each retry, then give up on that search
RATE_LIMIT_WAITS = (60, 180, 600)
# Stop the whole run (exit code 1) after this many searches in a row fail even after waiting. Retrying for
# hours while blocked adds nothing, as happened on GitHub Actions, where arXiv rate-limits the shared IPs
MAX_CONSECUTIVE_SEARCH_FAILURES = 5


# List every (field, category, year) cell to sample from
def plan_cells(years=YEARS):
    return [
        (field, category, year)
        for field, categories in CATEGORIES.items()
        for category in categories
        for year in years
    ]


# arXiv query for papers whose primary category matches and that were submitted in the given year
def make_query(category, year):
    return f"cat:{category} AND submittedDate:[{year}01010000 TO {year}12312359]"


# Ingest one downloaded paper with the library metadata. Returns the paper ID, or None if it had no text
def ingest_library_paper(paper, field):
    from backend.rag.ingest import ingest_pdf  # imported late: loads the embedding model

    return ingest_pdf(
        paper["pdf_path"],
        paper["title"],
        source="library",
        extra_metadata={
            "arxiv_id": paper["arxiv_id"],
            "field": field,
            "category": paper["category"],
            "year": paper["year"],
        },
    )


# Split `total` papers as evenly as possible across categories: {category: quota}, quotas sum to total
def split_evenly(total, categories):
    if total <= 0 or not categories:
        return {}
    base, extra = divmod(total, len(categories))
    quotas = {category: base + (1 if i < extra else 0) for i, category in enumerate(categories)}
    return {category: quota for category, quota in quotas.items() if quota > 0}


# Papers still needed per (field, year) so that each holds target * (categories in field) papers.
# Stored papers record their field and year but not the category that was queried, so evenness is
# enforced per (field, year); within a group the shortfall is spread across its categories
def group_deficits(existing_counts, target, years=YEARS):
    return {
        (field, year): max(0, target * len(categories) - existing_counts.get((field, year), 0))
        for field, categories in CATEGORIES.items()
        for year in years
    }


class RateLimitedError(RuntimeError):
    pass


# Run one arXiv search, waiting out HTTP 429/503 responses instead of failing at once
def search_with_backoff(search, waits=RATE_LIMIT_WAITS, sleep=time.sleep, **kwargs):
    for wait in (*waits, None):
        try:
            return search(**kwargs)
        except arxiv.HTTPError as error:
            if error.status not in (429, 503):
                raise
            if wait is None:
                raise RateLimitedError(f"arXiv is still rate-limiting (HTTP {error.status}) after retries") from error
            print(f"arXiv rate limit (HTTP {error.status}); waiting {wait}s before retrying")
            sleep(wait)


def _print_top_up_summary(added, failures, short, count_chunks):
    print("\n--- Summary ---")
    per_year = Counter()
    for (field, year), count in added.items():
        per_year[year] += count
    for year in sorted(per_year):
        print(f"{year}  +{per_year[year]}")
    print(f"Papers added: {sum(added.values())}, failures: {len(failures)}")
    if short:
        print("Groups still short (re-run the same command to try again):")
        for (field, year), missing in sorted(short.items()):
            print(f"  {year}  {field:25} -{missing}")
    print(f"Chunks in database: {count_chunks()}")


def top_up_library(years=YEARS, target=PAPERS_PER_CELL, dry_run=False, seed=0):
    from backend.rag.store import count_chunks, count_library_papers, library_arxiv_ids

    deficits = group_deficits(count_library_papers(), target, years)
    groups = {group: deficit for group, deficit in deficits.items() if deficit > 0}
    print(f"Target: {target} per (category, year) for {years[0]}-{years[-1]}. "
          f"{sum(groups.values())} papers to add across {len(groups)} (field, year) groups")
    if dry_run:
        for (field, year), deficit in sorted(groups.items(), key=lambda item: (item[0][1], item[0][0])):
            print(f"{year}  {field:25} +{deficit:3}  {split_evenly(deficit, CATEGORIES[field])}")
        return

    from backend.scripts.download_papers import download_papers

    rng = random.Random(seed)
    known_ids = library_arxiv_ids()
    added = Counter()
    short = {}
    failures = []
    consecutive_failures = 0

    for group_number, ((field, year), deficit) in enumerate(sorted(groups.items()), start=1):
        print(f"\n[{group_number}/{len(groups)}] {field} / {year}: need {deficit}")
        remaining = deficit
        categories = list(CATEGORIES[field])

        for attempt in range(TOP_UP_PASSES):
            if remaining <= 0 or not categories:
                break
            exhausted = []
            for category, quota in split_evenly(remaining, categories).items():
                # First pass samples a random window; later passes start nearer the top and the last
                # starts at 0, so small categories (e.g. econ.GN, which barely exists in 2017) aren't skipped past
                max_offset = MAX_RANDOM_OFFSET // (10 ** attempt)
                offset = 0 if attempt == TOP_UP_PASSES - 1 or max_offset <= 1 else rng.randrange(max_offset)
                try:
                    papers = search_with_backoff(
                        download_papers,
                        query=make_query(category, year),
                        max_results=quota,
                        offset=offset,
                        sort_by=arxiv.SortCriterion.SubmittedDate,
                        skip_ids=known_ids,
                    )
                except Exception as error:
                    print(f"Search failed for {category}: {error}")
                    failures.append((category, year, str(error)))
                    consecutive_failures += 1
                    if consecutive_failures >= MAX_CONSECUTIVE_SEARCH_FAILURES:
                        print(f"\nStopping: {consecutive_failures} searches in a row failed. arXiv is probably "
                              "blocking this machine; try again later or from another network.")
                        _print_top_up_summary(added, failures, short, count_chunks)
                        raise SystemExit(1)
                    continue
                consecutive_failures = 0
                if not papers and offset == 0:
                    exhausted.append(category)  # nothing new left in this category for this year

                for paper in papers:
                    known_ids.add(paper["arxiv_id"])  # also guards against cross-listed repeats
                    try:
                        paper_id = ingest_library_paper(paper, field)
                    except Exception as error:
                        print(f"Ingest failed for {paper['arxiv_id']}: {error}")
                        failures.append((category, year, str(error)))
                        continue
                    if paper_id:
                        added[(field, year)] += 1
                        remaining -= 1
            categories = [category for category in categories if category not in exhausted]

        if remaining > 0:
            short[(field, year)] = remaining
            print(f"Still {remaining} short for {field} / {year}")

    _print_top_up_summary(added, failures, short, count_chunks)


def build_library(years=YEARS, per_cell=PAPERS_PER_CELL, limit=None, dry_run=False, seed=0):
    cells = plan_cells(years)
    if limit is not None:
        cells = random.Random(seed).sample(cells, min(limit, len(cells)))

    print(f"{len(cells)} cells x {per_cell} papers = up to {len(cells) * per_cell} papers")
    if dry_run:
        for field, category, year in cells:
            print(f"{field:25} {category:20} {year}")
        return

    # Imported late so --dry-run stays fast
    from backend.scripts.download_papers import download_papers

    rng = random.Random(seed)
    papers_per_field = Counter()
    failures = []

    for cell_number, (field, category, year) in enumerate(cells, start=1):
        print(f"\n[{cell_number}/{len(cells)}] {field} / {category} / {year}")
        try:
            papers = download_papers(
                make_query(category, year),
                max_results=per_cell,
                offset=rng.randrange(MAX_RANDOM_OFFSET),
                sort_by=arxiv.SortCriterion.SubmittedDate,
            )
        except Exception as error:  
            print(f"Search failed: {error}")
            failures.append((category, year, str(error)))
            continue

        for paper in papers:
            try:
                paper_id = ingest_library_paper(paper, field)
            except Exception as error:
                print(f"Ingest failed for {paper['arxiv_id']}: {error}")
                failures.append((category, year, str(error)))
                continue
            if paper_id:
                papers_per_field[field] += 1

    # Imported here so --dry-run stays fast
    from backend.rag.store import count_chunks

    print("\n--- Summary ---")
    for field, count in sorted(papers_per_field.items()):
        print(f"{field:25} {count}")
    print(f"Papers: {sum(papers_per_field.values())}, failures: {len(failures)}")
    print(f"Chunks in database: {count_chunks()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--years", type=int, nargs="+", default=YEARS)
    parser.add_argument("--per-cell", type=int, default=PAPERS_PER_CELL)
    parser.add_argument("--limit", type=int, help="only sample this many random cells (for trial runs)")
    parser.add_argument("--dry-run", action="store_true", help="print the plan without downloading")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--target-per-cell", type=int,
                        help="top up so every (category, year) holds this many papers, skipping ones already stored")
    args = parser.parse_args()

    if args.target_per_cell is not None:
        top_up_library(args.years, args.target_per_cell, args.dry_run, args.seed)
    else:
        build_library(args.years, args.per_cell, args.limit, args.dry_run, args.seed)
