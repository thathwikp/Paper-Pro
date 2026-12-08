# Lets a user add their own papers to the library, either as a PDF file or by arXiv ID.
# Added papers are stored like library papers but with source="upload" and owner_id=<user id>, so only that
# user's searches can find them (generate.retrieval_options searches owner_ids=("public", user_id)).
#
# Metadata (used by the field and year filters and shown under each source):
#   arXiv ID  title, year, category and field come from the arXiv API, and citations link to the paper
#   PDF       the user types the title and picks the field and year. Either may be left unknown; those uploads
#             still pass the field/year filters (see store._filter_clause) rather than disappearing from search
import os
import re
import tempfile
from pathlib import Path

import arxiv
import pymupdf
import requests

from backend.rag.build_library import CATEGORIES
from backend.rag.ingest import ingest_pdf, make_paper_id
from backend.rag.store import delete_upload, find_arxiv_paper, list_uploads, paper_exists  # noqa: F401 (used by the app)
from backend.scripts.download_papers import fetch_pdf, strip_version

# Limits keep one user from filling the free 0.5 GB Supabase database (~0.26 MB per paper; ~390 MB used)
MAX_UPLOADS_PER_USER = 20
MAX_FILE_MB = 25
MAX_PAGES = 150

# New-style IDs ("2412.01208", "2412.01208v2") and old-style ones ("hep-th/9901001", "math.AG/0309136")
_ARXIV_ID = re.compile(r"(?<![\w.])(\d{4}\.\d{4,5}(?:v\d+)?|[a-z\-]+(?:\.[A-Z]{2})?/\d{7}(?:v\d+)?)(?!\w|\.\d)")

# arXiv archives outside the library's exact categories, mapped to the closest library field
_ARCHIVE_FIELDS = {
    "cs": "Computer Science", "math": "Mathematics", "stat": "Statistics", "astro-ph": "Astrophysics",
    "cond-mat": "Condensed Matter", "q-bio": "Quantitative Biology", "econ": "Economics",
    "q-fin": "Quantitative Finance", "eess": "Electrical Engineering",
    "physics": "Physics", "quant-ph": "Physics", "gr-qc": "Physics", "math-ph": "Physics", "nlin": "Physics",
    "hep-th": "Physics", "hep-ph": "Physics", "hep-ex": "Physics", "hep-lat": "Physics",
    "nucl-th": "Physics", "nucl-ex": "Physics",
}


class UploadError(Exception):
    """A problem to show the user, e.g. an invalid arXiv ID or a scanned PDF."""


# Pull an arXiv ID out of what the user typed: a bare ID, "arXiv:2412.01208" or an arxiv.org abs/pdf link.
# The version suffix is dropped, as for library papers. Returns None if there is no ID
def parse_arxiv_id(text):
    match = _ARXIV_ID.search((text or "").strip())
    return strip_version(match.group(1)) if match else None


# Library field for an arXiv category, e.g. "cs.NI" -> "Computer Science". None if no field fits
def field_for_category(category):
    for field, categories in CATEGORIES.items():
        if category in categories:
            return field
    return _ARCHIVE_FIELDS.get((category or "").split(".")[0])


# A title to prefill the form with: the PDF's embedded title if it looks real, else the file name
def suggest_title(pdf_bytes, filename):
    try:
        with pymupdf.open(stream=pdf_bytes, filetype="pdf") as document:
            title = (document.metadata or {}).get("title", "").strip()
    except Exception:  # unreadable PDFs are reported properly by add_pdf
        title = ""
    # Word and LaTeX exports often embed placeholders ("untitled", "Microsoft Word - draft.docx")
    if len(title) >= 8 and not re.match(r"(untitled|microsoft word|title)\b", title, re.I):
        return title
    return Path(filename).stem.replace("_", " ").replace("-", " ").strip() or "Untitled paper"


def _check_quota(owner_id):
    if len(list_uploads(owner_id)) >= MAX_UPLOADS_PER_USER:
        raise UploadError(f"You can add up to {MAX_UPLOADS_PER_USER} papers. Delete one to add another.")


# Write the bytes to a temporary file, ingest it, and always delete the file afterwards
def _ingest_bytes(pdf_bytes, title, owner_id, extra_metadata):
    handle, path = tempfile.mkstemp(suffix=".pdf")
    try:
        with os.fdopen(handle, "wb") as pdf_file:
            pdf_file.write(pdf_bytes)
        if paper_exists(make_paper_id(path, owner_id)):
            raise UploadError("You've already added this paper.")
        paper_id = ingest_pdf(path, title, source="upload", owner_id=owner_id, extra_metadata=extra_metadata)
    finally:
        os.remove(path)
    if paper_id is None:
        raise UploadError("No text could be read from this PDF. It may be a scanned image; "
                          "try a version with selectable text.")
    return paper_id


# Add a PDF the user uploaded. field/year may be None when the user doesn't know them. Returns the paper ID
def add_pdf(pdf_bytes, title, owner_id, field=None, year=None):
    if len(pdf_bytes) > MAX_FILE_MB * 1024 * 1024:
        raise UploadError(f"The file is larger than {MAX_FILE_MB} MB.")
    try:
        with pymupdf.open(stream=pdf_bytes, filetype="pdf") as document:
            encrypted, pages = document.needs_pass, document.page_count
    except Exception:
        raise UploadError("This file couldn't be opened as a PDF.") from None
    if encrypted:
        raise UploadError("This PDF is password-protected. Remove the password and upload it again.")
    if pages > MAX_PAGES:
        raise UploadError(f"This PDF has {pages} pages; the limit is {MAX_PAGES}.")
    title = (title or "").strip()
    if not title:
        raise UploadError("Please enter a title.")
    _check_quota(owner_id)

    metadata = {}
    if field:
        metadata["field"] = field
    if year:
        metadata["year"] = int(year)
    return _ingest_bytes(pdf_bytes, title, owner_id, metadata)


# Title, year, category and PDF link for an arXiv ID, or None if arXiv has no such paper
def fetch_arxiv_metadata(arxiv_id):
    client = arxiv.Client(num_retries=2)
    for result in client.results(arxiv.Search(id_list=[arxiv_id], max_results=1)):
        return {
            "arxiv_id": arxiv_id,
            "title": " ".join(result.title.split()),  # arXiv titles can contain line breaks
            "year": result.published.year,
            "category": result.primary_category,
            "pdf_url": result.pdf_url,
        }
    return None


# Add a paper by arXiv ID (or link). Returns {"status": "added" | "in_library", "title": ...}.
# "in_library" means the shared library already has it, so it's searchable without adding a copy
def add_arxiv_paper(text, owner_id):
    arxiv_id = parse_arxiv_id(text)
    if arxiv_id is None:
        raise UploadError("That doesn't look like an arXiv ID. Use a form like 2412.01208 or an arxiv.org link.")

    existing = find_arxiv_paper(arxiv_id, ("public", owner_id))
    if existing and existing["owner_id"] == "public":
        return {"status": "in_library", "title": existing["title"]}
    if existing:
        raise UploadError(f"You've already added this paper ({existing['title']}).")
    _check_quota(owner_id)

    try:
        paper = fetch_arxiv_metadata(arxiv_id)
        if paper is None:
            raise UploadError(f"arXiv has no paper with the ID {arxiv_id}.")
        pdf_bytes = fetch_pdf(paper["pdf_url"])
    except (arxiv.ArxivError, requests.RequestException, ValueError) as error:
        raise UploadError(f"Couldn't download the paper from arXiv ({error}). Try again in a minute.") from None

    metadata = {"arxiv_id": arxiv_id, "category": paper["category"], "year": paper["year"]}
    field = field_for_category(paper["category"])
    if field:
        metadata["field"] = field
    _ingest_bytes(pdf_bytes, paper["title"], owner_id, metadata)
    return {"status": "added", "title": paper["title"]}
