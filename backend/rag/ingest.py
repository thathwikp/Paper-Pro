# Takes a PDF and stores it in the vector database

import hashlib
import re

import pymupdf
from langchain_text_splitters import RecursiveCharacterTextSplitter

from backend.rag.store import add_chunks, embed_texts, paper_exists

# Configuration
CHUNK_SIZE = 1000           # Num chars per chunk
CHUNK_OVERLAP = 150         # Shared chars
MIN_CHUNK_LENGTH = 100

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=CHUNK_SIZE,
    chunk_overlap=CHUNK_OVERLAP
)

# --- Reference (bibliography) detection ------------------------------------------------------
# Bibliography chunks are lists of cited paper titles, so their embeddings sit close to topical
# questions even though they contain no answers (e.g. for a fuzzy dark matter question, dense search
# ranked three reference-list chunks above every real passage). We tag them at ingest and exclude
# them at search time (store._filter_clause).
#
# A chunk gets a score from patterns that are common in reference lists, counted per 1000 chars so
# short and long chunks are comparable. No single pattern is enough (prose cites papers too), so
# the score adds several signals and subtracts in-text citations, the main source of false alarms.

_YEAR = re.compile(r"(?<!\d)(?:19|20)\d{2}[a-z]?(?!\d)")
# Author-year citations inside prose: "(Bair et al., 2006)", "[Day et al. 2011]", "Zhang and Xia (2018)".
# Their years are subtracted, because prose that cites a lot would otherwise look like a bibliography
_IN_TEXT_CITATION = re.compile(
    r"(?:et al\.|[A-Z][a-z]+(?: and | & )[A-Z][a-z]+),?\s?[\(\[]?(?:19|20)\d{2}[a-z]?"
    r"|[\(\[][A-Z][A-Za-z\-]+(?: et al\.)?,? (?:19|20)\d{2}"
)
# Author initials: "J. P. Ostriker", "H.-Y. Schive", "Martin, R. A."
_INITIALS = re.compile(r"(?<![A-Za-z])[A-Z]\.(?:\s?-?[A-Z]\.)*(?=[\s,-])")
# Numbered entries at the start of a line: "[31] P.-H. Chavanis", "12. Smith, J."
_NUMBERED_ENTRY = re.compile(r"^\s*(?:\[\d{1,3}\]|\d{1,3}\.\s+[A-Z][a-z]+,? (?:[A-Z]\.|&))", re.M)
# Volume/issue/page and identifier patterns that almost only appear in references:
# "6(61):3066", "103, 023508 (2021)", "46:1932", DOIs, arXiv ids like 2412.01208
_VOLUME_OR_ID = re.compile(
    r"\b\d{1,4}\s?\(\d{1,4}\)\s?[:,]\s?\d+|\b\d{1,4},\s?[A-Z]?\d{2,6}\s?\((?:19|20)\d{2}\)"
    r"|\b\d{1,4}:\d{1,6}\b|doi\.org|doi:|DOI:|\d{4}\.\d{4,5}"
)
# Venue and publisher words
_VENUE = re.compile(
    r"Phys\. ?Rev|Proc\.|Proceedings|Conference on|Journal|arXiv|vol\.|Vol\.|pp\.|Lett\.|Astrophys\.|"
    r"Mon\. Not|Trans\.|Univ\. Press|University Press|In:|IEEE|ACM|Rev\. |Ann\. |Springer|Elsevier|Wiley|https?://"
)
_REFERENCES_HEADING = re.compile(
    r"^\s*(References|REFERENCES|Bibliography|BIBLIOGRAPHY|Literature Cited|Works Cited)\s*$", re.M)

# Chunks scoring at least this are references. Tuned on the library (Dec 2026): hand-labelling random
# chunks found ~30% references in the 8-12 band but ~80% in 12-16 and ~90% above 20. No chunk on an
# eval answer page scores above 12. See docs/issues_log.md and the notebook's reference-filter section
REFERENCE_SCORE_THRESHOLD = 12


def reference_score(text):
    per_1000 = 1000 / max(len(text), 1)
    in_text = len(_IN_TEXT_CITATION.findall(text))
    reference_years = max(len(_YEAR.findall(text)) - in_text, 0)
    return per_1000 * (
        reference_years
        + 0.5 * len(_INITIALS.findall(text))
        + 2 * len(_NUMBERED_ENTRY.findall(text))
        + 2 * len(_VOLUME_OR_ID.findall(text))
        + len(_VENUE.findall(text))
        - in_text
    ) + (5 if _REFERENCES_HEADING.search(text) else 0)


def is_reference_chunk(text, threshold=REFERENCE_SCORE_THRESHOLD):
    return reference_score(text) >= threshold


# Create ID from the PDF's contents. A user's upload also hashes the owner: otherwise a second user uploading the
# same PDF would be "already ingested" under the first user's owner_id, and could never search it.
# Library papers (owner "public") hash the bytes alone, so their existing IDs don't change
def make_paper_id(pdf_path, owner_id="public"):
    with open(pdf_path, "rb") as pdf_file:
        file_bytes = pdf_file.read()
    if owner_id != "public":
        file_bytes = f"{owner_id}\0".encode() + file_bytes
    full_hash = hashlib.sha256(file_bytes).hexdigest()
    return full_hash[:12]


# Check whether any chunks with this paper ID are already stored
def is_already_ingested(paper_id):
    return paper_exists(paper_id)


# Open PDF and split each page into chunks. Returns (page_number, chunk_text) pairs
def extract_page_chunks(pdf_path):
    page_chunks = []
    document = pymupdf.open(pdf_path)

    for page_number, page in enumerate(document, start=1):
        page_text = page.get_text()
        chunks_on_page = text_splitter.split_text(page_text)

        for chunk_text in chunks_on_page:
            if len(chunk_text) >= MIN_CHUNK_LENGTH:
                page_chunks.append((page_number, chunk_text))

    document.close()
    return page_chunks


# Ingest one PDF into the collection. Source is "library" or "upload"
def ingest_pdf(pdf_path, title, source="library", owner_id="public", extra_metadata=None):
    paper_id = make_paper_id(pdf_path, owner_id)

    if is_already_ingested(paper_id):
        print(f"Skipping '{title}' (already in database)")
        return paper_id

    page_chunks = extract_page_chunks(pdf_path)

    # Scanned or image-only PDFs have no extractable text
    if not page_chunks:
        print(f"Skipping '{title}' (no extractable text)")
        return None

    # Build parallel lists of IDs, texts, and metadata
    chunk_ids = []
    chunk_texts = []
    chunk_metadata = []

    for chunk_index, (page_number, chunk_text) in enumerate(page_chunks):
        chunk_ids.append(f"{paper_id}_{chunk_index}")
        chunk_texts.append(chunk_text)
        chunk_metadata.append({
            "paper_id": paper_id,
            "title": title,
            "page": page_number,
            "source": source,
            "owner_id": owner_id,
            # Bibliography chunks are kept (and still used for context expansion) but excluded from search
            "is_reference": is_reference_chunk(chunk_text),
            **(extra_metadata or {}),
        })

    # Embed all chunks in one batch
    chunk_vectors = embed_texts(chunk_texts)
    add_chunks(chunk_ids, chunk_texts, chunk_metadata, chunk_vectors)

    print(f"Ingested '{title}': {len(chunk_ids)} chunks")
    return paper_id