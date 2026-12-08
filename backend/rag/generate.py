# Turns a question into a cited answer: retrieve passages from the library, then ask Gemini to answer
# using only those passages. The prompt text itself lives in backend/prompts/templates.py.
#
# How it works (prepare_answer, then stream_answer):
#   1. Follow-up rewrite: if the chat already has messages, a quick Gemini call rewrites the new message into a
#      standalone question ("What are its limitations?" -> "What are the limitations of attention in
#      transformers?") and says whether it builds on the conversation. Retrieval only sees the text it is given,
#      so without this, follow-ups found unrelated papers or nothing at all.
#   2. Retrieval: retrieve() with the user's filters and the relevance gate, on the standalone question.
#   3. Carried sources: for a follow-up, the previous answer's sources are kept first (same [n] numbers), and new
#      ones are added after them. A refinement such as "make it simpler" then always has material, even when the
#      new search finds nothing. If there are no sources at all, the reply is NOT_COVERED and the LLM isn't called,
#      so it can't make up an answer (or citations) from its own memory.
#   4. Prompts: build_system_prompt() turns the user's answer-style preferences (audience level, Feynman technique
#      or direct explanation, length) into instructions on top of fixed grounding rules; build_prompt() adds the
#      recent chat turns, then the numbered sources and the question.
#   5. stream_answer() streams Gemini's reply so the UI can show it as it is written.
# The LLM API keeps no memory between calls: the app saves chats in Postgres (backend/app/accounts.py)
# and sends the last few turns with every new question.
import json
import os
from dataclasses import dataclass, field

from backend.prompts.templates import (  # noqa: F401  (re-exported for the app and tests)
    AUDIENCES, BASE_RULES, DEFAULT_STYLE, FOLLOW_UP_NOTE, LENGTH_REMINDERS, LENGTHS, NOT_COVERED, STYLES,
    USER_PROMPT, rewrite_prompt,
)
from backend.rag.retrieve import MIN_COSINE, MIN_RERANK_SCORE, _expand_context, _to_retrieved_chunk, retrieve
from backend.rag.store import get_chunks_by_ids

# Google retires models for new keys (gemini-2.5-flash returned 404 in Dec 2026), so it can be overridden in .env
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite")
HISTORY_TURNS = 6  # earlier messages sent with each question (3 question/answer pairs)
REWRITE_TURNS = 4  # earlier messages the follow-up rewrite sees
# Older answers are cut to this length for the rewrite (their topic is near the start). The LATEST answer is
# always sent whole: follow-ups like "explain the second point" refer to its structure, and with a 600-char cut
# the rewrite never saw the second bullet (it started at char 831) and picked the first one instead
REWRITE_ANSWER_CHARS = 600
MAX_SOURCES = 10  # carried + new sources sent to the LLM
# Slots always left for new search results in a follow-up. Without this, carried sources piled up turn after
# turn (5 -> 8 -> 10) until a new aspect such as limitations got no new papers at all
NEW_SOURCE_SLOTS = 3
LIBRARY_YEARS = (2017, 2025)
# Without the cross-encoder only the cosine gate is available; retrieve.py recommends ~0.5 when it's used alone
MIN_COSINE_ALONE = 0.5
DEFAULT_TEMPERATURE = 0.2  # low: stick closely to the sources rather than paraphrase freely
CHARS_PER_TOKEN = 4  # rough rule of thumb for English text, used for the token estimates shown in the app


def estimate_tokens(text):
    return round(len(text) / CHARS_PER_TOKEN)


# --- System prompt ---------------------------------------------------------------------------

# The instruction for one answer-style setting. Unknown or missing values fall back to the defaults
def _style_text(prefs, key, options):
    value = (prefs or {}).get(key)
    return options[value if value in options else DEFAULT_STYLE[key]]


# System prompt for the user's answer-style preferences
def build_system_prompt(prefs=None):
    def pick(key, options):
        return _style_text(prefs, key, options)

    return "\n\n".join([
        BASE_RULES,
        "Audience: " + pick("audience", AUDIENCES),
        "Explanation style: " + pick("explanation_style", STYLES),
        "Length: " + pick("answer_length", LENGTHS),
    ])


# --- Follow-up rewrite -----------------------------------------------------------------------

def _conversation_text(history):
    lines = []
    recent = list(history)[-REWRITE_TURNS:]
    latest_answer = max((i for i, m in enumerate(recent) if m["role"] == "assistant"), default=None)
    for i, message in enumerate(recent):
        content = message["content"]
        if message["role"] == "assistant" and i != latest_answer and len(content) > REWRITE_ANSWER_CHARS:
            content = content[:REWRITE_ANSWER_CHARS] + " ..."
        lines.append(f"{message['role']}: {content}")
    return "\n".join(lines)


# Returns (standalone_question, is_follow_up). Uses the LLM; see REWRITE_INSTRUCTIONS in the templates
def rewrite_question(question, history, model=GEMINI_MODEL):
    from google.genai import types

    response = _get_client().models.generate_content(
        model=model,
        contents=rewrite_prompt(_conversation_text(history), question),
        config=types.GenerateContentConfig(
            temperature=0.0, response_mime_type="application/json",
            thinking_config=types.ThinkingConfig(thinking_level="minimal"),
        ),
    )
    result = json.loads(response.text)
    return (result.get("standalone_question") or question).strip(), bool(result.get("is_follow_up"))


# If the rewrite fails (rate limit, bad JSON), fall back to searching the previous question plus this one
def _fallback_rewrite(question, history):
    previous = [m["content"] for m in history if m["role"] == "user"]
    return (f"{previous[-1]}\n{question}", True) if previous else (question, False)


# --- Retrieval -------------------------------------------------------------------------------

# retrieve() keyword arguments for the user's preferences (see accounts.DEFAULT_PREFS)
def retrieval_options(prefs, user_id=None):
    rerank = bool(prefs.get("rerank", True))
    year_range = tuple(prefs.get("year_range") or LIBRARY_YEARS)
    return {
        "k": int(prefs.get("k", 5)),
        "fields": prefs.get("fields") or None,
        # The full range is the same as no filter; passing None also keeps papers that have no year
        "year_range": None if year_range == LIBRARY_YEARS else year_range,
        "owner_ids": ("public", user_id) if user_id else ("public",),
        "max_per_paper": 2,
        "expand_neighbors": 1,
        "rerank": rerank,
        "min_cosine": MIN_COSINE if rerank else MIN_COSINE_ALONE,
        "min_rerank_score": MIN_RERANK_SCORE if rerank else None,
    }


# The sources of the most recent answer, reloaded from the database in their original order (so [n] stays the
# same). Answers saved before chunk ids were stored have none to reload
def previous_sources(history, expand_neighbors=1):
    for message in reversed(list(history)):
        if message["role"] == "assistant":
            citations = [c for c in message.get("citations") or [] if c.get("chunk_id")]
            break
    else:
        return []
    rows = get_chunks_by_ids([c["chunk_id"] for c in citations])
    chunks = []
    for citation in citations:
        row = rows.get(citation["chunk_id"])
        if row is None:
            continue  # e.g. the paper was deleted since
        # Restore both scores as they were when first retrieved. "score" alone is ambiguous (it holds the
        # cross-encoder score when reranking was on), so it is only a fallback for older saved answers
        cosine = citation.get("cosine", citation.get("score", 0))
        chunk = _to_retrieved_chunk({**row, "distance": 1 - cosine})
        chunk.rerank_score = citation.get("rerank_score")
        chunks.append(chunk)
    if chunks and expand_neighbors:
        _expand_context(chunks, expand_neighbors)
    return chunks


# --- Preparing an answer ---------------------------------------------------------------------

@dataclass
class PreparedAnswer:
    question: str                  # what the user typed
    search_query: str              # what was searched: the standalone rewrite for follow-ups
    is_follow_up: bool
    chunks: list                   # sources sent to the LLM; the first `carried` came from the previous answer
    carried: int = 0
    prefs: dict = field(default_factory=dict)
    history: list = field(default_factory=list)
    system_prompt: str = ""
    contents: list = field(default_factory=list)  # Gemini "contents": history turns + the user prompt
    rewrite_failed: bool = False
    rewrite_error: str = ""       # why the rewrite failed (e.g. a rate limit), shown in the prompt inspector

    @property
    def user_prompt(self):
        return self.contents[-1]["parts"][0]["text"] if self.contents else ""

    # Rough token counts of what is sent (system prompt, earlier turns, this turn), before calling the LLM
    def token_estimate(self):
        history = sum(estimate_tokens(c["parts"][0]["text"]) for c in self.contents[:-1])
        estimate = {"system": estimate_tokens(self.system_prompt), "history": history,
                    "user": estimate_tokens(self.user_prompt)}
        estimate["total"] = sum(estimate.values())
        return estimate


# Steps 1-4 above. With no sources, .chunks is [] and the caller should reply NOT_COVERED
def prepare_answer(question, prefs=None, history=(), user_id=None, retrieve_fn=retrieve, rewrite_fn=None):
    prefs = prefs or {}
    history = list(history)
    search_query, is_follow_up, rewrite_error = question, False, ""
    if history:
        try:
            search_query, is_follow_up = (rewrite_fn or rewrite_question)(question, history)
        except Exception as error:
            search_query, is_follow_up = _fallback_rewrite(question, history)
            rewrite_error = f"{type(error).__name__}: {error}"[:300]

    options = retrieval_options(prefs, user_id)
    found = retrieve_fn(search_query, **options)

    carried = previous_sources(history, options["expand_neighbors"]) if is_follow_up else []
    carried = carried[:MAX_SOURCES - NEW_SOURCE_SLOTS]  # cut from the end, so the kept ones keep their [n]
    carried_ids = {c.chunk_id for c in carried}
    chunks = (carried + [c for c in found if c.chunk_id not in carried_ids])[:MAX_SOURCES]

    prepared = PreparedAnswer(question, search_query, is_follow_up, chunks, len(carried), prefs, history,
                              rewrite_failed=bool(rewrite_error), rewrite_error=rewrite_error)
    if chunks:
        prepared.system_prompt = build_system_prompt(prefs)
        standalone = search_query if is_follow_up and search_query.strip() != question.strip() else None
        prepared.contents = build_prompt(question, chunks, history, prefs, standalone)
    return prepared


# --- User prompt -----------------------------------------------------------------------------

def format_sources(chunks):
    blocks = []
    for number, chunk in enumerate(chunks, start=1):
        blocks.append(f"[{number}] {chunk.citation()}\n{chunk.context or chunk.content}")
    return "\n\n".join(blocks)


# Gemini "contents": the recent chat turns, then the sources and the new question.
# The length reminder goes after the question: an instruction next to the question outweighs the system prompt,
# and the length of earlier answers in the chat, which the model otherwise tends to copy
def build_prompt(question, chunks, history=(), prefs=None, standalone=None):
    contents = []
    for message in list(history)[-HISTORY_TURNS:]:
        role = "model" if message["role"] == "assistant" else "user"
        contents.append({"role": role, "parts": [{"text": message["content"]}]})
    text = USER_PROMPT.format(
        sources=format_sources(chunks),
        question=question,
        follow_up_note=FOLLOW_UP_NOTE.format(standalone=standalone) if standalone else "",
        length_reminder=_style_text(prefs, "answer_length", LENGTH_REMINDERS),
    )
    contents.append({"role": "user", "parts": [{"text": text}]})
    return contents


# Short description of each source, saved with the answer. The chunk text is left out to save space; the
# chunk id is kept so a follow-up can reload the same sources
def citation_summary(chunks, carried=0):
    summaries = []
    for number, chunk in enumerate(chunks, start=1):
        arxiv_id = chunk.metadata.get("arxiv_id")
        summaries.append({
            "number": number,
            "chunk_id": chunk.chunk_id,
            "title": chunk.title,
            "page": chunk.page,
            "arxiv_id": arxiv_id,
            "url": f"https://arxiv.org/abs/{arxiv_id}" if arxiv_id else None,
            "uploaded": chunk.metadata.get("source") == "upload",  # one of the user's own papers (backend/rag/uploads.py)
            "field": chunk.metadata.get("field"),
            "year": chunk.metadata.get("year"),
            "score": round(chunk.rerank_score if chunk.rerank_score is not None else chunk.score, 3),
            "cosine": round(chunk.score, 3),
            "rerank_score": None if chunk.rerank_score is None else round(chunk.rerank_score, 3),
            "carried": number <= carried,
        })
    return summaries


# --- LLM -------------------------------------------------------------------------------------

_client = None


def _get_client():
    global _client
    if _client is None:
        api_key = os.environ.get("GEMINI_API_KEY")
        if not api_key:
            raise RuntimeError("GEMINI_API_KEY is not set. Get a free key at https://aistudio.google.com and add it to .env.")
        from google import genai
        _client = genai.Client(api_key=api_key)
    return _client


# Yield the answer text piece by piece as Gemini writes it.
# If usage is a dict, it is filled with Gemini's actual token counts once the reply is complete
def stream_answer(prepared, usage=None, model=GEMINI_MODEL):
    from google.genai import types

    config = types.GenerateContentConfig(
        system_instruction=prepared.system_prompt,
        temperature=float(prepared.prefs.get("temperature", DEFAULT_TEMPERATURE)),
        # Keep the model's hidden "thinking" step minimal: faster replies, and the sources do the heavy lifting.
        # Gemini 3.x uses thinking_level
        thinking_config=types.ThinkingConfig(thinking_level="minimal"),
    )
    stream = _get_client().models.generate_content_stream(model=model, contents=prepared.contents, config=config)
    for piece in stream:
        if piece.usage_metadata is not None and usage is not None:
            usage["prompt"] = piece.usage_metadata.prompt_token_count
            usage["answer"] = piece.usage_metadata.candidates_token_count
        if piece.text:
            yield piece.text


# Non-streaming helper for scripts and notebooks: returns (answer_text, citation summaries)
def answer(question, prefs=None, history=(), user_id=None):
    prepared = prepare_answer(question, prefs, history, user_id)
    if not prepared.chunks:
        return NOT_COVERED, []
    return "".join(stream_answer(prepared)), citation_summary(prepared.chunks, prepared.carried)
