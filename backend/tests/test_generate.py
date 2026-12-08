from backend.rag import generate
from backend.rag.retrieve import RetrievedChunk


def make_chunk(n, arxiv_id="1706.03762", rerank_score=None):
    return RetrievedChunk(
        chunk_id=f"paper{n}_0", paper_id=f"paper{n}", title=f"Paper {n}", page=n,
        content=f"content {n}", score=0.8, metadata={"arxiv_id": arxiv_id, "field": "Computer Science", "year": 2017},
        context=f"context {n}", rerank_score=rerank_score,
    )


def test_retrieval_options_default_prefs_use_both_gates_and_no_filters():
    options = generate.retrieval_options({"fields": [], "year_range": [2017, 2025], "k": 5, "rerank": True}, "u1")
    assert options["fields"] is None
    assert options["year_range"] is None
    assert options["owner_ids"] == ("public", "u1")
    assert options["min_rerank_score"] == generate.MIN_RERANK_SCORE
    assert options["min_cosine"] == generate.MIN_COSINE


def test_retrieval_options_without_rerank_uses_cosine_gate_only():
    options = generate.retrieval_options({"rerank": False, "year_range": [2020, 2022], "fields": ["Economics"]})
    assert options["min_rerank_score"] is None
    assert options["min_cosine"] == generate.MIN_COSINE_ALONE
    assert options["year_range"] == (2020, 2022)
    assert options["fields"] == ["Economics"]


def fake_retrieve_for(*topics):
    calls = []

    def fake_retrieve(question, **options):
        calls.append(question)
        return [make_chunk(10 + i) for i, topic in enumerate(topics) if topic in question.lower()]

    return fake_retrieve, calls


def test_prepare_answer_first_question_skips_rewrite():
    retrieve_fn, calls = fake_retrieve_for("attention")

    def no_rewrite(*args):
        raise AssertionError("rewrite called without history")

    prepared = generate.prepare_answer("How does attention work?", {}, retrieve_fn=retrieve_fn, rewrite_fn=no_rewrite)
    assert calls == ["How does attention work?"]
    assert not prepared.is_follow_up and prepared.carried == 0 and len(prepared.chunks) == 1
    assert prepared.system_prompt.startswith(generate.BASE_RULES)
    assert "Question: How does attention work?" in prepared.user_prompt
    assert prepared.token_estimate()["total"] > 0


def test_prepare_answer_follow_up_searches_rewrite_and_carries_previous_sources(monkeypatch):
    retrieve_fn, calls = fake_retrieve_for("limitations")
    carried = [make_chunk(1), make_chunk(2)]
    monkeypatch.setattr(generate, "previous_sources", lambda history, expand: list(carried))
    history = [{"role": "user", "content": "How does attention work?"}, {"role": "assistant", "content": "..."}]

    prepared = generate.prepare_answer(
        "What are its limitations?", {}, history, retrieve_fn=retrieve_fn,
        rewrite_fn=lambda q, h: ("What are the limitations of attention?", True))
    assert calls == ["What are the limitations of attention?"]
    # previous sources first, so their [n] numbers don't change, then the new ones
    assert [c.chunk_id for c in prepared.chunks] == ["paper1_0", "paper2_0", "paper10_0"]
    assert prepared.carried == 2
    assert "Read as a standalone question: What are the limitations of attention?" in prepared.user_prompt


def test_prepare_answer_refinement_with_no_new_results_still_answers(monkeypatch):
    retrieve_fn, _ = fake_retrieve_for()  # the new search finds nothing
    monkeypatch.setattr(generate, "previous_sources", lambda history, expand: [make_chunk(1)])
    prepared = generate.prepare_answer("Explain the second point in more detail", {},
                                       [{"role": "user", "content": "Q"}, {"role": "assistant", "content": "A"}],
                                       retrieve_fn=retrieve_fn, rewrite_fn=lambda q, h: ("Point two of Q", True))
    assert [c.chunk_id for c in prepared.chunks] == ["paper1_0"]


def test_prepare_answer_new_topic_does_not_carry_sources(monkeypatch):
    retrieve_fn, _ = fake_retrieve_for("pupil")
    monkeypatch.setattr(generate, "previous_sources", lambda *a: (_ for _ in ()).throw(AssertionError("carried")))
    prepared = generate.prepare_answer("Why do pupils dilate?", {}, [{"role": "user", "content": "Q"}],
                                       retrieve_fn=retrieve_fn, rewrite_fn=lambda q, h: (q, False))
    assert prepared.carried == 0 and len(prepared.chunks) == 1
    assert "standalone" not in prepared.user_prompt


def test_prepare_answer_leaves_room_for_new_sources(monkeypatch):
    retrieve_fn, _ = fake_retrieve_for("x", "y", "z", "w")
    monkeypatch.setattr(generate, "previous_sources", lambda h, e: [make_chunk(i) for i in range(1, 11)])
    prepared = generate.prepare_answer("x y z w", {}, [{"role": "user", "content": "Q"}],
                                       retrieve_fn=retrieve_fn, rewrite_fn=lambda q, h: (q, True))
    assert len(prepared.chunks) == generate.MAX_SOURCES
    assert prepared.carried == generate.MAX_SOURCES - generate.NEW_SOURCE_SLOTS


def test_prepare_answer_falls_back_when_rewrite_fails():
    retrieve_fn, calls = fake_retrieve_for("transformers")

    def broken_rewrite(*args):
        raise RuntimeError("429 rate limit")

    history = [{"role": "user", "content": "How do transformers work?"}, {"role": "assistant", "content": "..."}]
    prepared = generate.prepare_answer("what are its limitations?", {}, history,
                                       retrieve_fn=retrieve_fn, rewrite_fn=broken_rewrite)
    assert prepared.rewrite_failed and "429 rate limit" in prepared.rewrite_error
    assert calls == ["How do transformers work?\nwhat are its limitations?"]


def test_prepare_answer_returns_no_chunks_when_not_covered():
    prepared = generate.prepare_answer("best pizza in Philly", {}, retrieve_fn=lambda q, **o: [])
    assert prepared.chunks == [] and prepared.contents == []


def test_answer_skips_llm_when_library_does_not_cover_question(monkeypatch):
    monkeypatch.setattr(generate, "prepare_answer",
                        lambda *a, **k: generate.PreparedAnswer("q", "q", False, []))
    monkeypatch.setattr(generate, "stream_answer", lambda *a, **k: (_ for _ in ()).throw(AssertionError("LLM called")))
    assert generate.answer("best pizza in Philly") == (generate.NOT_COVERED, [])


def test_rewrite_sees_the_whole_latest_answer_but_cuts_older_ones():
    # Shaped like the recorded RL-in-robotics test: the second bullet starts well past 600 characters
    intro = "Reinforcement learning lets a robot learn by trial and error. " * 9
    latest = (intro + "\n\n* **Automating Walking and Movement:** robots learn to walk.\n"
              "* **Mastering Object Manipulation:** robots learn to grasp objects.\n")
    older = "An older answer about something else. " * 30
    history = [
        {"role": "user", "content": "first question"}, {"role": "assistant", "content": older},
        {"role": "user", "content": "How is RL used in robotics?"}, {"role": "assistant", "content": latest},
    ]
    assert latest.index("Mastering Object Manipulation") > generate.REWRITE_ANSWER_CHARS

    text = generate._conversation_text(history)

    assert "Mastering Object Manipulation" in text  # "the second point" is visible to the rewrite
    assert older not in text and older[:generate.REWRITE_ANSWER_CHARS] + " ..." in text


def test_rewrite_prompt_has_few_shot_examples_and_the_conversation():
    from backend.prompts.templates import REWRITE_EXAMPLES, rewrite_prompt
    prompt = rewrite_prompt("user: How do transformers work?", "what are its limitations?")
    for example in REWRITE_EXAMPLES:
        assert example["output"] in prompt
    assert prompt.endswith("Latest message: what are its limitations?\n\nJSON:")


def test_build_prompt_numbers_sources_and_keeps_recent_history():
    history = [{"role": "user" if i % 2 == 0 else "assistant", "content": f"m{i}"} for i in range(10)]
    contents = generate.build_prompt("Q?", [make_chunk(1), make_chunk(2)], history)
    assert len(contents) == generate.HISTORY_TURNS + 1
    assert contents[0]["parts"][0]["text"] == "m4"  # older turns dropped
    assert contents[1]["role"] == "model"  # Gemini calls the assistant "model"
    last = contents[-1]["parts"][0]["text"]
    assert "[1] Paper 1 (arXiv:1706.03762), p. 1\ncontext 1" in last
    assert "[2] Paper 2" in last
    assert "Question: Q?" in last
    assert last.endswith(f"({generate.LENGTH_REMINDERS['Standard']})")  # default length reminder comes last


def test_build_prompt_repeats_chosen_length_after_question():
    contents = generate.build_prompt("Q?", [make_chunk(1)], prefs={"answer_length": "Detailed"})
    assert contents[-1]["parts"][0]["text"].endswith(f"({generate.LENGTH_REMINDERS['Detailed']})")


def test_citation_summary_has_links_and_no_chunk_text():
    summary = generate.citation_summary([make_chunk(1, rerank_score=2.345), make_chunk(2, arxiv_id=None)])
    assert summary[0] == {
        "number": 1, "chunk_id": "paper1_0", "title": "Paper 1", "page": 1, "arxiv_id": "1706.03762",
        "url": "https://arxiv.org/abs/1706.03762", "uploaded": False, "field": "Computer Science", "year": 2017,
        "score": 2.345, "cosine": 0.8, "rerank_score": 2.345, "carried": False,
    }
    assert summary[1]["url"] is None and summary[1]["score"] == 0.8
    assert "content" not in summary[0] and "context" not in summary[0]


def test_system_prompt_defaults_keep_grounding_rules():
    prompt = generate.build_system_prompt()
    assert prompt.startswith(generate.BASE_RULES)
    assert generate.AUDIENCES["Undergraduate"] in prompt
    assert generate.STYLES["Direct explanation"] in prompt
    assert generate.LENGTHS["Standard"] in prompt


def test_system_prompt_follows_answer_style_prefs():
    prompt = generate.build_system_prompt(
        {"audience": "Middle school", "explanation_style": "Feynman technique", "answer_length": "Brief"})
    assert generate.AUDIENCES["Middle school"] in prompt
    assert "Feynman technique" in prompt and "An analogy" in prompt
    assert generate.LENGTHS["Brief"] in prompt
    assert "Cite every factual claim" in prompt  # styles never drop the citation rules


def test_system_prompt_ignores_unknown_values():
    prompt = generate.build_system_prompt({"audience": "PhD wizard", "explanation_style": None})
    assert generate.AUDIENCES["Undergraduate"] in prompt
    assert generate.STYLES["Direct explanation"] in prompt


def test_default_prefs_cover_every_style_option():
    from backend.app.accounts import DEFAULT_PREFS
    for key, options in [("audience", generate.AUDIENCES), ("explanation_style", generate.STYLES),
                         ("answer_length", generate.LENGTHS)]:
        assert DEFAULT_PREFS[key] in options
        assert DEFAULT_PREFS[key] == generate.DEFAULT_STYLE[key]


def test_previous_sources_restore_both_scores_in_order(monkeypatch):
    def fake_rows(ids):
        return {i: {"id": i, "content": f"text {i}", "metadata": {"paper_id": i.split("_")[0], "title": i, "page": 1}}
                for i in ids}

    monkeypatch.setattr(generate, "get_chunks_by_ids", fake_rows)
    citations = generate.citation_summary([make_chunk(2, rerank_score=4.5), make_chunk(1)])
    history = [{"role": "user", "content": "Q"}, {"role": "assistant", "content": "A", "citations": citations}]
    chunks = generate.previous_sources(history, expand_neighbors=0)
    assert [c.chunk_id for c in chunks] == ["paper2_0", "paper1_0"]  # same order, so [n] stays the same
    assert chunks[0].rerank_score == 4.5 and chunks[0].score == 0.8  # cross-encoder score not mistaken for cosine
    assert chunks[1].rerank_score is None and chunks[1].score == 0.8
