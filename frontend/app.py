# Paper Pro web app: log in, chat with the paper library, and keep chats and preferences per user
# Run from the project root:  streamlit run frontend/app.py
import sys
from pathlib import Path

import streamlit as st

# Streamlit puts only this file's folder (frontend/) on the import path; add the project root so `backend` imports
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

st.set_page_config(page_title="Paper Pro", page_icon="📄", layout="wide")


# Importing the backend loads the embedding model and connects to Supabase, which takes a while.
# cache_resource does it once per server process instead of on every Streamlit rerun
@st.cache_resource(show_spinner="Loading models and connecting to the paper library...")
def load_backend():
    from backend.app import accounts
    from backend.rag import generate
    from backend.rag.build_library import CATEGORIES
    from backend.rag.rerank import _get_model
    _get_model()  # load the cross-encoder now rather than on the first question
    return accounts, generate, list(CATEGORIES)


accounts, generate, FIELDS = load_backend()
state = st.session_state


# --- Login -----------------------------------------------------------------------------------

def login_page():
    st.title("📄 Paper Pro")
    st.caption("Ask questions about 1,485 arXiv papers and get answers with citations.")
    log_in, sign_up = st.tabs(["Log in", "Sign up"])

    with log_in, st.form("login"):
        username = st.text_input("Username")
        password = st.text_input("Password", type="password")
        if st.form_submit_button("Log in", type="primary"):
            user = accounts.authenticate(username, password)
            if user:
                start_session(user)
            else:
                st.error("Wrong username or password.")

    with sign_up, st.form("signup"):
        username = st.text_input("Choose a username")
        password = st.text_input("Choose a password", type="password",
                                 help=f"At least {accounts.MIN_PASSWORD_LENGTH} characters.")
        confirm = st.text_input("Repeat the password", type="password")
        if st.form_submit_button("Create account", type="primary"):
            if password != confirm:
                st.error("The passwords don't match.")
            else:
                try:
                    start_session(accounts.create_user(username, password))
                except accounts.AccountError as error:
                    st.error(str(error))


def start_session(user):
    state.user = user
    state.prefs = accounts.get_prefs(user["id"])
    state.conversation_id = None
    st.rerun()


def log_out():
    for key in ("user", "prefs", "conversation_id", "prompt_log", "show_inspector"):
        state.pop(key, None)


# --- Sidebar ---------------------------------------------------------------------------------

def sidebar(user_id):
    with st.sidebar:
        st.markdown(f"Signed in as **{state.user['username']}**")
        st.button("Log out", on_click=log_out, use_container_width=True)
        if st.button("➕ New chat", type="primary", use_container_width=True):
            state.conversation_id = None
            st.rerun()

        st.subheader("Chats")
        conversations = accounts.list_conversations(user_id)
        if not conversations:
            st.caption("No saved chats yet.")
        for conversation in conversations:
            open_col, delete_col = st.columns([5, 1])
            selected = conversation["id"] == state.conversation_id
            if open_col.button(conversation["title"], key=f"open_{conversation['id']}", use_container_width=True,
                               type="secondary" if not selected else "tertiary"):
                state.conversation_id = conversation["id"]
                st.rerun()
            if delete_col.button("🗑", key=f"delete_{conversation['id']}", help="Delete this chat"):
                accounts.delete_conversation(conversation["id"], user_id)
                if selected:
                    state.conversation_id = None
                st.rerun()

        st.subheader("Preferences")
        answer_style_panel(user_id)
        search_settings_panel(user_id)


# Merge the changed settings into the user's preferences and save them. Each panel saves only its own keys
def update_prefs(user_id, changes, message):
    state.prefs = {**state.prefs, **changes}
    accounts.save_prefs(user_id, state.prefs)
    st.toast(message)


def _option_index(options, value):
    options = list(options)
    return options.index(value) if value in options else 0


# Personal preferences: how the LLM writes its answers (turned into prompt instructions by generate.build_system_prompt).
# Form keys must differ from every session_state key: a form named "prefs" would claim state.prefs
def answer_style_panel(user_id):
    prefs = state.prefs
    with st.expander("🎓 Answer style"), st.form("answer_style_form"):
        audiences = list(generate.AUDIENCES)
        audience = st.select_slider("Audience education level", audiences, value=prefs["audience"]
                                    if prefs["audience"] in audiences else generate.DEFAULT_STYLE["audience"],
                                    help="How advanced the vocabulary and assumed background are.")
        style = st.radio("Explanation style", list(generate.STYLES),
                         index=_option_index(generate.STYLES, prefs["explanation_style"]),
                         help="Feynman technique: a simple explanation, an analogy, the tricky part, "
                              "then a one-sentence summary.")
        length = st.radio("Answer length", list(generate.LENGTHS), horizontal=True,
                          index=_option_index(generate.LENGTHS, prefs["answer_length"]))
        if st.form_submit_button("Save answer style"):
            update_prefs(user_id, {"audience": audience, "explanation_style": style, "answer_length": length},
                         "Answer style saved")


# Search and model settings: which papers are searched and how, plus the LLM's sampling temperature
def search_settings_panel(user_id):
    prefs = state.prefs
    with st.expander("🔧 Search & model settings"), st.form("search_settings_form"):
        fields = st.multiselect("Fields to search (empty = all)", FIELDS,
                                default=[f for f in prefs["fields"] if f in FIELDS])
        years = st.slider("Publication years", *generate.LIBRARY_YEARS, value=tuple(prefs["year_range"]))
        k = st.slider("Sources per answer", 3, 10, value=int(prefs["k"]))
        rerank = st.toggle("Rerank with cross-encoder (more accurate, a bit slower)", value=prefs["rerank"])
        temperature = st.slider("LLM temperature", 0.0, 1.0, value=float(prefs["temperature"]), step=0.1,
                                help="Lower sticks closer to the sources' wording; higher paraphrases more freely.")
        if st.form_submit_button("Save settings"):
            update_prefs(user_id, {"fields": fields, "year_range": list(years), "k": k, "rerank": rerank,
                                   "temperature": temperature}, "Settings saved")


# --- Chat ------------------------------------------------------------------------------------

MAX_REQUEST_CHARS = 2000  # setting max_chars makes the chat box show a live character counter
NOTICE = ("AI-generated from the cited excerpts and can be wrong or incomplete. "
          "Check the papers before relying on it; it is not a substitute for reading them or for expert advice.")


def show_sources(citations):
    if not citations:
        return
    with st.expander(f"Sources ({len(citations)})"):
        for c in citations:
            title = f"[{c['title']}]({c['url']})" if c.get("url") else c["title"]
            details = " · ".join(str(x) for x in (c.get("field"), c.get("year")) if x)
            if c.get("carried"):
                details += " · kept from the previous answer"
            st.markdown(f"**[{c['number']}]** {title}, p. {c['page']}" + (f"  \n_{details}_" if details else ""))


def show_assistant_message(content, citations):
    # A follow-up keeps the previous answer's sources, so carried sources mark it as a refinement
    carried = sum(1 for c in citations or [] if c.get("carried"))
    if carried:
        st.caption(f"🔁 Follow-up: builds on the previous answer and keeps its {carried} sources")
    st.markdown(content)
    show_sources(citations)
    if citations:
        st.caption(f"⚠️ {NOTICE}")


# --- Prompt inspector (right-hand panel) -----------------------------------------------------
# Shows exactly what was sent to the LLM for each turn: the follow-up rewrite, the system prompt, the user prompt
# and token counts. Kept in the session only (not saved to the database)

def log_prompt(conversation_id, prepared, usage):
    entry = {
        "question": prepared.question,
        "search_query": prepared.search_query,
        "is_follow_up": prepared.is_follow_up,
        "rewrite_failed": prepared.rewrite_failed,
        "rewrite_error": prepared.rewrite_error,
        "carried": prepared.carried,
        "sources": len(prepared.chunks),
        "system_prompt": prepared.system_prompt,
        "user_prompt": prepared.user_prompt,
        "history_turns": max(len(prepared.contents) - 1, 0),
        "estimate": prepared.token_estimate() if prepared.chunks else None,
        "usage": dict(usage),
    }
    state.setdefault("prompt_log", {}).setdefault(conversation_id, []).append(entry)


def toggle_inspector():
    state.show_inspector = not state.get("show_inspector", False)


def prompt_inspector():
    head, close = st.columns([5, 1], vertical_alignment="center")
    head.subheader("🔍 Prompt inspector")
    close.button("✖", on_click=toggle_inspector, help="Close the panel", key="close_inspector")

    entries = state.get("prompt_log", {}).get(state.conversation_id, [])
    if not entries:
        st.caption("Ask a question to see the exact prompt sent to Gemini. "
                   "Below is the system prompt your current answer style produces.")
        st.code(generate.build_system_prompt(state.prefs), language=None, wrap_lines=True)
        return

    labels = [f"Turn {i}: {e['question'][:40]}" for i, e in enumerate(entries, start=1)]
    index = st.selectbox("Turn", range(len(entries)), index=len(entries) - 1, format_func=labels.__getitem__)
    entry = entries[index]

    request_col, prompt_col, actual_col = st.columns(3)
    request_col.metric("Request", f"{len(entry['question'])} chars",
                       f"≈{generate.estimate_tokens(entry['question'])} tokens", delta_color="off")
    if entry["estimate"]:
        prompt_col.metric("Prompt (estimate)", f"≈{entry['estimate']['total']:,} tokens",
                          f"{entry['estimate']['user']:,} this turn", delta_color="off")
    if entry["usage"].get("prompt"):
        actual_col.metric("Gemini counted", f"{entry['usage']['prompt']:,} in",
                          f"{entry['usage'].get('answer') or 0:,} out", delta_color="off")

    st.markdown("**1. Follow-up rewrite**")
    if entry["is_follow_up"]:
        failed = " (rewrite failed; searched the previous question + this one)" if entry["rewrite_failed"] else ""
        st.markdown(f"Follow-up detected{failed}. Searched for:  \n> {entry['search_query']}")
        if entry.get("rewrite_error"):
            st.caption(f"Rewrite error: {entry['rewrite_error']}")
    elif entry["history_turns"] or entry["search_query"] != entry["question"]:
        st.markdown("New topic: searched the question as typed.")
    else:
        st.markdown("First question in the chat: no rewrite needed.")

    st.markdown("**2. Retrieval**")
    if entry["sources"]:
        carried = f", {entry['carried']} kept from the previous answer" if entry["carried"] else ""
        st.markdown(f"{entry['sources']} sources sent to the LLM{carried}.")
    else:
        st.markdown("The relevance gate found nothing in the library, so the LLM was **not** called.")
        return

    st.markdown("**3. Prompts sent to Gemini**")
    with st.expander("System prompt (role, grounding rules, your answer style)", expanded=True):
        st.code(entry["system_prompt"], language=None, wrap_lines=True)
    with st.expander(f"User prompt (sources + question; after {entry['history_turns']} earlier chat messages)"):
        st.code(entry["user_prompt"], language=None, wrap_lines=True)


def chat_page(user_id):
    history = accounts.get_messages(state.conversation_id, user_id) if state.conversation_id else []

    if state.get("show_inspector"):
        chat_col, panel_col = st.columns([3, 2], gap="large")
        with panel_col, st.container(height=780, border=True):
            prompt_inspector()
    else:
        chat_col = st.container()
        _, button_col = st.columns([5, 1])
        button_col.button("🔍 Show prompt", on_click=toggle_inspector, use_container_width=True,
                          help="Open a panel showing the exact prompts sent to the LLM")

    with chat_col:
        if not history:
            st.title("📄 Paper Pro")
            st.markdown("Ask a question and I'll answer from the paper library, citing the papers I used. "
                        "Then ask follow-ups to refine the answer, such as *make it simpler* or "
                        "*explain the second point in more detail*. For example: *How do transformers use "
                        "attention?* or *What causes the pupil to dilate during mental effort?*")
        for message in history:
            with st.chat_message(message["role"]):
                if message["role"] == "assistant":
                    show_assistant_message(message["content"], message["citations"])
                else:
                    st.markdown(message["content"])

    question = st.chat_input("Ask about the papers... (Shift+Enter for a new line)", max_chars=MAX_REQUEST_CHARS)
    if not question:
        return

    usage = {}
    with chat_col:
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            try:
                with st.spinner("Searching the library..."):
                    prepared = generate.prepare_answer(question, state.prefs, history, user_id)
                citations = generate.citation_summary(prepared.chunks, prepared.carried)
                if prepared.chunks:
                    if prepared.carried:
                        st.caption(f"🔁 Follow-up: builds on the previous answer and keeps its "
                                   f"{prepared.carried} sources")
                    answer = st.write_stream(generate.stream_answer(prepared, usage))
                else:
                    answer = generate.NOT_COVERED
                    st.markdown(answer)
                show_sources(citations)
            except Exception as error:  # e.g. Gemini rate limit or a dropped connection; nothing is saved
                st.error(f"Something went wrong: {error}")
                return

    # Save both turns only once the answer succeeded, so a failed call leaves no half-finished exchange
    if state.conversation_id is None:
        state.conversation_id = accounts.create_conversation(user_id, title=question[:60])
    accounts.add_message(state.conversation_id, user_id, "user", question)
    accounts.add_message(state.conversation_id, user_id, "assistant", answer, citations)
    log_prompt(state.conversation_id, prepared, usage)
    st.rerun()  # refresh the sidebar's chat list and the prompt inspector


# --- Main ------------------------------------------------------------------------------------

if "user" not in state:
    login_page()
else:
    sidebar(state.user["id"])
    chat_page(state.user["id"])
