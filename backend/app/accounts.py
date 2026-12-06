# User accounts, per-user preferences and saved chats, stored in the same Supabase Postgres as the papers
#
# Passwords are hashed with bcrypt (salted, deliberately slow), so the database never holds them in plain text.
# Every chat query filters by user_id as well as the conversation id, so one user can never read or
# change another user's chats, even with a guessed conversation id.
import uuid

import bcrypt
from psycopg.types.json import Jsonb

from backend.rag.store import _retry_on_disconnect, get_connection

MIN_PASSWORD_LENGTH = 8
MAX_USERNAME_LENGTH = 40

# Preferences a new user starts with (see app.py for how each is used)
DEFAULT_PREFS = {
    # Answer style (how the LLM writes; see generate.build_system_prompt)
    "audience": "Undergraduate", "explanation_style": "Direct explanation", "answer_length": "Standard",
    # Search and model settings
    "fields": [], "year_range": [2017, 2025], "k": 5, "rerank": True, "temperature": 0.2,
}

# Mirrors backend/db/schema.sql. RLS with no policies blocks Supabase's public REST API; the backend
# connects as the postgres role, which bypasses RLS
SCHEMA = [
    """create table if not exists users (
         id uuid primary key default gen_random_uuid(),
         username text unique not null,
         password_hash text not null,
         created_at timestamptz not null default now())""",
    """create table if not exists user_preferences (
         user_id uuid primary key references users(id) on delete cascade,
         prefs jsonb not null default '{}'::jsonb)""",
    """create table if not exists conversations (
         id uuid primary key default gen_random_uuid(),
         user_id uuid not null references users(id) on delete cascade,
         title text not null default 'New chat',
         created_at timestamptz not null default now(),
         updated_at timestamptz not null default now())""",
    """create table if not exists messages (
         id bigserial primary key,
         conversation_id uuid not null references conversations(id) on delete cascade,
         role text not null check (role in ('user', 'assistant')),
         content text not null,
         citations jsonb not null default '[]'::jsonb,
         created_at timestamptz not null default now())""",
    "create index if not exists conversations_user_idx on conversations (user_id, updated_at desc)",
    "create index if not exists messages_conversation_idx on messages (conversation_id, id)",
    "alter table users enable row level security",
    "alter table user_preferences enable row level security",
    "alter table conversations enable row level security",
    "alter table messages enable row level security",
]


class AccountError(ValueError):
    """A sign-up or login problem that can be shown to the user as is."""


@_retry_on_disconnect
def ensure_schema():
    for statement in SCHEMA:
        get_connection().execute(statement)


# --- Users -----------------------------------------------------------------------------------

def _normalize_username(username):
    return (username or "").strip().lower()


# Create an account and return {"id", "username"}. Raises AccountError for invalid or taken usernames
@_retry_on_disconnect
def create_user(username, password):
    username = _normalize_username(username)
    if not username or len(username) > MAX_USERNAME_LENGTH or not username.replace("_", "").replace(".", "").isalnum():
        raise AccountError(f"Usernames are 1-{MAX_USERNAME_LENGTH} letters, digits, '_' or '.'.")
    if len(password or "") < MIN_PASSWORD_LENGTH:
        raise AccountError(f"Passwords need at least {MIN_PASSWORD_LENGTH} characters.")
    password_hash = bcrypt.hashpw(password.encode(), bcrypt.gensalt()).decode()
    row = get_connection().execute(
        "insert into users (username, password_hash) values (%s, %s)"
        " on conflict (username) do nothing returning id",
        (username, password_hash),
    ).fetchone()
    if row is None:
        raise AccountError("That username is taken.")
    return {"id": str(row[0]), "username": username}


# Return {"id", "username"} if the password is right, else None (same answer for unknown users)
@_retry_on_disconnect
def authenticate(username, password):
    row = get_connection().execute(
        "select id, password_hash from users where username = %s", (_normalize_username(username),)
    ).fetchone()
    if row is None or not bcrypt.checkpw((password or "").encode(), row[1].encode()):
        return None
    return {"id": str(row[0]), "username": _normalize_username(username)}


@_retry_on_disconnect
def delete_user(user_id):
    get_connection().execute("delete from users where id = %s", (user_id,))


# --- Preferences -----------------------------------------------------------------------------

@_retry_on_disconnect
def get_prefs(user_id):
    row = get_connection().execute("select prefs from user_preferences where user_id = %s", (user_id,)).fetchone()
    return {**DEFAULT_PREFS, **(row[0] if row else {})}


@_retry_on_disconnect
def save_prefs(user_id, prefs):
    get_connection().execute(
        "insert into user_preferences (user_id, prefs) values (%s, %s)"
        " on conflict (user_id) do update set prefs = excluded.prefs",
        (user_id, Jsonb(prefs)),
    )


# --- Conversations and messages --------------------------------------------------------------

# The user's chats, most recently used first: [{"id", "title", "updated_at"}]
@_retry_on_disconnect
def list_conversations(user_id):
    rows = get_connection().execute(
        "select id, title, updated_at from conversations where user_id = %s order by updated_at desc",
        (user_id,),
    ).fetchall()
    return [{"id": str(r[0]), "title": r[1], "updated_at": r[2]} for r in rows]


# Not retried on disconnect: a retry after a lost reply could create the chat twice
def create_conversation(user_id, title="New chat"):
    conversation_id = str(uuid.uuid4())
    get_connection().execute(
        "insert into conversations (id, user_id, title) values (%s, %s, %s)",
        (conversation_id, user_id, title[:120]),
    )
    return conversation_id


@_retry_on_disconnect
def rename_conversation(conversation_id, user_id, title):
    get_connection().execute(
        "update conversations set title = %s where id = %s and user_id = %s",
        (title[:120], conversation_id, user_id),
    )


@_retry_on_disconnect
def delete_conversation(conversation_id, user_id):
    get_connection().execute("delete from conversations where id = %s and user_id = %s", (conversation_id, user_id))


# Messages of one chat in order: [{"role", "content", "citations"}]. Empty if the chat isn't the user's
@_retry_on_disconnect
def get_messages(conversation_id, user_id):
    rows = get_connection().execute(
        "select m.role, m.content, m.citations from messages m"
        " join conversations c on c.id = m.conversation_id"
        " where m.conversation_id = %s and c.user_id = %s order by m.id",
        (conversation_id, user_id),
    ).fetchall()
    return [{"role": r[0], "content": r[1], "citations": r[2]} for r in rows]


# Append a message and mark the chat as recently used. Raises AccountError if the chat isn't the user's.
# citations should be the short summaries from generate.citation_summary (no chunk text), to save space.
# Not retried on disconnect: a retry after a lost reply could store the message twice
def add_message(conversation_id, user_id, role, content, citations=()):
    with get_connection().transaction():
        updated = get_connection().execute(
            "update conversations set updated_at = now() where id = %s and user_id = %s",
            (conversation_id, user_id),
        ).rowcount
        if not updated:
            raise AccountError("Conversation not found.")
        get_connection().execute(
            "insert into messages (conversation_id, role, content, citations) values (%s, %s, %s, %s)",
            (conversation_id, role, content, Jsonb(list(citations))),
        )


# Size of the whole database in MB (the Supabase free tier allows 500)
@_retry_on_disconnect
def db_size_mb():
    return get_connection().execute("select pg_database_size(current_database())").fetchone()[0] / 1024 ** 2


ensure_schema()
