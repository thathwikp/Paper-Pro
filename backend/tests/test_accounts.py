# Runs against the real users/conversations tables, using throwaway accounts that are deleted afterwards
import uuid

import pytest

from backend.app import accounts


@pytest.fixture
def make_user():
    created = []

    def _make(password="correct horse"):
        user = accounts.create_user(f"test_{uuid.uuid4().hex[:10]}", password)
        created.append(user["id"])
        return user

    yield _make
    for user_id in created:
        accounts.delete_user(user_id)  # cascades to preferences, chats and messages


def test_sign_up_and_log_in(make_user):
    user = make_user()
    assert accounts.authenticate(user["username"], "correct horse") == user
    assert accounts.authenticate(user["username"].upper(), "correct horse") == user  # usernames ignore case
    assert accounts.authenticate(user["username"], "wrong password") is None
    assert accounts.authenticate("no_such_user_xyz", "correct horse") is None


def test_password_is_hashed(make_user):
    user = make_user()
    stored = accounts.get_connection().execute("select password_hash from users where id = %s", (user["id"],)).fetchone()[0]
    assert "correct horse" not in stored and stored.startswith("$2")


def test_duplicate_and_invalid_sign_ups_are_rejected(make_user):
    user = make_user()
    with pytest.raises(accounts.AccountError, match="taken"):
        accounts.create_user(user["username"], "another password")
    with pytest.raises(accounts.AccountError):
        accounts.create_user("short_pw_user", "123")
    with pytest.raises(accounts.AccountError):
        accounts.create_user("bad name!", "long enough password")


def test_preferences_default_then_saved(make_user):
    user = make_user()
    assert accounts.get_prefs(user["id"]) == accounts.DEFAULT_PREFS
    prefs = {"fields": ["Economics"], "year_range": [2020, 2025], "k": 7, "rerank": False}
    accounts.save_prefs(user["id"], prefs)
    # Saved values win; settings added after the user saved (e.g. answer style) fall back to the defaults
    assert accounts.get_prefs(user["id"]) == {**accounts.DEFAULT_PREFS, **prefs}


def test_chats_are_saved_and_private(make_user):
    alice, bob = make_user(), make_user()
    chat = accounts.create_conversation(alice["id"], "Transformers")
    accounts.add_message(chat, alice["id"], "user", "How does attention work?")
    accounts.add_message(chat, alice["id"], "assistant", "It weighs tokens [1].", [{"number": 1, "title": "Attention"}])

    messages = accounts.get_messages(chat, alice["id"])
    assert [m["role"] for m in messages] == ["user", "assistant"]
    assert messages[1]["citations"] == [{"number": 1, "title": "Attention"}]
    assert [c["title"] for c in accounts.list_conversations(alice["id"])] == ["Transformers"]

    # Bob can't see, write to or delete Alice's chat
    assert accounts.list_conversations(bob["id"]) == []
    assert accounts.get_messages(chat, bob["id"]) == []
    with pytest.raises(accounts.AccountError):
        accounts.add_message(chat, bob["id"], "user", "sneaky")
    accounts.delete_conversation(chat, bob["id"])
    assert len(accounts.get_messages(chat, alice["id"])) == 2

    accounts.delete_conversation(chat, alice["id"])
    assert accounts.list_conversations(alice["id"]) == []
