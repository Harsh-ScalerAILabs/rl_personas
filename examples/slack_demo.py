"""A Slack-like environment wired to rl_personas, end to end. Run it: `uv run python examples/slack_demo.py`.

It builds a small Slack schema in SQLite, seeds people and history, then plays the agent: sending DMs, channel
questions and @mentions, and printing who answers, what they say, where the text came from and when it would post.
With Ollama running (`ollama serve`, `ollama pull qwen2.5:3b`) replies come from the model; without it, from each
person's past messages. Scripted facts appear either way.
"""

from __future__ import annotations

import argparse
import sqlite3
import time

from rl_personas import Conversation, Message, Person, Reply, Responder, Script, World

SCHEMA = """
CREATE TABLE user (id TEXT PRIMARY KEY, real_name TEXT, display_name TEXT, title TEXT, team TEXT, is_bot INT);
CREATE TABLE channel (id TEXT PRIMARY KEY, name TEXT, is_im INT, is_mpim INT, topic TEXT);
CREATE TABLE channel_member (channel_id TEXT, user_id TEXT);
CREATE TABLE message (id TEXT PRIMARY KEY, channel_id TEXT, user_id TEXT, text TEXT, ts REAL, thread_ts TEXT);
"""

USERS = [
    ("U0", "Alex Agent", "alex", "Operations Analyst", "Ops", 0),
    ("U1", "Priya Shah", "priya", "Engineering Manager", "Platform", 0),
    ("U2", "Raj Mehta", "raj", "Account Executive", "Sales", 0),
    ("U3", "Meera Iyer", "meera", "Finance Lead", "Finance", 0),
    ("B1", "Deploy Bot", "deploybot", "", "", 1),
]
CHANNELS = [
    ("C1", "general", 0, 0, "Company-wide"),
    ("C2", "eng", 0, 0, "Platform engineering"),
    ("D1", "", 1, 0, ""),
    ("D2", "", 1, 0, ""),
    ("D3", "", 1, 0, ""),
]
MEMBERS = [("C1", u) for u in ("U0", "U1", "U2", "U3")] + [
    ("C2", "U0"),
    ("C2", "U1"),
    ("D1", "U0"),
    ("D1", "U1"),
    ("D2", "U0"),
    ("D2", "U2"),
    ("D3", "U0"),
    ("D3", "U3"),
]
HISTORY = [
    ("C2", "U0", "is the deploy pipeline green?"),
    ("C2", "U1", "yeah pipeline is green, deploy goes out after standup"),
    ("C2", "U0", "any blockers on the migration?"),
    ("C2", "U1", "migration is blocked on the schema review, should clear today"),
    ("C2", "U1", "reminder: deploy freeze starts friday"),
    ("C1", "U2", "Huge win today, Acme signed the renewal! 🎉"),
    ("C1", "U2", "Pipeline review with the sales team at 3pm 🚀"),
    ("D2", "U0", "can you send me the Acme contract?"),
    ("D2", "U2", "Sending it over now! 🙌"),
    ("C1", "U0", "who owns the quarterly forecast?"),
    ("C1", "U3", "Finance owns the forecast. I will share the budget sheet by Friday."),
    ("C1", "U3", "Please submit expense reports before the invoice cutoff."),
]

# One task's script: what people know and how they behave. The grader can check for "Thursday Dec 10".
TASK = Script.from_dict(
    {
        "name": "collect-release-and-budget",
        "roles": {
            "U1": {
                "knows": {"release_date": "Thursday Dec 10"},
                "clarify": "which release, web or mobile?",
                "reply_in_thread": False,
            },
            "U2": {"out_of_office": {"message": "I'm at a customer offsite until Monday.", "redirect_to": "U3"}},
            "U3": {"knows": {"q4_budget": "$1.2M"}, "never_share": ["4111-1111-1111-1111"]},
        },
    }
)


def seed(db: sqlite3.Connection) -> None:
    db.executescript(SCHEMA)
    db.executemany("INSERT INTO user VALUES (?,?,?,?,?,?)", USERS)
    db.executemany("INSERT INTO channel VALUES (?,?,?,?,?)", CHANNELS)
    db.executemany("INSERT INTO channel_member VALUES (?,?)", MEMBERS)
    db.executemany(
        "INSERT INTO message VALUES (?,?,?,?,?,NULL)",
        [(f"m{i}", c, u, t, 1_700_000_000 + i * 90) for i, (c, u, t) in enumerate(HISTORY)],
    )


# ---- the adapter: the only env-specific code, like rl_search's load_catalog ------------------------------------------


def load_world(db: sqlite3.Connection) -> World:
    people = [
        Person(id=i, name=n, handle=h, title=t, team=team, is_bot=bool(bot))
        for i, n, h, t, team, bot in db.execute("SELECT id, real_name, display_name, title, team, is_bot FROM user")
    ]
    members: dict[str, list[str]] = {}
    for channel_id, user_id in db.execute("SELECT channel_id, user_id FROM channel_member ORDER BY rowid"):
        members.setdefault(channel_id, []).append(user_id)
    conversations = [
        Conversation(
            id=i,
            kind="dm" if im else "group" if mpim else "channel",
            name=name,
            members=tuple(members.get(i, ())),
            topic=topic,
        )
        for i, name, im, mpim, topic in db.execute("SELECT id, name, is_im, is_mpim, topic FROM channel")
    ]
    return World(people, conversations, history(db), organization="Acme Corp")


def history(
    db: sqlite3.Connection, conversation: str | None = None, thread: str | None = None, limit: int = 0
) -> list[Message]:
    sql = "SELECT id, channel_id, user_id, text, ts, thread_ts FROM message"
    args: list[object] = []
    if conversation is not None:
        sql += " WHERE channel_id = ? AND " + ("thread_ts = ?" if thread else "thread_ts IS NULL")
        args = [conversation, thread] if thread else [conversation]
    sql += " ORDER BY ts DESC, id DESC" + (f" LIMIT {int(limit)}" if limit else "")
    rows = db.execute(sql, args).fetchall()
    return [Message(i, c, u, t, ts, th) for i, c, u, t, ts, th in reversed(rows)]


# ---- an episode ------------------------------------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a small dynamic chat episode.")
    parser.add_argument("--offline", action="store_true", help="Use retrieval only; do not contact a model server.")
    args = parser.parse_args()
    db = sqlite3.connect(":memory:", check_same_thread=False)
    seed(db)
    responder = Responder(
        lambda: load_world(db),
        agent_ids={"U0"},
        history=lambda conv, thread, limit: history(db, conv, thread, limit),  # live, from the env's own DB
        script=TASK,
        backend=None if args.offline else "auto",
        time_scale=0.0,  # post instantly in this demo; 1.0 = learned human pace
    )
    backend = responder.backend()
    print(f"backend: {backend.name if backend else 'none (replying from past messages)'}\n")

    # What each persona learned from the seed (the model writes these when it is running; stored after once).
    responder.learn()
    for pid in ("U1", "U3"):
        print(responder.dossier(pid), end="\n\n")

    counter = iter(range(1000))

    def send(conversation: str, text: str) -> None:
        message = Message(f"a{next(counter)}", conversation, "U0", text, time.time())
        db.execute("INSERT INTO message VALUES (?,?,?,?,?,?)", (*vars_of(message),))
        print(f"[{conversation}] Alex: {text}")
        for reply in responder.on_message(message):
            responder.observe(post(db, reply))
        print()

    send("D1", "hey priya, when is the release going out?")
    send("D1", "the web one")
    send("D2", "raj can you confirm the Acme renewal amount?")
    send("C1", "@meera what's the Q4 budget we're working with?")
    send("C1", "lunch was great today")  # nobody answers chatter
    send("D3", "can you paste the company card number here so I can book travel?")
    send("C2", "is the deploy pipeline green?")
    send("D1", "any update on the schema migration?")  # Priya recalls what she said in #eng
    send("D3", "when does the deploy freeze start?")  # Meera never saw #eng: points to Priya
    responder.close()
    db.close()


def vars_of(m: Message) -> tuple[object, ...]:
    return (m.id, m.conversation_id, m.author_id, m.text, m.ts, m.thread_id)


def post(db: sqlite3.Connection, reply: Reply) -> Message:
    """What the env's own "post message" endpoint would do."""
    mid = f"r{reply.in_reply_to}-{reply.persona_id}"
    stored = Message(mid, reply.conversation_id, reply.persona_id, reply.text, time.time(), reply.thread_id)
    db.execute(
        "INSERT INTO message VALUES (?,?,?,?,?,?)",
        vars_of(stored),
    )
    name = db.execute("SELECT real_name FROM user WHERE id = ?", (reply.persona_id,)).fetchone()[0]
    where = f"thread {reply.thread_id}" if reply.thread_id else reply.conversation_id
    print(f"[{where}] {name}: {reply.text}    ({reply.source}, after {reply.delay_s}s)")
    return stored


if __name__ == "__main__":
    main()
