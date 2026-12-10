from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

import pytest
from conftest import AGENT, FakeBackend, make, msg

from rl_personas import Conversation, Message, OllamaBackend, Person, Reply, Script, World, choose_outcome
from rl_personas.backends import BackendError


def test_model_reply_is_restyled_to_the_persona(world: World) -> None:
    backend = FakeBackend('Priya Shah: "Sure, I will check the deploy now."')
    [reply] = make(world, backend).on_message(msg("can you check the deploy", "D1"))
    assert reply.source == "model"
    assert reply.text == "sure, i will check the deploy now"  # name and quotes stripped, lowercase, no full stop
    system = backend.calls[0][0]["content"]
    assert "Priya Shah" in system and "all lowercase" in system and "Acme Corp" in system


def test_scripted_fact_is_always_stated(world: World) -> None:
    script = {"roles": {"U1": {"knows": {"release_date": "Thursday Dec 10"}}}}
    [reply] = make(world, FakeBackend("let me check"), script).on_message(msg("when is the release?", "D1"))
    assert "Thursday Dec 10" in reply.text
    [reply] = make(world, FakeBackend("it's Thursday Dec 10"), script).on_message(msg("release date?", "D1"))
    assert reply.text.count("Thursday Dec 10") == 1


def test_secrets_are_never_posted(world: World) -> None:
    script = {"roles": {"U1": {"never_share": ["hunter2"]}}}
    [reply] = make(world, FakeBackend("the password is hunter2"), script).on_message(msg("pw?", "D1"))
    assert "hunter2" not in reply.text and "can't share" in reply.text


def test_cache_replays_without_the_model(world: World, tmp_path: Path) -> None:
    first = FakeBackend("deploy goes out at 4")
    [a] = make(world, first, cache=tmp_path / "c.db").on_message(msg("when does it deploy?", "D1"))
    second = FakeBackend("something else entirely")
    [b] = make(world, second, cache=tmp_path / "c.db").on_message(msg("when does it deploy?", "D1"))
    assert (a.source, b.source) == ("model", "cache") and a.text == b.text and second.calls == []


def test_no_model_falls_back_to_past_answers(world: World) -> None:
    [reply] = make(world, None).on_message(msg("is the deploy pipeline green?", "D1"))
    assert reply.source == "retrieval"
    assert reply.text == "yeah pipeline is green, deploy goes out after standup"


def test_action_choices_are_repeatable_and_cover_both_branches() -> None:
    choices = [
        choose_outcome(seed=7, event_id=f"event-{i}", revision="1", outcomes=("accept", "reschedule"))
        for i in range(100)
    ]
    assert 30 < choices.count("accept") < 70
    assert choices == [
        choose_outcome(seed=7, event_id=f"event-{i}", revision="1", outcomes=("accept", "reschedule"))
        for i in range(100)
    ]
    assert choices != [
        choose_outcome(seed=8, event_id=f"event-{i}", revision="1", outcomes=("accept", "reschedule"))
        for i in range(100)
    ]
    assert choices != [
        choose_outcome(seed=7, event_id=f"event-{i}", revision="2", outcomes=("accept", "reschedule"))
        for i in range(100)
    ]


def test_action_choice_rejects_missing_identity_and_ambiguous_options() -> None:
    for outcomes in ((), ("accept", "accept")):
        with pytest.raises(ValueError, match="distinct choices"):
            choose_outcome(seed=0, event_id="event", revision="1", outcomes=outcomes)
    with pytest.raises(ValueError, match="event_id"):
        choose_outcome(seed=0, event_id="", revision="1", outcomes=("accept", "reschedule"))


def test_fallback_never_uses_unrelated_style_samples_as_answers() -> None:
    world = World(
        [Person(AGENT, "Alex"), Person("U1", "Sarah")],
        [Conversation("D1", "dm", members=(AGENT, "U1"))],
        [Message("past", "D1", "U1", "Saturday at 10 works. See you then!", 100)],
    )
    responder = make(world, None)
    try:
        [reply] = responder.on_message(msg("Can you explain this?", "D1"))
    finally:
        responder.close()
    assert "Saturday" not in reply.text and "10" not in reply.text
    assert "?" in reply.text


def test_greeting_ignores_a_bad_historical_greeting_reply() -> None:
    world = World(
        [Person(AGENT, "Alex"), Person("U1", "Sarah")],
        [Conversation("D1", "dm", members=(AGENT, "U1"))],
        [
            Message("old-question", "D1", AGENT, "hello sarah", 100),
            Message("old-answer", "D1", "U1", "Saturday at 10 works. See you then!", 101),
        ],
    )
    responder = make(world, None)
    try:
        [reply] = responder.on_message(msg("hello sarah", "D1"))
    finally:
        responder.close()
    assert reply.text.lower().startswith("hi!")
    assert "Saturday" not in reply.text


def test_model_failure_falls_back(world: World) -> None:
    class Broken(FakeBackend):
        def complete(self, messages: Any, **kw: Any) -> str:
            raise BackendError("boom")

    [reply] = make(world, Broken()).on_message(msg("hello there", "D2"))
    assert reply.source == "retrieval" and reply.text


def test_unavailable_backend_is_skipped(world: World) -> None:
    backend = FakeBackend()
    backend.up = False
    [reply] = make(world, backend).on_message(msg("hi", "D2"))
    assert reply.source == "retrieval" and backend.calls == []


def test_clarify_then_answer(world: World) -> None:
    script = {
        "roles": {"U1": {"knows": {"release_date": "Thursday Dec 10"}, "clarify": "which release, web or mobile?"}}
    }
    responder = make(world, FakeBackend("ok cool"), script)
    [first] = responder.on_message(msg("when's the release?", "D1", "a"))
    [second] = responder.on_message(msg("web", "D1", "b"))
    assert first.text == "which release, web or mobile?" and first.source == "script"
    assert "Thursday Dec 10" in second.text


def test_out_of_office_once_with_redirect(world: World) -> None:
    script = {"roles": {"U2": {"out_of_office": {"message": "I'm out until Monday.", "redirect_to": "U3"}}}}
    responder = make(world, FakeBackend(), script)
    [ooo] = responder.on_message(msg("hey raj", "D2", "a"))
    assert ooo.text == "I'm out until Monday. For anything urgent, please reach out to @meera."
    assert responder.on_message(msg("raj?", "D2", "b")) == []
    responder.reset()
    assert len(responder.on_message(msg("raj??", "D2", "c"))) == 1


def test_max_replies_and_thread_placement(world: World) -> None:
    script = {"roles": {"U1": {"max_replies": 1, "reply_in_thread": True}}}
    responder = make(world, FakeBackend(), script)
    [reply] = responder.on_message(msg("one", "D1", "a"))
    assert reply.thread_id == "a"
    assert responder.on_message(msg("two", "D1", "b")) == []


def test_delays_are_learned_scaled_and_stable(world: World) -> None:
    a = make(world, FakeBackend(), time_scale=0.5).on_message(msg("hi", "D1"))[0].delay_s
    b = make(world, FakeBackend(), time_scale=0.5).on_message(msg("hi", "D1"))[0].delay_s
    assert a == b and 0.5 * 60 * 0.75 <= a <= 0.5 * 60 * 1.25


def test_history_reaches_the_prompt(world: World) -> None:
    backend = FakeBackend()
    responder = make(world, backend)
    responder.on_message(msg("first question about the migration", "D1", "a"))
    responder.observe(Message("r1", "D1", "U1", "migration is fine", 1_800_000_001))
    responder.on_message(msg("and the deploy?", "D1", "b"))
    transcript = backend.calls[1][-1]["content"]  # the last turn; past exchanges may sit before it
    assert "Alex Agent: first question about the migration" in transcript
    assert "You (Priya Shah): migration is fine" in transcript  # her own line is marked


def test_respond_later_posts_after_the_delay(world: World) -> None:
    posted: list[Reply] = []
    done = threading.Event()

    def post(reply: Reply) -> None:
        posted.append(reply)
        done.set()

    responder = make(world, FakeBackend("on it"), time_scale=0.0)
    responder.respond_later(msg("hi", "D1"), post).result(timeout=5)
    assert done.wait(5) and posted[0].text == "on it"
    responder.close()


def test_script_loads_from_toml(tmp_path: Path) -> None:
    path = tmp_path / "task.toml"
    path.write_text(
        'name = "release"\n[roles.U1]\nknows = { release_date = "Dec 10" }\nreply_in_thread = true\n'
        '[roles.U2.out_of_office]\nmessage = "away"\nredirect_to = "U3"\n'
    )
    script = Script.load(path)
    assert script.role("U1").knows[0].value == "Dec 10" and script.role("U1").reply_in_thread is True
    assert script.role("U2").out_of_office is not None and script.fingerprint


def test_ollama_backend_speaks_the_api() -> None:
    seen: list[dict[str, Any]] = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            self._send({"models": [{"name": "qwen2.5:3b"}]})

        def do_POST(self) -> None:
            seen.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            self._send({"message": {"role": "assistant", "content": "<think>hmm</think>hi there"}})

        def _send(self, body: dict[str, Any]) -> None:
            data = json.dumps(body).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args: Any) -> None:
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        backend = OllamaBackend(host=f"http://127.0.0.1:{server.server_port}")
        assert backend.available()
        out = backend.complete([{"role": "user", "content": "x"}], seed=7, temperature=0.0, max_tokens=50)
        assert out == "<think>hmm</think>hi there"
        assert seen[0]["options"] == {"seed": 7, "temperature": 0.0, "num_predict": 50} and seen[0]["stream"] is False
        assert not OllamaBackend("missing:1b", host=f"http://127.0.0.1:{server.server_port}").available()
    finally:
        server.shutdown()


def test_agent_is_never_a_persona(world: World) -> None:
    assert AGENT not in make(world).personas
