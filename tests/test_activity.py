from __future__ import annotations

import copy
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest

from examples.hotel_activity import OPENAPI, DemoPlanner, HotelAdapter
from rl_personas.action_schema import ContractError, check_schema, validate
from rl_personas.activity import ActivityEngine, Decision, ModelPlanner
from rl_personas.activity_cli import refine
from rl_personas.activity_store import ActivityStore
from rl_personas.backends import OllamaBackend, OpenAICompatibleBackend
from rl_personas.capabilities import Behavior, Binding, discover, sync
from rl_personas.prompt import ChatMessages

MANIFEST = Path(__file__).parents[1] / "examples" / "hotel" / "RL_BEHAVIOR.md"


@pytest.fixture
def adapter() -> Any:
    instance = HotelAdapter()
    yield instance
    instance.close()


@pytest.fixture
def manifest(tmp_path: Path, adapter: HotelAdapter) -> Path:
    path = tmp_path / "RL_BEHAVIOR.md"
    path.write_text(MANIFEST.read_text())
    sync(path, adapter.openapi(), adapter.bindings())
    return path


def behavior_for(manifest: Path, *personas: str) -> Behavior:
    data = Behavior.load(manifest).data
    if personas:
        data["personas"] = [p for p in data["personas"] if p["id"] in personas]
    return Behavior.from_dict(data)


def test_hotel_lifecycle_and_replay(manifest: Path, adapter: HotelAdapter) -> None:
    store = ActivityStore()
    engine = ActivityEngine(Behavior.load(manifest), adapter, DemoPlanner(), store=store, seed=7)
    first = engine.tick("first")
    assert {r["action"] for r in first} == {"create_booking", "cancel_booking", "write_review"}
    assert all(r["status"] == "committed" for r in first)
    assert all(r["source"] == "script" for r in first)
    assert len(store.events("default")) == 3
    engine.tick("first")
    assert len(store.events("default")) == 3
    assert adapter.db.execute("SELECT status FROM bookings WHERE id='cancel-me'").fetchone()[0] == "cancelled"
    assert adapter.db.execute("SELECT COUNT(*) FROM reviews").fetchone()[0] == 1
    adapter.advance_days(4)
    second = engine.tick("second")
    assert [r["action"] for r in second if r["status"] == "committed"] == ["write_review"]
    assert adapter.db.execute("SELECT COUNT(*) FROM reviews").fetchone()[0] == 2
    engine.close()
    store.close()


def test_sync_preserves_rules_and_prose_and_disables_drift(manifest: Path, adapter: HotelAdapter) -> None:
    before = manifest.read_text()
    assert not sync(manifest, adapter.openapi(), adapter.bindings(), check=True)
    changed = copy.deepcopy(OPENAPI)
    del changed["paths"]["/bookings/{booking_id}/reviews"]
    changed["paths"]["/bookings"]["post"]["requestBody"]["content"]["application/json"]["schema"]["properties"][
        "new"
    ] = {"type": "string"}
    assert sync(manifest, changed, adapter.bindings(), check=True)
    assert manifest.read_text() == before
    assert sync(manifest, changed, adapter.bindings())
    behavior = Behavior.load(manifest)
    assert behavior.data["actions"] == Behavior.from_dict(Behavior.load(MANIFEST).data).data["actions"]
    assert behavior.data["capabilities"]["write_review"]["status"] == "removed"
    assert behavior.data["capabilities"]["create_booking"]["status"] == "candidate"
    assert set(behavior.active(changed, adapter.bindings())) == {"cancel_booking"}
    assert "Payments, refunds and staff responses" in manifest.read_text()


def test_new_apis_cannot_enable_themselves(manifest: Path, adapter: HotelAdapter) -> None:
    api = adapter.openapi()
    api["paths"]["/refunds"] = {"post": {"operationId": "refund", "responses": {}}}
    binding = {**adapter.bindings(), "refund": Binding(discover(api)["refund"].contract_hash, "fixture test")}
    sync(manifest, api, binding)
    assert "refund" not in Behavior.load(manifest).active(api, binding)
    assert not Behavior.load(manifest).active(api, {})


@pytest.mark.parametrize(
    "schema,value",
    [
        ({"type": "integer"}, True),
        ({"type": "number"}, float("nan")),
        ({"type": "string", "format": "date-time"}, "2026-12-04T12:00:00"),
        ({"type": "object", "additionalProperties": False}, {"surprise": "value"}),
        ({"type": "integer", "minimum": 1, "maximum": 5}, 6),
        ({"type": "array", "uniqueItems": True}, [1, 1]),
        ({"enum": [True]}, 1),
    ],
)
def test_input_validation(schema: dict[str, Any], value: Any) -> None:
    check_schema(schema)
    with pytest.raises(ContractError):
        validate(value, schema)


def test_unsupported_constraints_disable_action() -> None:
    api = copy.deepcopy(OPENAPI)
    schema = api["paths"]["/bookings"]["post"]["requestBody"]["content"]["application/json"]["schema"]
    schema["dependentRequired"] = {"room_id": ["payment"]}
    assert "Unsupported" in discover(api)["create_booking"].issue


def test_refs_and_duplicate_ids() -> None:
    api = copy.deepcopy(OPENAPI)
    api["components"] = {
        "schemas": {
            "Booking": api["paths"]["/bookings"]["post"]["requestBody"]["content"]["application/json"]["schema"]
        }
    }
    api["paths"]["/bookings"]["post"]["requestBody"]["content"]["application/json"]["schema"] = {
        "$ref": "#/components/schemas/Booking"
    }
    assert discover(api)["create_booking"].schema["properties"]["body"]["required"] == [
        "room_id",
        "start_day",
        "end_day",
    ]
    api["paths"]["/duplicate"] = copy.deepcopy(api["paths"]["/bookings"])
    with pytest.raises(ContractError, match="Duplicate"):
        discover(api)


class FixedModel:
    name = "test-model"

    def __init__(self, output: str) -> None:
        self.output = output
        self.prompts: list[ChatMessages] = []

    def available(self) -> bool:
        return True

    def complete(
        self, messages: ChatMessages, *, seed: int, temperature: float, max_tokens: int, json_mode: bool = False
    ) -> str:
        assert json_mode
        self.prompts.append(messages)
        return self.output


@pytest.mark.parametrize(
    "output",
    [
        "not json",
        '{"proceed": "yes", "fields": {}, "reason": "ok"}',
        '{"proceed": true, "fields": {"path.booking_id": "someone-else"}, "reason": "ok"}',
        '{"proceed": true, "fields": {"body.rating": 9, "body.text": "Good stay"}, "reason": "ok"}',
        '{"proceed": true, "fields": {}, "reason": "ok", "action": "refund"}',
    ],
)
def test_model_cannot_invent_actions_or_ids(manifest: Path, adapter: HotelAdapter, output: str) -> None:
    planner = ModelPlanner(FixedModel(output))
    engine = ActivityEngine(behavior_for(manifest, "bob"), adapter, planner)
    try:
        assert engine.tick()[0]["status"] == "rejected"
        assert adapter.db.execute("SELECT COUNT(*) FROM reviews").fetchone()[0] == 0
    finally:
        engine.close()


def test_model_uses_persona_and_actual_experience(manifest: Path, adapter: HotelAdapter) -> None:
    model = FixedModel(
        json.dumps(
            {
                "proceed": True,
                "fields": {
                    "body.rating": 4,
                    "body.text": "Spacious room, quick check-in; breakfast choice was limited.",
                },
                "reason": "Completed stay",
            }
        )
    )
    planner = ModelPlanner(model)
    engine = ActivityEngine(behavior_for(manifest, "bob"), adapter, planner)
    try:
        result = engine.tick()[0]
        assert result["source"] == "model" and result["status"] == "committed"
        assert planner.calls == 1 and planner.failures == 0
        prompt = model.prompts[0][1]["content"]
        assert "family traveler" in prompt and "limited choice" in prompt
        assert "cancel-me" not in prompt  # Bob never receives Alice's reservation
    finally:
        engine.close()


def test_reset_during_inference_discards_result(manifest: Path, adapter: HotelAdapter) -> None:
    entered, release = threading.Event(), threading.Event()

    class Slow(DemoPlanner):
        def decide(self, **kwargs: Any) -> Decision:
            entered.set()
            assert release.wait(5)
            return super().decide(**kwargs)

    engine = ActivityEngine(behavior_for(manifest, "cara"), adapter, Slow())
    with ThreadPoolExecutor() as pool:
        task = pool.submit(engine.tick)
        assert entered.wait(5)
        engine.reset(episode="next")
        release.set()
        assert task.result(timeout=5) == []
    assert adapter.db.execute("SELECT COUNT(*) FROM bookings WHERE person='cara'").fetchone()[0] == 0
    engine.close()


def test_state_change_during_inference_is_rejected(manifest: Path, adapter: HotelAdapter) -> None:
    class ChangeState(DemoPlanner):
        def decide(self, **kwargs: Any) -> Decision:
            adapter.advance_days(5)
            return super().decide(**kwargs)

    engine = ActivityEngine(behavior_for(manifest, "alice"), adapter, ChangeState())
    try:
        assert engine.tick()[0]["reason"] == "Stale state"
        assert adapter.db.execute("SELECT status FROM bookings WHERE id='cancel-me'").fetchone()[0] == "completed"
    finally:
        engine.close()


def test_durable_recovery_after_commit_ack_lost(manifest: Path, tmp_path: Path) -> None:
    class LostAck(HotelAdapter):
        lost = False

        def execute(self, event: dict[str, Any]) -> Any:
            result = super().execute(event)
            if not self.lost:
                self.lost = True
                raise TimeoutError("ack lost after commit")
            return result

    adapter = LostAck()
    journal = tmp_path / "journal.db"
    store = ActivityStore(journal)
    behavior = behavior_for(manifest, "cara")
    engine = ActivityEngine(behavior, adapter, DemoPlanner(), store=store)
    assert engine.tick("one")[0]["status"] == "pending"
    engine.close()
    store.close()
    store = ActivityStore(journal)
    restarted = ActivityEngine(behavior, adapter, DemoPlanner(), store=store)
    try:
        assert restarted.recover()[0]["status"] == "committed"
        assert restarted.recover() == []
        assert adapter.db.execute("SELECT COUNT(*) FROM bookings WHERE person='cara'").fetchone()[0] == 1
    finally:
        restarted.close()
        store.close()
        adapter.close()


def test_global_budget_and_clock_rollback(manifest: Path, adapter: HotelAdapter) -> None:
    data = Behavior.load(manifest).data
    data["activity"]["max_per_window"] = 1
    now = [10000.0]
    store = ActivityStore()
    engine = ActivityEngine(Behavior.from_dict(data), adapter, DemoPlanner(), store=store, clock=lambda: now[0])
    try:
        assert sum(r["status"] == "committed" for r in engine.tick()) == 1
        now[0] = 100.0
        assert not any(r["status"] == "committed" for r in engine.tick())
        engine.reset(episode="new")
        assert not any(r["status"] == "committed" for r in engine.tick())  # reset doesn't evade account caps
        now[0] = 14000.0
        assert sum(r["status"] == "committed" for r in engine.tick()) == 1
    finally:
        engine.close()
        store.close()


def test_ownership_preconditions_and_duplicate_review(adapter: HotelAdapter) -> None:
    cap = discover(OPENAPI)["write_review"]
    args = {"path": {"booking_id": "cancel-me"}, "body": {"rating": 5, "text": "A nice stay"}}
    assert adapter.validate("bob", cap, args, "0") == "Booking does not belong to this actor"
    assert adapter.validate("alice", cap, args, "0") == "Only completed stays can be reviewed"


def test_refinement_does_not_mutate_authored_rules_or_restart_identity(manifest: Path, adapter: HotelAdapter) -> None:
    store = ActivityStore()
    original = Behavior.load(manifest)
    engine = ActivityEngine(original, adapter, DemoPlanner(), store=store)
    engine.tick()
    report = refine(manifest, store, "default")
    after = Behavior.load(manifest)
    assert report["actions"]
    assert after.stamp == original.stamp
    assert after.data["actions"] == original.data["actions"]
    engine.close()
    store.close()


@pytest.mark.parametrize("url", ["https://example.com", "http://10.0.0.1:8080", "http://localhost@evil.example"])
def test_offline_backends_reject_nonlocal_urls(url: str) -> None:
    with pytest.raises(ContractError):
        OllamaBackend(host=url)
    with pytest.raises(ContractError):
        OpenAICompatibleBackend("test", base_url=url)


def test_concurrent_workers_cannot_duplicate_or_exceed_budget(
    manifest: Path, adapter: HotelAdapter, tmp_path: Path
) -> None:
    data = behavior_for(manifest, "cara").data
    data["activity"]["max_per_window"] = 1
    journal = tmp_path / "concurrent.db"
    stores = [ActivityStore(journal), ActivityStore(journal)]
    engines = [ActivityEngine(Behavior.from_dict(data), adapter, DemoPlanner(), store=s) for s in stores]
    try:
        with ThreadPoolExecutor() as pool:
            results = list(pool.map(lambda e: e.tick("same-step"), engines))
        assert sum(r["status"] == "committed" for batch in results for r in batch) == 1
        assert len(stores[0].events("default")) == 1
        assert adapter.db.execute("SELECT COUNT(*) FROM bookings WHERE person='cara'").fetchone()[0] == 1
    finally:
        for engine, store in zip(engines, stores, strict=True):
            engine.close()
            store.close()


def test_pending_actor_cannot_start_replacement(manifest: Path) -> None:
    class Uncertain(HotelAdapter):
        def execute(self, event: dict[str, Any]) -> Any:
            raise TimeoutError("unknown remote state")

    adapter = Uncertain()
    store = ActivityStore()
    engine = ActivityEngine(behavior_for(manifest, "cara"), adapter, DemoPlanner(), store=store)
    try:
        assert engine.tick("first")[0]["status"] == "pending"
        assert engine.tick("second")[0]["status"] == "limited"
        assert len(store.events("default")) == 1
    finally:
        engine.close()
        store.close()
        adapter.close()


def test_close_during_model_generation_prevents_commit(manifest: Path, adapter: HotelAdapter) -> None:
    entered, release = threading.Event(), threading.Event()

    class Slow(DemoPlanner):
        def decide(self, **kwargs: Any) -> Decision:
            entered.set()
            assert release.wait(5)
            return super().decide(**kwargs)

    engine = ActivityEngine(behavior_for(manifest, "cara"), adapter, Slow())
    with ThreadPoolExecutor() as pool:
        future = pool.submit(engine.tick)
        assert entered.wait(5)
        engine.close()
        release.set()
        assert future.result(timeout=5) == []
    assert adapter.db.execute("SELECT COUNT(*) FROM bookings WHERE person='cara'").fetchone()[0] == 0
    engine.close()  # idempotent


def test_active_api_removal_during_inference_blocks_execution(manifest: Path) -> None:
    class MutableAPI(HotelAdapter):
        removed = False

        def openapi(self) -> dict[str, Any]:
            api = super().openapi()
            if self.removed:
                del api["paths"]["/bookings"]
            return api

    adapter = MutableAPI()

    class Remove(DemoPlanner):
        def decide(self, **kwargs: Any) -> Decision:
            decision = super().decide(**kwargs)
            adapter.removed = True
            return decision

    engine = ActivityEngine(behavior_for(manifest, "cara"), adapter, Remove())
    try:
        assert engine.tick()[0]["status"] == "rejected"
        assert adapter.db.execute("SELECT COUNT(*) FROM bookings WHERE person='cara'").fetchone()[0] == 0
    finally:
        engine.close()
        adapter.close()


def test_unsupported_ref_does_not_hide_other_apis() -> None:
    api = copy.deepcopy(OPENAPI)
    api["paths"]["/bookings"]["post"]["requestBody"] = {"$ref": "https://external.example/schema"}
    caps = discover(api)
    assert caps["create_booking"].issue
    assert not caps["write_review"].issue


def test_local_backend_ignores_proxies_and_rejects_redirects(monkeypatch: pytest.MonkeyPatch) -> None:
    import urllib.request

    from rl_personas.local_transport import NoRedirect, opener

    monkeypatch.setenv("http_proxy", "http://proxy.example:1234")
    client: Any = opener()
    assert not any(
        isinstance(handler, urllib.request.ProxyHandler) and getattr(handler, "proxies", {})
        for handler in client.handlers
    )
    with pytest.raises(OSError, match="Redirects"):
        NoRedirect().redirect_request(None, None, 302, "", None, "https://external.example")


def test_native_backends_pass_actual_decision_schema(monkeypatch: pytest.MonkeyPatch) -> None:
    from rl_personas import LlamaCppBackend, backends

    captured = []

    def post(url: str, payload: dict[str, Any], timeout: float) -> dict[str, Any]:
        captured.append(payload)
        return {"message": {"content": "{}"}, "choices": [{"message": {"content": "{}"}}]}

    monkeypatch.setattr(backends, "_post", post)
    schema = {"type": "object", "properties": {}, "additionalProperties": False}
    ollama = OllamaBackend()
    compatible = OpenAICompatibleBackend("test")
    for backend in (ollama, compatible):
        assert backend.complete_structured([], schema=schema, seed=1, temperature=0, max_tokens=10) == "{}"
    assert captured[0]["format"] == schema
    assert captured[1]["response_format"]["json_schema"]["schema"] == schema

    class LocalRuntime:
        def create_chat_completion(self, **kwargs: Any) -> dict[str, Any]:
            assert kwargs["response_format"]["schema"] == schema
            return {"choices": [{"message": {"content": "{}"}}]}

    local = LlamaCppBackend("unused.gguf")
    local._llm = LocalRuntime()
    assert local.complete_structured([], schema=schema, seed=1, temperature=0, max_tokens=10) == "{}"


def test_model_empty_generation_schema_cannot_offer_argument_fields(manifest: Path, adapter: HotelAdapter) -> None:
    class StructuredModel(FixedModel):
        def complete_structured(
            self, messages: ChatMessages, *, schema: dict[str, Any], seed: int, temperature: float, max_tokens: int
        ) -> str:
            assert schema["properties"]["fields"] == {
                "type": "object",
                "properties": {},
                "additionalProperties": False,
            }
            assert "allowed.path" not in json.dumps(messages)
            return '{"proceed":true,"fields":{},"reason":"The work trip was cancelled"}'

    planner = ModelPlanner(StructuredModel("unused"))
    engine = ActivityEngine(behavior_for(manifest, "alice"), adapter, planner)
    try:
        assert engine.tick()[0]["status"] == "committed"
        assert planner.calls == 1
    finally:
        engine.close()
