"""Language-independent bridge serialization and a second, non-hotel domain."""

from __future__ import annotations

import io
import json
import sqlite3
import urllib.request
from dataclasses import asdict
from pathlib import Path
from typing import Any, cast

from rl_personas.activity import ActionResult, ActivityEngine, Decision, Opportunity, Snapshot
from rl_personas.activity_http import HttpEnvironmentAdapter
from rl_personas.capabilities import Behavior, Binding, Capability, discover, sync

API: dict[str, Any] = {
    "openapi": "3.1.0",
    "paths": {
        "/tickets/{ticket_id}/close": {
            "post": {
                "operationId": "close_ticket",
                "parameters": [{"name": "ticket_id", "in": "path", "required": True, "schema": {"type": "string"}}],
                "requestBody": {
                    "required": True,
                    "content": {
                        "application/json": {
                            "schema": {
                                "type": "object",
                                "properties": {"resolution": {"type": "string", "minLength": 4}},
                                "required": ["resolution"],
                                "additionalProperties": False,
                            }
                        }
                    },
                },
                "responses": {"200": {"description": "Closed"}},
            }
        }
    },
}


class TicketService:
    def __init__(self) -> None:
        self.db = sqlite3.connect(":memory:")
        self.db.execute("CREATE TABLE ticket (id TEXT, owner TEXT, status TEXT, resolution TEXT)")
        self.db.execute("INSERT INTO ticket VALUES ('T1', 'support-1', 'open', '')")
        self.receipts: dict[str, ActionResult] = {}
        self.generation = 0

    def openapi(self) -> dict[str, Any]:
        return API

    def bindings(self) -> dict[str, Binding]:
        return {
            "close_ticket": Binding(discover(API)["close_ticket"].contract_hash, "isolated ticket integration test")
        }

    def observe(self, persona_id: str) -> Snapshot:
        row = self.db.execute("SELECT * FROM ticket WHERE owner=?", (persona_id,)).fetchone()
        options = (
            ()
            if row[2] != "open"
            else (
                Opportunity(
                    "close-T1",
                    "close_ticket",
                    {"path": {"ticket_id": "T1"}, "body": {}},
                    {"resolution": "Password reset verified by the customer"},
                    ("body.resolution",),
                ),
            )
        )
        return Snapshot(row[2], {"id": persona_id, "role": "support engineer"}, options)

    def validate(self, persona_id: str, capability: Capability, arguments: dict[str, Any], revision: str) -> str | None:
        row = self.db.execute("SELECT * FROM ticket WHERE id=?", (arguments["path"]["ticket_id"],)).fetchone()
        if row is None or row[1] != persona_id or row[2] != revision or row[2] != "open":
            return "Ticket inaccessible or stale"
        return None

    def execute(self, event: dict[str, Any]) -> ActionResult:
        if event["id"] in self.receipts:
            return self.receipts[event["id"]]
        cap = discover(API).get(event["action"])
        if cap is None or event["generation"] != self.generation:
            return ActionResult(False, {}, "Invalid action/generation")
        error = self.validate(event["persona"], cap, event["arguments"], event["revision"])
        if error:
            return ActionResult(False, {}, error)
        with self.db:
            self.db.execute(
                "UPDATE ticket SET status='closed', resolution=? WHERE id=?",
                (event["arguments"]["body"]["resolution"], event["arguments"]["path"]["ticket_id"]),
            )
        result = ActionResult(True, {"ticket_id": "T1", "status": "closed"})
        self.receipts[event["id"]] = result
        return result

    def activate(self, namespace: str, episode: str, generation: int) -> None:
        self.generation = generation


class BridgeTransport:
    """Exercise HTTP request/response serialization without requiring a listening socket."""

    def __init__(self, service: TicketService) -> None:
        self.service = service
        self.paths: list[str] = []

    def open(self, request: urllib.request.Request, *, timeout: float) -> io.BytesIO:
        assert request.get_header("Authorization") == "Bearer test-only-token"
        raw = request.data
        assert raw is None or isinstance(raw, bytes)
        body = json.loads(raw) if raw else {}
        path = request.selector
        self.paths.append(path)
        result: Any
        if path == "/rl/openapi":
            result = self.service.openapi()
        elif path == "/rl/bindings":
            result = {k: asdict(v) for k, v in self.service.bindings().items()}
        elif path == "/rl/observe":
            result = asdict(self.service.observe(body["persona_id"]))
        elif path == "/rl/validate":
            result = {
                "rejection": self.service.validate(
                    body["persona_id"], Capability(**body["capability"]), body["arguments"], body["revision"]
                )
            }
        elif path == "/rl/execute":
            result = asdict(self.service.execute(body))
        elif path == "/rl/activate":
            self.service.activate(**body)
            result = {}
        else:
            raise AssertionError(path)
        return io.BytesIO(json.dumps(result).encode())


class TicketPlanner:
    def decide(
        self,
        *,
        behavior: Behavior,
        persona: dict[str, Any],
        snapshot: Snapshot,
        opportunity: Opportunity,
        capability: Capability,
        seed: int,
    ) -> Decision:
        assert "support" in behavior.data["environment"]
        assert snapshot.persona["role"] == "support engineer"
        assert capability.id == "close_ticket"
        return Decision(True, {"body.resolution": opportunity.facts["resolution"]}, "Verified resolution", "script")


def test_same_engine_handles_support_workflow_through_bridge(tmp_path: Path) -> None:
    service = TicketService()
    bridge = HttpEnvironmentAdapter("http://127.0.0.1:1234", token="test-only-token")
    transport = BridgeTransport(service)
    cast(Any, bridge)._opener = transport
    manifest = tmp_path / "RL_BEHAVIOR.md"
    data = {
        "version": 1,
        "environment": "Customer support ticket resolution",
        "personas": [{"id": "support-1"}],
        "actions": {"close_ticket": {"enabled": True}},
        "capabilities": {},
    }
    manifest.write_text("# Support\n\n```rl-behavior\n" + json.dumps(data) + "\n```\n")
    sync(manifest, bridge.openapi(), bridge.bindings())
    engine = ActivityEngine(Behavior.load(manifest), bridge, TicketPlanner())
    try:
        reports = engine.tick("step-1")
        assert reports[0]["status"] == "committed"
        assert service.db.execute("SELECT status, resolution FROM ticket").fetchone() == (
            "closed",
            "Password reset verified by the customer",
        )
        assert engine.tick("step-2")[0]["status"] == "idle"
        assert set(transport.paths) == {
            "/rl/openapi",
            "/rl/bindings",
            "/rl/activate",
            "/rl/observe",
            "/rl/validate",
            "/rl/execute",
        }
    finally:
        engine.close()
        service.db.close()
