"""Executable SQLite hotel adapter, using real transactional service handlers.

python -m examples.hotel_activity --demo
RL_HOTEL_DB=/tmp/hotel.db python -m rl_personas.activity_cli sync \
    --adapter examples.hotel_activity:create_adapter --manifest examples/hotel/RL_BEHAVIOR.md

The demo planner is explicitly scripted. Use activity_cli run with a local model
for actual model-driven decisions and generated review text.
"""

from __future__ import annotations

import argparse
import json
import os
import sqlite3
import threading
from dataclasses import asdict
from pathlib import Path
from typing import Any

from rl_personas.action_schema import ContractError, validate
from rl_personas.activity import ActionResult, ActivityEngine, Decision, Opportunity, Snapshot
from rl_personas.capabilities import Behavior, Binding, Capability, discover, sync
from rl_personas.conformance import check_activity_execution


def object_schema(properties: dict[str, Any]) -> dict[str, Any]:
    return {"type": "object", "properties": properties, "required": list(properties), "additionalProperties": False}


def operation(name: str, body: dict[str, Any] | None = None, *, path_id: bool = False) -> dict[str, Any]:
    result: dict[str, Any] = {
        "operationId": name,
        "summary": name.replace("_", " "),
        "responses": {"200": {"description": "Committed result"}},
    }
    if body is not None:
        result["requestBody"] = {"required": True, "content": {"application/json": {"schema": body}}}
    if path_id:
        result["parameters"] = [{"in": "path", "name": "booking_id", "required": True, "schema": {"type": "string"}}]
    return result


OPENAPI: dict[str, Any] = {
    "openapi": "3.1.0",
    "info": {"title": "Example hotel", "version": "1"},
    "paths": {
        "/bookings": {
            "post": operation(
                "create_booking",
                object_schema(
                    {
                        "room_id": {"type": "string"},
                        "start_day": {"type": "integer", "minimum": 0},
                        "end_day": {"type": "integer", "minimum": 1},
                    }
                ),
            )
        },
        "/bookings/{booking_id}/cancel": {"post": operation("cancel_booking", path_id=True)},
        "/bookings/{booking_id}/reviews": {
            "post": operation(
                "write_review",
                object_schema(
                    {
                        "rating": {"type": "integer", "minimum": 1, "maximum": 5},
                        "text": {"type": "string", "minLength": 5, "maxLength": 1200},
                    }
                ),
                path_id=True,
            )
        },
    },
}


class HotelAdapter:
    def __init__(self, path: str = ":memory:", *, verify: bool = True) -> None:
        self._lock = threading.RLock()
        self.db = sqlite3.connect(path, check_same_thread=False, isolation_level=None, timeout=30)
        self.db.row_factory = sqlite3.Row
        self.db.executescript("""
            PRAGMA foreign_keys=ON;
            CREATE TABLE IF NOT EXISTS meta (id INTEGER PRIMARY KEY, revision INTEGER, day INTEGER);
            INSERT OR IGNORE INTO meta VALUES (1, 0, 10);
            CREATE TABLE IF NOT EXISTS people (id TEXT PRIMARY KEY, niche TEXT, budget INTEGER);
            INSERT OR IGNORE INTO people VALUES ('alice', 'business traveler', 180),
                ('bob', 'family traveler', 200), ('cara', 'budget traveler', 90);
            CREATE TABLE IF NOT EXISTS rooms (id TEXT PRIMARY KEY, nightly_price INTEGER, description TEXT);
            INSERT OR IGNORE INTO rooms VALUES ('economy', 70, 'quiet economy room'), ('family', 150, 'family room');
            CREATE TABLE IF NOT EXISTS bookings (
                id TEXT PRIMARY KEY, person TEXT REFERENCES people(id), room TEXT REFERENCES rooms(id),
                start_day INTEGER, end_day INTEGER, status TEXT, experience TEXT
            );
            INSERT OR IGNORE INTO bookings VALUES ('cancel-me', 'alice', 'family', 12, 14, 'confirmed', '{}'),
                ('completed-stay', 'bob', 'family', 2, 5, 'completed',
                 '{"room": "spacious", "check_in": "quick", "breakfast": "limited choice"}');
            CREATE TABLE IF NOT EXISTS reviews (
                booking TEXT PRIMARY KEY REFERENCES bookings(id), person TEXT REFERENCES people(id),
                rating INTEGER, text TEXT
            );
            CREATE TABLE IF NOT EXISTS receipts (id TEXT PRIMARY KEY, result TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS generations (namespace TEXT PRIMARY KEY, episode TEXT, generation INTEGER);
        """)
        self._verified = verify and verify_handlers()
        self._bindings = (
            {
                key: Binding(
                    cap.contract_hash, "examples.hotel_activity.verify_handlers: isolated SQLite service checks"
                )
                for key, cap in discover(OPENAPI).items()
            }
            if self._verified
            else {}
        )

    def openapi(self) -> dict[str, Any]:
        result: dict[str, Any] = json.loads(json.dumps(OPENAPI))
        return result  # caller cannot mutate the service contract

    def bindings(self) -> dict[str, Binding]:
        return dict(self._bindings)

    def activate(self, namespace: str, episode: str, generation: int) -> None:
        with self._lock:
            self.db.execute("BEGIN IMMEDIATE")
            try:
                row = self.db.execute("SELECT * FROM generations WHERE namespace=?", (namespace,)).fetchone()
                if row and (
                    row["generation"] > generation or (row["generation"] == generation and row["episode"] != episode)
                ):
                    raise ContractError("Cannot reactivate a stale episode")
                self.db.execute("INSERT OR REPLACE INTO generations VALUES (?, ?, ?)", (namespace, episode, generation))
                self.db.execute("COMMIT")
            except BaseException:
                self.db.execute("ROLLBACK")
                raise

    def observe(self, persona_id: str) -> Snapshot:
        with self._lock:
            person = self.db.execute("SELECT * FROM people WHERE id=?", (persona_id,)).fetchone()
            if person is None:
                raise ContractError("Unknown persona")
            meta = self.db.execute("SELECT * FROM meta").fetchone()
            opportunities = []
            bookings = self.db.execute("SELECT * FROM bookings WHERE person=? ORDER BY id", (persona_id,)).fetchall()
            if persona_id == "alice":
                for booking in bookings:
                    if booking["status"] == "confirmed" and booking["start_day"] > meta["day"]:
                        opportunities.append(
                            Opportunity(
                                "cancel:" + booking["id"],
                                "cancel_booking",
                                {"path": {"booking_id": booking["id"]}},
                                {"reason": "The guest's work trip was cancelled", "booking": dict(booking)},
                            )
                        )
            for booking in bookings:
                reviewed = self.db.execute("SELECT 1 FROM reviews WHERE booking=?", (booking["id"],)).fetchone()
                if booking["status"] == "completed" and not reviewed:
                    opportunities.append(
                        Opportunity(
                            "review:" + booking["id"],
                            "write_review",
                            {"path": {"booking_id": booking["id"]}, "body": {}},
                            {"stay_experience": json.loads(booking["experience"])},
                            ("body.rating", "body.text"),
                        )
                    )
            if persona_id == "cara" and not bookings:
                for room in self.db.execute(
                    "SELECT * FROM rooms WHERE nightly_price<=? ORDER BY id", (person["budget"],)
                ):
                    args = {"body": {"room_id": room["id"], "start_day": meta["day"] + 1, "end_day": meta["day"] + 3}}
                    if (
                        self.validate(persona_id, discover(OPENAPI)["create_booking"], args, str(meta["revision"]))
                        is None
                    ):
                        opportunities.append(
                            Opportunity(
                                "book:" + room["id"],
                                "create_booking",
                                args,
                                {"room": dict(room), "need": "A two-night leisure trip"},
                            )
                        )
            return Snapshot(str(meta["revision"]), dict(person), tuple(opportunities))

    def validate(self, persona_id: str, capability: Capability, arguments: dict[str, Any], revision: str) -> str | None:
        with self._lock:
            validate(arguments, capability.schema)
            meta = self.db.execute("SELECT * FROM meta").fetchone()
            if str(meta["revision"]) != revision:
                return "Stale state"
            person = self.db.execute("SELECT * FROM people WHERE id=?", (persona_id,)).fetchone()
            if person is None:
                return "Unknown actor"
            if capability.id == "create_booking":
                body = arguments["body"]
                room = self.db.execute("SELECT * FROM rooms WHERE id=?", (body["room_id"],)).fetchone()
                if room is None or room["nightly_price"] > person["budget"]:
                    return "Room missing or over budget"
                if body["start_day"] <= meta["day"] or body["end_day"] <= body["start_day"]:
                    return "Invalid stay dates"
                occupied = self.db.execute(
                    "SELECT 1 FROM bookings WHERE room=? AND status='confirmed' AND start_day<? AND end_day>?",
                    (body["room_id"], body["end_day"], body["start_day"]),
                ).fetchone()
                return "Room unavailable" if occupied else None
            booking = self.db.execute(
                "SELECT * FROM bookings WHERE id=?", (arguments["path"]["booking_id"],)
            ).fetchone()
            if booking is None or booking["person"] != persona_id:
                return "Booking does not belong to this actor"
            if capability.id == "cancel_booking":
                return (
                    None
                    if booking["status"] == "confirmed" and booking["start_day"] > meta["day"]
                    else "Not cancellable"
                )
            if capability.id == "write_review":
                if booking["status"] != "completed":
                    return "Only completed stays can be reviewed"
                if self.db.execute("SELECT 1 FROM reviews WHERE booking=?", (booking["id"],)).fetchone():
                    return "Stay already reviewed"
                return None
            return "Unknown handler"

    def execute(self, event: dict[str, Any]) -> ActionResult:
        with self._lock:
            self.db.execute("BEGIN IMMEDIATE")
            try:
                receipt = self.db.execute("SELECT result FROM receipts WHERE id=?", (event["id"],)).fetchone()
                if receipt:
                    result = ActionResult(**json.loads(receipt[0]))
                else:
                    generation = self.db.execute(
                        "SELECT * FROM generations WHERE namespace=?", (event["namespace"],)
                    ).fetchone()
                    if generation is None or (generation["episode"], generation["generation"]) != (
                        event["episode"],
                        event["generation"],
                    ):
                        result = ActionResult(False, {}, "Stale episode")
                    else:
                        cap = discover(OPENAPI).get(event["action"])
                        if cap is None or cap.contract_hash != event["contract_hash"]:
                            result = ActionResult(False, {}, "Unknown or changed operation")
                        else:
                            rejection = self.validate(event["persona"], cap, event["arguments"], event["revision"])
                            result = ActionResult(False, {}, rejection) if rejection else self._mutate(event)
                    self.db.execute("INSERT INTO receipts VALUES (?, ?)", (event["id"], json.dumps(asdict(result))))
                self.db.execute("COMMIT")
                return result
            except BaseException:
                self.db.execute("ROLLBACK")
                raise

    def _mutate(self, event: dict[str, Any]) -> ActionResult:
        args, action = event["arguments"], event["action"]
        if action == "create_booking":
            booking_id = "booking-" + event["id"][:16]
            body = args["body"]
            self.db.execute(
                "INSERT INTO bookings VALUES (?, ?, ?, ?, ?, 'confirmed', '{}')",
                (booking_id, event["persona"], body["room_id"], body["start_day"], body["end_day"]),
            )
            state: dict[str, Any] = {"booking_id": booking_id, "status": "confirmed"}
        elif action == "cancel_booking":
            booking_id = args["path"]["booking_id"]
            self.db.execute("UPDATE bookings SET status='cancelled' WHERE id=?", (booking_id,))
            state = {"booking_id": booking_id, "status": "cancelled"}
        else:
            booking_id = args["path"]["booking_id"]
            self.db.execute(
                "INSERT INTO reviews VALUES (?, ?, ?, ?)",
                (booking_id, event["persona"], args["body"]["rating"], args["body"]["text"]),
            )
            state = {"booking_id": booking_id, "review": args["body"]}
        self.db.execute("UPDATE meta SET revision=revision+1")
        return ActionResult(True, state)

    def advance_days(self, days: int) -> None:
        """Host simulation-clock service: complete actual elapsed stays with seeded experience."""
        if days < 0:
            raise ValueError("Cannot rewind the hotel clock")
        with self._lock:
            self.db.execute("BEGIN IMMEDIATE")
            try:
                self.db.execute("UPDATE meta SET day=day+?, revision=revision+1", (days,))
                self.db.execute(
                    "UPDATE bookings SET status='completed', experience=? WHERE status='confirmed' "
                    "AND end_day<=(SELECT day FROM meta)",
                    (json.dumps({"room": "quiet", "check_in": "quick", "cleanliness": "clean"}),),
                )
                self.db.execute("COMMIT")
            except BaseException:
                self.db.execute("ROLLBACK")
                raise

    def close(self) -> None:
        self.db.close()


class DemoPlanner:
    """Deterministic fixtures only; never claim these decisions came from a model."""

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
        fields = {}
        if opportunity.action == "write_review":
            facts = opportunity.facts["stay_experience"]
            fields = {"body.rating": 4, "body.text": "; ".join(f"{k}: {v}" for k, v in facts.items())}
        return Decision(True, fields, "Scripted adapter demonstration", "script")


def verify_handlers() -> bool:
    """Attest only after actual service mutations succeed in isolated storage."""
    adapter = HotelAdapter(verify=False)
    try:
        adapter.activate("verify", "1", 0)
        for number, (actor, action) in enumerate(
            (("cara", "create_booking"), ("alice", "cancel_booking"), ("bob", "write_review"))
        ):
            snapshot = adapter.observe(actor)
            option = next(o for o in snapshot.opportunities if o.action == action)
            args = json.loads(json.dumps(option.arguments))
            if action == "write_review":
                args["body"] = {"rating": 4, "text": "Spacious room and quick check-in, but limited breakfast choice."}
            event = {
                "id": f"verify-{number}",
                "namespace": "verify",
                "episode": "1",
                "generation": 0,
                "persona": actor,
                "action": action,
                "contract_hash": discover(OPENAPI)[action].contract_hash,
                "revision": snapshot.revision,
                "arguments": args,
            }

            def assert_persisted(
                result: ActionResult, actor: str = actor, action: str = action, args: dict[str, Any] = args
            ) -> None:
                booking_id = result.state["booking_id"]
                booking = adapter.db.execute("SELECT * FROM bookings WHERE id=?", (booking_id,)).fetchone()
                assert booking is not None and booking["person"] == actor
                if action == "write_review":
                    reviews = adapter.db.execute("SELECT * FROM reviews WHERE booking=?", (booking_id,)).fetchall()
                    assert len(reviews) == 1 and reviews[0]["text"] == args["body"]["text"]
                else:
                    assert booking["status"] == result.state["status"]

            check_activity_execution(adapter, event, assert_persisted)
        return True
    finally:
        adapter.close()


def create_adapter() -> HotelAdapter:
    return HotelAdapter(os.environ.get("RL_HOTEL_DB", ":memory:"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demo", action="store_true")
    args = parser.parse_args()
    if not args.demo:
        parser.error("Use --demo, or import create_adapter through activity_cli")
    adapter = HotelAdapter()
    manifest = Path(__file__).parent / "hotel" / "RL_BEHAVIOR.md"
    sync(manifest, adapter.openapi(), adapter.bindings())
    engine = ActivityEngine(Behavior.load(manifest), adapter, DemoPlanner(), seed=7)
    try:
        print(json.dumps({"first_round": engine.tick("first")}, indent=2))
        adapter.advance_days(4)
        print(json.dumps({"after_stay": engine.tick("after-stay")}, indent=2))
    finally:
        engine.close()
        adapter.close()


if __name__ == "__main__":
    main()
