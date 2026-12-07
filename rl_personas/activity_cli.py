"""python -m rl_personas.activity_cli: init, sync, check, watch, run, inspect, refine."""

from __future__ import annotations

import argparse
import importlib
import json
import os
import threading
from collections import Counter
from pathlib import Path
from typing import Any, cast

from .action_schema import ContractError
from .activity import ActivityEngine, EnvironmentAdapter, ModelPlanner
from .activity_http import HttpEnvironmentAdapter
from .activity_store import ActivityStore
from .backends import LlamaCppBackend, OllamaBackend, OpenAICompatibleBackend
from .capabilities import BLOCK, Behavior, sync
from .local_transport import local_url


def load_adapter(args: argparse.Namespace) -> EnvironmentAdapter:
    if args.bridge:
        return HttpEnvironmentAdapter(args.bridge, token=os.environ.get("RL_BRIDGE_TOKEN"))
    if not args.adapter or ":" not in args.adapter:
        raise ContractError("Provide --adapter module:factory or --bridge http://127.0.0.1:PORT")
    module, name = args.adapter.split(":", 1)
    return cast(EnvironmentAdapter, getattr(importlib.import_module(module), name)())


def refine(manifest: Path, store: ActivityStore, namespace: str) -> dict[str, Any]:
    """Summarize observed results without silently rewriting authored behavior."""
    events = store.events(namespace, limit=1000)
    actions: dict[str, Any] = {}
    for action in sorted({e["action"] for e in events}):
        recent = [e for e in events if e["action"] == action]
        counts = dict(Counter(e["status"] for e in recent))
        suggestions = []
        if counts.get("pending"):
            suggestions.append(
                "Recover pending IDs before creating replacement actions; inspect adapter acknowledgements."
            )
        if counts.get("rejected"):
            suggestions.append("Review eligibility/context against current committed state and add regression cases.")
        actions[action] = {"observed": len(recent), "outcomes": counts, "suggestions": suggestions}
    report = {"sample_limit": 1000, "actions": actions}
    original = manifest.read_text()
    data = Behavior.load(manifest).data
    data["observations"] = report
    block = "```rl-behavior\n" + json.dumps(data, indent=2, ensure_ascii=False) + "\n```"
    updated = BLOCK.sub(lambda _: block, original)
    if updated != original:
        # Same directory atomic replacement; preserve authored text and file mode.
        import tempfile

        with tempfile.NamedTemporaryFile(mode="w", dir=manifest.parent, delete=False) as handle:
            temp = Path(handle.name)
            handle.write(updated)
        try:
            temp.chmod(manifest.stat().st_mode)
            os.replace(temp, manifest)
        finally:
            temp.unlink(missing_ok=True)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["init", "sync", "check", "watch", "run", "inspect", "refine"])
    parser.add_argument("--manifest", type=Path, default=Path("RL_BEHAVIOR.md"))
    parser.add_argument("--openapi", type=Path, help="Local exported OpenAPI JSON (sync/check without an adapter)")
    parser.add_argument("--adapter", help="Trusted Python module:factory returning an EnvironmentAdapter")
    parser.add_argument("--bridge", help="Loopback HTTP environment bridge")
    parser.add_argument("--journal", type=Path, default=Path("rl_activity.db"))
    parser.add_argument("--namespace", default="default")
    parser.add_argument("--episode", default="1")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--ticks", type=int, default=1)
    parser.add_argument("--interval", type=float, default=60)
    parser.add_argument("--backend", choices=["ollama", "openai-compatible", "llamacpp"], default="ollama")
    parser.add_argument("--model", default="qwen2.5:3b")
    parser.add_argument("--model-url", help="Loopback model endpoint")
    parser.add_argument("--model-path", help="Local GGUF file for llama.cpp")
    parser.add_argument("--environment", default="Describe this environment and its purpose.")
    parser.add_argument("--reset", action="store_true", help="Explicitly invalidate old work and start this episode")
    args = parser.parse_args()
    try:
        if args.command == "init":
            if args.manifest.exists():
                raise ContractError("Manifest already exists; use sync")
            data = {
                "version": 1,
                "environment": args.environment,
                "instructions": "Act within each persona's actual capabilities and interests.",
                "personas": [{"id": "replace-with-real-person-id", "preferences": {}}],
                "activity": {"max_per_tick": 1, "max_per_window": 20, "window_s": 3600, "participation": 0.5},
                "actions": {},
                "capabilities": {},
            }
            args.manifest.write_text(
                "# RL environment behavior\n\n"
                "Edit personas and action rules; sync maintains the capability inventory.\n\n"
                "```rl-behavior\n" + json.dumps(data, indent=2) + "\n```\n"
            )
            print(f"Created {args.manifest}; no actions are enabled.")
            return
        if args.command in {"inspect", "refine"}:
            store = ActivityStore(args.journal)
            try:
                result = (
                    store.events(args.namespace)
                    if args.command == "inspect"
                    else refine(args.manifest, store, args.namespace)
                )
                print(json.dumps(result, indent=2))
            finally:
                store.close()
            return
        if args.command in {"sync", "check", "watch"}:
            adapter = None if args.openapi else load_adapter(args)
            if args.interval <= 0:
                raise ContractError("Watch interval must be positive")
            stop = threading.Event()
            while True:
                api = json.loads(args.openapi.read_text()) if args.openapi else adapter.openapi() if adapter else {}
                bindings = adapter.bindings() if adapter else {}
                changed = sync(args.manifest, api, bindings, check=args.command == "check")
                print("Capability inventory differs" if changed else "Capability inventory is current", flush=True)
                if args.command == "check":
                    raise SystemExit(1 if changed else 0)
                if args.command != "watch":
                    return
                if args.journal.exists():
                    store = ActivityStore(args.journal)
                    try:
                        refine(args.manifest, store, args.namespace)
                    finally:
                        store.close()
                stop.wait(args.interval)
        adapter = load_adapter(args)
        behavior = Behavior.load(args.manifest)
        if not behavior.active(adapter.openapi(), adapter.bindings()):
            raise ContractError("No enabled, current, adapter-verified actions; run sync and configure actions")
        if args.backend == "llamacpp":
            if not args.model_path:
                raise ContractError("--model-path is required")
            backend: Any = LlamaCppBackend(args.model_path)
        else:
            url = args.model_url or ("http://127.0.0.1:11434" if args.backend == "ollama" else "http://127.0.0.1:8080")
            local_url(url)
            backend = (
                OllamaBackend(args.model, url) if args.backend == "ollama" else OpenAICompatibleBackend(args.model, url)
            )
        if not backend.available():
            raise ContractError("Local model unavailable; activity execution does not silently use fallback")
        store = ActivityStore(args.journal)
        try:
            if args.reset:
                # Initialize an unused namespace, or explicitly replace the existing generation.
                try:
                    store.attach(args.namespace, args.episode, behavior.stamp, args.seed)
                except ContractError:
                    pass
                generation = store.reset(args.namespace, args.episode, behavior.stamp, args.seed)
                adapter.activate(args.namespace, args.episode, generation)
            planner = ModelPlanner(backend)
            engine = ActivityEngine(
                behavior, adapter, planner, store=store, namespace=args.namespace, episode=args.episode, seed=args.seed
            )
            try:
                print(json.dumps({"recovered": engine.recover()}))
                result = engine.run(interval_s=args.interval, max_ticks=args.ticks)
                print(
                    json.dumps({"last_tick": result, "model_calls": planner.calls, "model_failures": planner.failures})
                )
            finally:
                engine.close()
        finally:
            store.close()
    except (ContractError, OSError, ValueError) as error:
        parser.exit(2, f"Error: {error}\n")
    except KeyboardInterrupt:
        parser.exit(130, "Stopped. Pending events remain in the journal for recovery.\n")


if __name__ == "__main__":
    main()
