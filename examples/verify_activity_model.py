"""Live, isolated hotel activity checks (no scripted fallback).

Use --model-url for a local OpenAI-compatible server, or --gemma-gguf with an
installed llama-completion executable for a CPU-only, network-free check. The
latter is a verification helper specifically for Gemma's chat template, not a
generic GGUF backend. The production LlamaCppBackend supports other model templates.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

from examples.hotel_activity import HotelAdapter
from rl_personas import ActivityEngine, ActivityStore, Behavior, ModelPlanner, OpenAICompatibleBackend, sync
from rl_personas.backends import Backend, BackendError
from rl_personas.prompt import ChatMessages


class GemmaCliBackend:
    """Exercise the actual local weights without needing a listening HTTP socket."""

    def __init__(self, path: Path) -> None:
        self.path = path.resolve(strict=True)
        if "gemma" not in path.name.lower():
            raise ValueError("This verification helper requires a Gemma GGUF")
        self.name = "llama-completion:" + path.name
        self.executable = shutil.which("llama-completion")
        self.outputs: list[str] = []

    def available(self) -> bool:
        return self.executable is not None and self.path.is_file()

    def complete(
        self,
        messages: ChatMessages,
        *,
        seed: int,
        temperature: float,
        max_tokens: int,
        json_mode: bool = False,
        response_schema: dict[str, Any] | None = None,
    ) -> str:
        if not self.executable:
            raise BackendError("llama-completion is not installed")
        prompt = "<start_of_turn>user\n" + "\n\n".join(m["content"] for m in messages)
        prompt += "<end_of_turn>\n<start_of_turn>model\n"
        with tempfile.TemporaryDirectory(prefix="rl-personas-inference-") as directory:
            file = Path(directory) / "prompt.txt"
            file.write_text(prompt)
            command = [
                self.executable,
                "-m",
                str(self.path),
                "-c",
                "8192",
                "-n",
                str(max_tokens),
                "--device",
                "none",
                "--no-op-offload",
                "--no-kv-offload",
                "--fit",
                "off",
                "-ngl",
                "0",
                "--temp",
                str(temperature),
                "--seed",
                str(seed),
                "--no-conversation",
                "--no-display-prompt",
                "--no-escape",
                "-f",
                str(file),
            ]
            if json_mode:
                command.extend(["-j", json.dumps(response_schema or {"type": "object"})])
            result = subprocess.run(command, capture_output=True, text=True, timeout=300, check=False)
            if result.returncode:
                raise BackendError("Local inference failed: " + result.stderr[-1500:])
            output = result.stdout.removesuffix("\n").strip().removesuffix("[end of text]").strip()
            self.outputs.append(output)
            print(json.dumps({"model_decision": output, "call": len(self.outputs)}), flush=True)
            return output

    def complete_structured(
        self, messages: ChatMessages, *, schema: dict[str, Any], seed: int, temperature: float, max_tokens: int
    ) -> str:
        return self.complete(
            messages, seed=seed, temperature=temperature, max_tokens=max_tokens, json_mode=True, response_schema=schema
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gemma-gguf", type=Path)
    parser.add_argument("--model-url", default="http://127.0.0.1:8080")
    parser.add_argument("--model", default="qwen2.5:3b")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    backend: Backend = (
        GemmaCliBackend(args.gemma_gguf) if args.gemma_gguf else OpenAICompatibleBackend(args.model, args.model_url)
    )
    if not backend.available():
        raise SystemExit("Local model unavailable; no fallback permitted")
    started = time.monotonic()
    adapter = HotelAdapter()
    store = ActivityStore()
    planner = ModelPlanner(backend)
    engine: ActivityEngine | None = None
    try:
        with tempfile.TemporaryDirectory(prefix="rl-activity-check-") as directory:
            manifest = Path(directory) / "RL_BEHAVIOR.md"
            manifest.write_text((Path(__file__).parent / "hotel" / "RL_BEHAVIOR.md").read_text())
            sync(manifest, adapter.openapi(), adapter.bindings())
            engine = ActivityEngine(Behavior.load(manifest), adapter, planner, store=store, seed=7)
            first = engine.tick("first")
            print(json.dumps({"first_round": first, "model_calls": planner.calls}), flush=True)
            assert {r.get("action") for r in first if r["status"] == "committed"} == {
                "create_booking",
                "cancel_booking",
                "write_review",
            }, first
            adapter.advance_days(4)
            second = engine.tick("after-stay")
            print(json.dumps({"after_stay": second, "model_calls": planner.calls}), flush=True)
            assert any(r.get("persona") == "cara" and r["status"] == "committed" for r in second), second
            events = store.events("default")
            assert len(events) == 4 and all(e["payload"]["source"] == "model" for e in events)
            assert planner.calls == 4 and planner.failures == 0
            assert adapter.db.execute("SELECT COUNT(*) FROM reviews").fetchone()[0] == 2
            assert adapter.db.execute("SELECT status FROM bookings WHERE id='cancel-me'").fetchone()[0] == "cancelled"
            report: dict[str, Any] = {
                "backend": backend.name,
                "model_calls": planner.calls,
                "model_failures": planner.failures,
                "elapsed_s": round(time.monotonic() - started, 2),
                "events": events,
                "reviews": [dict(row) for row in adapter.db.execute("SELECT * FROM reviews ORDER BY booking")],
            }
            if args.gemma_gguf:
                with args.gemma_gguf.open("rb") as handle:
                    report["model_sha256"] = hashlib.file_digest(handle, "sha256").hexdigest()
            if args.output:
                args.output.write_text(json.dumps(report, indent=2))
            print(json.dumps({k: v for k, v in report.items() if k != "events"}, indent=2))
    finally:
        if engine:
            engine.close()
        store.close()
        adapter.close()


if __name__ == "__main__":
    main()
