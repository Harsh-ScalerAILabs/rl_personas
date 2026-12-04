"""Versioned RL_BEHAVIOR.md contracts and OpenAPI capability discovery."""

from __future__ import annotations

import copy
import hashlib
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .action_schema import ContractError, check_schema

BLOCK = re.compile(r"(?ms)^```rl-behavior\s*\n(.*?)^```[ \t]*$")
METHODS = {"get", "post", "put", "patch", "delete"}


def fingerprint(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


@dataclass(frozen=True)
class Binding:
    """Adapter attestation from real integration checks, tied to one API contract."""

    contract_hash: str
    evidence: str


@dataclass(frozen=True)
class Capability:
    id: str
    method: str
    path: str
    description: str
    schema: dict[str, Any]
    contract_hash: str
    issue: str = ""


def _resolve(value: Any, document: dict[str, Any], stack: tuple[str, ...] = ()) -> Any:
    if isinstance(value, list):
        return [_resolve(v, document, stack) for v in value]
    if not isinstance(value, dict):
        return value
    if "$ref" in value:
        ref = value["$ref"]
        if not isinstance(ref, str) or not ref.startswith("#/") or ref in stack or len(stack) > 30:
            raise ContractError("External or recursive references need an adapter-provided schema")
        target: Any = document
        try:
            for part in ref[2:].split("/"):
                target = target[part.replace("~1", "/").replace("~0", "~")]
        except (KeyError, TypeError) as error:
            raise ContractError(f"Unresolved reference {ref}") from error
        resolved = _resolve(target, document, (*stack, ref))
        siblings = {k: v for k, v in value.items() if k != "$ref"}
        if set(siblings) - {"summary", "description", "title", "examples", "example", "deprecated"}:
            raise ContractError("Validation siblings of $ref require an explicit allOf")
        return {**resolved, **_resolve(siblings, document, stack)}
    return {k: _resolve(v, document, stack) for k, v in value.items()}


def discover(document: dict[str, Any]) -> dict[str, Capability]:
    """Inventory all OpenAPI operations. Unsupported input contracts stay disabled."""
    if not str(document.get("openapi", "")).startswith("3."):
        raise ContractError("An OpenAPI 3.x document is required")
    found: dict[str, Capability] = {}
    for path, raw_item in sorted(document.get("paths", {}).items()):
        if "$ref" in raw_item:
            item = _resolve(raw_item, document)
        else:
            item = raw_item
        for method in sorted(METHODS & item.keys()):
            operation = item[method]
            key = operation.get("operationId") or f"{method.upper()} {path}"
            if key in found:
                raise ContractError(f"Duplicate operationId: {key}")
            schema: dict[str, Any] = {"type": "object", "properties": {}, "additionalProperties": False}
            issue = ""
            parameters = item.get("parameters", [])
            try:
                # Resolve one operation at a time so an unsupported sibling API
                # doesn't disable every supported API in the environment.
                operation = _resolve(operation, document)
                parameters = _resolve(parameters, document)
                params: dict[tuple[str, str], dict[str, Any]] = {}
                for param in [*parameters, *operation.get("parameters", [])]:
                    params[(param["in"], param["name"])] = param
                required = []
                for location in ("path", "query", "header", "cookie"):
                    group: dict[str, Any] = {"type": "object", "properties": {}, "additionalProperties": False}
                    needed = []
                    for (loc, name), param in params.items():
                        if loc != location:
                            continue
                        if location in {"header", "cookie"}:
                            if param.get("required"):
                                raise ContractError("Required headers/cookies must be supplied by the adapter")
                            continue
                        if "schema" not in param:
                            raise ContractError("Content-encoded parameters are unsupported")
                        group["properties"][name] = param["schema"]
                        if param.get("required") or loc == "path":
                            needed.append(name)
                    if group["properties"]:
                        group["required"] = needed
                        schema["properties"][location] = group
                        if needed:
                            required.append(location)
                placeholders = set(re.findall(r"\{([^}]+)\}", path))
                if placeholders != set(schema["properties"].get("path", {}).get("properties", {})):
                    raise ContractError("Path parameters do not match the URL")
                if "requestBody" in operation:
                    body = operation["requestBody"]
                    content = body.get("content", {}).get("application/json")
                    if content is None or "schema" not in content:
                        raise ContractError("Only JSON request bodies are supported")
                    schema["properties"]["body"] = content["schema"]
                    if body.get("required"):
                        required.append("body")
                schema["required"] = required
                check_schema(schema)
            except (ContractError, KeyError, TypeError, ValueError) as error:
                issue = str(error)
            digest = fingerprint(
                {
                    "method": method,
                    "path": path,
                    "operation": operation,
                    "parameters": parameters,
                    "security": document.get("security", []),
                    "securitySchemes": document.get("components", {}).get("securitySchemes", {}),
                }
            )
            found[key] = Capability(key, method.upper(), path, operation.get("summary", ""), schema, digest, issue)
    return found


@dataclass(frozen=True)
class Behavior:
    """An episode pins this complete snapshot; sync never mutates a running episode."""

    data: dict[str, Any]

    @classmethod
    def load(cls, path: str | Path) -> Behavior:
        matches = list(BLOCK.finditer(Path(path).read_text()))
        if len(matches) != 1:
            raise ContractError("Expected exactly one fenced rl-behavior JSON block")
        try:
            data = json.loads(matches[0][1])
        except json.JSONDecodeError as error:
            raise ContractError(f"Invalid behavior JSON: {error}") from error
        return cls.from_dict(data)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Behavior:
        data = copy.deepcopy(data)
        if not isinstance(data, dict):
            raise ContractError("Behavior must be a JSON object")
        unknown = set(data) - {
            "version",
            "environment",
            "instructions",
            "personas",
            "actions",
            "activity",
            "capabilities",
            "observations",
        }
        if unknown or "actions" not in data:
            raise ContractError(f"Unknown behavior fields or missing actions: {sorted(unknown)}")
        if not isinstance(data.get("instructions", ""), str):
            raise ContractError("instructions must be text")
        for name in ("actions", "activity", "capabilities"):
            if not isinstance(data.get(name, {}), dict):
                raise ContractError(f"{name} must be an object")
        if data.get("version") != 1 or not isinstance(data.get("environment"), str) or not data["environment"].strip():
            raise ContractError("Behavior requires version=1 and an environment description")
        people = data.get("personas", [])
        if not isinstance(people, list) or not people:
            raise ContractError("At least one persona is required")
        ids = []
        for person in people:
            if not isinstance(person, dict) or not isinstance(person.get("id"), str) or not person["id"]:
                raise ContractError("Each persona requires an ID")
            ids.append(person["id"])
        if len(ids) != len(set(ids)):
            raise ContractError("Duplicate persona IDs")
        for name, rule in data.get("actions", {}).items():
            if not isinstance(rule, dict) or type(rule.get("enabled", False)) is not bool:
                raise ContractError(f"Invalid action rule: {name}")
            if set(rule) - {
                "enabled",
                "weight",
                "cooldown_s",
                "max_per_episode",
                "personas",
                "preconditions",
                "instructions",
            }:
                raise ContractError(f"Unknown settings for action {name}")
            if not isinstance(rule.get("instructions", ""), str):
                raise ContractError("Action instructions must be text")
            for key in ("personas", "preconditions"):
                if not isinstance(rule.get(key, []), list) or any(not isinstance(v, str) for v in rule.get(key, [])):
                    raise ContractError(f"{name}.{key} must be a list of strings")
            if set(rule.get("personas", [])) - set(ids):
                raise ContractError(f"{name} references an unknown persona")
            for key, default in (("weight", 1), ("cooldown_s", 0), ("max_per_episode", 100)):
                value = rule.get(key, default)
                if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                    raise ContractError(f"Invalid {name}.{key}")
            if type(rule.get("max_per_episode", 100)) is not int:
                raise ContractError("max_per_episode must be an integer")
        settings = data.get("activity", {})
        if set(settings) - {"max_per_tick", "max_per_window", "window_s", "max_context_chars", "participation"}:
            raise ContractError("Unknown activity setting")
        for key, default in (
            ("max_per_tick", 1),
            ("max_per_window", 20),
            ("window_s", 3600),
            ("max_context_chars", 24000),
        ):
            if type(settings.get(key, default)) is not int or settings.get(key, default) <= 0:
                raise ContractError(f"activity.{key} must be a positive integer")
        chance = settings.get("participation", 1.0)
        if type(chance) not in (int, float) or not 0 <= chance <= 1:
            raise ContractError("activity.participation must be between zero and one")
        return cls(data)

    @property
    def stamp(self) -> str:
        return fingerprint({k: v for k, v in self.data.items() if k != "observations"})

    def active(self, api: dict[str, Any], bindings: dict[str, Binding]) -> dict[str, Capability]:
        current = discover(api)
        inventory = self.data.get("capabilities", {})
        result = {}
        for key, rule in self.data.get("actions", {}).items():
            cap, binding, saved = current.get(key), bindings.get(key), inventory.get(key, {})
            if (
                rule.get("enabled")
                and cap
                and not cap.issue
                and binding
                and binding.evidence.strip()
                and saved.get("status") == "verified"
                and saved.get("contract_hash") == cap.contract_hash == binding.contract_hash
            ):
                result[key] = cap
        return result


def sync(
    path: str | Path, api: dict[str, Any], bindings: dict[str, Binding] | None = None, *, check: bool = False
) -> bool:
    """Update generated inventory only, preserving authored rules and prose.

    Returns True when a change is needed. `check=True` never writes (for CI).
    New operations are candidates until explicitly enabled AND adapter-verified.
    """
    path = Path(path)
    original = path.read_text()
    behavior = Behavior.load(path)
    bindings = bindings or {}
    inventory = {}
    for key, cap in discover(api).items():
        binding = bindings.get(key)
        verified = bool(binding and binding.evidence.strip() and binding.contract_hash == cap.contract_hash)
        inventory[key] = {
            "method": cap.method,
            "path": cap.path,
            "description": cap.description,
            "input_schema": cap.schema,
            "contract_hash": cap.contract_hash,
            "status": "unsupported" if cap.issue else "verified" if verified else "candidate",
            "reason": cap.issue or ("" if verified else "Adapter verification required"),
            "evidence": binding.evidence if verified and binding else "",
        }
    for key, old in behavior.data.get("capabilities", {}).items():
        if key not in inventory:
            inventory[key] = {**old, "status": "removed", "reason": "API no longer exists", "evidence": ""}
    behavior.data["capabilities"] = inventory
    block = "```rl-behavior\n" + json.dumps(behavior.data, indent=2, ensure_ascii=False, allow_nan=False) + "\n```"
    updated = BLOCK.sub(lambda _: block, original)
    if updated != original and not check:
        import os
        import tempfile

        with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as handle:
            temp = Path(handle.name)
            handle.write(updated)
        try:
            temp.chmod(path.stat().st_mode)
            os.replace(temp, path)
        finally:
            temp.unlink(missing_ok=True)
    return updated != original
