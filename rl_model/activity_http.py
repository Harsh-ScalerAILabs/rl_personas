"""Local HTTP bridge for environments implemented in any language.

The host exposes the six adapter methods under /rl/. Execute is an atomic service
operation, not a sequence of unguarded HTTP writes. See the integration guide.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from dataclasses import asdict
from typing import Any

from .action_schema import ContractError
from .activity import ActionResult, Opportunity, Snapshot
from .capabilities import Binding, Capability
from .local_transport import local_url, opener


class HttpEnvironmentAdapter:
    """No application credentials or executable endpoints are exposed to the model."""

    def __init__(
        self, base_url: str, *, token: str | None = None, timeout: float = 30, offline_only: bool = True
    ) -> None:
        if offline_only:
            local_url(base_url)
        self.base_url, self.token, self.timeout = base_url.rstrip("/"), token, timeout
        # Ignore environment proxy settings; never redirect requests off the configured host.
        self._opener = opener()

    def _call(self, path: str, body: dict[str, Any] | None = None) -> Any:
        headers = {"Content-Type": "application/json"}
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        request = urllib.request.Request(
            self.base_url + path,
            data=json.dumps(body, allow_nan=False).encode() if body is not None else None,
            headers=headers,
        )
        try:
            with self._opener.open(request, timeout=self.timeout) as response:
                raw = response.read(2_000_001)
            if len(raw) > 2_000_000:
                raise ContractError("Bridge response exceeded 2 MB")
            return json.loads(raw)
        except (urllib.error.URLError, TimeoutError, OSError, ValueError) as error:
            raise ContractError(f"Activity bridge request failed at {path}: {type(error).__name__}") from error

    def openapi(self) -> dict[str, Any]:
        result: dict[str, Any] = self._call("/rl/openapi")
        return result

    def bindings(self) -> dict[str, Binding]:
        return {key: Binding(**value) for key, value in self._call("/rl/bindings").items()}

    def observe(self, persona_id: str) -> Snapshot:
        value = self._call("/rl/observe", {"persona_id": persona_id})
        return Snapshot(
            value["revision"],
            value["persona"],
            tuple(
                Opportunity(
                    item["id"],
                    item["action"],
                    item["arguments"],
                    item.get("facts", {}),
                    tuple(item.get("generate", [])),
                )
                for item in value["opportunities"]
            ),
        )

    def validate(self, persona_id: str, capability: Capability, arguments: dict[str, Any], revision: str) -> str | None:
        result = self._call(
            "/rl/validate",
            {"persona_id": persona_id, "capability": asdict(capability), "arguments": arguments, "revision": revision},
        )
        reason: str | None = result.get("rejection")
        return reason

    def execute(self, event: dict[str, Any]) -> ActionResult:
        return ActionResult(**self._call("/rl/execute", event))

    def activate(self, namespace: str, episode: str, generation: int) -> None:
        self._call("/rl/activate", {"namespace": namespace, "episode": episode, "generation": generation})
