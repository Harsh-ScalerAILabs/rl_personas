"""Local models that write the replies. All run offline; none is required (see `fallback.py`)."""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from typing import Any, Protocol

from .local_transport import local_url, opener
from .prompt import ChatMessages


class BackendError(RuntimeError):
    """The model could not produce a reply; the responder falls back to past messages."""


class Backend(Protocol):
    name: str  # part of every cache key: a different model never replays another's replies

    def available(self) -> bool: ...

    def complete(
        self, messages: ChatMessages, *, seed: int, temperature: float, max_tokens: int, json_mode: bool = False
    ) -> str: ...


def _post(url: str, payload: dict[str, Any], timeout: float) -> Any:
    request = urllib.request.Request(
        url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"}, method="POST"
    )
    try:
        with opener().open(request, timeout=timeout) as response:
            return json.loads(response.read())
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError) as error:
        raise BackendError(f"{url}: {error}") from error


class _StructuredCompletion:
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
        raise NotImplementedError

    def complete_structured(
        self, messages: ChatMessages, *, schema: dict[str, Any], seed: int, temperature: float, max_tokens: int
    ) -> str:
        return self.complete(
            messages, seed=seed, temperature=temperature, max_tokens=max_tokens, json_mode=True, response_schema=schema
        )


class OllamaBackend(_StructuredCompletion):
    """An Ollama server on this machine (`ollama serve`; `ollama pull qwen2.5:3b`)."""

    def __init__(
        self,
        model: str = "qwen2.5:3b",
        host: str = "http://127.0.0.1:11434",
        timeout: float = 60.0,
        *,
        offline_only: bool = True,
    ):
        if offline_only:
            local_url(host)
        self.model, self.host, self.timeout = model, host.rstrip("/"), timeout
        self.name = f"ollama:{model}"

    def available(self) -> bool:
        try:
            with opener().open(f"{self.host}/api/tags", timeout=2) as response:
                tags = json.loads(response.read())
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError):
            return False
        names = {m.get("name", "") for m in tags.get("models", [])}
        return self.model in names or f"{self.model}:latest" in names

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
        body = _post(
            f"{self.host}/api/chat",
            {
                "model": self.model,
                "messages": messages,
                "stream": False,
                "keep_alive": "30m",
                "options": {"seed": seed, "temperature": temperature, "num_predict": max_tokens},
                **({"format": response_schema if response_schema is not None else "json"} if json_mode else {}),
            },
            self.timeout,
        )
        try:
            return str(body["message"]["content"])
        except (KeyError, TypeError) as error:
            raise BackendError(f"unexpected Ollama response: {body!r:.200}") from error


class OpenAICompatibleBackend(_StructuredCompletion):
    """Any local server speaking /v1/chat/completions: llama.cpp's llama-server, LM Studio, vLLM."""

    def __init__(
        self, model: str, base_url: str = "http://127.0.0.1:8080", timeout: float = 60.0, *, offline_only: bool = True
    ):
        if offline_only:
            local_url(base_url)
        self.model, self.base_url, self.timeout = model, base_url.rstrip("/"), timeout
        self.name = f"openai-compatible:{model}"

    def available(self) -> bool:
        try:
            with opener().open(f"{self.base_url}/v1/models", timeout=2):
                return True
        except (urllib.error.URLError, TimeoutError, OSError):
            return False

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
        body = _post(
            f"{self.base_url}/v1/chat/completions",
            {
                "model": self.model,
                "messages": messages,
                "seed": seed,
                "temperature": temperature,
                "max_tokens": max_tokens,
                **(
                    {
                        "response_format": {
                            "type": "json_schema",
                            "json_schema": {
                                "name": "rl_activity_decision",
                                "schema": response_schema,
                            },
                        }
                        if response_schema is not None
                        else {"type": "json_object"}
                    }
                    if json_mode
                    else {}
                ),
            },
            self.timeout,
        )
        try:
            return str(body["choices"][0]["message"]["content"])
        except (KeyError, IndexError, TypeError) as error:
            raise BackendError(f"unexpected response: {body!r:.200}") from error


class LlamaCppBackend(_StructuredCompletion):
    """A GGUF file run in-process (`pip install rl-personas[llamacpp]`): no server, nothing else to install."""

    def __init__(self, model_path: str, n_ctx: int = 4096, n_gpu_layers: int = -1):
        self.model_path, self.n_ctx, self.n_gpu_layers = model_path, n_ctx, n_gpu_layers
        self.name = f"llamacpp:{model_path.rsplit('/', 1)[-1]}"
        self._llm: Any = None

    def available(self) -> bool:
        try:
            import llama_cpp  # noqa: F401
        except ImportError:
            return False
        from pathlib import Path

        return Path(self.model_path).is_file()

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
        try:
            if self._llm is None:
                from llama_cpp import Llama

                self._llm = Llama(
                    self.model_path, n_ctx=self.n_ctx, n_gpu_layers=self.n_gpu_layers, seed=seed, verbose=False
                )
            out = self._llm.create_chat_completion(
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                seed=seed,
                **(
                    {
                        "response_format": {
                            "type": "json_object",
                            **({"schema": response_schema} if response_schema is not None else {}),
                        }
                    }
                    if json_mode
                    else {}
                ),
            )
            return str(out["choices"][0]["message"]["content"])
        except Exception as error:
            raise BackendError(f"llama.cpp: {error}") from error
