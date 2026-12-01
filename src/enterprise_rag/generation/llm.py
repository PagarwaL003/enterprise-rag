"""Minimal streaming client for a local Llama served by Ollama (POST /api/chat)."""

import json
from collections.abc import Iterator

import httpx


class LLMError(RuntimeError):
    pass


class OllamaClient:
    def __init__(self, base_url: str, model: str, temperature: float = 0.1,
                 num_ctx: int = 8192, timeout_s: float = 300.0):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.options = {"temperature": temperature, "num_ctx": num_ctx}
        self.timeout = httpx.Timeout(timeout_s, connect=5.0)

    def stream_chat(self, messages: list[dict], **options) -> Iterator[str]:
        """Extra kwargs override Ollama options for this call (e.g. num_predict=64)."""
        payload = {"model": self.model, "messages": messages, "stream": True,
                   "options": {**self.options, **options}}
        try:
            with httpx.stream("POST", f"{self.base_url}/api/chat", json=payload, timeout=self.timeout) as resp:
                if resp.status_code != 200:
                    resp.read()
                    raise LLMError(f"Ollama returned {resp.status_code}: {resp.text[:300]}")
                for line in resp.iter_lines():
                    if not line:
                        continue
                    event = json.loads(line)
                    if event.get("error"):
                        raise LLMError(event["error"])
                    token = event.get("message", {}).get("content", "")
                    if token:
                        yield token
                    if event.get("done"):
                        break
        except httpx.HTTPError as exc:
            raise LLMError(f"Cannot reach Ollama at {self.base_url}: {exc}") from exc

    def chat(self, messages: list[dict], **options) -> str:
        return "".join(self.stream_chat(messages, **options))

    def is_ready(self) -> bool:
        """True if Ollama is up AND the configured model is pulled."""
        try:
            tags = httpx.get(f"{self.base_url}/api/tags", timeout=3.0).json()
        except (httpx.HTTPError, ValueError):
            return False
        names = {m.get("name") for m in tags.get("models", [])}
        return self.model in names or f"{self.model}:latest" in names
