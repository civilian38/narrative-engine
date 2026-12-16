"""Shared helpers for mocking llama-server and AsyncOpenAI in unit tests."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, AsyncIterator, Callable

from narrative_engine.services.local_model_service import LocalModelService


def extract_schema_title(kwargs: dict[str, Any]) -> str:
    """Return the Pydantic schema title from OpenAI json_schema or legacy response_format."""
    response_format = kwargs.get("response_format") or {}
    if not isinstance(response_format, dict):
        return ""
    json_schema = response_format.get("json_schema")
    if isinstance(json_schema, dict):
        schema = json_schema.get("schema")
        if isinstance(schema, dict) and schema.get("title"):
            return str(schema["title"])
        if json_schema.get("name"):
            return str(json_schema["name"])
    schema = response_format.get("schema")
    if isinstance(schema, dict) and schema.get("title"):
        return str(schema["title"])
    return ""


def make_completion(
    content: str,
    *,
    usage: dict[str, int] | None = None,
) -> SimpleNamespace:
    """Build a minimal OpenAI ChatCompletion-compatible object."""
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=content))],
        usage=usage,
    )


async def make_stream(
    parts: list[str],
    *,
    usage: dict[str, int] | None = None,
) -> AsyncIterator[SimpleNamespace]:
    """Yield minimal OpenAI ChatCompletionChunk-compatible objects."""
    for idx, part in enumerate(parts):
        chunk_usage = usage if idx == len(parts) - 1 else None
        yield SimpleNamespace(
            choices=[
                SimpleNamespace(
                    delta=SimpleNamespace(content=part),
                    finish_reason="stop" if idx == len(parts) - 1 else None,
                )
            ],
            usage=chunk_usage,
        )


def attach_fake_llm(
    service: LocalModelService,
    *,
    create: Callable[..., Any] | None = None,
    count_tokens: Callable[[str], int] | None = None,
) -> None:
    """Replace chat completions and/or token counting on an existing LocalModelService."""
    if create is not None:
        service.client.chat.completions.create = create  # type: ignore[method-assign]
    if count_tokens is not None:
        service.count_tokens = count_tokens  # type: ignore[method-assign]


def patch_llama_server(
    monkeypatch,
    *,
    create: Callable[..., Any] | None = None,
    count_tokens: Callable[[str], int] | None = None,
) -> None:
    """Disable real llama-server startup and optionally inject fake completion/tokenizer callbacks."""

    async def _noop_start_server(self) -> None:
        return None

    monkeypatch.setattr(LocalModelService, "_start_server", _noop_start_server)

    if create is not None or count_tokens is not None:
        original_init = LocalModelService.__init__

        def _wrapped_init(self, *args, **kwargs):
            original_init(self, *args, **kwargs)
            attach_fake_llm(self, create=create, count_tokens=count_tokens)

        monkeypatch.setattr(LocalModelService, "__init__", _wrapped_init)
