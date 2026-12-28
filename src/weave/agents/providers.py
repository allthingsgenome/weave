"""Zone 1 thin HTTP LLM provider clients (OpenAI Responses/Chat, Anthropic, Gemini/Vertex)."""

from __future__ import annotations

import json
import math
import random
import threading
import time
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from typing import Any, NamedTuple, Protocol, runtime_checkable
from urllib.parse import urlsplit

import httpx

_RETRYABLE_STATUS_CODES: frozenset[int] = frozenset({429, 500, 502, 503, 504, 529})


class ProviderError(RuntimeError):
    """Raised when an upstream LLM HTTP request or response parsing fails."""


@dataclass(frozen=True)
class ToolDefinition:
    """JSON-schema tool declaration passed to an LLM provider."""

    name: str
    description: str
    parameters: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ToolCall:
    """Normalized tool invocation returned by an LLM provider."""

    id: str
    name: str
    arguments: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class UsageTokens:
    """Normalized token counts reported by an LLM provider turn."""

    input_tokens: int = 0
    cached_input_tokens: int = 0
    output_tokens: int = 0

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens


class ProviderResponse(NamedTuple):
    """Normalized `(assistant_blocks, tool_calls, usage_tokens, cost_usd)` provider result."""

    assistant_blocks: list[dict[str, Any]]
    tool_calls: list[ToolCall]
    usage_tokens: UsageTokens
    cost_usd: float


@runtime_checkable
class LLMProvider(Protocol):
    """Protocol implemented by Zone 1 HTTP LLM provider adapters."""

    @property
    def provider_name(self) -> str: ...

    @property
    def model(self) -> str: ...

    def complete(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        system_prompt: str = "",
        tools: Sequence[ToolDefinition] = (),
    ) -> ProviderResponse: ...

    def complete_with_trace(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        system_prompt: str = "",
        tools: Sequence[ToolDefinition] = (),
    ) -> tuple[ProviderResponse, dict[str, Any], dict[str, Any]]: ...


def _is_loopback_url(url: str) -> bool:
    host = (urlsplit(url).hostname or "").strip().lower()
    return host in {"127.0.0.1", "::1", "localhost"}


def _extract_image_block(block: Mapping[str, Any]) -> tuple[str, str] | None:
    """Extract `(media_type, base64_data)` from canonical, Anthropic, or OpenAI image blocks."""
    btype = block.get("type")
    if btype == "image":
        if isinstance(block.get("source"), Mapping):
            src = block["source"]
            if src.get("type") == "base64":
                media = src.get("media_type")
                data = src.get("data")
                if isinstance(media, str) and isinstance(data, str):
                    return media, data
        media = block.get("media_type")
        data = block.get("data")
        if isinstance(media, str) and isinstance(data, str):
            return media, data
    if btype == "image_url":
        img_obj = block.get("image_url")
        url_val = img_obj.get("url") if isinstance(img_obj, Mapping) else img_obj
        if isinstance(url_val, str) and url_val.startswith("data:") and ";base64," in url_val:
            header, data = url_val.split(";base64,", 1)
            media = header[5:]
            return media, data
    return None


def _iter_content_blocks(content: Any) -> list[dict[str, Any]]:
    """Normalize string or block-list message content into canonical block dicts."""
    if content is None:
        return []
    if isinstance(content, str):
        return [{"type": "text", "text": content}] if content else []
    if not isinstance(content, Sequence):
        return [{"type": "text", "text": str(content)}]

    blocks: list[dict[str, Any]] = []
    for item in content:
        if not isinstance(item, Mapping):
            continue
        btype = item.get("type")
        if btype in {"text", "input_text", "output_text"} and isinstance(item.get("text"), str):
            blocks.append({"type": "text", "text": item["text"]})
        elif (img := _extract_image_block(item)) is not None:
            media_type, b64_data = img
            blocks.append({"type": "image", "media_type": media_type, "data": b64_data})
        elif btype in {"tool_use", "tool_result"}:
            blocks.append(dict(item))
    return blocks


def _extract_text_from_content(content: Any) -> str:
    parts = [
        str(block["text"])
        for block in _iter_content_blocks(content)
        if block.get("type") == "text"
    ]
    return "\n".join(parts)


def _extract_tool_calls_from_message(msg: Mapping[str, Any]) -> list[ToolCall]:
    calls: list[ToolCall] = []
    raw_calls = msg.get("tool_calls")
    if isinstance(raw_calls, Sequence):
        for idx, tc in enumerate(raw_calls):
            if not isinstance(tc, Mapping):
                continue
            fn = tc.get("function")
            if isinstance(fn, Mapping):
                name = str(fn.get("name", ""))
                raw_args = fn.get("arguments", {})
            else:
                name = str(tc.get("name", ""))
                raw_args = tc.get("arguments", {})
            args = _parse_tool_arguments(raw_args)
            call_id = str(tc.get("id") or f"call_{idx}")
            if name:
                calls.append(ToolCall(id=call_id, name=name, arguments=args))

    content = msg.get("content")
    if not calls and isinstance(content, Sequence) and not isinstance(content, str):
        for idx, block in enumerate(content):
            if isinstance(block, Mapping) and block.get("type") == "tool_use":
                name = str(block.get("name", ""))
                args = _parse_tool_arguments(block.get("input", {}))
                call_id = str(block.get("id") or f"toolu_{idx}")
                if name:
                    calls.append(ToolCall(id=call_id, name=name, arguments=args))
    return calls


def _mapping_field(obj: Mapping[str, Any], key: str) -> Mapping[str, Any]:
    val = obj.get(key)
    return val if isinstance(val, Mapping) else {}


def _parse_tool_arguments(raw: Any) -> dict[str, Any]:
    if isinstance(raw, Mapping):
        return dict(raw)
    if isinstance(raw, str):
        stripped = raw.strip()
        if not stripped:
            return {}
        try:
            parsed = json.loads(stripped)
        except json.JSONDecodeError:
            return {"raw_arguments": raw}
        return dict(parsed) if isinstance(parsed, Mapping) else {"value": parsed}
    return {}


def _parse_retry_after_seconds(raw_value: str | None) -> float | None:
    """Parse HTTP `Retry-After` header (delta-seconds or HTTP-date) into non-negative seconds."""
    if not raw_value:
        return None
    text = raw_value.strip()
    if not text:
        return None
    try:
        secs = float(text)
    except ValueError:
        secs = math.nan
    if math.isfinite(secs) and secs >= 0.0:
        return secs
    try:
        dt = parsedate_to_datetime(text)
    except (TypeError, ValueError, IndexError, OverflowError):
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return max(0.0, (dt - datetime.now(UTC)).total_seconds())


def _compute_cost_usd(
    usage: UsageTokens,
    raw_payload: Mapping[str, Any],
    pricing_per_1m: tuple[float, float, float] | None,
) -> float:
    raw_usage = raw_payload.get("usage")
    if isinstance(raw_usage, Mapping):
        for key in ("cost_usd", "cost", "total_cost"):
            val = raw_usage.get(key)
            if (
                isinstance(val, (int, float))
                and not isinstance(val, bool)
                and math.isfinite(val)
                and val >= 0
            ):
                return float(val)
    for key in ("cost_usd", "cost"):
        val = raw_payload.get(key)
        if (
            isinstance(val, (int, float))
            and not isinstance(val, bool)
            and math.isfinite(val)
            and val >= 0
        ):
            return float(val)
    if pricing_per_1m is None:
        return 0.0
    in_rate, cached_rate, out_rate = pricing_per_1m
    uncached = max(0, usage.input_tokens - usage.cached_input_tokens)
    computed = (
        (uncached * in_rate)
        + (usage.cached_input_tokens * cached_rate)
        + (usage.output_tokens * out_rate)
    ) / 1_000_000.0
    return float(computed) if math.isfinite(computed) and computed >= 0.0 else 0.0


class _BaseHttpProvider:
    """Shared synchronous `httpx.Client` lifecycle and request/trace execution helper."""

    provider_name: str

    def __init__(
        self,
        *,
        model: str,
        api_base: str,
        api_key: str | None = None,
        extra_headers: Mapping[str, str] | None = None,
        timeout_s: float = 300.0,
        client: httpx.Client | None = None,
        transport: httpx.BaseTransport | None = None,
        pricing_per_1m: tuple[float, float, float] | None = None,
        max_retries: int = 3,
        retry_base_delay_s: float = 0.5,
        retry_max_delay_s: float = 60.0,
        stop_event: threading.Event | None = None,
    ) -> None:
        if not model or not model.strip():
            raise ValueError("Provider model must be a non-empty string")
        if max_retries < 0:
            raise ValueError(f"max_retries must be >= 0, got {max_retries}")
        if not math.isfinite(retry_base_delay_s) or retry_base_delay_s < 0.0:
            raise ValueError(
                f"retry_base_delay_s must be finite and >= 0, got {retry_base_delay_s}"
            )
        if not math.isfinite(retry_max_delay_s) or retry_max_delay_s < 0.0:
            raise ValueError(
                f"retry_max_delay_s must be finite and >= 0, got {retry_max_delay_s}"
            )
        self._model = model
        self._api_base = api_base.rstrip("/")
        self._api_key = api_key or ""
        self._extra_headers = dict(extra_headers or {})
        self._timeout_s = timeout_s
        self._pricing_per_1m = pricing_per_1m
        self._max_retries = int(max_retries)
        self._retry_base_delay_s = float(retry_base_delay_s)
        self._retry_max_delay_s = float(retry_max_delay_s)
        self._stop_event = stop_event
        self._owns_client = client is None
        self._client = client or httpx.Client(
            timeout=timeout_s,
            transport=transport,
            trust_env=not _is_loopback_url(self._api_base),
        )

    @property
    def model(self) -> str:
        return self._model

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def __enter__(self) -> _BaseHttpProvider:
        return self

    def __exit__(self, *_args: object) -> None:
        self.close()

    def _build_request(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        system_prompt: str,
        tools: Sequence[ToolDefinition],
    ) -> tuple[str, dict[str, str], dict[str, Any]]:
        raise NotImplementedError

    def _parse_response(self, data: Mapping[str, Any]) -> ProviderResponse:
        raise NotImplementedError

    def _compute_backoff_delay(self, attempt: int) -> float:
        exp_delay = min(self._retry_max_delay_s, self._retry_base_delay_s * (2.0**attempt))
        if exp_delay <= 0.0:
            return 0.0
        return exp_delay * (0.5 + 0.5 * random.random())

    def _wait_retry_delay(self, delay_s: float) -> bool:
        """Sleep `delay_s` cooperatively; return False if cancelled via `stop_event`."""
        if self._stop_event is not None:
            if self._stop_event.is_set():
                return False
            if delay_s > 0.0:
                return not self._stop_event.wait(delay_s)
            return not self._stop_event.is_set()
        if delay_s > 0.0:
            time.sleep(delay_s)
        return True

    def complete_with_trace(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        system_prompt: str = "",
        tools: Sequence[ToolDefinition] = (),
    ) -> tuple[ProviderResponse, dict[str, Any], dict[str, Any]]:
        url, headers, payload = self._build_request(
            messages, system_prompt=system_prompt, tools=tools
        )
        req_headers = {"Content-Type": "application/json", **headers, **self._extra_headers}

        resp: httpx.Response | None = None
        for attempt in range(self._max_retries + 1):
            if self._stop_event is not None and self._stop_event.is_set():
                raise ProviderError(f"{self.provider_name} request cancelled")
            try:
                resp = self._client.post(url, headers=req_headers, json=payload)
            except (httpx.TransportError, httpx.TimeoutException) as exc:
                if attempt < self._max_retries:
                    delay_s = self._compute_backoff_delay(attempt)
                    if not self._wait_retry_delay(delay_s):
                        raise ProviderError(
                            f"{self.provider_name} request cancelled while retrying"
                        ) from exc
                    continue
                raise ProviderError(
                    f"{self.provider_name} request to {url} failed: {type(exc).__name__}"
                ) from exc
            except httpx.HTTPError as exc:
                raise ProviderError(
                    f"{self.provider_name} request to {url} failed: {type(exc).__name__}"
                ) from exc

            if resp.status_code in _RETRYABLE_STATUS_CODES and attempt < self._max_retries:
                retry_after = _parse_retry_after_seconds(resp.headers.get("retry-after"))
                delay_s = (
                    min(self._retry_max_delay_s, retry_after)
                    if retry_after is not None
                    else self._compute_backoff_delay(attempt)
                )
                if not self._wait_retry_delay(delay_s):
                    raise ProviderError(f"{self.provider_name} request cancelled while retrying")
                continue
            break

        assert resp is not None
        if resp.status_code >= 400:
            snippet = resp.text[:400].strip()
            raise ProviderError(
                f"{self.provider_name} returned HTTP {resp.status_code}: {snippet}"
            )

        try:
            parsed = resp.json()
        except ValueError as exc:
            raise ProviderError(f"{self.provider_name} returned invalid JSON response") from exc
        if not isinstance(parsed, dict):
            raise ProviderError(f"{self.provider_name} response JSON must be an object")

        normalized = self._parse_response(parsed)
        return normalized, payload, parsed

    def complete(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        system_prompt: str = "",
        tools: Sequence[ToolDefinition] = (),
    ) -> ProviderResponse:
        response, _req, _raw = self.complete_with_trace(
            messages, system_prompt=system_prompt, tools=tools
        )
        return response


class OpenAIResponsesProvider(_BaseHttpProvider):
    """Thin Zone 1 HTTP client for the OpenAI Responses API (`/v1/responses`)."""

    provider_name = "openai"

    def __init__(
        self,
        *,
        model: str = "gpt-5-mini",
        api_base: str | None = None,
        api_key: str | None = None,
        extra_headers: Mapping[str, str] | None = None,
        timeout_s: float = 300.0,
        client: httpx.Client | None = None,
        transport: httpx.BaseTransport | None = None,
        pricing_per_1m: tuple[float, float, float] | None = None,
        max_retries: int = 3,
        retry_base_delay_s: float = 0.5,
        retry_max_delay_s: float = 60.0,
        stop_event: threading.Event | None = None,
    ) -> None:
        super().__init__(
            model=model,
            api_base=api_base or "https://api.openai.com/v1",
            api_key=api_key,
            extra_headers=extra_headers,
            timeout_s=timeout_s,
            client=client,
            transport=transport,
            pricing_per_1m=pricing_per_1m,
            max_retries=max_retries,
            retry_base_delay_s=retry_base_delay_s,
            retry_max_delay_s=retry_max_delay_s,
            stop_event=stop_event,
        )

    def _endpoint(self) -> str:
        if self._api_base.endswith("/responses"):
            return self._api_base
        return f"{self._api_base}/responses"

    def _build_request(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        system_prompt: str,
        tools: Sequence[ToolDefinition],
    ) -> tuple[str, dict[str, str], dict[str, Any]]:
        input_items: list[dict[str, Any]] = []
        pending_tool_images: list[dict[str, Any]] = []

        def _flush_tool_images() -> None:
            if pending_tool_images:
                input_items.append({"role": "user", "content": list(pending_tool_images)})
                pending_tool_images.clear()

        for msg in messages:
            role = str(msg.get("role", "user"))
            blocks = _iter_content_blocks(msg.get("content"))
            if role != "tool":
                _flush_tool_images()
            if role == "user":
                parts: list[dict[str, Any]] = []
                for block in blocks:
                    if block["type"] == "text":
                        parts.append({"type": "input_text", "text": block["text"]})
                    elif block["type"] == "image":
                        data_url = f"data:{block['media_type']};base64,{block['data']}"
                        parts.append({"type": "input_image", "image_url": data_url})
                input_items.append({"role": "user", "content": parts})
            elif role == "assistant":
                text_parts = [
                    {"type": "output_text", "text": block["text"]}
                    for block in blocks
                    if block["type"] == "text" and block["text"]
                ]
                if text_parts:
                    input_items.append({"role": "assistant", "content": text_parts})
                for tc in _extract_tool_calls_from_message(msg):
                    input_items.append(
                        {
                            "type": "function_call",
                            "call_id": tc.id,
                            "name": tc.name,
                            "arguments": json.dumps(tc.arguments),
                        }
                    )
            elif role == "tool":
                call_id = str(msg.get("tool_call_id") or "")
                output_text = _extract_text_from_content(msg.get("content"))
                input_items.append(
                    {
                        "type": "function_call_output",
                        "call_id": call_id,
                        "output": output_text,
                    }
                )
                for b in blocks:
                    if b["type"] == "image":
                        pending_tool_images.append(
                            {
                                "type": "input_image",
                                "image_url": f"data:{b['media_type']};base64,{b['data']}",
                            }
                        )

        _flush_tool_images()

        payload: dict[str, Any] = {
            "model": self._model,
            "input": input_items,
        }
        if system_prompt:
            payload["instructions"] = system_prompt
        if tools:
            payload["tools"] = [
                {
                    "type": "function",
                    "name": t.name,
                    "description": t.description,
                    "parameters": t.parameters,
                }
                for t in tools
            ]

        headers: dict[str, str] = {}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        return self._endpoint(), headers, payload

    def _parse_response(self, data: Mapping[str, Any]) -> ProviderResponse:
        assistant_blocks: list[dict[str, Any]] = []
        tool_calls: list[ToolCall] = []

        raw_output = data.get("output")
        if isinstance(raw_output, Sequence):
            for idx, item in enumerate(raw_output):
                if not isinstance(item, Mapping):
                    continue
                itype = item.get("type")
                if itype == "message":
                    content = item.get("content")
                    if isinstance(content, Sequence) and not isinstance(content, str):
                        for part in content:
                            if not isinstance(part, Mapping):
                                continue
                            if part.get("type") in {"output_text", "text"} and isinstance(
                                part.get("text"), str
                            ):
                                assistant_blocks.append({"type": "text", "text": part["text"]})
                elif itype == "function_call":
                    name = str(item.get("name") or "")
                    call_id = str(item.get("call_id") or item.get("id") or f"call_{idx}")
                    args = _parse_tool_arguments(item.get("arguments", {}))
                    if name:
                        tool_calls.append(ToolCall(id=call_id, name=name, arguments=args))

        if (
            not assistant_blocks
            and isinstance(data.get("output_text"), str)
            and data["output_text"]
        ):
            assistant_blocks.append({"type": "text", "text": data["output_text"]})

        raw_usage = _mapping_field(data, "usage")
        in_details = _mapping_field(raw_usage, "input_tokens_details")
        usage = UsageTokens(
            input_tokens=int(raw_usage.get("input_tokens", 0) or 0),
            cached_input_tokens=int(in_details.get("cached_tokens", 0) or 0),
            output_tokens=int(raw_usage.get("output_tokens", 0) or 0),
        )
        cost = _compute_cost_usd(usage, data, self._pricing_per_1m)
        return ProviderResponse(assistant_blocks, tool_calls, usage, cost)


class OpenAIChatCompletionsProvider(_BaseHttpProvider):
    """Thin Zone 1 HTTP client for OpenAI Chat Completions (`/v1/chat/completions`)."""

    provider_name = "openai_completions"

    def __init__(
        self,
        *,
        model: str = "gpt-4o",
        api_base: str | None = None,
        api_key: str | None = None,
        extra_headers: Mapping[str, str] | None = None,
        timeout_s: float = 300.0,
        client: httpx.Client | None = None,
        transport: httpx.BaseTransport | None = None,
        pricing_per_1m: tuple[float, float, float] | None = None,
        max_retries: int = 3,
        retry_base_delay_s: float = 0.5,
        retry_max_delay_s: float = 60.0,
        stop_event: threading.Event | None = None,
    ) -> None:
        super().__init__(
            model=model,
            api_base=api_base or "https://api.openai.com/v1",
            api_key=api_key,
            extra_headers=extra_headers,
            timeout_s=timeout_s,
            client=client,
            transport=transport,
            pricing_per_1m=pricing_per_1m,
            max_retries=max_retries,
            retry_base_delay_s=retry_base_delay_s,
            retry_max_delay_s=retry_max_delay_s,
            stop_event=stop_event,
        )

    def _endpoint(self) -> str:
        if self._api_base.endswith("/chat/completions"):
            return self._api_base
        return f"{self._api_base}/chat/completions"

    def _build_request(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        system_prompt: str,
        tools: Sequence[ToolDefinition],
    ) -> tuple[str, dict[str, str], dict[str, Any]]:
        chat_messages: list[dict[str, Any]] = []
        if system_prompt:
            chat_messages.append({"role": "system", "content": system_prompt})

        pending_tool_images: list[dict[str, Any]] = []

        def _flush_tool_images() -> None:
            if pending_tool_images:
                chat_messages.append({"role": "user", "content": list(pending_tool_images)})
                pending_tool_images.clear()

        for msg in messages:
            role = str(msg.get("role", "user"))
            blocks = _iter_content_blocks(msg.get("content"))
            if role != "tool":
                _flush_tool_images()
            if role == "user":
                if len(blocks) == 1 and blocks[0]["type"] == "text":
                    chat_messages.append({"role": "user", "content": blocks[0]["text"]})
                else:
                    parts: list[dict[str, Any]] = []
                    for block in blocks:
                        if block["type"] == "text":
                            parts.append({"type": "text", "text": block["text"]})
                        elif block["type"] == "image":
                            data_url = f"data:{block['media_type']};base64,{block['data']}"
                            parts.append({"type": "image_url", "image_url": {"url": data_url}})
                    chat_messages.append({"role": "user", "content": parts})
            elif role == "assistant":
                text_val = _extract_text_from_content(msg.get("content"))
                calls = _extract_tool_calls_from_message(msg)
                entry: dict[str, Any] = {
                    "role": "assistant",
                    "content": text_val if text_val else None,
                }
                if calls:
                    entry["tool_calls"] = [
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {
                                "name": tc.name,
                                "arguments": json.dumps(tc.arguments),
                            },
                        }
                        for tc in calls
                    ]
                chat_messages.append(entry)
            elif role == "tool":
                chat_messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": str(msg.get("tool_call_id") or ""),
                        "content": _extract_text_from_content(msg.get("content")),
                    }
                )
                for b in blocks:
                    if b["type"] == "image":
                        pending_tool_images.append(
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": f"data:{b['media_type']};base64,{b['data']}"
                                },
                            }
                        )

        _flush_tool_images()

        payload: dict[str, Any] = {
            "model": self._model,
            "messages": chat_messages,
        }
        if tools:
            payload["tools"] = [
                {
                    "type": "function",
                    "function": {
                        "name": t.name,
                        "description": t.description,
                        "parameters": t.parameters,
                    },
                }
                for t in tools
            ]

        headers: dict[str, str] = {}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        return self._endpoint(), headers, payload

    def _parse_response(self, data: Mapping[str, Any]) -> ProviderResponse:
        choices = data.get("choices")
        first_choice = choices[0] if isinstance(choices, Sequence) and choices else {}
        message = first_choice.get("message") if isinstance(first_choice, Mapping) else {}
        if not isinstance(message, Mapping):
            message = {}

        assistant_blocks: list[dict[str, Any]] = []
        raw_content = message.get("content")
        if isinstance(raw_content, str) and raw_content:
            assistant_blocks.append({"type": "text", "text": raw_content})
        elif isinstance(raw_content, Sequence):
            for block in _iter_content_blocks(raw_content):
                if block["type"] == "text":
                    assistant_blocks.append(block)

        tool_calls = _extract_tool_calls_from_message(message)
        raw_usage = _mapping_field(data, "usage")
        prompt_details = _mapping_field(raw_usage, "prompt_tokens_details")
        in_tokens = int(raw_usage.get("prompt_tokens", raw_usage.get("input_tokens", 0)) or 0)
        cached_tokens = int(prompt_details.get("cached_tokens", 0) or 0)
        out_tokens = int(raw_usage.get("completion_tokens", raw_usage.get("output_tokens", 0)) or 0)
        usage = UsageTokens(
            input_tokens=in_tokens,
            cached_input_tokens=cached_tokens,
            output_tokens=out_tokens,
        )
        cost = _compute_cost_usd(usage, data, self._pricing_per_1m)
        return ProviderResponse(assistant_blocks, tool_calls, usage, cost)


class AnthropicMessagesProvider(_BaseHttpProvider):
    """Thin Zone 1 HTTP client for the Anthropic Messages API (`/v1/messages`)."""

    provider_name = "anthropic"

    def __init__(
        self,
        *,
        model: str = "claude-sonnet-4",
        api_base: str | None = None,
        api_key: str | None = None,
        max_tokens: int = 8192,
        anthropic_version: str = "2023-06-01",
        extra_headers: Mapping[str, str] | None = None,
        timeout_s: float = 300.0,
        client: httpx.Client | None = None,
        transport: httpx.BaseTransport | None = None,
        pricing_per_1m: tuple[float, float, float] | None = None,
        max_retries: int = 3,
        retry_base_delay_s: float = 0.5,
        retry_max_delay_s: float = 60.0,
        stop_event: threading.Event | None = None,
    ) -> None:
        self._max_tokens = max_tokens
        self._anthropic_version = anthropic_version
        super().__init__(
            model=model,
            api_base=api_base or "https://api.anthropic.com",
            api_key=api_key,
            extra_headers=extra_headers,
            timeout_s=timeout_s,
            client=client,
            transport=transport,
            pricing_per_1m=pricing_per_1m,
            max_retries=max_retries,
            retry_base_delay_s=retry_base_delay_s,
            retry_max_delay_s=retry_max_delay_s,
            stop_event=stop_event,
        )

    def _endpoint(self) -> str:
        if self._api_base.endswith("/messages"):
            return self._api_base
        if self._api_base.endswith("/v1"):
            return f"{self._api_base}/messages"
        return f"{self._api_base}/v1/messages"

    @staticmethod
    def _to_anthropic_blocks(blocks: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for block in blocks:
            if block["type"] == "text":
                if block["text"]:
                    out.append({"type": "text", "text": block["text"]})
            elif block["type"] == "image":
                out.append(
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": block["media_type"],
                            "data": block["data"],
                        },
                    }
                )
        return out

    def _build_request(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        system_prompt: str,
        tools: Sequence[ToolDefinition],
    ) -> tuple[str, dict[str, str], dict[str, Any]]:
        anth_messages: list[dict[str, Any]] = []
        for msg in messages:
            role = str(msg.get("role", "user"))
            blocks = _iter_content_blocks(msg.get("content"))
            if role == "user":
                anth_blocks = self._to_anthropic_blocks(blocks)
                if anth_messages and anth_messages[-1]["role"] == "user":
                    anth_messages[-1]["content"].extend(anth_blocks)
                else:
                    anth_messages.append({"role": "user", "content": anth_blocks})
            elif role == "assistant":
                anth_blocks = self._to_anthropic_blocks(blocks)
                for tc in _extract_tool_calls_from_message(msg):
                    anth_blocks.append(
                        {
                            "type": "tool_use",
                            "id": tc.id,
                            "name": tc.name,
                            "input": tc.arguments,
                        }
                    )
                if anth_messages and anth_messages[-1]["role"] == "assistant":
                    anth_messages[-1]["content"].extend(anth_blocks)
                else:
                    anth_messages.append({"role": "assistant", "content": anth_blocks})
            elif role == "tool":
                tool_content = self._to_anthropic_blocks(blocks)
                result_block: dict[str, Any] = {
                    "type": "tool_result",
                    "tool_use_id": str(msg.get("tool_call_id") or ""),
                    "content": tool_content if tool_content else "",
                }
                if anth_messages and anth_messages[-1]["role"] == "user":
                    anth_messages[-1]["content"].append(result_block)
                else:
                    anth_messages.append({"role": "user", "content": [result_block]})

        for entry in anth_messages:
            if not entry["content"]:
                entry["content"] = [{"type": "text", "text": "(empty)"}]

        payload: dict[str, Any] = {
            "model": self._model,
            "max_tokens": self._max_tokens,
            "messages": anth_messages,
        }
        if system_prompt:
            payload["system"] = system_prompt
        if tools:
            payload["tools"] = [
                {
                    "name": t.name,
                    "description": t.description,
                    "input_schema": t.parameters,
                }
                for t in tools
            ]

        headers = {"anthropic-version": self._anthropic_version}
        if self._api_key:
            headers["x-api-key"] = self._api_key
        return self._endpoint(), headers, payload

    def _parse_response(self, data: Mapping[str, Any]) -> ProviderResponse:
        assistant_blocks: list[dict[str, Any]] = []
        tool_calls: list[ToolCall] = []

        raw_content = data.get("content")
        if isinstance(raw_content, Sequence) and not isinstance(raw_content, str):
            for idx, block in enumerate(raw_content):
                if not isinstance(block, Mapping):
                    continue
                btype = block.get("type")
                if btype == "text" and isinstance(block.get("text"), str):
                    assistant_blocks.append({"type": "text", "text": block["text"]})
                elif btype == "tool_use":
                    name = str(block.get("name") or "")
                    call_id = str(block.get("id") or f"toolu_{idx}")
                    args = _parse_tool_arguments(block.get("input", {}))
                    if name:
                        tool_calls.append(ToolCall(id=call_id, name=name, arguments=args))

        raw_usage = _mapping_field(data, "usage")
        cache_read = int(raw_usage.get("cache_read_input_tokens", 0) or 0)
        cache_create = int(raw_usage.get("cache_creation_input_tokens", 0) or 0)
        base_in = int(raw_usage.get("input_tokens", 0) or 0)
        usage = UsageTokens(
            input_tokens=base_in + cache_read + cache_create,
            cached_input_tokens=cache_read,
            output_tokens=int(raw_usage.get("output_tokens", 0) or 0),
        )
        cost = _compute_cost_usd(usage, data, self._pricing_per_1m)
        return ProviderResponse(assistant_blocks, tool_calls, usage, cost)


class GeminiProvider(_BaseHttpProvider):
    """Thin Zone 1 HTTP client for Gemini AI Studio REST and Vertex AI `generateContent`."""

    provider_name = "gemini"

    def __init__(
        self,
        *,
        model: str = "gemini-2.5-pro",
        api_base: str | None = None,
        api_key: str | None = None,
        use_vertex: bool | None = None,
        extra_headers: Mapping[str, str] | None = None,
        timeout_s: float = 300.0,
        client: httpx.Client | None = None,
        transport: httpx.BaseTransport | None = None,
        pricing_per_1m: tuple[float, float, float] | None = None,
        max_retries: int = 3,
        retry_base_delay_s: float = 0.5,
        retry_max_delay_s: float = 60.0,
        stop_event: threading.Event | None = None,
    ) -> None:
        effective_base = api_base or "https://generativelanguage.googleapis.com/v1beta"
        if use_vertex is None:
            self._use_vertex = "aiplatform.googleapis.com" in effective_base
        else:
            self._use_vertex = use_vertex
        super().__init__(
            model=model,
            api_base=effective_base,
            api_key=api_key,
            extra_headers=extra_headers,
            timeout_s=timeout_s,
            client=client,
            transport=transport,
            pricing_per_1m=pricing_per_1m,
            max_retries=max_retries,
            retry_base_delay_s=retry_base_delay_s,
            retry_max_delay_s=retry_max_delay_s,
            stop_event=stop_event,
        )

    def _endpoint(self) -> str:
        if self._api_base.endswith(":generateContent"):
            return self._api_base
        return f"{self._api_base}/models/{self._model}:generateContent"

    def _build_request(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        system_prompt: str,
        tools: Sequence[ToolDefinition],
    ) -> tuple[str, dict[str, str], dict[str, Any]]:
        call_names: dict[str, str] = {}
        contents: list[dict[str, Any]] = []

        def _append_content(role_name: str, parts: list[dict[str, Any]]) -> None:
            if not parts:
                return
            if contents and contents[-1]["role"] == role_name:
                contents[-1]["parts"].extend(parts)
            else:
                contents.append({"role": role_name, "parts": list(parts)})

        for msg in messages:
            role = str(msg.get("role", "user"))
            blocks = _iter_content_blocks(msg.get("content"))
            if role == "user":
                parts: list[dict[str, Any]] = []
                for block in blocks:
                    if block["type"] == "text" and block["text"]:
                        parts.append({"text": block["text"]})
                    elif block["type"] == "image":
                        parts.append(
                            {
                                "inlineData": {
                                    "mimeType": block["media_type"],
                                    "data": block["data"],
                                }
                            }
                        )
                _append_content("user", parts)
            elif role == "assistant":
                parts = [{"text": b["text"]} for b in blocks if b["type"] == "text" and b["text"]]
                for tc in _extract_tool_calls_from_message(msg):
                    call_names[tc.id] = tc.name
                    parts.append({"functionCall": {"name": tc.name, "args": tc.arguments}})
                _append_content("model", parts)
            elif role == "tool":
                call_id = str(msg.get("tool_call_id") or "")
                tool_name = str(msg.get("name") or call_names.get(call_id) or "bash")
                parts = [
                    {
                        "functionResponse": {
                            "name": tool_name,
                            "response": {"output": _extract_text_from_content(msg.get("content"))},
                        }
                    }
                ]
                for block in blocks:
                    if block["type"] == "image":
                        parts.append(
                            {
                                "inlineData": {
                                    "mimeType": block["media_type"],
                                    "data": block["data"],
                                }
                            }
                        )
                _append_content("user", parts)

        if not contents:
            contents.append({"role": "user", "parts": [{"text": "(empty)"}]})

        payload: dict[str, Any] = {"contents": contents}
        if system_prompt:
            payload["systemInstruction"] = {"parts": [{"text": system_prompt}]}
        if tools:
            payload["tools"] = [
                {
                    "functionDeclarations": [
                        {
                            "name": t.name,
                            "description": t.description,
                            "parameters": t.parameters,
                        }
                        for t in tools
                    ]
                }
            ]

        headers: dict[str, str] = {}
        if self._api_key:
            if self._use_vertex:
                headers["Authorization"] = f"Bearer {self._api_key}"
            else:
                headers["x-goog-api-key"] = self._api_key
        return self._endpoint(), headers, payload

    def _parse_response(self, data: Mapping[str, Any]) -> ProviderResponse:
        candidates = data.get("candidates")
        first = candidates[0] if isinstance(candidates, Sequence) and candidates else {}
        content = first.get("content") if isinstance(first, Mapping) else {}
        parts = content.get("parts") if isinstance(content, Mapping) else []
        if not isinstance(parts, Sequence):
            parts = []

        assistant_blocks: list[dict[str, Any]] = []
        tool_calls: list[ToolCall] = []
        for part in parts:
            if not isinstance(part, Mapping):
                continue
            if part.get("thought"):
                continue
            if isinstance(part.get("text"), str):
                assistant_blocks.append({"type": "text", "text": part["text"]})
            elif isinstance(part.get("functionCall"), Mapping):
                fc = part["functionCall"]
                name = str(fc.get("name") or "")
                call_id = str(fc.get("id") or f"gemini_call_{uuid.uuid4().hex[:12]}")
                args = _parse_tool_arguments(fc.get("args", {}))
                if name:
                    tool_calls.append(ToolCall(id=call_id, name=name, arguments=args))

        raw_usage = _mapping_field(data, "usageMetadata")
        candidates_tokens = int(raw_usage.get("candidatesTokenCount", 0) or 0)
        thoughts_tokens = int(raw_usage.get("thoughtsTokenCount", 0) or 0)
        usage = UsageTokens(
            input_tokens=int(raw_usage.get("promptTokenCount", 0) or 0),
            cached_input_tokens=int(raw_usage.get("cachedContentTokenCount", 0) or 0),
            output_tokens=candidates_tokens + thoughts_tokens,
        )
        cost = _compute_cost_usd(usage, data, self._pricing_per_1m)
        return ProviderResponse(assistant_blocks, tool_calls, usage, cost)


def create_provider(
    provider: str,
    *,
    model: str | None = None,
    api_base: str | None = None,
    api_key: str | None = None,
    extra_headers: Mapping[str, str] | None = None,
    timeout_s: float = 300.0,
    client: httpx.Client | None = None,
    transport: httpx.BaseTransport | None = None,
    pricing_per_1m: tuple[float, float, float] | None = None,
    max_retries: int = 3,
    retry_base_delay_s: float = 0.5,
    retry_max_delay_s: float = 60.0,
    stop_event: threading.Event | None = None,
) -> _BaseHttpProvider:
    """Instantiate a Zone 1 LLM HTTP provider client by name."""
    norm = provider.strip().lower()
    if norm in {"openai", "openai_responses", "responses"}:
        return OpenAIResponsesProvider(
            model=model or "gpt-5-mini",
            api_base=api_base,
            api_key=api_key,
            extra_headers=extra_headers,
            timeout_s=timeout_s,
            client=client,
            transport=transport,
            pricing_per_1m=pricing_per_1m,
            max_retries=max_retries,
            retry_base_delay_s=retry_base_delay_s,
            retry_max_delay_s=retry_max_delay_s,
            stop_event=stop_event,
        )
    if norm in {"openai_chat", "openai_completions", "chat_completions"}:
        return OpenAIChatCompletionsProvider(
            model=model or "gpt-4o",
            api_base=api_base,
            api_key=api_key,
            extra_headers=extra_headers,
            timeout_s=timeout_s,
            client=client,
            transport=transport,
            pricing_per_1m=pricing_per_1m,
            max_retries=max_retries,
            retry_base_delay_s=retry_base_delay_s,
            retry_max_delay_s=retry_max_delay_s,
            stop_event=stop_event,
        )
    if norm == "anthropic":
        return AnthropicMessagesProvider(
            model=model or "claude-sonnet-4",
            api_base=api_base,
            api_key=api_key,
            extra_headers=extra_headers,
            timeout_s=timeout_s,
            client=client,
            transport=transport,
            pricing_per_1m=pricing_per_1m,
            max_retries=max_retries,
            retry_base_delay_s=retry_base_delay_s,
            retry_max_delay_s=retry_max_delay_s,
            stop_event=stop_event,
        )
    if norm in {"gemini", "vertex"}:
        return GeminiProvider(
            model=model or "gemini-2.5-pro",
            api_base=api_base,
            api_key=api_key,
            use_vertex=(True if norm == "vertex" else None),
            extra_headers=extra_headers,
            timeout_s=timeout_s,
            client=client,
            transport=transport,
            pricing_per_1m=pricing_per_1m,
            max_retries=max_retries,
            retry_base_delay_s=retry_base_delay_s,
            retry_max_delay_s=retry_max_delay_s,
            stop_event=stop_event,
        )
    raise ValueError(
        f"Unsupported LLM provider {provider!r}; expected one of "
        "'openai', 'openai_completions', 'anthropic', 'gemini', 'vertex'"
    )


__all__ = [
    "AnthropicMessagesProvider",
    "GeminiProvider",
    "LLMProvider",
    "OpenAIChatCompletionsProvider",
    "OpenAIResponsesProvider",
    "ProviderError",
    "ProviderResponse",
    "ToolCall",
    "ToolDefinition",
    "UsageTokens",
    "create_provider",
]
