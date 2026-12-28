"""Built-in FreeHand direct-API agent runtime with Zone 1/Zone 2 split & self-editable context."""

from __future__ import annotations

import base64
import binascii
import contextlib
import copy
import errno
import hashlib
import json
import os
import shutil
import stat
import subprocess
import threading
import time
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from weave.agents.base import (
    AgentCapabilities,
    AgentContext,
    EventCallback,
    MeterSnapshot,
    SessionResult,
    _prompt_contains_block,
    build_zone2_sandbox_spec,
    emit_turn_event,
)
from weave.agents.prompt import build_runtime_prompt, format_meter_line
from weave.agents.providers import (
    LLMProvider,
    ProviderError,
    ToolCall,
    ToolDefinition,
    create_provider,
)
from weave.paths import atomic_write_text
from weave.sandbox.base import _terminate_process_group
from weave.types import IsolationTier, canonical_json

_MIN_BASH_TIMEOUT_S = 1
_MAX_BASH_TIMEOUT_S = 86_400
_MAX_TRANSCRIPT_BYTES = 32 * 1024 * 1024
_VALID_ROLES: frozenset[str] = frozenset({"user", "assistant", "tool"})
_VALID_IMAGE_MIMES: frozenset[str] = frozenset(
    {"image/png", "image/jpeg", "image/gif", "image/webp"}
)

BASH_TOOL = ToolDefinition(
    name="bash",
    description=(
        "Execute a shell command inside the isolated Zone 2 workspace sandbox (`/workspace`)."
    ),
    parameters={
        "type": "object",
        "properties": {
            "command": {
                "type": "string",
                "description": "Shell command executed with `bash -c` in `/workspace`.",
            },
            "timeout_s": {
                "type": "integer",
                "description": "Command timeout in seconds (clamped to 1..86400; default 120).",
                "default": 120,
            },
        },
        "required": ["command"],
    },
)


class TranscriptValidationError(ValueError):
    """Raised when an edited `/workspace/.weave_agent/transcript.json` fails validation."""


def _reject_nonfinite_json(token: str) -> Any:
    raise TranscriptValidationError(f"Non-finite JSON constant disallowed: {token!r}")


def _validate_base64_image(media_type: Any, data: Any) -> dict[str, Any]:
    if not isinstance(media_type, str) or media_type.lower() not in _VALID_IMAGE_MIMES:
        raise TranscriptValidationError(f"Unsupported image media_type: {media_type!r}")
    if not isinstance(data, str) or not data.strip():
        raise TranscriptValidationError("Image block requires non-empty base64 data")
    try:
        decoded = base64.b64decode(data, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise TranscriptValidationError("Image block contains invalid base64 payload") from exc
    if not decoded:
        raise TranscriptValidationError("Image block decoded to zero bytes")
    return {"type": "image", "media_type": media_type.lower(), "data": data}


def _validate_content_block(block: Any) -> dict[str, Any]:
    if not isinstance(block, Mapping):
        raise TranscriptValidationError("Content block entries must be JSON objects")
    btype = block.get("type")
    if btype in {"text", "input_text", "output_text"}:
        text = block.get("text")
        if not isinstance(text, str):
            raise TranscriptValidationError(f"Text block missing string 'text': {block!r}")
        return {"type": "text", "text": text}
    if btype == "image":
        src = block.get("source")
        if isinstance(src, Mapping):
            if src.get("type") != "base64":
                raise TranscriptValidationError("Image source must have type='base64'")
            return _validate_base64_image(src.get("media_type"), src.get("data"))
        return _validate_base64_image(block.get("media_type"), block.get("data"))
    if btype == "image_url":
        img_obj = block.get("image_url")
        url_val = img_obj.get("url") if isinstance(img_obj, Mapping) else img_obj
        if (
            not isinstance(url_val, str)
            or not url_val.startswith("data:")
            or ";base64," not in url_val
        ):
            raise TranscriptValidationError(
                "image_url blocks in transcript.json must be base64 data: URLs"
            )
        header, b64_data = url_val.split(";base64,", 1)
        return _validate_base64_image(header[5:], b64_data)
    if btype == "tool_use":
        call_id = block.get("id")
        name = block.get("name")
        inp = block.get("input", {})
        if not isinstance(call_id, str) or not call_id:
            raise TranscriptValidationError("tool_use block requires non-empty 'id'")
        if not isinstance(name, str) or not name:
            raise TranscriptValidationError("tool_use block requires non-empty 'name'")
        if not isinstance(inp, Mapping):
            raise TranscriptValidationError("tool_use block requires object 'input'")
        return {"type": "tool_use", "id": call_id, "name": name, "input": dict(inp)}
    if btype == "tool_result":
        tool_use_id = block.get("tool_use_id")
        if not isinstance(tool_use_id, str) or not tool_use_id:
            raise TranscriptValidationError("tool_result block requires non-empty 'tool_use_id'")
        inner = block.get("content", "")
        validated_inner = _validate_message_content(inner)
        return {"type": "tool_result", "tool_use_id": tool_use_id, "content": validated_inner}
    raise TranscriptValidationError(f"Unsupported transcript content block type: {btype!r}")


def _validate_message_content(content: Any) -> str | list[dict[str, Any]]:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return [_validate_content_block(item) for item in content]
    raise TranscriptValidationError(
        f"Message 'content' must be a string or block list, got {type(content).__name__}"
    )


def _validate_tool_calls(raw_calls: Any) -> list[dict[str, Any]]:
    if not isinstance(raw_calls, list):
        raise TranscriptValidationError("'tool_calls' must be a list")
    validated: list[dict[str, Any]] = []
    for item in raw_calls:
        if not isinstance(item, Mapping):
            raise TranscriptValidationError("Each tool_call entry must be an object")
        call_id = item.get("id")
        if not isinstance(call_id, str) or not call_id:
            raise TranscriptValidationError("tool_call missing non-empty 'id'")
        fn = item.get("function")
        if isinstance(fn, Mapping):
            name = fn.get("name")
            raw_args = fn.get("arguments", {})
        else:
            name = item.get("name")
            raw_args = item.get("arguments", {})
        if not isinstance(name, str) or not name:
            raise TranscriptValidationError("tool_call missing non-empty 'name'")
        if isinstance(raw_args, str):
            try:
                parsed_args = json.loads(raw_args, parse_constant=_reject_nonfinite_json)
            except json.JSONDecodeError as exc:
                raise TranscriptValidationError("tool_call arguments JSON is invalid") from exc
            if not isinstance(parsed_args, Mapping):
                raise TranscriptValidationError("tool_call arguments JSON must be an object")
            args = dict(parsed_args)
        elif isinstance(raw_args, Mapping):
            args = dict(raw_args)
        else:
            raise TranscriptValidationError(
                "tool_call 'arguments' must be an object or JSON string"
            )
        validated.append({"id": call_id, "name": name, "arguments": args})
    return validated


def validate_transcript(raw: Any) -> list[dict[str, Any]]:
    """Validate and normalize an edited transcript message array."""
    if not isinstance(raw, list) or not raw:
        raise TranscriptValidationError("Transcript must be a non-empty JSON array of messages")

    normalized: list[dict[str, Any]] = []
    for idx, entry in enumerate(raw):
        if not isinstance(entry, Mapping):
            raise TranscriptValidationError(f"Transcript entry {idx} must be a JSON object")
        role = entry.get("role")
        if not isinstance(role, str) or role not in _VALID_ROLES:
            raise TranscriptValidationError(f"Transcript entry {idx} has invalid role {role!r}")

        has_content = "content" in entry and entry["content"] is not None
        has_tool_calls = "tool_calls" in entry and entry["tool_calls"] is not None

        msg: dict[str, Any] = {"role": role}
        if role == "tool":
            call_id = entry.get("tool_call_id")
            if not isinstance(call_id, str) or not call_id:
                raise TranscriptValidationError(
                    f"Tool message at index {idx} missing non-empty 'tool_call_id'"
                )
            msg["tool_call_id"] = call_id
            if isinstance(entry.get("name"), str) and entry["name"]:
                msg["name"] = entry["name"]
            msg["content"] = _validate_message_content(entry.get("content", ""))
        elif role == "assistant":
            if not has_content and not has_tool_calls:
                raise TranscriptValidationError(
                    f"Assistant message at index {idx} requires 'content' or 'tool_calls'"
                )
            if has_content:
                msg["content"] = _validate_message_content(entry["content"])
            if has_tool_calls:
                calls = _validate_tool_calls(entry["tool_calls"])
                if not calls and not has_content:
                    raise TranscriptValidationError(
                        f"Assistant message at index {idx} has empty 'tool_calls' and no 'content'"
                    )
                if calls:
                    msg["tool_calls"] = calls
        else:  # user
            if not has_content:
                raise TranscriptValidationError(f"User message at index {idx} requires 'content'")
            msg["content"] = _validate_message_content(entry["content"])

        normalized.append(msg)
    return normalized


def _parse_transcript_bytes(raw_bytes: bytes) -> list[dict[str, Any]]:
    try:
        text = raw_bytes.decode("utf-8")
        parsed = json.loads(text, parse_constant=_reject_nonfinite_json)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise TranscriptValidationError(f"Invalid transcript JSON: {exc}") from exc
    return validate_transcript(parsed)


def _serialize_transcript(messages: Sequence[Mapping[str, Any]]) -> str:
    return json.dumps(list(messages), indent=2, ensure_ascii=False, allow_nan=False) + "\n"


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _clamp_timeout(raw_timeout: Any, default_s: int) -> int:
    if raw_timeout is None or isinstance(raw_timeout, bool):
        return default_s
    try:
        parsed = int(raw_timeout)
    except (TypeError, ValueError):
        return default_s
    return max(_MIN_BASH_TIMEOUT_S, min(_MAX_BASH_TIMEOUT_S, parsed))


def _format_tool_output_text(
    *,
    returncode: int,
    timed_out: bool,
    timeout_s: int,
    stdout_text: str,
    stderr_text: str,
) -> str:
    parts = [f"exit_code: {returncode}"]
    if timed_out:
        parts.append(f"timed_out: true (limit {timeout_s}s)")
    if stdout_text:
        parts.append(f"stdout:\n{stdout_text.rstrip()}")
    if stderr_text:
        parts.append(f"stderr:\n{stderr_text.rstrip()}")
    return "\n".join(parts)


def _truncate_output_for_transcript(
    full_text: str,
    *,
    max_chars: int,
    container_log_path: str,
) -> str:
    if len(full_text) <= max_chars:
        return full_text
    notice = f"\n...[truncated; full output saved to {container_log_path}]...\n"
    budget = max(80, max_chars - len(notice))
    head_len = (budget * 2) // 3
    tail_len = budget - head_len
    tail = full_text[-tail_len:] if tail_len > 0 else ""
    return f"{full_text[:head_len]}{notice}{tail}"


def _append_note_to_messages(messages: list[dict[str, Any]], note: str) -> None:
    """Append a concise factual notice to the last user turn or as a new user message."""
    if messages and messages[-1].get("role") == "user":
        content = messages[-1].get("content")
        if isinstance(content, str):
            messages[-1]["content"] = f"{content}\n\n{note}" if content else note
            return
        if isinstance(content, list):
            content.append({"type": "text", "text": note})
            return
    messages.append({"role": "user", "content": note})


def _ensure_real_dir(path: Path) -> None:
    """Ensure `path` exists as a real directory, replacing symlinks or regular files."""
    if os.path.islink(path) or (path.exists() and not path.is_dir()):
        path.unlink()
    path.mkdir(parents=True, exist_ok=True)


def _remove_non_regular_transcript_node(path: Path) -> str | None:
    """Verify `path` is a regular file via `lstat`; remove non-regular nodes and return reason."""
    try:
        st = os.lstat(path)
    except FileNotFoundError:
        return "transcript.json missing"
    if stat.S_ISLNK(st.st_mode):
        path.unlink()
        return "symlink disallowed at transcript.json"
    if stat.S_ISDIR(st.st_mode):
        shutil.rmtree(path)
        return "directory disallowed at transcript.json"
    if not stat.S_ISREG(st.st_mode):
        path.unlink()
        return "non-regular file disallowed at transcript.json"
    return None


def _close_dangling_tool_calls(messages: list[dict[str, Any]], *, reason: str) -> bool:
    """Append synthetic tool outputs if `messages` ends with unanswered assistant `tool_calls`."""
    answered_ids: set[str] = set()
    trailing_asst: Mapping[str, Any] | None = None
    for msg in reversed(messages):
        role = msg.get("role")
        if role == "tool":
            call_id = msg.get("tool_call_id")
            if isinstance(call_id, str) and call_id:
                answered_ids.add(call_id)
            continue
        if role == "assistant":
            trailing_asst = msg
        break

    if trailing_asst is None:
        return False

    pending: list[tuple[str, str]] = []
    for tc in trailing_asst.get("tool_calls", ()):
        if isinstance(tc, Mapping):
            cid = tc.get("id")
            cname = tc.get("name")
            if isinstance(cid, str) and cid and cid not in answered_ids:
                pending.append((cid, str(cname or "bash")))
    content = trailing_asst.get("content")
    if isinstance(content, list):
        for block in content:
            if isinstance(block, Mapping) and block.get("type") == "tool_use":
                cid = block.get("id")
                cname = block.get("name")
                if isinstance(cid, str) and cid and cid not in answered_ids:
                    pending.append((cid, str(cname or "bash")))

    for cid, cname in pending:
        messages.append(
            {
                "role": "tool",
                "tool_call_id": cid,
                "name": cname,
                "content": reason,
            }
        )
    return bool(pending)


def _read_transcript_bounded(
    path: Path,
    *,
    max_bytes: int = _MAX_TRANSCRIPT_BYTES,
) -> tuple[bytes | None, str | None]:
    """Open `path` with `O_NOFOLLOW | O_NONBLOCK`, verify `fstat` regular & size cap, and read."""
    open_flags = os.O_RDONLY | os.O_NOFOLLOW | getattr(os, "O_NONBLOCK", 0)
    try:
        fd = os.open(path, open_flags)
    except FileNotFoundError:
        return None, "transcript.json missing"
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            with contextlib.suppress(OSError):
                path.unlink()
            return None, "symlink disallowed at transcript.json"
        if exc.errno == errno.EISDIR:
            with contextlib.suppress(OSError):
                shutil.rmtree(path)
            return None, "directory disallowed at transcript.json"
        if exc.errno in (errno.ENXIO, errno.EOPNOTSUPP):
            with contextlib.suppress(OSError):
                path.unlink()
            return None, "non-regular file disallowed at transcript.json"
        return None, f"unreadable transcript.json ({exc.strerror or type(exc).__name__})"

    try:
        st = os.fstat(fd)
        if stat.S_ISDIR(st.st_mode):
            os.close(fd)
            fd = -1
            shutil.rmtree(path)
            return None, "directory disallowed at transcript.json"
        if not stat.S_ISREG(st.st_mode):
            os.close(fd)
            fd = -1
            path.unlink(missing_ok=True)
            return None, "non-regular file disallowed at transcript.json"
        if st.st_size > max_bytes:
            return None, f"transcript.json exceeds size cap ({st.st_size} > {max_bytes} bytes)"

        chunks: list[bytes] = []
        total = 0
        limit = max_bytes + 1
        while total < limit:
            chunk = os.read(fd, min(65536, limit - total))
            if not chunk:
                break
            chunks.append(chunk)
            total += len(chunk)
        if total > max_bytes:
            return None, f"transcript.json exceeds size cap (> {max_bytes} bytes)"
        raw = b"".join(chunks) if len(chunks) > 1 else (chunks[0] if chunks else b"")
        return raw, None
    finally:
        if fd >= 0:
            os.close(fd)


def _has_pending_tool_call(messages: Sequence[Mapping[str, Any]], call_id: str) -> bool:
    answered_ids: set[str] = set()
    for msg in reversed(messages):
        role = msg.get("role")
        if role == "tool":
            answered_id = msg.get("tool_call_id")
            if isinstance(answered_id, str) and answered_id:
                answered_ids.add(answered_id)
            continue
        if role == "assistant":
            if call_id in answered_ids:
                return False
            for tc in msg.get("tool_calls", ()):
                if isinstance(tc, Mapping) and tc.get("id") == call_id:
                    return True
            content = msg.get("content")
            if isinstance(content, list):
                for block in content:
                    if (
                        isinstance(block, Mapping)
                        and block.get("type") == "tool_use"
                        and block.get("id") == call_id
                    ):
                        return True
            return False
        # Stop at any non-tool, non-assistant message (e.g. `user`) so we never emit
        # illegal `[assistant(tool_call), user, tool]` ordering.
        return False
    return False


class FreehandApiAdapter:
    """Built-in FreeHand direct-API runtime with Zone 1 LLM HTTP & Zone 2 sandboxed bash."""

    def __init__(self) -> None:
        self._interrupted = threading.Event()
        self._proc_lock = threading.Lock()
        self._active_proc: subprocess.Popen[bytes] | None = None

    @property
    def name(self) -> str:
        return "freehand_api"

    @property
    def capabilities(self) -> AgentCapabilities:
        return AgentCapabilities(
            editable_transcript=True,
            default_session_mode="continuous",
            isolation_tier=IsolationTier.TIER_A_STRICT,
        )

    def interrupt(self) -> None:
        """Signal cooperative cancellation and terminate any active Zone 2 bash process group."""
        self._interrupted.set()
        with self._proc_lock:
            proc = self._active_proc
        if proc is not None:
            _terminate_process_group(proc)

    def _build_meter(
        self,
        ctx: AgentContext,
        *,
        turn: int,
        context_tokens: int,
        tokens_in: int,
        tokens_cached: int,
        tokens_out: int,
        api_cost_usd: float,
        elapsed_s: float,
    ) -> MeterSnapshot:
        base = (
            ctx.meter_provider()
            if ctx.meter_provider is not None
            else (ctx.initial_meter or MeterSnapshot(phase=ctx.phase))
        )
        return MeterSnapshot(
            turn=turn,
            max_turns=ctx.max_turns if ctx.max_turns is not None else base.max_turns,
            context_tokens=context_tokens,
            context_window_tokens=(
                ctx.context_window_tokens
                if ctx.context_window_tokens is not None
                else base.context_window_tokens
            ),
            tokens_in=tokens_in,
            tokens_cached=tokens_cached,
            tokens_out=tokens_out,
            api_cost_usd=api_cost_usd,
            compute_used=base.compute_used,
            compute_limit=base.compute_limit,
            budget_unit=base.budget_unit,
            val_evals_used=base.val_evals_used,
            max_val_evals=base.max_val_evals,
            elapsed_s=elapsed_s,
            time_limit_s=base.time_limit_s,
            phase=base.phase,
            best_score=base.best_score,
            primary_metric=base.primary_metric,
            backend=base.backend,
            gpu_shape=base.gpu_shape,
            steering_note_count=base.steering_note_count,
            latest_steering_note_at=base.latest_steering_note_at,
            steering_notes_path=base.steering_notes_path,
        )

    def _write_transcript_file(
        self,
        *,
        messages: Sequence[Mapping[str, Any]],
        transcript_path: Path,
    ) -> tuple[str, list[dict[str, Any]]]:
        snapshot: list[dict[str, Any]] = [copy.deepcopy(dict(m)) for m in messages]
        serialized = _serialize_transcript(snapshot)
        _ensure_real_dir(transcript_path.parent)
        node_err = _remove_non_regular_transcript_node(transcript_path)
        # Missing file is expected on first write; symlinks/dirs/specials were safely cleared above.
        _ = node_err
        atomic_write_text(
            transcript_path,
            serialized,
            anchor_root=transcript_path.parent.parent,
        )
        return _sha256_bytes(serialized.encode("utf-8")), snapshot

    def _write_transcript_and_snapshot(
        self,
        *,
        messages: Sequence[Mapping[str, Any]],
        transcript_path: Path,
        last_good_path: Path,
    ) -> tuple[str, list[dict[str, Any]]]:
        sha, snapshot = self._write_transcript_file(
            messages=messages,
            transcript_path=transcript_path,
        )
        serialized = _serialize_transcript(snapshot)
        atomic_write_text(last_good_path, serialized)
        return sha, snapshot

    def _reconcile_transcript_on_disk(
        self,
        *,
        ctx: AgentContext,
        transcript_path: Path,
        last_good_path: Path,
        current_messages: list[dict[str, Any]],
        rollback_messages: Sequence[Mapping[str, Any]],
        last_written_sha: str,
        turn_index: int,
        on_event: EventCallback | None,
        update_last_good: bool = True,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], str, str | None]:
        _ensure_real_dir(transcript_path.parent)
        raw_bytes, reject_reason = _read_transcript_bounded(transcript_path)
        if reject_reason is None and raw_bytes is not None:
            disk_sha = _sha256_bytes(raw_bytes)
            if disk_sha == last_written_sha:
                baseline = [copy.deepcopy(dict(m)) for m in rollback_messages]
                return current_messages, baseline, last_written_sha, None
            try:
                adopted = _parse_transcript_bytes(raw_bytes)
            except TranscriptValidationError as exc:
                reject_reason = str(exc)
            else:
                if update_last_good:
                    atomic_write_text(last_good_path, _serialize_transcript(adopted))
                emit_turn_event(
                    on_event,
                    event_type="transcript_adopted",
                    ctx=ctx,
                    isolation_tier=IsolationTier.TIER_A_STRICT,
                    turn_index=turn_index,
                    message=f"Adopted valid transcript.json edit ({len(adopted)} messages).",
                    data={"message_count": len(adopted), "sha256": disk_sha},
                )
                return copy.deepcopy(adopted), copy.deepcopy(adopted), disk_sha, None

        if update_last_good:
            restored_sha, restored = self._write_transcript_and_snapshot(
                messages=rollback_messages,
                transcript_path=transcript_path,
                last_good_path=last_good_path,
            )
        else:
            restored_sha, restored = self._write_transcript_file(
                messages=rollback_messages,
                transcript_path=transcript_path,
            )
        note = (
            f"[weave] transcript.json edit rejected ({reject_reason}); "
            "restored from last valid snapshot."
        )
        emit_turn_event(
            on_event,
            event_type="transcript_rollback",
            ctx=ctx,
            isolation_tier=IsolationTier.TIER_A_STRICT,
            turn_index=turn_index,
            message=note,
            data={"reason": reject_reason},
        )
        return copy.deepcopy(restored), restored, restored_sha, note

    def _run_zone2_bash(
        self,
        ctx: AgentContext,
        command: str,
        timeout_s: int,
    ) -> tuple[int, str, str, bool]:
        assert ctx.sandbox is not None
        spec = build_zone2_sandbox_spec(ctx, ["bash", "-c", command], include_llm_relay=False)
        proc = ctx.sandbox.popen(
            spec,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        with self._proc_lock:
            self._active_proc = proc
            already_interrupted = self._interrupted.is_set()

        timed_out = False
        stdout_bytes = b""
        stderr_bytes = b""

        def _abort_and_drain(drain_timeout_s: float) -> tuple[bytes, bytes]:
            _terminate_process_group(proc)
            try:
                return proc.communicate(timeout=drain_timeout_s)
            except subprocess.TimeoutExpired as exc:
                for pipe in (proc.stdout, proc.stderr):
                    if pipe is not None:
                        with contextlib.suppress(OSError):
                            pipe.close()
                with contextlib.suppress(subprocess.TimeoutExpired):
                    proc.wait(timeout=0.25)
                return (exc.stdout or b""), (exc.stderr or b"")

        try:
            if already_interrupted:
                stdout_bytes, stderr_bytes = _abort_and_drain(0.25)
            else:
                deadline = time.monotonic() + float(timeout_s)
                while True:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0.0:
                        timed_out = True
                        stdout_bytes, stderr_bytes = _abort_and_drain(2.0)
                        break
                    step_timeout = min(0.5, remaining)
                    try:
                        stdout_bytes, stderr_bytes = proc.communicate(timeout=step_timeout)
                        break
                    except subprocess.TimeoutExpired as exc:
                        if self._interrupted.is_set():
                            stdout_bytes, stderr_bytes = _abort_and_drain(0.25)
                            if not stdout_bytes and exc.stdout:
                                stdout_bytes = exc.stdout
                            if not stderr_bytes and exc.stderr:
                                stderr_bytes = exc.stderr
                            break
        finally:
            with self._proc_lock:
                self._active_proc = None

        rc = proc.returncode if proc.returncode is not None else -9
        return (
            rc,
            stdout_bytes.decode("utf-8", errors="replace"),
            stderr_bytes.decode("utf-8", errors="replace"),
            timed_out,
        )

    def _append_calltrace(
        self,
        calltrace_path: Path,
        *,
        turn_index: int,
        provider_name: str,
        model: str,
        raw_request: Mapping[str, Any],
        raw_response: Mapping[str, Any],
        tokens_in: int,
        tokens_cached: int,
        tokens_out: int,
        cost_usd: float,
    ) -> None:
        record = {
            "turn_index": turn_index,
            "timestamp": datetime.now(UTC).isoformat(),
            "provider": provider_name,
            "model": model,
            "request": dict(raw_request),
            "response": dict(raw_response),
            "usage": {
                "input_tokens": tokens_in,
                "cached_input_tokens": tokens_cached,
                "output_tokens": tokens_out,
                "cost_usd": cost_usd,
            },
        }
        with calltrace_path.open("a", encoding="utf-8") as fh:
            fh.write(canonical_json(record) + "\n")

    def run_session(
        self,
        ctx: AgentContext,
        on_event: EventCallback | None = None,
    ) -> SessionResult:
        if ctx.sandbox is None:
            raise ValueError("FreehandApiAdapter requires a Zone 2 SandboxBackend on ctx.sandbox")

        self._interrupted.clear()
        started = time.monotonic()

        worktree = ctx.worktree_dir.expanduser().resolve()
        host_state = ctx.host_state_dir.expanduser().resolve()
        worktree.mkdir(parents=True, exist_ok=True)
        host_state.mkdir(parents=True, exist_ok=True)

        agent_dir = worktree / ".weave_agent"
        outputs_dir = agent_dir / "outputs"
        _ensure_real_dir(agent_dir)
        _ensure_real_dir(outputs_dir)

        transcript_path = agent_dir / "transcript.json"
        last_good_path = host_state / "transcript.last_good.json"
        calltrace_path = host_state / "calltrace.jsonl"

        if ctx.system_prompt_override and ctx.system_prompt_override.strip():
            system_prompt = ctx.system_prompt_override.strip()
            has_override = True
        else:
            system_prompt = build_runtime_prompt(ctx)
            has_override = False
        init_meter = self._build_meter(
            ctx,
            turn=0,
            context_tokens=0,
            tokens_in=0,
            tokens_cached=0,
            tokens_out=0,
            api_cost_usd=0.0,
            elapsed_s=0.0,
        )
        default_initial_body = f"Begin work on lab `{ctx.lab_id}` (phase: {ctx.phase})."
        if (
            ctx.user_prompt
            and ctx.user_prompt.strip()
            and not (has_override and _prompt_contains_block(system_prompt, ctx.user_prompt))
        ):
            initial_body = ctx.user_prompt
        else:
            initial_body = default_initial_body
        initial_user_content = f"{initial_body}\n\n{format_meter_line(init_meter)}"

        if last_good_path.is_file():
            last_good_messages = _parse_transcript_bytes(last_good_path.read_bytes())
            if _close_dangling_tool_calls(
                last_good_messages,
                reason="[interrupted] prior tool call ended without output.",
            ):
                atomic_write_text(last_good_path, _serialize_transcript(last_good_messages))
            messages = copy.deepcopy(last_good_messages)
            last_written_sha = _sha256_bytes(
                _serialize_transcript(last_good_messages).encode("utf-8")
            )
            if not os.path.lexists(transcript_path):
                last_written_sha, last_good_messages = self._write_transcript_and_snapshot(
                    messages=last_good_messages,
                    transcript_path=transcript_path,
                    last_good_path=last_good_path,
                )
                emit_turn_event(
                    on_event,
                    event_type="transcript_restored",
                    ctx=ctx,
                    isolation_tier=IsolationTier.TIER_A_STRICT,
                    turn_index=0,
                    message="Restored missing transcript.json from last valid snapshot.",
                )
            else:
                messages, last_good_messages, last_written_sha, resume_rollback_note = (
                    self._reconcile_transcript_on_disk(
                        ctx=ctx,
                        transcript_path=transcript_path,
                        last_good_path=last_good_path,
                        current_messages=messages,
                        rollback_messages=last_good_messages,
                        last_written_sha=last_written_sha,
                        turn_index=0,
                        on_event=on_event,
                        update_last_good=True,
                    )
                )
                if resume_rollback_note is not None:
                    _append_note_to_messages(messages, resume_rollback_note)
                    last_written_sha, last_good_messages = self._write_transcript_and_snapshot(
                        messages=messages,
                        transcript_path=transcript_path,
                        last_good_path=last_good_path,
                    )
            if _close_dangling_tool_calls(
                messages,
                reason="[interrupted] prior tool call ended without output.",
            ):
                last_written_sha, last_good_messages = self._write_transcript_and_snapshot(
                    messages=messages,
                    transcript_path=transcript_path,
                    last_good_path=last_good_path,
                )
            if (
                (ctx.session_mode == "episodic" and ctx.user_prompt and ctx.user_prompt.strip())
                or (messages and messages[-1].get("role") == "assistant")
            ):
                messages.append({"role": "user", "content": initial_user_content})
                last_written_sha, last_good_messages = self._write_transcript_and_snapshot(
                    messages=messages,
                    transcript_path=transcript_path,
                    last_good_path=last_good_path,
                )
        else:
            messages = [{"role": "user", "content": initial_user_content}]
            last_written_sha, last_good_messages = self._write_transcript_and_snapshot(
                messages=messages,
                transcript_path=transcript_path,
                last_good_path=last_good_path,
            )

        owns_provider = ctx.llm_client is None
        provider: LLMProvider
        if ctx.llm_client is not None:
            provider = ctx.llm_client
        else:
            provider = create_provider(
                ctx.provider,
                model=ctx.model,
                api_base=ctx.api_base,
                api_key=ctx.api_key,
                extra_headers=ctx.api_headers,
                timeout_s=ctx.request_timeout_s,
                stop_event=self._interrupted,
            )

        total_in = 0
        total_cached = 0
        total_out = 0
        total_cost = 0.0
        last_context_tokens = 0
        turns_executed = 0

        try:
            turn_idx = 0
            while True:
                if self._interrupted.is_set():
                    emit_turn_event(
                        on_event,
                        event_type="session_interrupted",
                        ctx=ctx,
                        isolation_tier=IsolationTier.TIER_A_STRICT,
                        turn_index=turn_idx,
                        message="Session interrupted before turn",
                    )
                    return SessionResult(
                        adapter_name=self.name,
                        isolation_tier=IsolationTier.TIER_A_STRICT,
                        session_mode=ctx.session_mode,
                        status="interrupted",
                        returncode=130,
                        turns=turns_executed,
                        tokens_in=total_in,
                        tokens_cached=total_cached,
                        tokens_out=total_out,
                        api_cost_usd=total_cost,
                        elapsed_s=max(0.0, time.monotonic() - started),
                        transcript_path=transcript_path,
                        calltrace_path=calltrace_path,
                    )

                if ctx.max_turns is not None and turn_idx >= ctx.max_turns:
                    emit_turn_event(
                        on_event,
                        event_type="session_max_turns",
                        ctx=ctx,
                        isolation_tier=IsolationTier.TIER_A_STRICT,
                        turn_index=turn_idx,
                        message=f"Reached max_turns={ctx.max_turns}",
                    )
                    return SessionResult(
                        adapter_name=self.name,
                        isolation_tier=IsolationTier.TIER_A_STRICT,
                        session_mode=ctx.session_mode,
                        status="max_turns",
                        returncode=0,
                        turns=turns_executed,
                        tokens_in=total_in,
                        tokens_cached=total_cached,
                        tokens_out=total_out,
                        api_cost_usd=total_cost,
                        elapsed_s=max(0.0, time.monotonic() - started),
                        transcript_path=transcript_path,
                        calltrace_path=calltrace_path,
                    )

                messages, last_good_messages, last_written_sha, pre_rollback_note = (
                    self._reconcile_transcript_on_disk(
                        ctx=ctx,
                        transcript_path=transcript_path,
                        last_good_path=last_good_path,
                        current_messages=messages,
                        rollback_messages=last_good_messages,
                        last_written_sha=last_written_sha,
                        turn_index=turn_idx,
                        on_event=on_event,
                        update_last_good=True,
                    )
                )
                if pre_rollback_note is not None:
                    _append_note_to_messages(messages, pre_rollback_note)
                    last_written_sha, last_good_messages = self._write_transcript_and_snapshot(
                        messages=messages,
                        transcript_path=transcript_path,
                        last_good_path=last_good_path,
                    )

                try:
                    resp, raw_req, raw_resp = provider.complete_with_trace(
                        messages,
                        system_prompt=system_prompt,
                        tools=[BASH_TOOL],
                    )
                except ProviderError as exc:
                    if self._interrupted.is_set():
                        emit_turn_event(
                            on_event,
                            event_type="session_interrupted",
                            ctx=ctx,
                            isolation_tier=IsolationTier.TIER_A_STRICT,
                            turn_index=turn_idx,
                            message="Session interrupted during LLM request",
                        )
                        return SessionResult(
                            adapter_name=self.name,
                            isolation_tier=IsolationTier.TIER_A_STRICT,
                            session_mode=ctx.session_mode,
                            status="interrupted",
                            returncode=130,
                            turns=turns_executed,
                            tokens_in=total_in,
                            tokens_cached=total_cached,
                            tokens_out=total_out,
                            api_cost_usd=total_cost,
                            elapsed_s=max(0.0, time.monotonic() - started),
                            transcript_path=transcript_path,
                            calltrace_path=calltrace_path,
                        )
                    err_text = str(exc)
                    emit_turn_event(
                        on_event,
                        event_type="session_error",
                        ctx=ctx,
                        isolation_tier=IsolationTier.TIER_A_STRICT,
                        turn_index=turn_idx,
                        message=err_text,
                        data={"error_type": type(exc).__name__},
                    )
                    return SessionResult(
                        adapter_name=self.name,
                        isolation_tier=IsolationTier.TIER_A_STRICT,
                        session_mode=ctx.session_mode,
                        status="error",
                        returncode=1,
                        turns=turns_executed,
                        tokens_in=total_in,
                        tokens_cached=total_cached,
                        tokens_out=total_out,
                        api_cost_usd=total_cost,
                        elapsed_s=max(0.0, time.monotonic() - started),
                        transcript_path=transcript_path,
                        calltrace_path=calltrace_path,
                        error=err_text,
                    )
                turns_executed += 1

                total_in += resp.usage_tokens.input_tokens
                total_cached += resp.usage_tokens.cached_input_tokens
                total_out += resp.usage_tokens.output_tokens
                total_cost += resp.cost_usd
                last_context_tokens = resp.usage_tokens.total_tokens

                self._append_calltrace(
                    calltrace_path,
                    turn_index=turn_idx,
                    provider_name=getattr(provider, "provider_name", ctx.provider),
                    model=getattr(provider, "model", ctx.model or "gpt-5-mini"),
                    raw_request=raw_req,
                    raw_response=raw_resp,
                    tokens_in=resp.usage_tokens.input_tokens,
                    tokens_cached=resp.usage_tokens.cached_input_tokens,
                    tokens_out=resp.usage_tokens.output_tokens,
                    cost_usd=resp.cost_usd,
                )

                text_parts = [
                    str(b["text"])
                    for b in resp.assistant_blocks
                    if b.get("type") == "text" and isinstance(b.get("text"), str)
                ]
                assistant_text = "\n".join(text_parts)
                assistant_msg: dict[str, Any] = {"role": "assistant"}
                if assistant_text or not resp.tool_calls:
                    assistant_msg["content"] = assistant_text
                if resp.tool_calls:
                    assistant_msg["tool_calls"] = [
                        {"id": tc.id, "name": tc.name, "arguments": tc.arguments}
                        for tc in resp.tool_calls
                    ]
                messages.append(assistant_msg)
                if resp.tool_calls:
                    # Only write transcript.json before running tools; keep last_good_path at
                    # the last completed turn until tool outputs are appended.
                    last_written_sha, _ = self._write_transcript_file(
                        messages=messages,
                        transcript_path=transcript_path,
                    )
                else:
                    last_written_sha, last_good_messages = self._write_transcript_and_snapshot(
                        messages=messages,
                        transcript_path=transcript_path,
                        last_good_path=last_good_path,
                    )

                emit_turn_event(
                    on_event,
                    event_type="assistant_turn",
                    ctx=ctx,
                    isolation_tier=IsolationTier.TIER_A_STRICT,
                    turn_index=turn_idx,
                    message=assistant_text,
                    data={
                        "tool_call_count": len(resp.tool_calls),
                        "tokens_in": resp.usage_tokens.input_tokens,
                        "tokens_cached": resp.usage_tokens.cached_input_tokens,
                        "tokens_out": resp.usage_tokens.output_tokens,
                        "api_cost_usd": resp.cost_usd,
                        "context_tokens": resp.usage_tokens.total_tokens,
                    },
                )

                if not resp.tool_calls:
                    emit_turn_event(
                        on_event,
                        event_type="session_completed",
                        ctx=ctx,
                        isolation_tier=IsolationTier.TIER_A_STRICT,
                        turn_index=turn_idx,
                        message=assistant_text,
                    )
                    return SessionResult(
                        adapter_name=self.name,
                        isolation_tier=IsolationTier.TIER_A_STRICT,
                        session_mode=ctx.session_mode,
                        status="completed",
                        returncode=0,
                        turns=turns_executed,
                        final_text=assistant_text,
                        tokens_in=total_in,
                        tokens_cached=total_cached,
                        tokens_out=total_out,
                        api_cost_usd=total_cost,
                        elapsed_s=max(0.0, time.monotonic() - started),
                        transcript_path=transcript_path,
                        calltrace_path=calltrace_path,
                    )

                tool_outputs: list[tuple[ToolCall, str]] = []
                for call_idx, tc in enumerate(resp.tool_calls):
                    if tc.name != "bash":
                        tool_outputs.append(
                            (
                                tc,
                                f"Error: unknown tool {tc.name!r}; only 'bash' is available.",
                            )
                        )
                        continue
                    raw_cmd = tc.arguments.get("command")
                    if not isinstance(raw_cmd, str) or not raw_cmd.strip():
                        tool_outputs.append(
                            (tc, "Error: 'bash' requires a non-empty string 'command'.")
                        )
                        continue

                    timeout_s = _clamp_timeout(
                        tc.arguments.get("timeout_s"),
                        ctx.default_bash_timeout_s,
                    )
                    rc, stdout_text, stderr_text, timed_out = self._run_zone2_bash(
                        ctx, raw_cmd, timeout_s
                    )
                    if self._interrupted.is_set():
                        for done_tc, done_out in tool_outputs:
                            messages.append(
                                {
                                    "role": "tool",
                                    "tool_call_id": done_tc.id,
                                    "name": done_tc.name,
                                    "content": done_out,
                                }
                            )
                        for rem_tc in resp.tool_calls[call_idx:]:
                            messages.append(
                                {
                                    "role": "tool",
                                    "tool_call_id": rem_tc.id,
                                    "name": rem_tc.name,
                                    "content": (
                                        "[interrupted] bash command interrupted before completion."
                                    ),
                                }
                            )
                        self._write_transcript_and_snapshot(
                            messages=messages,
                            transcript_path=transcript_path,
                            last_good_path=last_good_path,
                        )
                        emit_turn_event(
                            on_event,
                            event_type="session_interrupted",
                            ctx=ctx,
                            isolation_tier=IsolationTier.TIER_A_STRICT,
                            turn_index=turn_idx,
                            message="Session interrupted during bash execution",
                        )
                        return SessionResult(
                            adapter_name=self.name,
                            isolation_tier=IsolationTier.TIER_A_STRICT,
                            session_mode=ctx.session_mode,
                            status="interrupted",
                            returncode=130,
                            turns=turns_executed,
                            tokens_in=total_in,
                            tokens_cached=total_cached,
                            tokens_out=total_out,
                            api_cost_usd=total_cost,
                            elapsed_s=max(0.0, time.monotonic() - started),
                            transcript_path=transcript_path,
                            calltrace_path=calltrace_path,
                        )

                    full_output = _format_tool_output_text(
                        returncode=rc,
                        timed_out=timed_out,
                        timeout_s=timeout_s,
                        stdout_text=stdout_text,
                        stderr_text=stderr_text,
                    )
                    log_name = (
                        f"turn_{turn_idx:04d}.log"
                        if call_idx == 0
                        else f"turn_{turn_idx:04d}_{call_idx:02d}.log"
                    )
                    _ensure_real_dir(agent_dir)
                    _ensure_real_dir(outputs_dir)
                    log_path = outputs_dir / log_name
                    if os.path.islink(log_path):
                        log_path.unlink()
                    elif log_path.is_dir():
                        shutil.rmtree(log_path)
                    atomic_write_text(
                        log_path,
                        full_output + "\n",
                        anchor_root=ctx.worktree_dir,
                    )
                    container_log_path = f"/workspace/.weave_agent/outputs/{log_name}"
                    truncated_output = _truncate_output_for_transcript(
                        full_output,
                        max_chars=ctx.tool_output_max_chars,
                        container_log_path=container_log_path,
                    )
                    tool_outputs.append((tc, truncated_output))

                # Reconcile any transcript.json edit performed by the model inside bash.
                messages, last_good_messages, last_written_sha, bash_rollback_note = (
                    self._reconcile_transcript_on_disk(
                        ctx=ctx,
                        transcript_path=transcript_path,
                        last_good_path=last_good_path,
                        current_messages=messages,
                        rollback_messages=messages,
                        last_written_sha=last_written_sha,
                        turn_index=turn_idx,
                        on_event=on_event,
                        update_last_good=False,
                    )
                )

                meter = self._build_meter(
                    ctx,
                    turn=turn_idx + 1,
                    context_tokens=last_context_tokens,
                    tokens_in=total_in,
                    tokens_cached=total_cached,
                    tokens_out=total_out,
                    api_cost_usd=total_cost,
                    elapsed_s=max(0.0, time.monotonic() - started),
                )
                meter_footer = format_meter_line(meter)

                for idx_out, (tc, output_text) in enumerate(tool_outputs):
                    chunks = [output_text]
                    if idx_out == len(tool_outputs) - 1:
                        if bash_rollback_note is not None:
                            chunks.append(bash_rollback_note)
                        chunks.append(meter_footer)
                    combined = "\n\n".join(chunks)

                    if _has_pending_tool_call(messages, tc.id):
                        messages.append(
                            {
                                "role": "tool",
                                "tool_call_id": tc.id,
                                "name": tc.name,
                                "content": combined,
                            }
                        )
                    else:
                        messages.append(
                            {
                                "role": "user",
                                "content": f"[tool {tc.name} ({tc.id})]\n{combined}",
                            }
                        )

                last_written_sha, last_good_messages = self._write_transcript_and_snapshot(
                    messages=messages,
                    transcript_path=transcript_path,
                    last_good_path=last_good_path,
                )
                for tc, output_text in tool_outputs:
                    emit_turn_event(
                        on_event,
                        event_type="tool_result",
                        ctx=ctx,
                        isolation_tier=IsolationTier.TIER_A_STRICT,
                        turn_index=turn_idx,
                        message=output_text[:400],
                        data={"tool_name": tc.name, "tool_call_id": tc.id},
                    )
                turn_idx += 1
        finally:
            if owns_provider and hasattr(provider, "close"):
                provider.close()


__all__ = [
    "BASH_TOOL",
    "FreehandApiAdapter",
    "TranscriptValidationError",
    "validate_transcript",
]
