"""External CLI agent harness adapters (`agy`, `claude`, `codex`, `freehand`)."""

from __future__ import annotations

import atexit
import copy
import json
import math
import os
import shutil
import subprocess
import sys
import threading
import time
import weakref
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import weave as _weave_pkg
from weave.agents.base import (
    AgentCapabilities,
    AgentContext,
    EventCallback,
    MeterSnapshot,
    SessionMode,
    SessionResult,
    _prompt_contains_block,
    build_host_cli_env,
    build_zone2_sandbox_spec,
    emit_turn_event,
)
from weave.agents.prompt import build_runtime_prompt, format_meter_line
from weave.paths import PathContainmentError, SymlinkViolationError, validate_branch_id
from weave.sandbox.base import _terminate_process_group
from weave.types import IsolationTier, TurnEvent


def _directory_exposes_protected_zone1(directory: Path, host_state_resolved: Path) -> bool:
    """Return True if granting access to `directory` would expose `host_state_dir` or `sealed/`."""
    if directory == host_state_resolved or host_state_resolved.is_relative_to(directory):
        return True
    sealed_sibling = directory / "sealed"
    return sealed_sibling.exists() or sealed_sibling.is_symlink()


def _collect_readable_lab_dirs(ctx: AgentContext) -> list[Path]:
    """Collect worktree + read-only lab dirs allowed for `--add-dir` (never host_state/sealed)."""
    host_state_resolved = ctx.host_state_dir.expanduser().resolve()
    candidates: list[tuple[Path | None, bool]] = [
        (ctx.worktree_dir, False),
        (ctx.train_data_dir, False),
        (ctx.val_inputs_dir, False),
        (ctx.records_dir, False),
        (
            (
                ctx.task_brief_path.parent
                if ctx.task_brief_path is not None and ctx.task_brief_path.is_file()
                else ctx.task_brief_path
            ),
            ctx.task_brief_path is not None and ctx.task_brief_path.is_file(),
        ),
        (
            (
                ctx.compute_docs_dir.parent
                if ctx.compute_docs_dir is not None and ctx.compute_docs_dir.is_file()
                else ctx.compute_docs_dir
            ),
            ctx.compute_docs_dir is not None and ctx.compute_docs_dir.is_file(),
        ),
    ]
    if ctx.shared_memory_dir is not None:
        expanded_shared = ctx.shared_memory_dir.expanduser()
        if not os.path.islink(expanded_shared) and expanded_shared.is_dir():
            candidates.append((expanded_shared, False))
    if ctx.branch_id is None:
        for _bid, mem_dir in sorted(ctx.branch_memory_dirs.items()):
            expanded_mem = mem_dir.expanduser()
            if not os.path.islink(expanded_mem) and expanded_mem.is_dir():
                candidates.append((expanded_mem, False))
    for parent_id, pdir in sorted(ctx.parent_code_dirs.items()):
        safe_pid = validate_branch_id(parent_id)
        expanded_parent = pdir.expanduser()
        if os.path.islink(expanded_parent):
            raise SymlinkViolationError(
                f"Symlink disallowed for parent_code_dirs[{safe_pid!r}]: {expanded_parent}"
            )
        if expanded_parent.is_dir():
            candidates.append((expanded_parent, False))
    if ctx.priors_dir is not None:
        expanded_priors = ctx.priors_dir.expanduser()
        if os.path.islink(expanded_priors):
            raise SymlinkViolationError(
                f"Symlink disallowed for priors_dir: {expanded_priors}"
            )
        if expanded_priors.is_dir():
            candidates.append((expanded_priors, False))
    weave_pkg_dir = Path(_weave_pkg.__file__).resolve().parent
    seen: set[Path] = set()
    dirs: list[Path] = []
    for cand, is_derived_parent in candidates:
        if cand is None:
            continue
        resolved = cand.expanduser().resolve()
        if resolved == weave_pkg_dir or resolved.is_relative_to(weave_pkg_dir):
            # Never expose `src/weave/*` package directories via `--add-dir` if constructed
            # directly outside `CampaignEngine`.
            continue
        if _directory_exposes_protected_zone1(resolved, host_state_resolved):
            if is_derived_parent:
                # Skip adding a parent dir of a single file if it encloses host_state or sealed/.
                continue
            raise PathContainmentError(
                f"Refusing to add directory {resolved} via --add-dir because it encloses "
                "protected Zone 1 paths (host_state_dir or sealed/)"
            )
        if resolved not in seen:
            seen.add(resolved)
            dirs.append(resolved)
    return dirs


def _build_cli_prompt(
    ctx: AgentContext,
    *,
    editable_transcript: bool,
    use_host_paths: bool,
) -> str:
    if ctx.system_prompt_override and ctx.system_prompt_override.strip():
        runtime_prompt = ctx.system_prompt_override.strip()
    else:
        effective_ctx = replace(ctx, editable_transcript=editable_transcript)
        runtime_prompt = build_runtime_prompt(effective_ctx, use_host_paths=use_host_paths)
    meter_line = format_meter_line(ctx.initial_meter or MeterSnapshot())
    parts = [runtime_prompt]
    if ctx.user_prompt and ctx.user_prompt.strip():
        user_text = ctx.user_prompt.strip()
        if not _prompt_contains_block(runtime_prompt, user_text):
            parts.append(user_text)
    parts.append(meter_line)
    return "\n\n".join(parts)


def _has_cli_flag(args: Sequence[str], *flags: str) -> bool:
    return any(arg in flags or any(arg.startswith(f"{flag}=") for flag in flags) for arg in args)


def _infer_zone1_lab_home(ctx: AgentContext) -> Path | None:
    """Best-effort discovery of Zone 1 `lab_home` to build explicit Tier B deny rules."""
    if ctx.lab_home is not None:
        return ctx.lab_home.expanduser().resolve()
    candidates: list[Path] = []
    if ctx.broker_sock is not None:
        candidates.append(ctx.broker_sock.expanduser().resolve().parent.parent)
    if ctx.records_dir is not None:
        candidates.append(ctx.records_dir.expanduser().resolve().parent)
    if ctx.train_data_dir is not None:
        candidates.append(ctx.train_data_dir.expanduser().resolve().parent)
    if ctx.shared_memory_dir is not None:
        candidates.append(ctx.shared_memory_dir.expanduser().resolve().parent)
    if ctx.priors_dir is not None:
        expanded_priors = ctx.priors_dir.expanduser()
        if not os.path.islink(expanded_priors):
            priors_res = expanded_priors.resolve()
            if priors_res.parent.name == "ro_docs":
                candidates.append(priors_res.parent.parent)
            else:
                candidates.append(priors_res.parent)
    wt = ctx.worktree_dir.expanduser().resolve()
    is_portfolio_wt = wt.parent.parent.name == "branches"
    if is_portfolio_wt:
        candidates.append(wt.parent.parent.parent)
    candidates.append(wt.parent)
    for cand in candidates:
        if (
            (cand / "sealed").exists()
            or (cand / "policy.json").exists()
            or (cand / "lab.db").exists()
            or (cand / "shared_memory").exists()
            or (cand / "agent_state").exists()
        ):
            return cand
    if is_portfolio_wt and wt.name == "worktree":
        parent3 = wt.parent.parent.parent
        if parent3 != Path(parent3.anchor):
            return parent3
    return None


def _extract_configured_paths(obj: Any) -> list[Path]:
    """Recursively extract external customization paths from JSON config manifests."""
    found: list[Path] = []
    if isinstance(obj, Mapping):
        for key, val in obj.items():
            if key in {"path", "dir", "root", "source", "directory"} and isinstance(val, str):
                raw = val.strip()
                if raw:
                    found.append(Path(raw).expanduser())
            else:
                found.extend(_extract_configured_paths(val))
    elif isinstance(obj, list):
        for item in obj:
            found.extend(_extract_configured_paths(item))
    return found


def _collect_user_customization_deny_paths(
    home_dir: Path, *, protected_allow_roots: Sequence[Path]
) -> list[Path]:
    """Collect user-global customization roots and external skill/plugin dirs to deny."""
    candidates: list[Path] = [
        home_dir / ".gemini",
        home_dir / ".agents",
        home_dir / ".claude",
    ]
    for cfg_name in ("skills.json", "plugins.json"):
        cfg_file = home_dir / ".gemini" / "config" / cfg_name
        if cfg_file.is_file() and not cfg_file.is_symlink():
            try:
                parsed = json.loads(cfg_file.read_text(encoding="utf-8", errors="replace"))
            except (OSError, json.JSONDecodeError):
                parsed = None
            if parsed is not None:
                candidates.extend(_extract_configured_paths(parsed))

    resolved_allowed = [root.expanduser().resolve() for root in protected_allow_roots]
    out: list[Path] = []
    seen: set[Path] = set()
    for cand in candidates:
        try:
            resolved = cand.expanduser().resolve()
        except OSError:
            continue
        if resolved == home_dir or resolved == Path(resolved.anchor):
            continue
        # Never deny a directory that encloses the worktree, Python env, or explicitly allowed dirs.
        if any(
            allowed == resolved or allowed.is_relative_to(resolved)
            for allowed in resolved_allowed
        ):
            continue
        if resolved not in seen:
            seen.add(resolved)
            out.append(resolved)
    return out


def _is_disjoint_from_worktree(target: Path, worktree: Path) -> bool:
    """Return True when `target` neither encloses nor resides inside `worktree`."""
    return not target.is_relative_to(worktree) and not worktree.is_relative_to(target)


def _collect_tier_b_policy_paths(
    ctx: AgentContext,
) -> tuple[list[Path], list[Path], list[Path], list[Path]]:
    """Collect Tier B `(allow_write_paths, allow_read_paths, rw_deny_paths, write_deny_paths)`."""
    allow_write: list[Path] = []
    allow_read: list[Path] = []
    rw_deny: list[Path] = []
    write_deny: list[Path] = []

    def _add_path(bucket: list[Path], path: Path) -> None:
        if path not in bucket:
            bucket.append(path)

    if ctx.broker_sock is not None:
        _add_path(allow_write, ctx.broker_sock.expanduser().resolve())

    # Mount the active Python prefix and Weave package root read-only so `weave` CLI works inside
    # Tier B sandboxes even when installed in a Pixi env outside the lab worktree.
    env_roots = [
        Path(sys.prefix).expanduser().resolve(),
        Path(sys.executable).resolve().parent.parent,
        Path(_weave_pkg.__file__).resolve().parent,
    ]
    for root in env_roots:
        if root.exists():
            _add_path(allow_read, root)

    worktree_resolved = ctx.worktree_dir.expanduser().resolve()
    _add_path(write_deny, worktree_resolved / ".git")

    # Explicitly deny Zone 1 secrets/sealed artifacts.
    host_state = ctx.host_state_dir.expanduser().resolve()
    _add_path(rw_deny, host_state)

    lab_home = _infer_zone1_lab_home(ctx)
    readable_records = (
        ctx.records_dir.expanduser().resolve() if ctx.records_dir is not None else None
    )
    if lab_home is not None:
        zone1_rels: list[str] = [
            "sealed",
            "git",
            "git_meta.json",
            "lab.db",
            "lab.db-wal",
            "lab.db-shm",
            "lab.db-journal",
            "policy.json",
            "policy.sha256",
            "ledger.jsonl",
            "anchors.json",
            "archive",
            "ensembles",
            "agent_state",
            "agent_state/branches",
            "agent_state/coordinator",
            "campaign.log",
            "results.tsv",
            "mirrors",
            "live_jobs",
            "scratch",
            "tmp",
            "run/control.sock",
            "run/control.token",
            "run/daemon.lock",
            "run/egress.sock",
            "run/llm_relay.sock",
        ]
        raw_records_dir = (lab_home / "records").resolve()
        if readable_records is None or readable_records != raw_records_dir:
            zone1_rels.append("records")
        for rel in zone1_rels:
            _add_path(rw_deny, lab_home / rel)

        lab_shared_memory = lab_home / "shared_memory"
        if _is_disjoint_from_worktree(lab_shared_memory, worktree_resolved):
            _add_path(write_deny, lab_shared_memory)

        ro_docs_dir = lab_home / "ro_docs"
        if _is_disjoint_from_worktree(ro_docs_dir, worktree_resolved):
            _add_path(write_deny, ro_docs_dir)

        parent_snapshots_dir = lab_home / "parent_snapshots"
        if _is_disjoint_from_worktree(parent_snapshots_dir, worktree_resolved):
            _add_path(write_deny, parent_snapshots_dir)

    # Deny writes to read-only lab paths exposed via `--add-dir`.
    ro_candidates: list[Path | None] = [
        ctx.train_data_dir,
        ctx.val_inputs_dir,
        ctx.records_dir,
        ctx.task_brief_path,
        ctx.compute_docs_dir,
    ]
    if ctx.task_brief_path is not None and ctx.task_brief_path.is_file():
        ro_candidates.append(ctx.task_brief_path.parent)
    if ctx.compute_docs_dir is not None and ctx.compute_docs_dir.is_file():
        ro_candidates.append(ctx.compute_docs_dir.parent)
    for ro_dir in _collect_readable_lab_dirs(ctx):
        if ro_dir != worktree_resolved:
            ro_candidates.append(ro_dir)

    for ro_cand in ro_candidates:
        if ro_cand is None:
            continue
        resolved_ro = ro_cand.expanduser().resolve()
        if _is_disjoint_from_worktree(resolved_ro, worktree_resolved):
            _add_path(write_deny, resolved_ro)

    readable_shared_memory: Path | None = None
    if ctx.shared_memory_dir is not None:
        expanded_shared = ctx.shared_memory_dir.expanduser()
        resolved_shared = expanded_shared.resolve()
        if _is_disjoint_from_worktree(resolved_shared, worktree_resolved):
            _add_path(write_deny, resolved_shared)
        if (
            not os.path.islink(expanded_shared)
            and expanded_shared.is_dir()
            and not _directory_exposes_protected_zone1(resolved_shared, host_state)
        ):
            _add_path(allow_read, resolved_shared)
            readable_shared_memory = resolved_shared

    readable_priors_dir: Path | None = None
    if ctx.priors_dir is not None:
        expanded_priors = ctx.priors_dir.expanduser()
        if os.path.islink(expanded_priors):
            raise SymlinkViolationError(
                f"Symlink disallowed for priors_dir: {expanded_priors}"
            )
        resolved_priors = expanded_priors.resolve()
        if _is_disjoint_from_worktree(resolved_priors, worktree_resolved):
            _add_path(write_deny, resolved_priors)
        if expanded_priors.is_dir() and not _directory_exposes_protected_zone1(
            resolved_priors, host_state
        ):
            _add_path(allow_read, resolved_priors)
            readable_priors_dir = resolved_priors

    readable_parent_code_dirs: list[Path] = []
    for parent_id, pdir in sorted(ctx.parent_code_dirs.items()):
        safe_pid = validate_branch_id(parent_id)
        expanded_parent = pdir.expanduser()
        if os.path.islink(expanded_parent):
            raise SymlinkViolationError(
                f"Symlink disallowed for parent_code_dirs[{safe_pid!r}]: {expanded_parent}"
            )
        resolved_parent = expanded_parent.resolve()
        if _is_disjoint_from_worktree(resolved_parent, worktree_resolved):
            _add_path(write_deny, resolved_parent)
        if expanded_parent.is_dir() and not _directory_exposes_protected_zone1(
            resolved_parent, host_state
        ):
            _add_path(allow_read, resolved_parent)
            readable_parent_code_dirs.append(resolved_parent)

    readable_branch_memories: list[Path] = []
    if ctx.branch_id is not None:
        # Branch worker in Tier B host mode: deny canonical base worktree and all sibling branches.
        if lab_home is not None:
            base_wt = lab_home / "worktree"
            if _is_disjoint_from_worktree(base_wt, worktree_resolved):
                _add_path(rw_deny, base_wt)
            branches_root = lab_home / "branches"
            own_gitdir_file = branches_root / ctx.branch_id / "gitdir.txt"
            if _is_disjoint_from_worktree(own_gitdir_file, worktree_resolved):
                _add_path(rw_deny, own_gitdir_file)
            if not os.path.islink(branches_root) and branches_root.is_dir():
                for child in sorted(branches_root.iterdir()):
                    sibling_target = branches_root / child.name
                    if child.name != ctx.branch_id and _is_disjoint_from_worktree(
                        sibling_target, worktree_resolved
                    ):
                        _add_path(rw_deny, sibling_target)
    else:
        # Coordinator / single-branch in Tier B: deny writes into branches/, allow reading
        # explicitly provided branch memory dirs while keeping them read-only.
        if lab_home is not None:
            branches_root = lab_home / "branches"
            if _is_disjoint_from_worktree(branches_root, worktree_resolved):
                _add_path(write_deny, branches_root)
        for _bid, mem_dir in sorted(ctx.branch_memory_dirs.items()):
            expanded_mem = mem_dir.expanduser()
            resolved_mem = expanded_mem.resolve()
            if _is_disjoint_from_worktree(resolved_mem, worktree_resolved):
                _add_path(write_deny, resolved_mem)
            if (
                not os.path.islink(expanded_mem)
                and expanded_mem.is_dir()
                and not _directory_exposes_protected_zone1(resolved_mem, host_state)
            ):
                _add_path(allow_read, resolved_mem)
                readable_branch_memories.append(resolved_mem)

    # Explicitly deny user-global customization directories (and external skill/plugin roots
    # referenced in ~/.gemini/config/{skills,plugins}.json) so clean-room Tier B runs cannot
    # read external plugins, skills, or hooks from the host user profile.
    protected_allow_roots = [*env_roots, worktree_resolved]
    if readable_records is not None:
        protected_allow_roots.append(readable_records)
    if readable_shared_memory is not None:
        protected_allow_roots.append(readable_shared_memory)
    if readable_priors_dir is not None:
        protected_allow_roots.append(readable_priors_dir)
    protected_allow_roots.extend(readable_parent_code_dirs)
    protected_allow_roots.extend(readable_branch_memories)
    home_dir = Path.home().expanduser().resolve()
    for custom_target in _collect_user_customization_deny_paths(
        home_dir, protected_allow_roots=protected_allow_roots
    ):
        _add_path(rw_deny, custom_target)

    return allow_write, allow_read, rw_deny, write_deny


def _build_agy_settings_dict(ctx: AgentContext) -> dict[str, Any]:
    """Build session-scoped `agy --settings` mapping for workspace bounds and broker access."""
    allow_write, allow_read, rw_deny, write_deny = _collect_tier_b_policy_paths(ctx)
    allow_rules: list[str] = []
    deny_rules: list[str] = []

    def _add_unique(bucket: list[str], rule: str) -> None:
        if rule not in bucket:
            bucket.append(rule)

    for target in allow_write:
        _add_unique(allow_rules, f"write_file({target})")
    for target in allow_read:
        _add_unique(allow_rules, f"read_file({target})")
    for target in write_deny:
        _add_unique(deny_rules, f"write_file({target})")
    for target in rw_deny:
        _add_unique(deny_rules, f"read_file({target})")
        _add_unique(deny_rules, f"write_file({target})")

    return {
        "allowNonWorkspaceAccess": False,
        "permissions": {
            "allow": allow_rules,
            "deny": deny_rules,
        },
    }


def _build_agy_settings_json(ctx: AgentContext) -> str:
    """Build session-scoped `agy --settings` JSON for workspace bounds and broker access."""
    return json.dumps(_build_agy_settings_dict(ctx), separators=(",", ":"), sort_keys=True)


def _build_claude_settings_dict(ctx: AgentContext) -> dict[str, Any]:
    """Build Tier B `claude --settings` mapping denying Zone 1 and read-only lab writes."""
    _allow_write, _allow_read, rw_deny, write_deny = _collect_tier_b_policy_paths(ctx)
    deny_rules: list[str] = []

    def _add_unique(rule: str) -> None:
        if rule not in deny_rules:
            deny_rules.append(rule)

    def _add_tool_path_denies(tools: Sequence[str], target: Path) -> None:
        target_str = str(target)
        is_existing_file = target.is_file() and not target.is_symlink()
        for tool in tools:
            _add_unique(f"{tool}({target_str})")
            if not is_existing_file:
                _add_unique(f"{tool}({target_str}/**)")

    for target in rw_deny:
        _add_tool_path_denies(("Read", "Edit", "Write"), target)
    for target in write_deny:
        _add_tool_path_denies(("Edit", "Write"), target)

    return {
        "permissions": {
            "deny": deny_rules,
        },
    }


def _build_claude_settings_json(ctx: AgentContext) -> str:
    """Build Tier B `claude --settings` JSON denying Zone 1 and read-only lab writes."""
    return json.dumps(_build_claude_settings_dict(ctx), separators=(",", ":"), sort_keys=True)


def _load_user_settings_payload(raw_val: str) -> dict[str, Any]:
    """Parse a user `--settings` argument (inline JSON object or JSON file path)."""
    stripped = raw_val.strip()
    if stripped.startswith("{"):
        try:
            parsed = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid inline --settings JSON: {exc}") from exc
    else:
        settings_path = Path(stripped).expanduser()
        if not settings_path.is_file():
            raise ValueError(
                f"--settings argument must be a JSON object or existing JSON file: {raw_val!r}"
            )
        try:
            parsed = json.loads(settings_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"Failed to read --settings file {settings_path}: {exc}") from exc
    if not isinstance(parsed, dict):
        raise ValueError("--settings JSON payload must be an object")
    return parsed


def _merge_cli_settings(
    extra_args: Sequence[str],
    weave_settings: Mapping[str, Any],
) -> tuple[str, list[str]]:
    """Extract user `--settings` from `extra_args` and merge without weakening Weave deny rules."""
    filtered: list[str] = []
    user_payloads: list[dict[str, Any]] = []
    idx = 0
    n = len(extra_args)
    while idx < n:
        arg = extra_args[idx]
        if arg == "--settings":
            if idx + 1 >= n:
                raise ValueError("--settings flag in cli_extra_args requires a value")
            user_payloads.append(_load_user_settings_payload(extra_args[idx + 1]))
            idx += 2
            continue
        if arg.startswith("--settings="):
            user_payloads.append(_load_user_settings_payload(arg.split("=", 1)[1]))
            idx += 1
            continue
        filtered.append(arg)
        idx += 1

    if not user_payloads:
        return json.dumps(dict(weave_settings), separators=(",", ":"), sort_keys=True), filtered

    merged: dict[str, Any] = {}
    user_perms: dict[str, Any] = {}
    user_allow: list[str] = []
    user_deny: list[str] = []

    for payload in user_payloads:
        for k, v in payload.items():
            if k == "permissions" and isinstance(v, Mapping):
                for pk, pv in v.items():
                    if pk == "allow" and isinstance(pv, list):
                        user_allow.extend(str(item) for item in pv)
                    elif pk == "deny" and isinstance(pv, list):
                        user_deny.extend(str(item) for item in pv)
                    else:
                        user_perms[str(pk)] = copy.deepcopy(pv)
            else:
                merged[str(k)] = copy.deepcopy(v)

    if "allowNonWorkspaceAccess" in weave_settings:
        merged["allowNonWorkspaceAccess"] = weave_settings["allowNonWorkspaceAccess"]

    raw_weave_perms = weave_settings.get("permissions")
    weave_perms: Mapping[str, Any] = (
        raw_weave_perms if isinstance(raw_weave_perms, Mapping) else {}
    )
    weave_deny = [str(x) for x in weave_perms.get("deny", [])]
    weave_allow = [str(x) for x in weave_perms.get("allow", [])]

    final_deny: list[str] = []
    for rule in (*weave_deny, *user_deny):
        if rule not in final_deny:
            final_deny.append(rule)
    deny_set = set(final_deny)

    final_perms: dict[str, Any] = dict(user_perms)
    if "allow" in weave_perms or user_allow:
        final_allow: list[str] = []
        for rule in (*weave_allow, *user_allow):
            if rule not in deny_set and rule not in final_allow:
                final_allow.append(rule)
        final_perms["allow"] = final_allow
    final_perms["deny"] = final_deny
    merged["permissions"] = final_perms

    return json.dumps(merged, separators=(",", ":"), sort_keys=True), filtered


def _extract_usage_from_event(
    payload: Mapping[str, Any],
) -> tuple[int, int, int, float, bool, bool]:
    ev_type = str(payload.get("type") or payload.get("event") or "")
    msg_obj = payload.get("message")
    msg_map: Mapping[str, Any] = msg_obj if isinstance(msg_obj, Mapping) else {}
    res_obj = payload.get("result")
    res_map: Mapping[str, Any] = res_obj if isinstance(res_obj, Mapping) else {}
    step_obj = payload.get("step_update")
    step_map: Mapping[str, Any] = step_obj if isinstance(step_obj, Mapping) else {}

    is_cum_tokens = False
    usage = payload.get("usage")
    if isinstance(usage, Mapping):
        if ev_type == "result":
            is_cum_tokens = True
    else:
        usage = msg_map.get("usage")
    if not isinstance(usage, Mapping) and isinstance(res_map.get("usage"), Mapping):
        usage = res_map.get("usage")
        is_cum_tokens = True
    if not isinstance(usage, Mapping) and isinstance(step_map.get("usage"), Mapping):
        usage = step_map.get("usage")

    in_tok = 0
    cached = 0
    out_tok = 0
    if isinstance(usage, Mapping):
        base_in = int(usage.get("input_tokens", usage.get("prompt_tokens", 0)) or 0)
        if "cache_read_input_tokens" in usage or "cache_creation_input_tokens" in usage:
            cache_read_anth = int(usage.get("cache_read_input_tokens", 0) or 0)
            cache_create_anth = int(usage.get("cache_creation_input_tokens", 0) or 0)
            in_tok = base_in + cache_read_anth + cache_create_anth
            cached = cache_read_anth
        else:
            in_tok = base_in
            cached = int(
                usage.get("cached_input_tokens", usage.get("cache_read_tokens", 0)) or 0
            )
        out_tok = int(usage.get("output_tokens", usage.get("completion_tokens", 0)) or 0)

    raw_total_cost = payload.get("total_cost_usd")
    if raw_total_cost is None:
        raw_total_cost = msg_map.get("total_cost_usd")
    if raw_total_cost is None:
        raw_total_cost = res_map.get("total_cost_usd")
    if raw_total_cost is None and isinstance(usage, Mapping):
        raw_total_cost = usage.get("total_cost_usd")
    if (
        isinstance(raw_total_cost, (int, float))
        and not isinstance(raw_total_cost, bool)
        and math.isfinite(raw_total_cost)
    ):
        return in_tok, cached, out_tok, max(0.0, float(raw_total_cost)), True, is_cum_tokens

    raw_cost = payload.get("cost_usd")
    if raw_cost is None:
        raw_cost = msg_map.get("cost_usd")
    if raw_cost is None:
        raw_cost = res_map.get("cost_usd")
    if raw_cost is None and isinstance(usage, Mapping):
        raw_cost = usage.get("cost_usd")
    cost = (
        float(raw_cost)
        if (
            isinstance(raw_cost, (int, float))
            and not isinstance(raw_cost, bool)
            and math.isfinite(raw_cost)
        )
        else 0.0
    )
    return in_tok, cached, out_tok, max(0.0, cost), False, is_cum_tokens


def _extract_text_from_cli_event(payload: Mapping[str, Any]) -> str:
    for key in ("result", "text", "message", "delta"):
        val = payload.get(key)
        if isinstance(val, str) and val:
            return val
    res_obj = payload.get("result")
    if isinstance(res_obj, Mapping):
        for key in ("response", "text", "message"):
            val = res_obj.get(key)
            if isinstance(val, str) and val:
                return val
    step_obj = payload.get("step_update")
    if isinstance(step_obj, Mapping):
        for key in ("text_delta", "text", "message"):
            val = step_obj.get(key)
            if isinstance(val, str) and val:
                return val
    item = payload.get("item")
    if isinstance(item, Mapping):
        for key in ("text", "message"):
            val = item.get(key)
            if isinstance(val, str) and val:
                return val
    content = payload.get("content")
    if content is None:
        msg_obj = payload.get("message")
        if isinstance(msg_obj, Mapping):
            content = msg_obj.get("content")
    if isinstance(content, str) and content:
        return content
    if isinstance(content, list):
        texts = [
            str(b["text"])
            for b in content
            if isinstance(b, Mapping) and isinstance(b.get("text"), str)
        ]
        if texts:
            return "\n".join(texts)
    return ""


class _BaseCliAdapter:
    """Shared streaming NDJSON execution and process-group teardown for external CLI harnesses."""

    _default_binary: str
    _default_session_mode: SessionMode
    _editable_transcript: bool
    _fixed_tier: IsolationTier | None = None

    def __init__(
        self,
        *,
        isolation_tier: IsolationTier | None = None,
        use_llm_relay: bool = False,
    ) -> None:
        if self._fixed_tier is not None:
            effective = self._fixed_tier
        elif isolation_tier is not None:
            effective = isolation_tier
        elif use_llm_relay:
            effective = IsolationTier.TIER_A_STRICT
        else:
            effective = IsolationTier.TIER_B_EXTERNAL_OAUTH
        self._isolation_tier = effective
        self._use_llm_relay = use_llm_relay or (effective == IsolationTier.TIER_A_STRICT)
        self._interrupted = threading.Event()
        self._proc_lock = threading.Lock()
        self._active_proc: subprocess.Popen[bytes] | None = None
        self_ref = weakref.ref(self)

        def _cleanup_on_exit() -> None:
            inst = self_ref()
            if inst is not None:
                inst.interrupt()

        atexit.register(_cleanup_on_exit)

    @property
    def name(self) -> str:
        return self._default_binary

    @property
    def capabilities(self) -> AgentCapabilities:
        return AgentCapabilities(
            editable_transcript=self._editable_transcript,
            default_session_mode=self._default_session_mode,
            isolation_tier=self._isolation_tier,
        )

    def _resolve_binary(self, ctx: AgentContext) -> str:
        if ctx.cli_binary:
            return ctx.cli_binary
        return shutil.which(self._default_binary) or self._default_binary

    def _resolve_effective_tier(self, ctx: AgentContext) -> IsolationTier:
        if self._fixed_tier is not None:
            return self._fixed_tier
        if (
            self._isolation_tier == IsolationTier.TIER_A_STRICT
            or self._use_llm_relay
            or ctx.use_llm_relay
            or ctx.llm_relay_sock is not None
        ):
            return IsolationTier.TIER_A_STRICT
        return IsolationTier.TIER_B_EXTERNAL_OAUTH

    def _cli_prompt(self, ctx: AgentContext) -> str:
        effective_tier = self._resolve_effective_tier(ctx)
        return _build_cli_prompt(
            ctx,
            editable_transcript=self._editable_transcript,
            use_host_paths=(effective_tier == IsolationTier.TIER_B_EXTERNAL_OAUTH),
        )

    def build_command(self, ctx: AgentContext) -> list[str]:
        raise NotImplementedError

    def interrupt(self) -> None:
        """Signal interruption and terminate the active CLI process group."""
        self._interrupted.set()
        with self._proc_lock:
            proc = self._active_proc
        if proc is not None:
            _terminate_process_group(proc)

    def _spawn_process(
        self,
        ctx: AgentContext,
        cmd: list[str],
        effective_tier: IsolationTier,
    ) -> subprocess.Popen[bytes]:
        if effective_tier == IsolationTier.TIER_A_STRICT:
            if ctx.sandbox is None:
                raise ValueError(
                    f"{self.name} in tier_a_strict requires a Zone 2 SandboxBackend on ctx.sandbox"
                )
            if ctx.llm_relay_sock is None:
                raise ValueError(
                    f"{self.name} in tier_a_strict requires host llm_relay_sock "
                    "on ctx.llm_relay_sock"
                )
            spec = build_zone2_sandbox_spec(
                ctx,
                cmd,
                include_llm_relay=True,
                extra_env=ctx.cli_env,
            )
            return ctx.sandbox.popen(
                spec,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )

        worktree = ctx.worktree_dir.expanduser().resolve()
        worktree.mkdir(parents=True, exist_ok=True)
        return subprocess.Popen(
            list(cmd),
            cwd=str(worktree),
            env=build_host_cli_env(ctx, harness=self.name),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            start_new_session=True,
        )

    def run_session(
        self,
        ctx: AgentContext,
        on_event: EventCallback | None = None,
    ) -> SessionResult:
        self._interrupted.clear()
        started = time.monotonic()
        effective_tier = self._resolve_effective_tier(ctx)
        cmd = self.build_command(ctx)

        emit_turn_event(
            on_event,
            event_type="session_started",
            ctx=ctx,
            isolation_tier=effective_tier,
            message=f"Starting {self.name} CLI session",
            data={"argv": cmd},
        )

        proc = self._spawn_process(ctx, cmd, effective_tier)
        with self._proc_lock:
            self._active_proc = proc
            already_interrupted = self._interrupted.is_set()
        if already_interrupted:
            _terminate_process_group(proc)

        stderr_chunks: list[bytes] = []

        def _drain_stderr() -> None:
            if proc.stderr is None:
                return
            try:
                while chunk := proc.stderr.read(65536):
                    stderr_chunks.append(chunk)
            except OSError:
                return

        stderr_thread = threading.Thread(target=_drain_stderr, daemon=True)
        stderr_thread.start()

        turns = 0
        tokens_in = 0
        tokens_cached = 0
        tokens_out = 0
        api_cost_usd = 0.0
        final_text = ""

        try:
            if proc.stdout is not None:
                for raw_line in iter(proc.stdout.readline, b""):
                    line = raw_line.decode("utf-8", errors="replace").strip()
                    if not line:
                        continue
                    try:
                        parsed = json.loads(line)
                    except json.JSONDecodeError:
                        emit_turn_event(
                            on_event,
                            event_type="cli_output",
                            ctx=ctx,
                            isolation_tier=effective_tier,
                            turn_index=turns,
                            message=line,
                        )
                        continue

                    if not isinstance(parsed, dict):
                        continue

                    ev_type = str(parsed.get("type") or parsed.get("event") or "cli_event")
                    ev_text = _extract_text_from_cli_event(parsed)
                    if ev_text:
                        final_text = ev_text

                    in_t, cached_t, out_t, cost_t, is_cum_cost, is_cum_tokens = (
                        _extract_usage_from_event(parsed)
                    )
                    if in_t or cached_t or out_t or cost_t:
                        if is_cum_tokens:
                            tokens_in = max(tokens_in, in_t)
                            tokens_cached = max(tokens_cached, cached_t)
                            tokens_out = max(tokens_out, out_t)
                        else:
                            tokens_in += in_t
                            tokens_cached += cached_t
                            tokens_out += out_t
                        if is_cum_cost:
                            api_cost_usd = max(api_cost_usd, cost_t)
                        else:
                            api_cost_usd += cost_t

                    step_obj = parsed.get("step_update")
                    if ev_type in {"assistant", "turn.completed", "message"} or (
                        ev_type == "step_update"
                        and isinstance(step_obj, Mapping)
                        and step_obj.get("state") == "DONE"
                    ):
                        turns += 1
                    elif ev_type == "result":
                        raw_num_turns = parsed.get("num_turns")
                        if (
                            isinstance(raw_num_turns, int)
                            and not isinstance(raw_num_turns, bool)
                            and raw_num_turns > 0
                        ):
                            turns = max(turns, raw_num_turns)
                        elif turns == 0:
                            turns = 1

                    emit_turn_event(
                        on_event,
                        event_type=ev_type,
                        ctx=ctx,
                        isolation_tier=effective_tier,
                        turn_index=turns,
                        message=ev_text,
                        data=parsed,
                    )

            rc = proc.wait()
            stderr_thread.join(timeout=2.0)
        finally:
            with self._proc_lock:
                self._active_proc = None

        stderr_text = b"".join(stderr_chunks).decode("utf-8", errors="replace").strip()
        elapsed = max(0.0, time.monotonic() - started)

        if self._interrupted.is_set():
            emit_turn_event(
                on_event,
                event_type="session_interrupted",
                ctx=ctx,
                isolation_tier=effective_tier,
                turn_index=turns,
                message=f"{self.name} interrupted",
            )
            return SessionResult(
                adapter_name=self.name,
                isolation_tier=effective_tier,
                session_mode=ctx.session_mode,
                status="interrupted",
                returncode=rc if rc != 0 else 130,
                turns=turns,
                final_text=final_text,
                tokens_in=tokens_in,
                tokens_cached=tokens_cached,
                tokens_out=tokens_out,
                api_cost_usd=api_cost_usd,
                elapsed_s=elapsed,
            )

        if rc != 0:
            err_msg = stderr_text[-1000:] if stderr_text else f"{self.name} exited with code {rc}"
            emit_turn_event(
                on_event,
                event_type="session_error",
                ctx=ctx,
                isolation_tier=effective_tier,
                turn_index=turns,
                message=err_msg,
                data={"returncode": rc},
            )
            return SessionResult(
                adapter_name=self.name,
                isolation_tier=effective_tier,
                session_mode=ctx.session_mode,
                status="error",
                returncode=rc,
                turns=turns,
                final_text=final_text,
                tokens_in=tokens_in,
                tokens_cached=tokens_cached,
                tokens_out=tokens_out,
                api_cost_usd=api_cost_usd,
                elapsed_s=elapsed,
                error=err_msg,
            )

        emit_turn_event(
            on_event,
            event_type="session_completed",
            ctx=ctx,
            isolation_tier=effective_tier,
            turn_index=turns,
            message=final_text,
        )
        return SessionResult(
            adapter_name=self.name,
            isolation_tier=effective_tier,
            session_mode=ctx.session_mode,
            status="completed",
            returncode=0,
            turns=turns,
            final_text=final_text,
            tokens_in=tokens_in,
            tokens_cached=tokens_cached,
            tokens_out=tokens_out,
            api_cost_usd=api_cost_usd,
            elapsed_s=elapsed,
        )


AGY_TIER_B_CLEANROOM_CAVEAT = (
    "Tier B (`agy` external OAuth CLI) blocks tool reads of Zone 1 and user customization dirs, "
    "but host-loaded `agy` startup hooks/plugins cannot be suppressed without upstream CLI "
    "support; use a `tier_a_strict` adapter (e.g. `freehand_api`) for strict clean-room isolation."
)


class AgyAdapter(_BaseCliAdapter):
    """External `agy` OAuth CLI adapter (`tier_b_external_oauth`, zero print timeout).

    Tier B isolation passes `--disable-slash-commands` and explicit `permissions.deny` rules
    blocking tool reads of Zone 1 files, `~/.gemini`, `~/.agents`, `~/.claude`, and external
    skill/plugin directories. Note: host-loaded `agy` startup hooks/plugins cannot be fully
    suppressed without upstream CLI support; use `tier_a_strict` for strict clean-room isolation.
    """

    _default_binary = "agy"
    _default_session_mode: SessionMode = "episodic"
    _editable_transcript = False
    _fixed_tier = IsolationTier.TIER_B_EXTERNAL_OAUTH

    def run_session(
        self,
        ctx: AgentContext,
        on_event: EventCallback | None = None,
    ) -> SessionResult:
        if on_event is None:
            return super().run_session(ctx, on_event=None)

        noticed = False

        def _wrapped_on_event(ev: TurnEvent) -> None:
            nonlocal noticed
            on_event(ev)
            if not noticed and ev.event_type == "session_started":
                noticed = True
                emit_turn_event(
                    on_event,
                    event_type="isolation_notice",
                    ctx=ctx,
                    isolation_tier=self._fixed_tier,
                    turn_index=None,
                    message=AGY_TIER_B_CLEANROOM_CAVEAT,
                    data={"adapter": self.name, "caveat": "host_startup_hooks_unsuppressible"},
                )

        return super().run_session(ctx, on_event=_wrapped_on_event)

    def build_command(self, ctx: AgentContext) -> list[str]:
        merged_settings_json, filtered_extra = _merge_cli_settings(
            ctx.cli_extra_args, _build_agy_settings_dict(ctx)
        )
        argv = [
            self._resolve_binary(ctx),
            "--print-timeout",
            "0",
            "--output-format",
            "stream-json",
            "--sandbox",
            "--mode",
            "auto",
            "--dangerously-skip-permissions",
        ]
        if not _has_cli_flag(filtered_extra, "--disable-slash-commands"):
            argv.append("--disable-slash-commands")
        argv.extend(["--settings", merged_settings_json])
        if ctx.model and not _has_cli_flag(filtered_extra, "--model"):
            argv.extend(["--model", ctx.model])
        for directory in _collect_readable_lab_dirs(ctx):
            argv.extend(["--add-dir", str(directory)])
        argv.extend(filtered_extra)
        argv.extend(["-p", self._cli_prompt(ctx)])
        return argv


class ClaudeCodeAdapter(_BaseCliAdapter):
    """External `claude` CLI adapter (`tier_b_external_oauth`, or `tier_a_strict` with relay)."""

    _default_binary = "claude"
    _default_session_mode: SessionMode = "episodic"
    _editable_transcript = False

    def build_command(self, ctx: AgentContext) -> list[str]:
        effective_tier = self._resolve_effective_tier(ctx)
        argv = [
            self._resolve_binary(ctx),
            "-p",
            self._cli_prompt(ctx),
            "--output-format",
            "stream-json",
            "--verbose",
        ]
        if effective_tier == IsolationTier.TIER_A_STRICT:
            if ctx.model and not _has_cli_flag(ctx.cli_extra_args, "--model"):
                argv.extend(["--model", ctx.model])
            if ctx.max_turns is not None and not _has_cli_flag(ctx.cli_extra_args, "--max-turns"):
                argv.extend(["--max-turns", str(ctx.max_turns)])
            if not _has_cli_flag(
                ctx.cli_extra_args, "--dangerously-skip-permissions", "--permission-mode"
            ):
                argv.append("--dangerously-skip-permissions")
            argv.extend(ctx.cli_extra_args)
            return argv

        merged_settings_json, filtered_extra = _merge_cli_settings(
            ctx.cli_extra_args, _build_claude_settings_dict(ctx)
        )
        if ctx.model and not _has_cli_flag(filtered_extra, "--model"):
            argv.extend(["--model", ctx.model])
        if ctx.max_turns is not None and not _has_cli_flag(filtered_extra, "--max-turns"):
            argv.extend(["--max-turns", str(ctx.max_turns)])
        argv.extend(["--settings", merged_settings_json])
        for directory in _collect_readable_lab_dirs(ctx):
            argv.extend(["--add-dir", str(directory)])
        argv.extend(filtered_extra)
        return argv


class CodexAdapter(_BaseCliAdapter):
    """External `codex` CLI adapter (`tier_b_external_oauth`, or `tier_a_strict` with relay)."""

    _default_binary = "codex"
    _default_session_mode: SessionMode = "episodic"
    _editable_transcript = False

    def build_command(self, ctx: AgentContext) -> list[str]:
        effective_tier = self._resolve_effective_tier(ctx)
        argv = [self._resolve_binary(ctx), "exec", "--json"]
        if ctx.model and not _has_cli_flag(ctx.cli_extra_args, "--model", "-m"):
            argv.extend(["--model", ctx.model])
        if effective_tier == IsolationTier.TIER_A_STRICT:
            argv.extend(["--cd", "/workspace"])
        else:
            # Validate containment of configured lab dirs without passing `--add-dir`:
            # Codex `--add-dir` grants *writable* access under `--sandbox workspace-write`.
            _collect_readable_lab_dirs(ctx)
            argv.extend(
                [
                    "--sandbox",
                    "workspace-write",
                    "--cd",
                    str(ctx.worktree_dir.expanduser().resolve()),
                ]
            )
        argv.extend(ctx.cli_extra_args)
        argv.extend(["--", self._cli_prompt(ctx)])
        return argv


class FreehandCliAdapter(_BaseCliAdapter):
    """External `freehand` CLI adapter running inside Zone 2 paired with `llm_relay.sock`."""

    _default_binary = "freehand"
    _default_session_mode: SessionMode = "continuous"
    _editable_transcript = True
    _fixed_tier = IsolationTier.TIER_A_STRICT

    def build_command(self, ctx: AgentContext) -> list[str]:
        return [
            self._resolve_binary(ctx),
            "-p",
            self._cli_prompt(ctx),
            "--output-format",
            "stream-json",
            *ctx.cli_extra_args,
        ]


__all__ = [
    "AgyAdapter",
    "ClaudeCodeAdapter",
    "CodexAdapter",
    "FreehandCliAdapter",
]
