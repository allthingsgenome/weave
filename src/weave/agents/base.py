"""Core agent adapter protocol, capabilities, runtime context, and Zone 2 sandbox helpers."""

from __future__ import annotations

import os
import shlex
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field

from weave.paths import PathContainmentError, SymlinkViolationError, validate_branch_id
from weave.sandbox.base import MountSpec, ResourceLimits, SandboxBackend, SandboxSpec
from weave.types import IsolationTier, TurnEvent

SessionMode = Literal["continuous", "episodic"]
PhaseMode = Literal["baseline", "research"]
EventCallback = Callable[[TurnEvent], None]

_SECRET_ENV_NAMES: frozenset[str] = frozenset(
    {
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
        "GEMINI_API_KEY",
        "GOOGLE_API_KEY",
        "AZURE_OPENAI_API_KEY",
        "WEAVE_API_KEY",
        "LLM_API_KEY",
    }
)

_ZONE2_RELAY_RUNNER = """\
import json, os, signal, subprocess, sys, tempfile, time
from pathlib import Path

cfg = json.loads(sys.argv[1])
cmd = sys.argv[2:]
child_env = dict(os.environ)
relay_procs = []
child_proc = None

def _shutdown(_signum=None, _frame=None):
    if child_proc is not None and child_proc.poll() is None:
        child_proc.terminate()

signal.signal(signal.SIGTERM, _shutdown)
signal.signal(signal.SIGINT, _shutdown)

try:
    with tempfile.TemporaryDirectory(prefix="weave_relay_", dir="/tmp") as tmp_dir:
        tmp_root = Path(tmp_dir)
        net_relay_script = cfg.get("net_relay_script")
        for item in cfg.get("relays", []):
            kind = item["kind"]
            uds = item["uds"]
            port_file = tmp_root / f"{kind}.port"
            relay_cmd = (
                [sys.executable, net_relay_script, "--uds", uds, "--port-file", str(port_file)]
                if net_relay_script and os.path.isfile(net_relay_script)
                else [
                    sys.executable,
                    "-m",
                    "weave.sandbox.net_relay",
                    "--uds",
                    uds,
                    "--port-file",
                    str(port_file),
                ]
            )
            proc = subprocess.Popen(
                relay_cmd,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            relay_procs.append(proc)
            deadline = time.monotonic() + 5.0
            while not port_file.is_file() and time.monotonic() < deadline:
                if proc.poll() is not None:
                    raise RuntimeError(f"net_relay for {kind} exited early with {proc.returncode}")
                time.sleep(0.02)
            if not port_file.is_file():
                raise TimeoutError(f"Timed out waiting for net_relay {kind} port file")
            port = int(port_file.read_text(encoding="utf-8").strip())
            if kind == "egress":
                proxy_url = f"http://127.0.0.1:{port}"
                child_env["HTTP_PROXY"] = proxy_url
                child_env["HTTPS_PROXY"] = proxy_url
                child_env["http_proxy"] = proxy_url
                child_env["https_proxy"] = proxy_url
                child_env["NO_PROXY"] = "127.0.0.1,localhost"
                child_env["no_proxy"] = "127.0.0.1,localhost"
            elif kind == "llm_relay":
                base_url = f"http://127.0.0.1:{port}"
                child_env["WEAVE_LLM_RELAY_URL"] = base_url
                child_env["OPENAI_BASE_URL"] = f"{base_url}/v1"
                child_env["OPENAI_API_BASE"] = f"{base_url}/v1"
                child_env["ANTHROPIC_BASE_URL"] = base_url
                child_env["GOOGLE_GEMINI_BASE_URL"] = base_url
                child_env["OPENAI_API_KEY"] = "weave-llm-relay-dummy"
                child_env["ANTHROPIC_API_KEY"] = "weave-llm-relay-dummy"
                child_env["GEMINI_API_KEY"] = "weave-llm-relay-dummy"
        child_proc = subprocess.Popen(cmd, env=child_env)
        rc = child_proc.wait()
        raise SystemExit(rc)
finally:
    for p in relay_procs:
        if p.poll() is None:
            p.terminate()
    for p in relay_procs:
        try:
            p.wait(timeout=2.0)
        except Exception:
            p.kill()
"""


@dataclass(frozen=True)
class AgentCapabilities:
    """Declared runtime capabilities and isolation guarantees of an `AgentAdapter`."""

    editable_transcript: bool = False
    default_session_mode: SessionMode = "episodic"
    isolation_tier: IsolationTier = IsolationTier.TIER_B_EXTERNAL_OAUTH


@dataclass(frozen=True)
class MeterSnapshot:
    """Point-in-time factual resource and evaluation telemetry for the `[weave]` footer."""

    turn: int = 0
    max_turns: int | None = None
    context_tokens: int = 0
    context_window_tokens: int | None = None
    tokens_in: int = 0
    tokens_cached: int = 0
    tokens_out: int = 0
    api_cost_usd: float = 0.0
    compute_used: float = 0.0
    compute_limit: float = 0.0
    budget_unit: str = "ccu"
    val_evals_used: int = 0
    max_val_evals: int = 0
    elapsed_s: float = 0.0
    time_limit_s: float | None = None
    phase: PhaseMode = "research"
    best_score: float | None = None
    primary_metric: str | None = None
    backend: str | None = None
    gpu_shape: str | None = None
    steering_note_count: int = 0
    latest_steering_note_at: str | None = None
    steering_notes_path: str | None = None


@dataclass
class AgentContext:
    """Execution context handed by the lab daemon/engine to an `AgentAdapter` session."""

    lab_id: str
    session_mode: SessionMode
    worktree_dir: Path
    host_state_dir: Path
    phase: PhaseMode = "research"
    train_data_dir: Path | None = None
    records_dir: Path | None = None
    task_brief_path: Path | None = None
    compute_docs_dir: Path | None = None
    val_inputs_dir: Path | None = None
    broker_sock: Path | None = None
    broker_token: str | None = None
    egress_sock: Path | None = None
    llm_relay_sock: Path | None = None
    sandbox: SandboxBackend | None = None
    limits: ResourceLimits | None = None
    scratch_dir: Path | None = None
    editable_transcript: bool = True
    episode_id: int | None = None
    max_turns: int | None = None
    default_bash_timeout_s: int = 120
    tool_output_max_chars: int = 40_000
    user_prompt: str | None = None
    extra_system_context: str | None = None
    system_prompt_override: str | None = None
    lab_home: Path | None = None
    branch_id: str | None = None
    shared_memory_dir: Path | None = None
    branch_memory_dirs: dict[str, Path] = field(default_factory=dict)
    parent_code_dirs: dict[str, Path] = field(default_factory=dict)
    priors_dir: Path | None = None
    provider: str = "openai"
    model: str | None = None
    api_base: str | None = None
    api_key: str | None = None
    api_headers: dict[str, str] = field(default_factory=dict)
    llm_client: Any | None = None
    request_timeout_s: float = 300.0
    context_window_tokens: int | None = None
    cli_binary: str | None = None
    cli_extra_args: list[str] = field(default_factory=list)
    cli_env: dict[str, str] = field(default_factory=dict)
    use_llm_relay: bool = False
    initial_meter: MeterSnapshot | None = None
    meter_provider: Callable[[], MeterSnapshot] | None = None
    lab_env: dict[str, str] = field(default_factory=dict)
    baseline_budget_min: int | None = None
    baseline_max_evals: int | None = None

    def __post_init__(self) -> None:
        if not self.lab_id or not self.lab_id.strip():
            raise ValueError("AgentContext.lab_id must be a non-empty string")
        resolved_ws = self.worktree_dir.expanduser().resolve()
        resolved_state = self.host_state_dir.expanduser().resolve()
        if resolved_state.is_relative_to(resolved_ws):
            raise PathContainmentError(
                f"Zone 1 host_state_dir {resolved_state} cannot reside inside "
                f"Zone 2 worktree_dir {resolved_ws}"
            )
        if self.default_bash_timeout_s < 1 or self.default_bash_timeout_s > 86400:
            raise ValueError(
                f"default_bash_timeout_s must be in 1..86400, got {self.default_bash_timeout_s}"
            )
        if self.tool_output_max_chars < 100:
            raise ValueError(
                f"tool_output_max_chars must be >= 100, got {self.tool_output_max_chars}"
            )
        if self.max_turns is not None and self.max_turns < 1:
            raise ValueError(f"max_turns must be >= 1 when set, got {self.max_turns}")
        if self.branch_id is not None:
            validate_branch_id(self.branch_id)


class SessionResult(BaseModel):
    """Completed outcome and telemetry summary returned by `AgentAdapter.run_session`."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    adapter_name: str = Field(min_length=1)
    isolation_tier: IsolationTier
    session_mode: SessionMode
    status: Literal["completed", "interrupted", "max_turns", "error"]
    returncode: int = 0
    turns: int = Field(default=0, ge=0)
    final_text: str = ""
    tokens_in: int = Field(default=0, ge=0)
    tokens_cached: int = Field(default=0, ge=0)
    tokens_out: int = Field(default=0, ge=0)
    api_cost_usd: float = Field(default=0.0, ge=0.0)
    elapsed_s: float = Field(default=0.0, ge=0.0)
    transcript_path: Path | None = None
    calltrace_path: Path | None = None
    error: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


@runtime_checkable
class AgentAdapter(Protocol):
    """Harness-agnostic runtime protocol for built-in and external CLI research agents."""

    @property
    def name(self) -> str: ...

    @property
    def capabilities(self) -> AgentCapabilities: ...

    def run_session(
        self,
        ctx: AgentContext,
        on_event: EventCallback | None = None,
    ) -> SessionResult: ...

    def interrupt(self) -> None: ...


def emit_turn_event(
    on_event: EventCallback | None,
    *,
    event_type: str,
    ctx: AgentContext,
    isolation_tier: IsolationTier,
    turn_index: int | None = None,
    message: str = "",
    data: dict[str, Any] | None = None,
) -> None:
    """Safely build and dispatch a `TurnEvent` when a listener callback is provided."""
    if on_event is None:
        return
    on_event(
        TurnEvent(
            event_type=event_type,
            lab_id=ctx.lab_id,
            episode_id=ctx.episode_id,
            turn_index=turn_index,
            isolation_tier=isolation_tier,
            message=message,
            data=data or {},
        )
    )


def build_zone2_mounts(
    ctx: AgentContext,
    *,
    include_llm_relay: bool = False,
) -> list[MountSpec]:
    """Construct strict Zone 2 bind mounts (`worktree` rw, lab docs/data/records ro, sockets)."""
    mounts: list[MountSpec] = [
        MountSpec(host_path=ctx.worktree_dir, container_path="/workspace", read_only=False)
    ]
    git_pointer = ctx.worktree_dir / ".git"
    if git_pointer.is_file() and not os.path.islink(git_pointer):
        mounts.append(
            MountSpec(
                host_path=Path("/dev/null"),
                container_path="/workspace/.git",
                read_only=True,
            )
        )
    if ctx.train_data_dir is not None:
        mounts.append(
            MountSpec(
                host_path=ctx.train_data_dir,
                container_path="/lab/data/train",
                read_only=True,
            )
        )
    if ctx.val_inputs_dir is not None:
        mounts.append(
            MountSpec(
                host_path=ctx.val_inputs_dir,
                container_path="/lab/data/val_inputs",
                read_only=True,
            )
        )
    if ctx.records_dir is not None:
        mounts.append(
            MountSpec(host_path=ctx.records_dir, container_path="/lab/records", read_only=True)
        )
    if ctx.task_brief_path is not None:
        brief_target = "/lab/task" if ctx.task_brief_path.is_dir() else "/lab/task/brief.md"
        mounts.append(
            MountSpec(host_path=ctx.task_brief_path, container_path=brief_target, read_only=True)
        )
    if ctx.compute_docs_dir is not None:
        docs_target = (
            "/lab/compute/README.md" if ctx.compute_docs_dir.is_file() else "/lab/compute"
        )
        mounts.append(
            MountSpec(host_path=ctx.compute_docs_dir, container_path=docs_target, read_only=True)
        )
    if ctx.shared_memory_dir is not None:
        shared_dir = ctx.shared_memory_dir.expanduser()
        if not os.path.islink(shared_dir) and shared_dir.is_dir():
            mounts.append(
                MountSpec(
                    host_path=shared_dir.resolve(),
                    container_path="/lab/shared_memory",
                    read_only=True,
                )
            )
    for bid, mem_dir in sorted(ctx.branch_memory_dirs.items()):
        safe_bid = validate_branch_id(bid)
        expanded_mem = mem_dir.expanduser()
        if not os.path.islink(expanded_mem) and expanded_mem.is_dir():
            mounts.append(
                MountSpec(
                    host_path=expanded_mem.resolve(),
                    container_path=f"/lab/branches/{safe_bid}/memory",
                    read_only=True,
                )
            )
    for parent_id, pdir in sorted(ctx.parent_code_dirs.items()):
        safe_pid = validate_branch_id(parent_id)
        expanded_parent = pdir.expanduser()
        if os.path.islink(expanded_parent):
            raise SymlinkViolationError(
                f"Symlink disallowed for parent_code_dirs[{safe_pid!r}]: {expanded_parent}"
            )
        if expanded_parent.is_dir():
            mounts.append(
                MountSpec(
                    host_path=expanded_parent.resolve(),
                    container_path=f"/lab/parents/{safe_pid}",
                    read_only=True,
                )
            )
    if ctx.priors_dir is not None:
        expanded_priors = ctx.priors_dir.expanduser()
        if os.path.islink(expanded_priors):
            raise SymlinkViolationError(
                f"Symlink disallowed for priors_dir: {expanded_priors}"
            )
        if expanded_priors.is_dir():
            mounts.append(
                MountSpec(
                    host_path=expanded_priors.resolve(),
                    container_path="/lab/priors",
                    read_only=True,
                )
            )
    if ctx.broker_sock is not None:
        mounts.append(
            MountSpec(
                host_path=ctx.broker_sock,
                container_path="/run/weave/broker.sock",
                read_only=False,
            )
        )
    if include_llm_relay and ctx.llm_relay_sock is not None:
        mounts.append(
            MountSpec(
                host_path=ctx.llm_relay_sock,
                container_path="/run/weave/llm_relay.sock",
                read_only=False,
            )
        )
    return mounts


def build_zone2_env(
    ctx: AgentContext,
    *,
    extra: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Build sanitized Zone 2 environment excluding all host LLM API keys."""
    env: dict[str, str] = {
        "WEAVE_LAB_ID": ctx.lab_id,
        "WEAVE_SESSION_MODE": ctx.session_mode,
        "WEAVE_PHASE": ctx.phase,
    }
    if ctx.broker_sock is not None:
        env["WEAVE_BROKER_SOCK"] = "/run/weave/broker.sock"
    if ctx.broker_token is not None:
        env["WEAVE_BROKER_TOKEN"] = ctx.broker_token

    for source in (ctx.lab_env, extra or {}):
        for key, value in source.items():
            if key.upper() in _SECRET_ENV_NAMES:
                continue
            if ctx.api_key and ctx.api_key in value:
                continue
            env[key] = value
    return env


def wrap_zone2_relay_command(
    cmd: Sequence[str],
    *,
    has_egress: bool,
    has_llm_relay: bool,
    python_exe: str | None = None,
) -> list[str]:
    """Wrap a Zone 2 command with loopback `net_relay` bridges when UDS sockets are present."""
    relays: list[dict[str, str]] = []
    if has_egress:
        relays.append({"kind": "egress", "uds": "/run/weave/egress.sock"})
    if has_llm_relay:
        relays.append({"kind": "llm_relay", "uds": "/run/weave/llm_relay.sock"})
    if not relays:
        return list(cmd)
    import json

    cfg: dict[str, Any] = {"relays": relays}
    if python_exe is None:
        net_relay_py = Path(__file__).resolve().parent.parent / "sandbox" / "net_relay.py"
        if net_relay_py.is_file():
            cfg["net_relay_script"] = str(net_relay_py)
    cfg_json = json.dumps(cfg, separators=(",", ":"))
    exe = python_exe if python_exe is not None else sys.executable
    return [exe, "-c", _ZONE2_RELAY_RUNNER, cfg_json, *cmd]


def build_zone2_sandbox_spec(
    ctx: AgentContext,
    cmd: Sequence[str],
    *,
    include_llm_relay: bool = False,
    extra_env: Mapping[str, str] | None = None,
) -> SandboxSpec:
    """Assemble a complete fail-closed `SandboxSpec` for Zone 2 execution."""
    has_llm_relay = include_llm_relay and ctx.llm_relay_sock is not None
    has_egress = ctx.egress_sock is not None
    relay_python = (
        "python3"
        if ctx.sandbox is not None and getattr(ctx.sandbox, "name", None) == "apptainer"
        else None
    )
    wrapped_cmd = wrap_zone2_relay_command(
        cmd,
        has_egress=has_egress,
        has_llm_relay=has_llm_relay,
        python_exe=relay_python,
    )
    return SandboxSpec(
        cmd=wrapped_cmd,
        cwd="/workspace",
        mounts=build_zone2_mounts(ctx, include_llm_relay=has_llm_relay),
        env=build_zone2_env(ctx, extra=extra_env),
        network_none=True,
        egress_sock=ctx.egress_sock,
        scratch_dir=ctx.scratch_dir,
        limits=ctx.limits,
    )


_HOST_CLI_BASELINE_ENV_KEYS: tuple[str, ...] = (
    "PATH",
    "HOME",
    "USER",
    "LOGNAME",
    "SHELL",
    "TERM",
    "COLORTERM",
    "LANG",
    "LC_ALL",
    "LC_CTYPE",
    "LC_MESSAGES",
    "TZ",
    "TMPDIR",
    "TEMP",
    "TMP",
    "XDG_CONFIG_HOME",
    "XDG_DATA_HOME",
    "XDG_STATE_HOME",
    "XDG_CACHE_HOME",
    "XDG_RUNTIME_DIR",
    "SSL_CERT_FILE",
    "SSL_CERT_DIR",
    "REQUESTS_CA_BUNDLE",
    "NODE_EXTRA_CA_CERTS",
    "NO_COLOR",
    "FORCE_COLOR",
    "CI",
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "NO_PROXY",
    "http_proxy",
    "https_proxy",
    "no_proxy",
)

_HOST_CLI_HARNESS_ENV_KEYS: dict[str, tuple[str, ...]] = {
    "agy": (
        "GEMINI_API_KEY",
        "GOOGLE_API_KEY",
        "GOOGLE_CLOUD_PROJECT",
        "GOOGLE_CLOUD_LOCATION",
        "GOOGLE_APPLICATION_CREDENTIALS",
        "CLOUDSDK_CORE_PROJECT",
        "CLOUDSDK_AUTH_ACCESS_TOKEN_FILE",
        "AGY_CONFIG_DIR",
    ),
    "claude": (
        "ANTHROPIC_API_KEY",
        "CLAUDE_CONFIG_DIR",
    ),
    "codex": (
        "OPENAI_API_KEY",
        "OPENAI_BASE_URL",
        "OPENAI_ORG_ID",
        "OPENAI_PROJECT_ID",
        "CODEX_HOME",
    ),
}


def build_host_cli_env(
    ctx: AgentContext,
    *,
    extra: Mapping[str, str] | None = None,
    harness: str | None = None,
) -> dict[str, str]:
    """Construct allowlisted host environment for Tier B external OAuth CLI subprocesses."""
    allowed_keys: set[str] = set(_HOST_CLI_BASELINE_ENV_KEYS)
    if harness:
        allowed_keys.update(_HOST_CLI_HARNESS_ENV_KEYS.get(harness.strip().lower(), ()))

    env: dict[str, str] = {}
    for key in allowed_keys:
        val = os.environ.get(key)
        if val is not None:
            env[key] = val

    py_bin_dir = str(Path(sys.executable).resolve().parent)
    existing_path = env.get("PATH", "")
    path_parts = [p for p in existing_path.split(os.pathsep) if p]
    if not path_parts or path_parts[0] != py_bin_dir:
        env["PATH"] = os.pathsep.join([py_bin_dir, *path_parts])
    env["WEAVE_LAB_ID"] = ctx.lab_id
    env["WEAVE_SESSION_MODE"] = ctx.session_mode
    env["WEAVE_PHASE"] = ctx.phase
    if ctx.broker_sock is not None:
        env["WEAVE_BROKER_SOCK"] = str(ctx.broker_sock)
    if ctx.broker_token is not None:
        env["WEAVE_BROKER_TOKEN"] = ctx.broker_token
    env.update(ctx.lab_env)
    env.update(ctx.cli_env)
    if extra:
        env.update(extra)
    return env


def _prompt_contains_block(prompt: str, text: str) -> bool:
    """Return True if `text` already appears as a standalone paragraph block in `prompt`."""
    needle = text.strip()
    if not needle:
        return False
    if prompt == needle:
        return True
    return (
        f"\n\n{needle}\n\n" in prompt
        or prompt.startswith(f"{needle}\n\n")
        or prompt.endswith(f"\n\n{needle}")
    )


def format_shell_command(cmd: Sequence[str]) -> str:
    """Format argv cleanly for diagnostic logs without exposing secrets."""
    return " ".join(shlex.quote(tok) for tok in cmd)


__all__ = [
    "AgentAdapter",
    "AgentCapabilities",
    "AgentContext",
    "EventCallback",
    "MeterSnapshot",
    "PhaseMode",
    "SessionMode",
    "SessionResult",
    "build_host_cli_env",
    "build_zone2_env",
    "build_zone2_mounts",
    "build_zone2_sandbox_spec",
    "emit_turn_event",
    "format_shell_command",
    "wrap_zone2_relay_command",
]
