"""Operator and sandboxed-agent Typer CLI (`weave`)."""

from __future__ import annotations

import contextlib
import errno
import inspect
import json
import math
import os
import posixpath
import re
import shutil
import signal
import socket
import sqlite3
import stat
import subprocess
import sys
import threading
import uuid
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Any, BinaryIO, cast
from urllib.parse import urlsplit

import numpy as np
import typer
import yaml
from rich.console import Console
from rich.table import Table

import weave.lab.engine as _engine_mod
from weave.agents.cli_harnesses import AGY_TIER_B_CLEANROOM_CAVEAT
from weave.agents.registry import list_agents
from weave.cli.client import BrokerClient, BrokerClientError
from weave.cli.reporting import (
    _open_ro_sqlite,
    _ro_table_names,
    build_campaign_report_data,
    build_lab_status_payload,
    render_baseline_summary,
    render_campaign_report_json,
    render_campaign_report_markdown,
    render_campaign_summary,
    render_catalog_entry,
    render_catalog_list,
    render_decision_record,
    render_doctor_report,
    render_ensemble_spec,
    render_eval_receipt,
    render_init_summary,
    render_portfolio_table,
    render_reap_report,
    render_sealed_ensemble_report,
    render_sealed_test_report,
    render_status_panel,
)
from weave.connectors.base import ComputeConnector
from weave.connectors.colab import resolve_colab_budget_script, resolve_colab_sif
from weave.connectors.registry import get_connector, list_connectors
from weave.lab._uds import _MAX_UDS_PATH_BYTES
from weave.lab.broker import LabControlClient
from weave.lab.catalog import (
    inspect_catalog_entry,
    list_catalog_entries,
    publish_lab_to_catalog,
    remove_catalog_entry,
    stage_catalog_priors_for_lab,
)
from weave.lab.db import GlobalLeaseDB, LabDB
from weave.lab.distill import (
    materialize_augmented_teacher_targets,
    materialize_teacher_targets,
)
from weave.lab.engine import CampaignEngine, LabDaemon, amend_lab_budget
from weave.lab.ensemble import (
    build_diversity_ensemble,
    build_multi_lab_diversity_ensemble,
    load_ensemble_spec,
)
from weave.lab.leases import LeaseManager
from weave.lab.ledger import LedgerStore, verify_lab_integrity
from weave.lab.workspace import WorkspaceManager
from weave.paths import (
    LabPaths,
    PathContainmentError,
    SymlinkViolationError,
    assert_no_symlinks,
    atomic_write_text,
    default_catalog_dir,
    default_weave_home,
    hash_directory_tree,
)
from weave.sandbox import (
    ApptainerSandbox,
    BwrapSandbox,
    MountSpec,
    SandboxMountError,
    SandboxSpec,
    is_systemd_run_available,
    select_sandbox_backend,
    validate_mounts_forbid_host_tmp,
)
from weave.sandbox.base import _FORBIDDEN_TMP_ROOTS
from weave.tasks.base import (
    DatasetBundle,
    resolve_metric_direction,
    resolve_task_default_primary_metric,
)
from weave.tasks.registry import get_task, list_tasks
from weave.types import (
    CampaignPolicy,
    DecisionAction,
    EgressProfile,
    EvalIsolationMode,
    EvalLimits,
    ExplorationMode,
    FeedbackMode,
    LeaseRecord,
    LeaseState,
    PortfolioSchedule,
    parse_gpu_pool,
)
from weave.web.server import start_web_server

_LAB_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_ALLOWED_BASELINE_EGRESS = frozenset({EgressProfile.OFFLINE, EgressProfile.PACKAGES_ONLY})
_VALID_SESSION_MODES = frozenset({"auto", "continuous", "episodic"})
_VALID_EXEC_ACTIONS = frozenset({"run", "status", "logs", "cancel"})
_VALID_REPORT_FORMATS = frozenset({"md", "markdown", "json", "both"})
DEFAULT_WEB_PORT = 8765


def _launch_web_dashboard(
    labs_root: Path,
    *,
    host: str,
    port: int | None,
    lab_id: str | None,
    allow_remote: bool | None = None,
) -> tuple[str, str, Callable[[], None]]:
    """Start `weave web` with automatic fallback on default port conflicts."""
    web_kwargs: dict[str, Any] = {
        "host": host,
        "port": DEFAULT_WEB_PORT if port is None else port,
        "lab_id": lab_id,
    }
    if allow_remote is not None:
        web_kwargs["allow_remote"] = allow_remote
    if port is None:
        web_kwargs["fallback_on_conflict"] = True
    web_url, token, stop_web = start_web_server(labs_root, **web_kwargs)
    if port is None:
        parsed = urlsplit(web_url)
        if parsed.port is not None and parsed.port != DEFAULT_WEB_PORT:
            base_url = f"{parsed.scheme}://{parsed.netloc}"
            typer.echo(
                f"Note: default port {DEFAULT_WEB_PORT} was in use; "
                f"started weave web on {base_url}",
                err=True,
            )
    return web_url, token, stop_web

app = typer.Typer(
    name="weave",
    help="Weave autonomous virtual research laboratory CLI.",
    no_args_is_help=True,
)
portfolio_app = typer.Typer(
    name="portfolio",
    help="Coordinator-only multi-branch portfolio management commands (via Zone 1 broker).",
    no_args_is_help=True,
)
app.add_typer(portfolio_app, name="portfolio")

catalog_app = typer.Typer(
    name="catalog",
    help="Opt-in local prior architecture catalog ('Local CAMEO') management.",
    no_args_is_help=True,
)
app.add_typer(catalog_app, name="catalog")


def _rmtree_force_writable(path: Path) -> None:
    """Remove a directory tree even if it contains read-only `0o444`/`0o555` staged files."""
    if not os.path.lexists(path) or os.path.islink(path):
        return
    for root, dirs, files in os.walk(path, topdown=True, followlinks=False):
        root_p = Path(root)
        with contextlib.suppress(OSError):
            os.chmod(root_p, 0o700)
        for dname in dirs:
            dp = root_p / dname
            if not os.path.islink(dp):
                with contextlib.suppress(OSError):
                    os.chmod(dp, 0o700)
        for fname in files:
            fp = root_p / fname
            if not os.path.islink(fp):
                with contextlib.suppress(OSError):
                    os.chmod(fp, 0o600)
    shutil.rmtree(path, ignore_errors=True)


def _parse_positive_int_csv(raw_values: Sequence[str] | None, *, flag_name: str) -> list[int]:
    """Parse repeatable / comma-separated positive integer IDs."""
    items = _parse_csv_list(raw_values)
    result: list[int] = []
    seen: set[int] = set()
    for token in items:
        try:
            val = int(token)
        except ValueError as exc:
            raise ValueError(f"{flag_name} expects integer IDs, got {token!r}") from exc
        if val < 1:
            raise ValueError(f"{flag_name} expects positive integer IDs >= 1, got {val}")
        if val not in seen:
            seen.add(val)
            result.append(val)
    return result


def _parse_portfolio_schedule_opt(raw: str | None) -> PortfolioSchedule | None:
    if raw is None:
        return None
    norm = raw.strip().lower()
    if norm == PortfolioSchedule.SYNC.value:
        return PortfolioSchedule.SYNC
    if norm == PortfolioSchedule.ASYNC.value:
        return PortfolioSchedule.ASYNC
    raise ValueError(f"--portfolio-schedule must be 'sync' or 'async', got {raw!r}")


def _console() -> Console:
    return Console()


def _fail(message: str, *, code: int = 1) -> typer.Exit:
    Console(stderr=True).print(f"[red]Error:[/red] {message}")
    return typer.Exit(code=code)


def _validate_lab_id(lab_id: str) -> str:
    if lab_id in {".", ".."} or not _LAB_ID_RE.fullmatch(lab_id):
        raise ValueError(
            f"Invalid lab_id {lab_id!r}: must match {_LAB_ID_RE.pattern} and not be '.' or '..'"
        )
    return lab_id


def _validate_init_lab_paths(paths: LabPaths) -> None:
    """Fail-fast path pre-checks before `weave init` creates directories on disk."""
    forbidden_roots: list[Path] = []
    for raw_root in _FORBIDDEN_TMP_ROOTS:
        for cand_root in (raw_root, raw_root.resolve()):
            if cand_root not in forbidden_roots:
                forbidden_roots.append(cand_root)

    for label, host_path in (
        ("lab_home", paths.lab_home),
        ("worktree_dir", paths.worktree_dir),
    ):
        expanded = Path(os.path.expanduser(str(host_path)))
        lexical = Path("/" + posixpath.normpath(os.path.abspath(str(expanded))).lstrip("/"))
        resolved = expanded.resolve(strict=False)
        for candidate in (lexical, resolved):
            for tmp_root in forbidden_roots:
                if tmp_root.is_relative_to(candidate) or candidate.is_relative_to(tmp_root):
                    raise ValueError(
                        f"Refusing to initialize {label} at {host_path} (resolved {resolved}): "
                        f"path touches forbidden host tmp root {tmp_root}. Zone 2/3 sandboxes "
                        "forbid mounting host /tmp or /var/tmp roots; choose a non-tmp path "
                        "such as ~/.weave or ~/.cache/weave."
                    )

    for sock_name in ("control.sock", "broker.sock", "egress.sock"):
        sock_path = (paths.run_dir / sock_name).expanduser()
        byte_len = len(str(sock_path).encode("utf-8"))
        if byte_len > _MAX_UDS_PATH_BYTES:
            raise ValueError(
                f"Unix socket path {sock_path} is {byte_len} UTF-8 bytes, exceeding the "
                f"{_MAX_UDS_PATH_BYTES}-byte Linux sun_path limit. Choose a shorter "
                "--labs-root or --lab-id."
            )


def _resolve_weave_home(labs_root: Path | None) -> Path:
    if labs_root is None:
        return default_weave_home()
    root = labs_root.expanduser().resolve()
    if root.name == "labs" and not (root / "labs").is_dir():
        has_parent_leases = (root.parent / "global_leases.db").is_file()
        has_direct_lab = root.is_dir() and any(
            (child / "policy.json").is_file() for child in root.iterdir() if child.is_dir()
        )
        if has_parent_leases or has_direct_lab:
            return root.parent
    return root


def _discover_single_lab_id(weave_home: Path) -> str:
    labs_dir = weave_home / "labs"
    if (labs_dir / "default" / "policy.json").is_file():
        return "default"
    if labs_dir.is_dir():
        candidates = sorted(
            child.name
            for child in labs_dir.iterdir()
            if child.is_dir() and (child / "policy.json").is_file()
        )
        if len(candidates) == 1:
            return candidates[0]
        if len(candidates) > 1:
            raise ValueError(
                f"Multiple labs found under {labs_dir}: {', '.join(candidates)}; "
                "pass --lab-id explicitly"
            )
    return "default"


def _read_persisted_worktree_dir(lab_home: Path) -> Path | None:
    """Restore persisted `worktree_dir` from `lab.db` (`campaign_meta`) with symlink checks."""
    db_path = lab_home / "lab.db"
    if os.path.islink(db_path) or not db_path.is_file():
        return None
    conn = _open_ro_sqlite(db_path)
    if conn is None:
        return None
    try:
        tables = _ro_table_names(conn)
        if "campaign_meta" not in tables:
            return None
        with contextlib.suppress(sqlite3.Error):
            row = conn.execute(
                "SELECT value_json FROM campaign_meta WHERE key = 'worktree_dir'"
            ).fetchone()
            if row is None:
                return None
            raw_wt = json.loads(str(row["value_json"]))
    except Exception:
        return None
    finally:
        conn.close()
    if not isinstance(raw_wt, str) or not raw_wt.strip():
        return None
    cand = Path(raw_wt.strip()).expanduser()
    if any(os.path.islink(p) for p in (cand, *cand.parents)):
        raise SymlinkViolationError(f"Symlink disallowed in persisted worktree_dir: {cand}")
    return cand


def _resolve_host_lab_paths(
    *,
    lab_id: str | None = None,
    lab_home: Path | None = None,
    labs_root: Path | None = None,
) -> LabPaths:
    if lab_home is not None:
        wh = _resolve_weave_home(labs_root) if labs_root is not None else None
        resolved_lh = lab_home.expanduser().resolve()
        persisted_wt = _read_persisted_worktree_dir(resolved_lh)
        return LabPaths(resolved_lh, weave_home=wh, worktree_dir=persisted_wt)

    wh = _resolve_weave_home(labs_root)
    resolved_id = _validate_lab_id(lab_id) if lab_id is not None else _discover_single_lab_id(wh)
    paths = LabPaths.for_lab(resolved_id, weave_home=wh)
    if not paths.policy_path.is_file() and labs_root is not None:
        direct_candidate = labs_root.expanduser().resolve() / resolved_id
        if (direct_candidate / "policy.json").is_file():
            persisted_wt = _read_persisted_worktree_dir(direct_candidate)
            return LabPaths(direct_candidate, weave_home=wh, worktree_dir=persisted_wt)
    persisted_wt = _read_persisted_worktree_dir(paths.lab_home)
    if persisted_wt is not None:
        return LabPaths(paths.lab_home, weave_home=wh, worktree_dir=persisted_wt)
    return paths


def _parse_csv_list(raw_values: Sequence[str] | None) -> list[str]:
    if not raw_values:
        return []
    out: list[str] = []
    for item in raw_values:
        for tok in item.split(","):
            cleaned = tok.strip()
            if cleaned:
                out.append(cleaned)
    return out


def _normalize_optional_col(value: str | None) -> str | None:
    if value is None:
        return None
    cleaned = value.strip()
    if not cleaned or cleaned.lower() in {"none", "null"}:
        return None
    return cleaned


def _parse_kv_mappings(
    items: Sequence[str] | None, *, flag_name: str
) -> dict[str, str]:
    """Parse repeatable `<suite>=<value>` CLI option pairs."""
    mapping: dict[str, str] = {}
    if not items:
        return mapping
    for raw in items:
        if "=" not in raw:
            raise ValueError(f"{flag_name} expects '<suite>=<col>', got {raw!r}")
        key_part, val_part = raw.split("=", 1)
        suite_name = key_part.strip()
        col_spec = val_part.strip()
        if not suite_name or not col_spec:
            raise ValueError(f"{flag_name} expects non-empty '<suite>=<col>', got {raw!r}")
        mapping[suite_name] = col_spec
    return mapping


_NPY_MAGIC = b"\x93NUMPY"


def _open_regular_nofollow(path: Path) -> BinaryIO:
    """Open `path` read-only with `O_NOFOLLOW`, rejecting symlinks and non-regular files."""
    assert_no_symlinks(path)
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | getattr(os, "O_NONBLOCK", 0))
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise SymlinkViolationError(f"Symlink disallowed on open: {path}") from exc
        if exc.errno == errno.ENXIO:
            raise PathContainmentError(f"Non-regular file disallowed: {path}") from exc
        raise
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise PathContainmentError(f"Non-regular file disallowed: {path}")
        return os.fdopen(fd, "rb")
    except Exception:
        os.close(fd)
        raise


def _validate_existing_input_path(raw: Path, label: str) -> Path:
    """Validate that `raw` exists (file or directory) with zero symlinks."""
    expanded = raw.expanduser()
    if not os.path.lexists(expanded):
        raise FileNotFoundError(f"{label} not found: {expanded}")
    assert_no_symlinks(expanded)
    resolved = expanded.resolve()
    if not resolved.exists():
        raise FileNotFoundError(f"{label} not found: {resolved}")
    return resolved


def _reject_non_finite_json_constant(token: str) -> Any:
    raise ValueError(f"Non-finite JSON constant {token!r} is disallowed")


def _parse_task_config_value(raw_val: str) -> Any:
    cleaned = raw_val.strip()
    if not cleaned:
        return ""
    try:
        return json.loads(cleaned, parse_constant=_reject_non_finite_json_constant)
    except (json.JSONDecodeError, ValueError):
        return cleaned


def _parse_task_config_overrides(items: Sequence[str] | None) -> dict[str, Any]:
    """Parse repeatable `--task-config <key=value>` options with JSON literal parsing."""
    parsed: dict[str, Any] = {}
    if not items:
        return parsed
    for raw in items:
        if "=" not in raw:
            raise ValueError(f"--task-config expects '<key>=<value>', got {raw!r}")
        key_part, val_part = raw.split("=", 1)
        key = key_part.strip()
        if not key:
            raise ValueError(f"--task-config expects non-empty key in {raw!r}")
        parsed[key] = _parse_task_config_value(val_part)
    return parsed


def _parse_task_config_json(path: Path) -> dict[str, Any]:
    """Load a JSON or YAML task configuration mapping with symlink & O_NOFOLLOW checks."""
    resolved = _validate_existing_input_path(path, "Task config file")
    with _open_regular_nofollow(resolved) as handle:
        raw_text = handle.read().decode("utf-8")
    suffix = resolved.suffix.lower()
    if suffix in {".yaml", ".yml"}:
        loaded = yaml.safe_load(raw_text)
    elif suffix == ".json":
        loaded = json.loads(raw_text, parse_constant=_reject_non_finite_json_constant)
    else:
        try:
            loaded = json.loads(raw_text, parse_constant=_reject_non_finite_json_constant)
        except (json.JSONDecodeError, ValueError):
            loaded = yaml.safe_load(raw_text)
    if not isinstance(loaded, Mapping):
        raise ValueError(
            f"--task-config-json file {resolved} must contain a JSON/YAML mapping, "
            f"got {type(loaded).__name__}"
        )
    out: dict[str, Any] = {}
    for k, v in loaded.items():
        if not isinstance(k, str) or not k.strip():
            raise ValueError(f"--task-config-json keys must be non-empty strings, got {k!r}")
        out[k] = v
    return out


def _parse_suite_mappings(items: Sequence[str] | None) -> dict[str, Path]:
    suites: dict[str, Path] = {}
    if not items:
        return suites
    for raw in items:
        if "=" not in raw:
            raise ValueError(f"Expected '<suite_name>=<path>', got {raw!r}")
        name_part, path_part = raw.split("=", 1)
        suite_name = name_part.strip()
        path_str = path_part.strip()
        if not suite_name or not path_str:
            raise ValueError(f"Expected non-empty '<suite_name>=<path>', got {raw!r}")
        suites[suite_name] = _validate_existing_input_path(
            Path(path_str), f"Suite path for {suite_name!r}"
        )
    return suites


def _normalize_optional_path(raw: str | Path | None) -> Path | None:
    if raw is None:
        return None
    cleaned = str(raw).strip()
    if not cleaned:
        return None
    return Path(cleaned)


def _normalize_optional_str(raw: str | None) -> str | None:
    if raw is None:
        return None
    cleaned = raw.strip()
    return cleaned if cleaned else None


def _build_broker_client(
    broker_sock: str | Path | None,
    broker_token: str | None,
    *,
    timeout_s: float | None = 300.0,
) -> BrokerClient:
    norm_sock = _normalize_optional_path(broker_sock)
    norm_token = _normalize_optional_str(broker_token)
    if norm_sock is not None and norm_token is not None:
        return BrokerClient(norm_sock, norm_token, timeout_s=timeout_s)
    if norm_sock is not None or norm_token is not None:
        sock = norm_sock or _normalize_optional_path(os.environ.get("WEAVE_BROKER_SOCK"))
        token = norm_token or _normalize_optional_str(os.environ.get("WEAVE_BROKER_TOKEN"))
        if sock is None or token is None:
            raise BrokerClientError("Both WEAVE_BROKER_SOCK and WEAVE_BROKER_TOKEN are required")
        return BrokerClient(sock, token, timeout_s=timeout_s)
    return BrokerClient.from_env(timeout_s=timeout_s)


def _validate_optional_finite_float(
    value: float | None,
    flag_name: str,
    *,
    min_value: float | None = None,
    strict_min: bool = False,
) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not math.isfinite(float(value)):
        raise _fail(f"{flag_name} must be a finite number, got {value!r}")
    fval = float(value)
    if min_value is not None:
        if strict_min and fval <= min_value:
            raise _fail(f"{flag_name} must be > {min_value:g}, got {value!r}")
        if not strict_min and fval < min_value:
            raise _fail(f"{flag_name} must be >= {min_value:g}, got {value!r}")
    return fval


def _validate_output_path_no_symlinks(raw: Path, label: str) -> Path:
    """Normalize an output path and reject symlinks at the target or any ancestor component."""
    expanded = raw.expanduser()
    abs_path = expanded if expanded.is_absolute() else Path.cwd() / expanded
    cur = Path(abs_path.anchor) if abs_path.anchor else Path("/")
    for part in abs_path.parts[1:]:
        if part in {"", "."}:
            continue
        if part == "..":
            cur = cur.parent
            continue
        cur = cur / part
        if os.path.islink(cur):
            raise SymlinkViolationError(f"Symlink disallowed for {label} path: {cur}")
    if os.path.lexists(cur) and cur.is_dir():
        raise IsADirectoryError(f"{label} path is a directory, expected a file: {cur}")
    return cur


def _read_control_token(control_sock: Path) -> str | None:
    """Safely read optional `control.token` beside `control.sock` via `O_NOFOLLOW | O_NONBLOCK`."""
    token_path = control_sock.parent / "control.token"
    try:
        fd = os.open(
            token_path,
            os.O_RDONLY | os.O_NOFOLLOW | getattr(os, "O_NONBLOCK", 0),
        )
    except OSError:
        return None
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            return None
        with os.fdopen(fd, "rb", closefd=False) as fh:
            raw = fh.read(4096)
    except OSError:
        return None
    finally:
        with contextlib.suppress(OSError):
            os.close(fd)
    try:
        tok = raw.decode("utf-8").strip()
    except UnicodeDecodeError:
        return None
    return tok if tok else None


def _probe_control_sock(
    control_sock: Path,
    command: str = "ping",
    *,
    timeout_s: float = 1.0,
) -> dict[str, Any] | None:
    if os.path.islink(control_sock) or not control_sock.exists():
        return None
    payload: dict[str, Any] = {"command": command}
    tok = _read_control_token(control_sock)
    if tok is not None:
        payload["token"] = tok
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
            sock.settimeout(timeout_s)
            sock.connect(str(control_sock))
            sock.sendall((json.dumps(payload) + "\n").encode("utf-8"))
            with sock.makefile("r", encoding="utf-8") as reader:
                raw_line = reader.readline()
    except OSError:
        return None
    if not raw_line:
        return None
    try:
        resp = json.loads(raw_line)
    except json.JSONDecodeError:
        return None
    return dict(resp) if isinstance(resp, dict) else None


def _run_version_probe(binary: str | None, args: list[str]) -> str | None:
    if not binary:
        return None
    try:
        proc = subprocess.run(
            [binary, *args],
            capture_output=True,
            text=True,
            timeout=5.0,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    output = (proc.stdout or proc.stderr or "").strip()
    return output.splitlines()[0] if output else None


def _wait_for_web_shutdown() -> None:
    """Block until SIGINT, SIGTERM, or KeyboardInterrupt so `weave web` serves until stopped."""
    stop_evt = threading.Event()
    on_main = threading.current_thread() is threading.main_thread()
    prev_sigint: Any = None
    prev_sigterm: Any = None
    if on_main:
        prev_sigint = signal.getsignal(signal.SIGINT)
        prev_sigterm = signal.getsignal(signal.SIGTERM)

        def _handle_sig(_signum: int, _frame: Any) -> None:
            stop_evt.set()

        signal.signal(signal.SIGINT, _handle_sig)
        signal.signal(signal.SIGTERM, _handle_sig)

    try:
        while not stop_evt.wait(timeout=0.5):
            continue
    except KeyboardInterrupt:
        pass
    finally:
        if on_main:
            if prev_sigint is not None:
                signal.signal(signal.SIGINT, prev_sigint)
            if prev_sigterm is not None:
                signal.signal(signal.SIGTERM, prev_sigterm)


# ---------------------------------------------------------------------------
# Subcommand 1: weave init
# ---------------------------------------------------------------------------


@app.command("init")
def init_cmd(
    train: Annotated[Path, typer.Option("--train", help="Path to training split table.")],
    val: Annotated[Path, typer.Option("--val", help="Path to validation split table.")],
    lab_id: Annotated[str | None, typer.Option("--lab-id", help="Unique lab identifier.")] = None,
    task_name: Annotated[
        str, typer.Option("--task", help="Registered task name.")
    ] = "seq2function",
    test: Annotated[
        Path | None, typer.Option("--test", help="Optional held-out test split.")
    ] = None,
    ism: Annotated[Path | None, typer.Option("--ism", help="Optional ISM OOD suite.")] = None,
    motif_grammar: Annotated[
        Path | None, typer.Option("--motif-grammar", help="Optional motif-grammar OOD suite.")
    ] = None,
    synthetic: Annotated[
        Path | None, typer.Option("--synthetic", help="Optional synthetic OOD suite.")
    ] = None,
    ood: Annotated[
        list[str] | None,
        typer.Option("--ood", help="Additional OOD suite mapping <name>=<path> (repeatable)."),
    ] = None,
    lab_home: Annotated[
        Path | None, typer.Option("--lab-home", help="Explicit Zone 1 lab home directory.")
    ] = None,
    labs_root: Annotated[
        Path | None,
        typer.Option("--labs-root", help="Root Weave directory (defaults to ~/.weave)."),
    ] = None,
    workspace: Annotated[
        Path | None, typer.Option("--workspace", help="Explicit Zone 2 worktree directory.")
    ] = None,
    attach: Annotated[
        Path | None,
        typer.Option("--attach", help="Attach isolated git worktree from existing repo."),
    ] = None,
    base_ref: Annotated[
        str, typer.Option("--base-ref", help="Base git ref when using --attach.")
    ] = "HEAD",
    primary_metric: Annotated[
        str | None, typer.Option("--primary-metric", help="Primary validation metric name.")
    ] = None,
    higher_is_better: Annotated[
        bool | None,
        typer.Option(
            "--higher-is-better/--lower-is-better",
            help="Metric optimization direction (defaults to task registry).",
        ),
    ] = None,
    seq_col: Annotated[str, typer.Option("--seq-col", help="Sequence column name.")] = "sequence",
    id_col: Annotated[str, typer.Option("--id-col", help="Row ID column name.")] = "row_id",
    target_cols: Annotated[
        list[str] | None,
        typer.Option("--target-cols", help="Target column names (comma-separated or repeated)."),
    ] = None,
    group_col: Annotated[
        str | None,
        typer.Option("--group-col", help="Locus/feature group column for audit & bootstrap."),
    ] = "feat_id",
    chrom_col: Annotated[
        str | None,
        typer.Option("--chrom-col", help="Chromosome column for split leakage audit."),
    ] = "chrom",
    strand_col: Annotated[
        str | None,
        typer.Option("--strand-col", help="Strand column for sense/antisense axes."),
    ] = "sense",
    allele_group_col: Annotated[
        str | None,
        typer.Option("--allele-group-col", help="Variant ID column for allelic delta axis."),
    ] = "variant_id",
    allele_role_col: Annotated[
        str | None, typer.Option("--allele-role-col", help="Allele role column (ref/alt).")
    ] = "allele_role",
    ood_target_col: Annotated[
        str | None,
        typer.Option("--ood-target-col", help="Target column mapping for single-target OOD."),
    ] = None,
    ood_group_col: Annotated[
        list[str] | None,
        typer.Option(
            "--ood-group-col",
            help="OOD group column mapping <suite>=<col> or <suite>=<col1>+<col2> (repeatable).",
        ),
    ] = None,
    ood_role_col: Annotated[
        list[str] | None,
        typer.Option(
            "--ood-role-col",
            help="OOD role column mapping <suite>=<col> for WT/MUT delta scoring (repeatable).",
        ),
    ] = None,
    task_config_items: Annotated[
        list[str] | None,
        typer.Option(
            "--task-config",
            help=(
                "Task configuration override <key>=<value> (repeatable; JSON literals parsed "
                "with string fallback)."
            ),
        ),
    ] = None,
    task_config_json: Annotated[
        Path | None,
        typer.Option(
            "--task-config-json",
            help="Optional JSON/YAML task configuration mapping file.",
        ),
    ] = None,
    homology_threshold: Annotated[
        float,
        typer.Option(
            "--homology-threshold", help="Fail-closed MinHash Jaccard homology threshold (0, 1]."
        ),
    ] = 0.5,
    strand_aware: Annotated[
        bool,
        typer.Option(
            "--strand-aware/--no-strand-aware",
            help="Treat RC-only sequence overlap as warning and run forward-strand homology.",
        ),
    ] = False,
    max_val_evals: Annotated[
        int, typer.Option("--max-val-evals", min=1, help="Hard validation evaluation ceiling.")
    ] = 50,
    baseline_budget_min: Annotated[
        int,
        typer.Option(
            "--baseline-budget-min",
            min=1,
            help="Default Phase 0 baseline time budget in minutes.",
        ),
    ] = 90,
    baseline_max_evals: Annotated[
        int,
        typer.Option(
            "--baseline-max-evals",
            min=1,
            help="Hard Phase 0 baseline evaluation ceiling.",
        ),
    ] = 6,
    max_compute_budget: Annotated[
        float,
        typer.Option("--max-compute-budget", min=0.0, help="Hard campaign compute spend cap."),
    ] = 0.0,
    reserve_budget: Annotated[
        float,
        typer.Option(
            "--reserve-budget",
            min=0.0,
            help="Minimum external account balance floor (never deducted from max-compute-budget).",
        ),
    ] = 0.0,
    budget_unit: Annotated[
        str, typer.Option("--budget-unit", help="Compute budget unit label.")
    ] = "ccu",
    egress_profile: Annotated[
        EgressProfile,
        typer.Option("--egress-profile", help="Host egress proxy allowlist profile."),
    ] = EgressProfile.PACKAGES_LITERATURE,
    feedback_mode: Annotated[
        FeedbackMode,
        typer.Option("--feedback-mode", help="Validation score disclosure regime."),
    ] = FeedbackMode.FULL,
    ladder_step: Annotated[
        float, typer.Option("--ladder-step", min=0.0, help="Minimum ladder improvement step.")
    ] = 0.005,
    thresholdout_threshold: Annotated[
        float,
        typer.Option("--thresholdout-threshold", min=0.0, help="Thresholdout gap tolerance."),
    ] = 0.02,
    thresholdout_sigma: Annotated[
        float,
        typer.Option("--thresholdout-sigma", min=0.0, help="Thresholdout Laplace noise scale."),
    ] = 0.01,
    eval_isolation_mode: Annotated[
        EvalIsolationMode,
        typer.Option("--eval-isolation-mode", help="Validation input isolation mode."),
    ] = EvalIsolationMode.STRICT_BLIND,
    allowed_backends: Annotated[
        list[str] | None,
        typer.Option(
            "--allowed-backends", help="Allowed compute backends (comma-separated or repeated)."
        ),
    ] = None,
    allowed_gpus: Annotated[
        list[str] | None,
        typer.Option(
            "--allowed-gpus", help="Allowed GPU/TPU shapes (comma-separated or repeated)."
        ),
    ] = None,
    allow_high_burn: Annotated[
        bool,
        typer.Option(
            "--allow-high-burn/--no-allow-high-burn", help="Allow high-burn GPU shapes."
        ),
    ] = False,
    checkpoint_sync_min: Annotated[
        float,
        typer.Option(
            "--checkpoint-sync-min", help="Periodic checkpoint mirror interval (minutes)."
        ),
    ] = 10.0,
    idle_reap_min: Annotated[
        float, typer.Option("--idle-reap-min", help="Idle remote worker reap timeout (minutes).")
    ] = 15.0,
    reference_score: Annotated[
        float | None,
        typer.Option("--reference-score", help="Optional reference score anchor for SBS."),
    ] = None,
    sandbox_backend: Annotated[
        str, typer.Option("--sandbox-backend", help="Sandbox backend (auto|bwrap|apptainer).")
    ] = "auto",
    branches: Annotated[
        int,
        typer.Option(
            "--branches",
            min=1,
            max=64,
            help="Number of architecture branches (1 = single-branch, >=2 = portfolio mode).",
        ),
    ] = 1,
    max_parallel_branches: Annotated[
        int | None,
        typer.Option(
            "--max-parallel-branches",
            min=1,
            max=64,
            help="Max concurrent branches in portfolio mode (defaults to min(branches, 2)).",
        ),
    ] = None,
    portfolio_schedule: Annotated[
        str,
        typer.Option(
            "--portfolio-schedule",
            help="Portfolio branch scheduling mode (sync|async; default: sync).",
        ),
    ] = "sync",
    coordinator_wake_every: Annotated[
        int | None,
        typer.Option(
            "--coordinator-wake-every",
            min=1,
            max=64,
            help=(
                "Optional async-mode cadence: wake Coordinator every N completed branch slots "
                "even when queued allocations keep all parallel slots full."
            ),
        ),
    ] = None,
    min_evals_before_prune: Annotated[
        int,
        typer.Option(
            "--min-evals-before-prune",
            min=0,
            max=64,
            help=(
                "Protected trial window: minimum completed research evals per branch "
                "before Coordinator may prune it (default: 0)."
            ),
        ),
    ] = 0,
    branch_model_tier: Annotated[
        list[str] | None,
        typer.Option(
            "--branch-model-tier",
            help=(
                "Optional named branch model tier '<tier>=<model>' (repeatable, e.g. "
                "deep=claude-opus-4-6, sprint=gemini-2.5-flash) for heterogeneous portfolios."
            ),
        ),
    ] = None,
    branch_spec: Annotated[
        list[str] | None,
        typer.Option(
            "--branch-spec",
            help="Optional portfolio branch seed '<name>: <architecture hypothesis>' (repeatable).",
        ),
    ] = None,
    skip_shared_eda: Annotated[
        bool,
        typer.Option(
            "--skip-shared-eda",
            help="Disable Round 0 Coordinator shared CPU EDA in portfolio mode.",
        ),
    ] = False,
    teachers: Annotated[
        str | None,
        typer.Option(
            "--teachers",
            help=(
                "Optional Stage 2 teacher source (ensemble spec JSON path, teacher lab home, "
                "or teacher lab ID under --labs-root) to materialize read-only "
                "train distillation targets."
            ),
        ),
    ] = None,
    teacher_max_members: Annotated[
        int | None,
        typer.Option(
            "--teacher-max-members",
            min=1,
            help=(
                "Max teacher models when auto-building an ensemble from a source lab "
                "(default: reuse latest.json if present, else 5)."
            ),
        ),
    ] = None,
    teacher_eval_ids: Annotated[
        list[str] | None,
        typer.Option(
            "--teacher-eval-ids",
            help="Optional CSV/repeatable eval IDs from the source teacher lab.",
        ),
    ] = None,
    teacher_backend: Annotated[
        str,
        typer.Option(
            "--teacher-backend",
            help="Backend for Stage 2 teacher inference (local|local_gpu|slurm|colab|ssh).",
        ),
    ] = "local",
    teacher_gpu: Annotated[
        str | None,
        typer.Option(
            "--teacher-gpu",
            help="Optional GPU shape for remote Stage 2 teacher inference.",
        ),
    ] = None,
    teacher_separate_eval_vm: Annotated[
        bool,
        typer.Option(
            "--teacher-separate-eval-vm",
            help=(
                "Force a dedicated ephemeral VM for remote Stage 2 teacher inference "
                "(also automatic when --teacher-allow-over-budget is active, the default)."
            ),
        ),
    ] = False,
    teacher_allow_over_budget: Annotated[
        bool,
        typer.Option(
            "--teacher-allow-over-budget/--no-teacher-allow-over-budget",
            help=(
                "Permit remote teacher inference after source lab budget exhaustion "
                "(uses one ephemeral VM torn down after labeling; reserve floor still enforced)."
            ),
        ),
    ] = True,
    teacher_parallel_workers: Annotated[
        int | None,
        typer.Option(
            "--teacher-parallel-workers",
            min=1,
            help="Max concurrent GPU workers for cluster teacher inference (slurm|local_gpu).",
        ),
    ] = None,
    teacher_prefer_oof: Annotated[
        bool,
        typer.Option(
            "--teacher-prefer-oof",
            help=(
                "Prefer verified archived out-of-fold train predictions (oof_train_preds.*) "
                "when present to avoid in-sample teacher overfitting."
            ),
        ),
    ] = False,
    teacher_timeout_s: Annotated[
        float,
        typer.Option(
            "--teacher-timeout-s",
            help="Per-teacher prediction timeout in seconds (default: 1800).",
        ),
    ] = 1800.0,
    teacher_extra_inputs: Annotated[
        Path | None,
        typer.Option(
            "--teacher-extra-inputs",
            help=(
                "Optional unlabeled augmented sequence pool (Parquet/CSV/TSV/NPZ/init.yaml) "
                "to label with Stage 2 teachers into read-only teacher_aug_targets.* "
                "(requires --teachers)."
            ),
        ),
    ] = None,
    catalog_priors: Annotated[
        str | None,
        typer.Option(
            "--catalog-priors",
            help=(
                "Optional opt-in local prior catalog selector ('auto' or CSV entry IDs) "
                "staged read-only at /lab/priors/."
            ),
        ),
    ] = None,
    catalog_max_priors: Annotated[
        int,
        typer.Option(
            "--catalog-max-priors",
            min=1,
            help="Max prior architectures to stage when --catalog-priors auto is used.",
        ),
    ] = 5,
    catalog_dir: Annotated[
        Path | None,
        typer.Option(
            "--catalog-dir",
            help="Optional local catalog directory override (defaults to <labs-root>/catalog).",
        ),
    ] = None,
    sandbox_sif: Annotated[
        Path | None,
        typer.Option(
            "--sandbox-sif",
            help="Optional Apptainer SIF image path (used by --teachers Zone 3 distillation).",
        ),
    ] = None,
    max_infer_s: Annotated[
        float | None,
        typer.Option(
            "--max-infer-s",
            help="Optional host-enforced validation inference latency ceiling (seconds).",
        ),
    ] = None,
    max_ckpt_mb: Annotated[
        float | None,
        typer.Option(
            "--max-ckpt-mb",
            help="Optional host-enforced checkpoint size ceiling (MiB).",
        ),
    ] = None,
    metric_floor: Annotated[
        list[str] | None,
        typer.Option(
            "--metric-floor",
            help="Optional secondary metric floor 'key=value' (repeatable).",
        ),
    ] = None,
    metric_ceiling: Annotated[
        list[str] | None,
        typer.Option(
            "--metric-ceiling",
            help="Optional secondary metric ceiling 'key=value' (repeatable).",
        ),
    ] = None,
    seed: Annotated[
        int, typer.Option("--seed", help="Deterministic split permutation & bootstrap seed.")
    ] = 42,
    json_out: Annotated[bool, typer.Option("--json", help="Emit JSON output.")] = False,
) -> None:
    """Initialize a new Zone 1 lab, audit splits fail-closed, and create isolated worktree."""
    for flag_name, raw_float in (
        ("--homology-threshold", homology_threshold),
        ("--max-compute-budget", max_compute_budget),
        ("--reserve-budget", reserve_budget),
        ("--ladder-step", ladder_step),
        ("--thresholdout-threshold", thresholdout_threshold),
        ("--thresholdout-sigma", thresholdout_sigma),
        ("--checkpoint-sync-min", checkpoint_sync_min),
        ("--idle-reap-min", idle_reap_min),
    ):
        if not math.isfinite(raw_float):
            raise _fail(f"{flag_name} must be a finite number, got {raw_float!r}")
    if reference_score is not None and not math.isfinite(reference_score):
        raise _fail(f"--reference-score must be a finite number, got {reference_score!r}")
    if max_infer_s is not None and not math.isfinite(max_infer_s):
        raise _fail(f"--max-infer-s must be a finite number, got {max_infer_s!r}")
    if max_ckpt_mb is not None and not math.isfinite(max_ckpt_mb):
        raise _fail(f"--max-ckpt-mb must be a finite number, got {max_ckpt_mb!r}")

    if not (0.0 < homology_threshold <= 1.0):
        raise _fail(f"--homology-threshold must be in (0, 1], got {homology_threshold}")
    if checkpoint_sync_min <= 0.0:
        raise _fail(f"--checkpoint-sync-min must be > 0, got {checkpoint_sync_min}")
    if idle_reap_min <= 0.0:
        raise _fail(f"--idle-reap-min must be > 0, got {idle_reap_min}")
    if not math.isfinite(teacher_timeout_s) or teacher_timeout_s <= 0.0:
        raise _fail(f"--teacher-timeout-s must be a finite number > 0, got {teacher_timeout_s!r}")
    if teacher_extra_inputs is not None and (teachers is None or not teachers.strip()):
        raise _fail("--teacher-extra-inputs requires --teachers")
    if coordinator_wake_every is not None and branches == 1:
        raise _fail("--coordinator-wake-every requires --branches >= 2")
    if min_evals_before_prune > 0 and branches == 1:
        raise _fail("--min-evals-before-prune requires --branches >= 2")
    parsed_branch_model_tiers: dict[str, str] = {}
    if branch_model_tier:
        if branches == 1:
            raise _fail("--branch-model-tier requires --branches >= 2")
        try:
            parsed_branch_model_tiers = _parse_kv_mappings(
                branch_model_tier, flag_name="--branch-model-tier"
            )
        except Exception as exc:
            raise _fail(str(exc)) from exc

    norm_sandbox_backend = sandbox_backend.strip().lower()
    if norm_sandbox_backend not in {"auto", "bwrap", "apptainer"}:
        raise _fail(
            f"--sandbox-backend must be 'auto', 'bwrap', or 'apptainer', got {sandbox_backend!r}"
        )

    if max_parallel_branches is None:
        resolved_max_parallel = min(branches, 2) if branches >= 2 else 1
    else:
        if branches == 1 and max_parallel_branches > 1:
            raise _fail("--max-parallel-branches > 1 requires --branches >= 2")
        if max_parallel_branches > branches:
            raise _fail(
                f"--max-parallel-branches ({max_parallel_branches}) cannot exceed "
                f"--branches ({branches})"
            )
        resolved_max_parallel = max_parallel_branches

    cleaned_branch_specs: list[str] = []
    if branch_spec:
        for raw_spec in branch_spec:
            cleaned = raw_spec.strip()
            if not cleaned:
                raise _fail("--branch-spec entries must be non-empty strings")
            cleaned_branch_specs.append(cleaned)
        if branches == 1:
            raise _fail("--branch-spec requires --branches >= 2")
        if len(cleaned_branch_specs) > branches:
            raise _fail(
                f"Provided {len(cleaned_branch_specs)} --branch-spec entries, "
                f"which exceeds --branches ({branches})"
            )

    exploration_mode = ExplorationMode.PORTFOLIO if branches >= 2 else ExplorationMode.SINGLE
    shared_eda_enabled = not skip_shared_eda

    try:
        resolved_portfolio_schedule = (
            _parse_portfolio_schedule_opt(portfolio_schedule) or PortfolioSchedule.SYNC
        )
        parsed_teacher_eval_ids = _parse_positive_int_csv(
            teacher_eval_ids, flag_name="--teacher-eval-ids"
        )
    except Exception as exc:
        raise _fail(str(exc)) from exc

    try:
        parsed_metric_floors: dict[str, float] = {}
        for k, v in _parse_kv_mappings(metric_floor, flag_name="--metric-floor").items():
            fval = float(v)
            if not math.isfinite(fval):
                raise ValueError(f"--metric-floor {k!r} must be finite, got {v!r}")
            parsed_metric_floors[k] = fval
        parsed_metric_ceilings: dict[str, float] = {}
        for k, v in _parse_kv_mappings(metric_ceiling, flag_name="--metric-ceiling").items():
            fval = float(v)
            if not math.isfinite(fval):
                raise ValueError(f"--metric-ceiling {k!r} must be finite, got {v!r}")
            parsed_metric_ceilings[k] = fval
        eval_limits = EvalLimits(
            max_infer_s=max_infer_s,
            max_ckpt_mb=max_ckpt_mb,
            metric_floors=parsed_metric_floors,
            metric_ceilings=parsed_metric_ceilings,
        )
    except Exception as exc:
        raise _fail(f"Invalid eval_limits option: {exc}") from exc

    try:
        default_id = lab_home.name if lab_home is not None else "default"
        resolved_lab_id = _validate_lab_id(lab_id if lab_id is not None else default_id)
        if lab_home is not None:
            wh = _resolve_weave_home(labs_root) if labs_root is not None else None
            paths = LabPaths(lab_home, weave_home=wh, worktree_dir=workspace)
        else:
            wh = _resolve_weave_home(labs_root)
            paths = LabPaths.for_lab(resolved_lab_id, weave_home=wh, worktree_dir=workspace)
        _validate_init_lab_paths(paths)
    except Exception as exc:
        raise _fail(str(exc)) from exc

    if (
        paths.policy_path.exists()
        or paths.db_path.exists()
        or (paths.worktree_dir / ".git").exists()
    ):
        raise _fail(f"Lab {resolved_lab_id!r} already exists at {paths.lab_home}")

    try:
        task = get_task(task_name)
    except Exception as exc:
        raise _fail(f"Failed to load task {task_name!r}: {exc}") from exc

    try:
        json_task_cfg = (
            _parse_task_config_json(task_config_json) if task_config_json is not None else {}
        )
        cli_task_cfg = _parse_task_config_overrides(task_config_items)
        extra_ood = _parse_suite_mappings(ood)
        parsed_ood_group_cols = _parse_kv_mappings(ood_group_col, flag_name="--ood-group-col")
        parsed_ood_role_cols = _parse_kv_mappings(ood_role_col, flag_name="--ood-role-col")
    except Exception as exc:
        raise _fail(str(exc)) from exc

    parsed_target_cols = _parse_csv_list(target_cols)
    raw_backends = [b.strip().lower() for b in _parse_csv_list(allowed_backends)]
    parsed_backends = list(dict.fromkeys(raw_backends)) or ["local"]
    known_backends = set(list_connectors())
    for backend_name in parsed_backends:
        if backend_name not in known_backends:
            raise _fail(
                f"Unknown compute backend {backend_name!r}; "
                f"available: {', '.join(sorted(known_backends))}"
            )
    if "ssh" in parsed_backends and not os.environ.get("WEAVE_SSH_HOST", "").strip():
        raise _fail(
            "Backend 'ssh' is enabled in --allowed-backends, but WEAVE_SSH_HOST is not set"
        )
    parsed_gpus = [g.upper() for g in _parse_csv_list(allowed_gpus)]

    task_config: dict[str, Any] = {
        "seq_col": seq_col,
        "id_col": id_col,
        "group_col": _normalize_optional_col(group_col),
        "chrom_col": _normalize_optional_col(chrom_col),
        "strand_col": _normalize_optional_col(strand_col),
        "allele_group_col": _normalize_optional_col(allele_group_col),
        "allele_role_col": _normalize_optional_col(allele_role_col),
        "homology_threshold": homology_threshold,
        "strand_aware": strand_aware,
    }
    task_config.update(json_task_cfg)
    task_config.update(cli_task_cfg)
    if parsed_target_cols:
        task_config["target_cols"] = parsed_target_cols
    if ood_target_col is not None:
        task_config["ood_target_col"] = ood_target_col
    if parsed_ood_group_cols:
        existing_gc = task_config.get("ood_group_cols")
        if isinstance(existing_gc, Mapping):
            task_config["ood_group_cols"] = {**dict(existing_gc), **parsed_ood_group_cols}
        else:
            task_config["ood_group_cols"] = parsed_ood_group_cols
    if parsed_ood_role_cols:
        existing_rc = task_config.get("ood_role_cols")
        if isinstance(existing_rc, Mapping):
            task_config["ood_role_cols"] = {**dict(existing_rc), **parsed_ood_role_cols}
        else:
            task_config["ood_role_cols"] = parsed_ood_role_cols

    raw_hom = task_config.get("homology_threshold", homology_threshold)
    if isinstance(raw_hom, bool) or not isinstance(raw_hom, (int, float)):
        raise _fail(f"homology_threshold must be a float in (0, 1], got {raw_hom!r}")
    effective_homology = float(raw_hom)
    if not math.isfinite(effective_homology) or not (0.0 < effective_homology <= 1.0):
        raise _fail(f"homology_threshold must be in (0, 1], got {effective_homology}")
    task_config["homology_threshold"] = effective_homology

    resolved_metric = (
        primary_metric
        if primary_metric is not None
        else resolve_task_default_primary_metric(task, task_config)
    ).strip()
    if task.metric_directions:
        try:
            task_direction = resolve_metric_direction(resolved_metric, task.metric_directions)
        except KeyError as exc:
            raise _fail(str(exc)) from exc
        if higher_is_better is not None and higher_is_better != task_direction:
            expected_flag = "--higher-is-better" if task_direction else "--lower-is-better"
            raise _fail(
                f"Metric direction mismatch for {resolved_metric!r}: "
                f"task requires {expected_flag}"
            )
        resolved_higher = task_direction
    else:
        if higher_is_better is None:
            raise _fail(
                f"Task {task_name!r} has no registered metric_directions for {resolved_metric!r}; "
                "pass --higher-is-better or --lower-is-better"
            )
        resolved_higher = higher_is_better

    try:
        train_path = _validate_existing_input_path(train, "Training dataset")
        val_path = _validate_existing_input_path(val, "Validation dataset")
        ood_paths: dict[str, Path] = {}
        for suite_name, raw_p in (
            ("ism", ism),
            ("motif_grammar", motif_grammar),
            ("synthetic", synthetic),
        ):
            if raw_p is not None:
                ood_paths[suite_name] = _validate_existing_input_path(
                    raw_p, f"OOD suite {suite_name!r}"
                )
        ood_paths.update(extra_ood)
        test_path: Path | None = (
            _validate_existing_input_path(test, "Held-out test dataset")
            if test is not None
            else None
        )
    except Exception as exc:
        raise _fail(str(exc)) from exc

    bundle = DatasetBundle(
        train_path=train_path,
        val_path=val_path,
        test_path=test_path,
        ood_paths=ood_paths,
        task_config=task_config,
    )

    lab_home_existed = paths.lab_home.exists()
    db: LabDB | None = None
    try:
        paths.ensure_dirs(create_worktree=False)
        public_dir = paths.lab_home / "public"
        prepared = task.prepare_dataset(
            bundle,
            public_dir=public_dir,
            sealed_dir=paths.sealed_dir,
            seed=seed,
        )
        audit = task.audit_splits(
            prepared,
            task_config=task_config,
            homology_threshold=effective_homology,
        )
        if not audit.ok:
            if not lab_home_existed:
                shutil.rmtree(paths.lab_home, ignore_errors=True)
            err_detail = "; ".join(audit.errors) or "split leakage detected"
            raise _fail(f"Split leakage audit failed (fail-closed): {err_detail}")

        atomic_write_text(
            paths.sealed_dir / "prepared_splits.json",
            prepared.model_dump_json(indent=2) + "\n",
            mode=0o600,
        )

        policy = CampaignPolicy(
            lab_id=resolved_lab_id,
            task_name=task_name,
            primary_metric=resolved_metric,
            higher_is_better=resolved_higher,
            allowed_backends=parsed_backends,
            allowed_gpus=parsed_gpus,
            allow_high_burn=allow_high_burn,
            max_compute_budget=max_compute_budget,
            reserve_budget=reserve_budget,
            budget_unit=budget_unit,
            max_val_evals=max_val_evals,
            baseline_budget_min=baseline_budget_min,
            baseline_max_evals=baseline_max_evals,
            idle_reap_s=max(1, round(idle_reap_min * 60.0)),
            checkpoint_sync_interval_s=max(1, round(checkpoint_sync_min * 60.0)),
            feedback_mode=feedback_mode,
            ladder_step=ladder_step,
            thresholdout_threshold=thresholdout_threshold,
            thresholdout_sigma=thresholdout_sigma,
            eval_isolation_mode=eval_isolation_mode,
            egress_profile=egress_profile,
            sandbox_backend=norm_sandbox_backend,
            homology_threshold=effective_homology,
            reference_score=reference_score,
            task_config=task_config,
            exploration_mode=exploration_mode,
            portfolio_branches=branches,
            max_parallel_branches=resolved_max_parallel,
            portfolio_schedule=resolved_portfolio_schedule,
            coordinator_wake_every=coordinator_wake_every,
            min_evals_before_prune=min_evals_before_prune,
            branch_model_tiers=parsed_branch_model_tiers,
            portfolio_branch_specs=cleaned_branch_specs,
            shared_eda_enabled=shared_eda_enabled,
            eval_limits=eval_limits,
            created_at=datetime.now(UTC),
        )
        atomic_write_text(paths.policy_path, policy.canonical_json() + "\n", mode=0o600)
        atomic_write_text(
            paths.policy_sha256_path, policy.canonical_sha256() + "\n", mode=0o600
        )

        teacher_manifest_payload: dict[str, Any] | None = None
        teacher_aug_manifest_payload: dict[str, Any] | None = None
        if teachers is not None and teachers.strip():
            eff_sif = sandbox_sif.expanduser() if sandbox_sif is not None else None
            if eff_sif is None:
                env_sif = os.environ.get("WEAVE_SANDBOX_SIF", "").strip()
                if env_sif:
                    eff_sif = Path(env_sif)
            distill_sandbox = select_sandbox_backend(norm_sandbox_backend, sif_path=eff_sif)
            eff_wh = wh if wh is not None else paths.catalog_dir.parent
            distill_manifest = materialize_teacher_targets(
                source=teachers.strip(),
                target_paths=paths,
                target_policy=policy,
                target_prepared=prepared,
                sandbox=distill_sandbox,
                weave_home=eff_wh,
                max_members=teacher_max_members,
                eval_ids=parsed_teacher_eval_ids or None,
                backend=teacher_backend,
                gpu=teacher_gpu,
                separate_eval_vm=teacher_separate_eval_vm,
                allow_over_budget=teacher_allow_over_budget,
                sandbox_sif=eff_sif,
                predict_timeout_s=teacher_timeout_s,
                parallel_workers=teacher_parallel_workers,
                prefer_oof_train_preds=teacher_prefer_oof,
            )
            teacher_manifest_payload = distill_manifest.model_dump(mode="json")
            if teacher_extra_inputs is not None:
                aug_in_path = _validate_existing_input_path(
                    teacher_extra_inputs, "Teacher augmented inputs"
                )
                aug_manifest = materialize_augmented_teacher_targets(
                    source=teachers.strip(),
                    extra_inputs=aug_in_path,
                    output_dir=prepared.train_path.parent,
                    target_paths=paths,
                    target_policy=policy,
                    target_prepared=prepared,
                    sandbox=distill_sandbox,
                    weave_home=eff_wh,
                    max_members=teacher_max_members,
                    eval_ids=parsed_teacher_eval_ids or None,
                    backend=teacher_backend,
                    gpu=teacher_gpu,
                    separate_eval_vm=teacher_separate_eval_vm,
                    allow_over_budget=teacher_allow_over_budget,
                    sandbox_sif=eff_sif,
                    predict_timeout_s=teacher_timeout_s,
                    parallel_workers=teacher_parallel_workers,
                )
                teacher_aug_manifest_payload = aug_manifest.model_dump(mode="json")
            # Refresh dataset_sha256 so Stage 2 remote dataset cache never collides with Stage 1.
            prepared = prepared.model_copy(
                update={"dataset_sha256": hash_directory_tree(prepared.train_path.parent)}
            )
            atomic_write_text(
                paths.sealed_dir / "prepared_splits.json",
                prepared.model_dump_json(indent=2) + "\n",
                mode=0o600,
            )

        staged_priors_payload: list[dict[str, Any]] = []
        if catalog_priors is not None and catalog_priors.strip():
            eff_catalog_dir = (
                catalog_dir.expanduser().resolve()
                if catalog_dir is not None
                else paths.catalog_dir
            )
            staged_entries = stage_catalog_priors_for_lab(
                target_priors_dir=paths.priors_dir,
                selector=catalog_priors.strip(),
                task_name=task_name,
                catalog_dir=eff_catalog_dir,
                max_priors=catalog_max_priors,
            )
            staged_priors_payload = [e.model_dump(mode="json") for e in staged_entries]

        db = LabDB(paths.db_path)
        db.set_meta("worktree_dir", str(paths.worktree_dir))
        db.set_meta("prepared_splits", prepared.model_dump(mode="json"))
        db.set_meta("split_audit", audit.model_dump(mode="json"))
        if teacher_manifest_payload is not None:
            db.set_meta("teacher_manifest", teacher_manifest_payload)
        if teacher_aug_manifest_payload is not None:
            db.set_meta("teacher_aug_manifest", teacher_aug_manifest_payload)
            db.set_meta("teacher_aug_manifests", [teacher_aug_manifest_payload])
        if staged_priors_payload:
            db.set_meta("catalog_priors", staged_priors_payload)

        trivial = task.compute_trivial_floor(
            prepared,
            primary_metric=policy.primary_metric,
            task_config=policy.task_config,
        )
        anchors: dict[str, Any] = {"trivial": trivial}
        if reference_score is not None:
            anchors["reference"] = {
                "primary_metric": policy.primary_metric,
                "higher_is_better": policy.higher_is_better,
                "primary_score": float(reference_score),
            }

        ledger = LedgerStore(paths, db, policy.feedback_mode)
        ledger.write_anchors(anchors)
        ledger.append_event(
            "anchor",
            policy.lab_id,
            {"anchor": "trivial", **trivial},
            isolation_tier=policy.isolation_tier,
        )
        db.close()
        db = None

        ws = WorkspaceManager(paths, lab_id=policy.lab_id)
        attached_from: Path | None = None
        if attach is not None:
            attached_from = attach.expanduser().resolve()
            head_commit = ws.init_attach(
                attached_from,
                branch_name=f"weave/{policy.lab_id}",
                base_ref=base_ref,
            )
        else:
            tpl_stage = paths.scratch_dir / "init_templates"
            shutil.rmtree(tpl_stage, ignore_errors=True)
            tpl_stage.mkdir(parents=True, exist_ok=True)
            try:
                task.scaffold_templates(tpl_stage, overwrite=True)
                template_files = {
                    p.relative_to(tpl_stage).as_posix(): p.read_text(encoding="utf-8")
                    for p in sorted(tpl_stage.rglob("*"))
                    if p.is_file()
                }
                template_files.setdefault("requirements.txt", "numpy\npandas\npyarrow\npyyaml\n")
            finally:
                shutil.rmtree(tpl_stage, ignore_errors=True)
            head_commit = ws.init_greenfield(template_files)
    except typer.Exit:
        raise
    except Exception as exc:
        if db is not None:
            with contextlib.suppress(Exception):
                db.close()
        if not lab_home_existed:
            _rmtree_force_writable(paths.lab_home)
        raise _fail(str(exc)) from exc

    if json_out:
        init_json: dict[str, Any] = {
            "lab_id": policy.lab_id,
            "lab_home": str(paths.lab_home),
            "worktree_dir": str(paths.worktree_dir),
            "head_commit": head_commit,
            "policy_sha256": policy.canonical_sha256(),
            "policy": policy.model_dump(mode="json"),
            "anchors": anchors,
            "audit": audit.model_dump(mode="json"),
        }
        if teacher_manifest_payload is not None:
            init_json["teacher_manifest"] = teacher_manifest_payload
        if teacher_aug_manifest_payload is not None:
            init_json["teacher_aug_manifest"] = teacher_aug_manifest_payload
        if staged_priors_payload:
            init_json["catalog_priors"] = staged_priors_payload
        typer.echo(
            json.dumps(
                init_json,
                indent=2,
                sort_keys=True,
                allow_nan=False,
            )
        )
        return

    render_init_summary(
        _console(),
        paths=paths,
        policy=policy,
        anchors=anchors,
        head_commit=head_commit,
        attached_from=attached_from,
        teacher_manifest=teacher_manifest_payload,
        catalog_priors=staged_priors_payload or None,
    )


# ---------------------------------------------------------------------------
# Subcommand 2: weave baseline
# ---------------------------------------------------------------------------


@app.command("baseline")
def baseline_cmd(
    lab_id: Annotated[str | None, typer.Option("--lab-id", help="Lab identifier.")] = None,
    lab_home: Annotated[
        Path | None, typer.Option("--lab-home", help="Explicit lab home directory.")
    ] = None,
    labs_root: Annotated[
        Path | None, typer.Option("--labs-root", help="Root Weave directory.")
    ] = None,
    agent: Annotated[str, typer.Option("--agent", help="Agent adapter name.")] = "freehand_api",
    budget_min: Annotated[
        int | None,
        typer.Option(
            "--budget-min",
            min=1,
            help="Time budget in minutes (defaults to policy.baseline_budget_min).",
        ),
    ] = None,
    max_evals: Annotated[
        int | None,
        typer.Option(
            "--max-evals",
            min=1,
            help=(
                "Max baseline evaluations "
                "(defaults to policy.baseline_max_evals; must be <= policy ceiling)."
            ),
        ),
    ] = None,
    egress_profile: Annotated[
        EgressProfile,
        typer.Option(
            "--egress-profile",
            help="Constrained baseline egress profile (offline|packages-only).",
        ),
    ] = EgressProfile.PACKAGES_ONLY,
    provider: Annotated[
        str | None, typer.Option("--provider", help="LLM provider override.")
    ] = None,
    model: Annotated[str | None, typer.Option("--model", help="Model name override.")] = None,
    api_base: Annotated[
        str | None, typer.Option("--api-base", help="API base URL override.")
    ] = None,
    max_turns: Annotated[
        int | None, typer.Option("--max-turns", min=1, help="Max agent turns.")
    ] = None,
    user_prompt: Annotated[
        str | None, typer.Option("--user-prompt", help="Optional prompt add-on.")
    ] = None,
    sandbox_sif: Annotated[
        Path | None,
        typer.Option(
            "--sandbox-sif",
            help="Optional Apptainer SIF image path (defaults to WEAVE_SANDBOX_SIF).",
        ),
    ] = None,
    json_out: Annotated[bool, typer.Option("--json", help="Emit JSON output.")] = False,
) -> None:
    """Run environment-constrained Phase 0 Auto-Baseline to anchor `auto_baseline`."""
    if egress_profile not in _ALLOWED_BASELINE_EGRESS:
        raise _fail(
            f"--egress-profile for baseline must be 'offline' or 'packages-only', "
            f"got {egress_profile.value!r}"
        )

    try:
        paths = _resolve_host_lab_paths(lab_id=lab_id, lab_home=lab_home, labs_root=labs_root)
    except Exception as exc:
        raise _fail(str(exc)) from exc
    if not paths.policy_path.is_file():
        raise _fail(f"Lab policy not found at {paths.policy_path}")

    if agent.strip().lower() == "agy":
        typer.echo(f"Note: {AGY_TIER_B_CLEANROOM_CAVEAT}", err=True)

    overrides: dict[str, Any] = {}
    for key, val in (
        ("provider", provider),
        ("model", model),
        ("api_base", api_base),
        ("max_turns", max_turns),
        ("user_prompt", user_prompt),
    ):
        if val is not None:
            overrides[key] = val

    daemon_kwargs: dict[str, Any] = {}
    if sandbox_sif is not None:
        daemon_kwargs["sandbox_sif"] = sandbox_sif.expanduser()
    elif "sandbox_sif" in inspect.signature(LabDaemon.__init__).parameters:
        daemon_kwargs["sandbox_sif"] = None

    try:
        daemon = LabDaemon(paths, **daemon_kwargs)
        engine = CampaignEngine(daemon)
        summary = engine.run_baseline(
            agent,
            budget_min=budget_min,
            max_evals=max_evals,
            egress_profile=egress_profile,
            **overrides,
        )
    except Exception as exc:
        raise _fail(str(exc)) from exc

    if json_out:
        typer.echo(summary.model_dump_json(indent=2))
    else:
        render_baseline_summary(_console(), summary)

    if summary.status == "error":
        raise typer.Exit(code=1)


# ---------------------------------------------------------------------------
# Subcommand 3: weave run
# ---------------------------------------------------------------------------


def _execute_research_campaign(
    *,
    paths: LabPaths,
    labs_root: Path | None,
    lab_home: Path | None,
    agent: str,
    session_mode: str,
    max_episodes: int | None,
    web: bool,
    web_port: int | None,
    provider: str | None,
    model: str | None,
    api_base: str | None,
    max_turns: int | None,
    user_prompt: str | None,
    acquire_retries: int | None,
    acquire_interval_s: float | None,
    max_parallel_branches: int | None = None,
    portfolio_schedule: str | None = None,
    coordinator_wake_every: int | None = None,
    coordinator_model: str | None = None,
    sandbox_sif: Path | None = None,
    json_out: bool,
) -> None:
    """Shared host runner for `weave run` and `weave resume`."""
    norm_mode = session_mode.strip().lower()
    if norm_mode not in _VALID_SESSION_MODES:
        raise _fail(
            f"--session-mode must be 'auto', 'continuous', or 'episodic', got {session_mode!r}"
        )
    try:
        resolved_schedule = _parse_portfolio_schedule_opt(portfolio_schedule)
    except ValueError as exc:
        raise _fail(str(exc)) from exc
    acquire_interval_s = _validate_optional_finite_float(
        acquire_interval_s, "--acquire-interval-s", min_value=0.0
    )

    if agent.strip().lower() == "agy":
        typer.echo(f"Note: {AGY_TIER_B_CLEANROOM_CAVEAT}", err=True)

    stop_web: Callable[[], None] | None = None
    if web:
        web_labs_root = (
            _resolve_weave_home(labs_root)
            if (labs_root is not None or lab_home is None)
            else (
                paths.lab_home.parent.parent
                if paths.lab_home.parent.name == "labs"
                else paths.lab_home.parent
            )
        )
        try:
            web_url, _web_token, stop_web = _launch_web_dashboard(
                web_labs_root,
                host="127.0.0.1",
                port=web_port,
                lab_id=paths.lab_home.name,
            )
        except Exception as exc:
            raise _fail(f"Failed to start weave web server: {exc}") from exc
        if json_out:
            typer.echo(f"Weave web dashboard: {web_url}", err=True)
        else:
            typer.echo(f"Weave web dashboard: {web_url}")

    overrides: dict[str, Any] = {}
    for key, val in (
        ("provider", provider),
        ("model", model),
        ("api_base", api_base),
        ("max_turns", max_turns),
        ("user_prompt", user_prompt),
    ):
        if val is not None:
            overrides[key] = val

    resolved_coordinator_model = _normalize_optional_str(coordinator_model)
    daemon_kwargs: dict[str, Any] = {
        "acquire_retries": acquire_retries,
        "acquire_interval_s": acquire_interval_s,
    }
    if sandbox_sif is not None:
        daemon_kwargs["sandbox_sif"] = sandbox_sif.expanduser()
    elif "sandbox_sif" in inspect.signature(LabDaemon.__init__).parameters:
        daemon_kwargs["sandbox_sif"] = None

    try:
        daemon = LabDaemon(paths, **daemon_kwargs)
        engine = CampaignEngine(daemon)
        summary = engine.run_research(
            agent,
            session_mode=cast(Any, norm_mode),
            max_episodes=max_episodes,
            max_parallel_branches=max_parallel_branches,
            coordinator_model=resolved_coordinator_model,
            portfolio_schedule=resolved_schedule,
            coordinator_wake_every=coordinator_wake_every,
            **overrides,
        )
    except typer.Exit:
        raise
    except Exception as exc:
        raise _fail(str(exc)) from exc
    finally:
        if stop_web is not None:
            with contextlib.suppress(Exception):
                stop_web()

    if json_out:
        typer.echo(summary.model_dump_json(indent=2))
    else:
        portfolio_data: dict[str, Any] | None = None
        with contextlib.suppress(Exception):
            if (
                getattr(getattr(daemon, "policy", None), "exploration_mode", None)
                == ExplorationMode.PORTFOLIO
            ):
                status_after = build_lab_status_payload(paths)
                cand = status_after.get("portfolio")
                if isinstance(cand, dict) and cand.get("enabled"):
                    portfolio_data = cand
        render_campaign_summary(_console(), summary, portfolio=portfolio_data)
        if summary.stop_reason in {"max_compute_budget", "max_val_evals"}:
            root_arg = f" --labs-root {labs_root}" if labs_root is not None else ""
            if summary.stop_reason == "max_compute_budget":
                flag_hint = "--add-budget <AMOUNT>"
                reason_txt = "compute budget ceiling reached"
            else:
                flag_hint = "--add-evals <N>"
                reason_txt = "validation eval ceiling reached"
            typer.echo(
                f"Hint: {reason_txt}. Continue with: "
                f"weave resume{root_arg} --lab-id {paths.lab_home.name} {flag_hint}",
                err=True,
            )

    if summary.stop_reason == "error":
        raise typer.Exit(code=1)


@app.command("run")
def run_cmd(
    lab_id: Annotated[str | None, typer.Option("--lab-id", help="Lab identifier.")] = None,
    lab_home: Annotated[
        Path | None, typer.Option("--lab-home", help="Explicit lab home directory.")
    ] = None,
    labs_root: Annotated[
        Path | None, typer.Option("--labs-root", help="Root Weave directory.")
    ] = None,
    agent: Annotated[str, typer.Option("--agent", help="Agent adapter name.")] = "freehand_api",
    session_mode: Annotated[
        str, typer.Option("--session-mode", help="Session mode (auto|continuous|episodic).")
    ] = "auto",
    max_episodes: Annotated[
        int | None, typer.Option("--max-episodes", min=1, help="Max episodes in episodic mode.")
    ] = None,
    web: Annotated[
        bool, typer.Option("--web", help="Launch weave web dashboard alongside run.")
    ] = False,
    web_port: Annotated[
        int | None,
        typer.Option(
            "--web-port",
            min=0,
            max=65535,
            help="Web UI port (defaults to 8765 with automatic fallback if busy; 0 = ephemeral).",
        ),
    ] = None,
    provider: Annotated[
        str | None, typer.Option("--provider", help="LLM provider override.")
    ] = None,
    model: Annotated[str | None, typer.Option("--model", help="Model name override.")] = None,
    api_base: Annotated[
        str | None, typer.Option("--api-base", help="API base URL override.")
    ] = None,
    max_turns: Annotated[
        int | None, typer.Option("--max-turns", min=1, help="Max turns per episode.")
    ] = None,
    user_prompt: Annotated[
        str | None, typer.Option("--user-prompt", help="Optional prompt add-on.")
    ] = None,
    acquire_retries: Annotated[
        int | None,
        typer.Option(
            "--acquire-retries",
            min=0,
            help="Retries when remote GPU provisioning hits transient capacity/timeout errors.",
        ),
    ] = None,
    acquire_interval_s: Annotated[
        float | None,
        typer.Option(
            "--acquire-interval-s",
            min=0.0,
            help="Seconds to wait between remote GPU acquisition retries.",
        ),
    ] = None,
    max_parallel_branches: Annotated[
        int | None,
        typer.Option(
            "--max-parallel-branches",
            min=1,
            max=64,
            help="Runtime override for max concurrent portfolio branches.",
        ),
    ] = None,
    portfolio_schedule: Annotated[
        str | None,
        typer.Option(
            "--portfolio-schedule",
            help="Optional runtime override for portfolio schedule (sync|async).",
        ),
    ] = None,
    coordinator_wake_every: Annotated[
        int | None,
        typer.Option(
            "--coordinator-wake-every",
            min=1,
            max=64,
            help="Optional async-mode runtime override: wake Coordinator every N completed slots.",
        ),
    ] = None,
    coordinator_model: Annotated[
        str | None,
        typer.Option(
            "--coordinator-model",
            help="Optional separate LLM model name for portfolio Coordinator rounds.",
        ),
    ] = None,
    sandbox_sif: Annotated[
        Path | None,
        typer.Option(
            "--sandbox-sif",
            help="Optional Apptainer SIF image path (defaults to WEAVE_SANDBOX_SIF).",
        ),
    ] = None,
    json_out: Annotated[bool, typer.Option("--json", help="Emit JSON output.")] = False,
) -> None:
    """Run the autonomous Research Phase campaign inside hard policy ceilings."""
    try:
        paths = _resolve_host_lab_paths(lab_id=lab_id, lab_home=lab_home, labs_root=labs_root)
    except Exception as exc:
        raise _fail(str(exc)) from exc
    if not paths.policy_path.is_file():
        raise _fail(f"Lab policy not found at {paths.policy_path}")

    _execute_research_campaign(
        paths=paths,
        labs_root=labs_root,
        lab_home=lab_home,
        agent=agent,
        session_mode=session_mode,
        max_episodes=max_episodes,
        web=web,
        web_port=web_port,
        provider=provider,
        model=model,
        api_base=api_base,
        max_turns=max_turns,
        user_prompt=user_prompt,
        acquire_retries=acquire_retries,
        acquire_interval_s=acquire_interval_s,
        max_parallel_branches=max_parallel_branches,
        portfolio_schedule=portfolio_schedule,
        coordinator_wake_every=coordinator_wake_every,
        coordinator_model=coordinator_model,
        sandbox_sif=sandbox_sif,
        json_out=json_out,
    )


# ---------------------------------------------------------------------------
# Subcommand 3b: weave resume (host-only budget/eval top-up + continuation)
# ---------------------------------------------------------------------------


@app.command("resume")
def resume_cmd(
    lab_id: Annotated[str | None, typer.Option("--lab-id", help="Lab identifier.")] = None,
    lab_home: Annotated[
        Path | None, typer.Option("--lab-home", help="Explicit lab home directory.")
    ] = None,
    labs_root: Annotated[
        Path | None, typer.Option("--labs-root", help="Root Weave directory.")
    ] = None,
    add_budget: Annotated[
        float | None,
        typer.Option(
            "--add-budget",
            help="Add fresh compute budget on top of max(current ceiling, current spend).",
        ),
    ] = None,
    max_compute_budget: Annotated[
        float | None,
        typer.Option(
            "--max-compute-budget",
            help="Raise the absolute compute budget ceiling (must exceed current ceiling & spend).",
        ),
    ] = None,
    add_evals: Annotated[
        int | None,
        typer.Option(
            "--add-evals",
            min=1,
            help="Add extra validation evals on top of max(current ceiling, used evals).",
        ),
    ] = None,
    max_val_evals: Annotated[
        int | None,
        typer.Option(
            "--max-val-evals",
            min=1,
            help="Raise the absolute validation eval ceiling (must exceed current ceiling & used).",
        ),
    ] = None,
    reason: Annotated[
        str,
        typer.Option(
            "--reason",
            help="Operator rationale recorded in the hash-chained ledger when raising ceilings.",
        ),
    ] = "",
    budget_only: Annotated[
        bool,
        typer.Option(
            "--budget-only",
            help="Amend budget/eval ceilings and exit without launching an agent session.",
        ),
    ] = False,
    agent: Annotated[str, typer.Option("--agent", help="Agent adapter name.")] = "freehand_api",
    session_mode: Annotated[
        str, typer.Option("--session-mode", help="Session mode (auto|continuous|episodic).")
    ] = "auto",
    max_episodes: Annotated[
        int | None, typer.Option("--max-episodes", min=1, help="Max episodes in episodic mode.")
    ] = None,
    web: Annotated[
        bool, typer.Option("--web", help="Launch weave web dashboard alongside resume.")
    ] = False,
    web_port: Annotated[
        int | None,
        typer.Option(
            "--web-port",
            min=0,
            max=65535,
            help="Web UI port (defaults to 8765 with automatic fallback if busy; 0 = ephemeral).",
        ),
    ] = None,
    provider: Annotated[
        str | None, typer.Option("--provider", help="LLM provider override.")
    ] = None,
    model: Annotated[str | None, typer.Option("--model", help="Model name override.")] = None,
    api_base: Annotated[
        str | None, typer.Option("--api-base", help="API base URL override.")
    ] = None,
    max_turns: Annotated[
        int | None, typer.Option("--max-turns", min=1, help="Max turns per episode.")
    ] = None,
    user_prompt: Annotated[
        str | None, typer.Option("--user-prompt", help="Optional prompt add-on.")
    ] = None,
    acquire_retries: Annotated[
        int | None,
        typer.Option(
            "--acquire-retries",
            min=0,
            help="Retries when remote GPU provisioning hits transient capacity/timeout errors.",
        ),
    ] = None,
    acquire_interval_s: Annotated[
        float | None,
        typer.Option(
            "--acquire-interval-s",
            min=0.0,
            help="Seconds to wait between remote GPU acquisition retries.",
        ),
    ] = None,
    max_parallel_branches: Annotated[
        int | None,
        typer.Option(
            "--max-parallel-branches",
            min=1,
            max=64,
            help="Runtime override for max concurrent portfolio branches.",
        ),
    ] = None,
    portfolio_schedule: Annotated[
        str | None,
        typer.Option(
            "--portfolio-schedule",
            help="Optional runtime override for portfolio schedule (sync|async).",
        ),
    ] = None,
    coordinator_wake_every: Annotated[
        int | None,
        typer.Option(
            "--coordinator-wake-every",
            min=1,
            max=64,
            help="Optional async-mode runtime override: wake Coordinator every N completed slots.",
        ),
    ] = None,
    coordinator_model: Annotated[
        str | None,
        typer.Option(
            "--coordinator-model",
            help="Optional separate LLM model name for portfolio Coordinator rounds.",
        ),
    ] = None,
    sandbox_sif: Annotated[
        Path | None,
        typer.Option(
            "--sandbox-sif",
            help="Optional Apptainer SIF image path (defaults to WEAVE_SANDBOX_SIF).",
        ),
    ] = None,
    json_out: Annotated[bool, typer.Option("--json", help="Emit JSON output.")] = False,
) -> None:
    """Resume an existing campaign, optionally raising compute budget or val eval ceilings."""
    norm_mode = session_mode.strip().lower()
    if norm_mode not in _VALID_SESSION_MODES:
        raise _fail(
            f"--session-mode must be 'auto', 'continuous', or 'episodic', got {session_mode!r}"
        )
    add_budget = _validate_optional_finite_float(
        add_budget, "--add-budget", min_value=0.0, strict_min=True
    )
    max_compute_budget = _validate_optional_finite_float(
        max_compute_budget, "--max-compute-budget", min_value=0.0, strict_min=True
    )
    acquire_interval_s = _validate_optional_finite_float(
        acquire_interval_s, "--acquire-interval-s", min_value=0.0
    )

    has_amendment = any(
        val is not None for val in (add_budget, max_compute_budget, add_evals, max_val_evals)
    )
    if budget_only and not has_amendment:
        raise _fail(
            "--budget-only requires at least one of --add-budget, --max-compute-budget, "
            "--add-evals, or --max-val-evals"
        )

    try:
        paths = _resolve_host_lab_paths(lab_id=lab_id, lab_home=lab_home, labs_root=labs_root)
    except Exception as exc:
        raise _fail(str(exc)) from exc
    if not paths.policy_path.is_file():
        raise _fail(f"Lab policy not found at {paths.policy_path}")

    # Validate adapter before mutating policy.json so a typo never leaves an orphaned amendment.
    if not budget_only:
        try:
            _engine_mod.get_agent(agent)
        except Exception as exc:
            raise _fail(f"Invalid --agent {agent!r}: {exc}") from exc

    if has_amendment:
        try:
            amendment = amend_lab_budget(
                paths,
                add_budget=add_budget,
                max_compute_budget=max_compute_budget,
                add_evals=add_evals,
                max_val_evals=max_val_evals,
                reason=reason,
            )
        except Exception as exc:
            raise _fail(str(exc)) from exc

        if budget_only:
            if json_out:
                typer.echo(amendment.model_dump_json(indent=2))
            elif amendment.amended:
                typer.echo(
                    f"Updated '{amendment.lab_id}': "
                    f"compute {amendment.old_max_compute_budget:.4g} -> "
                    f"{amendment.new_max_compute_budget:.4g}, "
                    f"val_evals {amendment.old_max_val_evals} -> {amendment.new_max_val_evals} "
                    f"(ledger seq #{amendment.ledger_seq})"
                )
            else:
                typer.echo(f"No policy change needed for '{amendment.lab_id}'.")
            return

        if amendment.amended:
            note = (
                f"Budget updated for '{amendment.lab_id}': "
                f"compute {amendment.old_max_compute_budget:.4g} -> "
                f"{amendment.new_max_compute_budget:.4g}, "
                f"val_evals {amendment.old_max_val_evals} -> {amendment.new_max_val_evals} "
                f"(ledger seq #{amendment.ledger_seq})"
            )
            typer.echo(note, err=json_out)

    _execute_research_campaign(
        paths=paths,
        labs_root=labs_root,
        lab_home=lab_home,
        agent=agent,
        session_mode=norm_mode,
        max_episodes=max_episodes,
        web=web,
        web_port=web_port,
        provider=provider,
        model=model,
        api_base=api_base,
        max_turns=max_turns,
        user_prompt=user_prompt,
        acquire_retries=acquire_retries,
        acquire_interval_s=acquire_interval_s,
        max_parallel_branches=max_parallel_branches,
        portfolio_schedule=portfolio_schedule,
        coordinator_wake_every=coordinator_wake_every,
        coordinator_model=coordinator_model,
        sandbox_sif=sandbox_sif,
        json_out=json_out,
    )


# ---------------------------------------------------------------------------
# Subcommand 4: weave exec (sandboxed UDS client)
# ---------------------------------------------------------------------------


@app.command("exec")
def exec_cmd(
    cmd: Annotated[
        list[str] | None,
        typer.Argument(help="Command after `--`, or `<status|logs|cancel> <job_id>`."),
    ] = None,
    action: Annotated[
        str, typer.Option("--action", help="Execution action (run|status|logs|cancel).")
    ] = "run",
    job_id: Annotated[
        str | None, typer.Option("--job-id", help="Detached job ID for status/logs/cancel.")
    ] = None,
    backend: Annotated[
        str,
        typer.Option("--backend", help="Compute backend (local|local_gpu|slurm|colab|ssh)."),
    ] = "local",
    gpu: Annotated[
        str | None,
        typer.Option(
            "--gpu",
            help=(
                "Requested GPU/TPU shape or ordered comma-separated pool "
                "(e.g. G4,A100+HM,A100,H100)."
            ),
        ),
    ] = None,
    min_vram_gb: Annotated[
        float | None,
        typer.Option(
            "--min-vram-gb",
            help=(
                "Minimum GPU VRAM in GB "
                "(auto-sorted cheapest-first within policy.allowed_gpus)."
            ),
        ),
    ] = None,
    acquire_timeout: Annotated[
        float | None,
        typer.Option(
            "--acquire-timeout",
            help=(
                "Optional capacity wait timeout in seconds "
                "(default: wait until allocated or cancelled)."
            ),
        ),
    ] = None,
    detach: Annotated[
        bool, typer.Option("--detach", help="Run job detached and return job_id.")
    ] = False,
    upload: Annotated[
        list[str] | None,
        typer.Option("--upload", help="Worktree path to upload (repeatable)."),
    ] = None,
    download: Annotated[
        list[str] | None,
        typer.Option("--download", help="Remote path (or remote:local) to download (repeatable)."),
    ] = None,
    checkpoint_dir: Annotated[
        str | None,
        typer.Option("--checkpoint-dir", help="Checkpoint directory to watch and mirror."),
    ] = None,
    sync_dir: Annotated[
        str | None,
        typer.Option("--sync-dir", help="Local worktree destination for checkpoint mirroring."),
    ] = None,
    sync_interval_min: Annotated[
        float | None,
        typer.Option("--sync-interval-min", help="Requested checkpoint sync interval (minutes)."),
    ] = None,
    allow_high_burn: Annotated[
        bool,
        typer.Option("--allow-high-burn", help="Request high-burn GPU if policy permits."),
    ] = False,
    fresh_lease: Annotated[
        bool,
        typer.Option(
            "--fresh-lease",
            help="Rotate any idle warm lease on this backend before starting the job.",
        ),
    ] = False,
    offset: Annotated[
        int, typer.Option("--offset", min=0, help="Byte offset for `--action logs`.")
    ] = 0,
    max_bytes: Annotated[
        int, typer.Option("--max-bytes", min=1, help="Max log bytes to fetch.")
    ] = 65536,
    timeout_s: Annotated[
        float | None, typer.Option("--timeout-s", help="Optional sync job timeout (s).")
    ] = None,
    cwd: Annotated[
        str | None, typer.Option("--cwd", help="Optional working directory inside worker.")
    ] = None,
    broker_sock: Annotated[
        str | None,
        typer.Option("--broker-sock", envvar="WEAVE_BROKER_SOCK", help="Broker UDS socket path."),
    ] = None,
    broker_token: Annotated[
        str | None,
        typer.Option("--broker-token", envvar="WEAVE_BROKER_TOKEN", help="Broker auth token."),
    ] = None,
    json_out: Annotated[bool, typer.Option("--json", help="Emit JSON output.")] = False,
) -> None:
    """Execute or manage a compute job via the trusted Zone 1 UDS broker."""
    resolved_action = action.strip().lower()
    resolved_job_id = job_id
    resolved_cmd = list(cmd or [])

    if (
        "--" not in sys.argv
        and resolved_action == "run"
        and resolved_job_id is None
        and len(resolved_cmd) == 2
        and resolved_cmd[0] in {"status", "logs", "cancel"}
    ):
        resolved_action = resolved_cmd[0]
        resolved_job_id = resolved_cmd[1]
        resolved_cmd = []

    if resolved_action not in _VALID_EXEC_ACTIONS:
        raise _fail(f"Unsupported --action {action!r}; expected run|status|logs|cancel")

    request_id = f"req-{uuid.uuid4().hex[:12]}"
    params: dict[str, Any] = {"action": resolved_action}
    if resolved_action == "run":
        if not resolved_cmd:
            raise _fail(
                "`weave exec` requires a command after `--` (e.g. `weave exec -- python train.py`)"
            )
        if gpu is not None and min_vram_gb is not None:
            raise _fail("Cannot specify both --gpu and --min-vram-gb")
        if gpu is not None:
            try:
                parse_gpu_pool(gpu)
            except ValueError as exc:
                raise _fail(str(exc)) from exc
        if min_vram_gb is not None and (
            isinstance(min_vram_gb, bool)
            or not math.isfinite(float(min_vram_gb))
            or float(min_vram_gb) <= 0.0
        ):
            raise _fail(f"--min-vram-gb must be finite and > 0, got {min_vram_gb!r}")
        if acquire_timeout is not None and (
            isinstance(acquire_timeout, bool)
            or not math.isfinite(float(acquire_timeout))
            or float(acquire_timeout) < 0.0
        ):
            raise _fail(f"--acquire-timeout must be finite and >= 0, got {acquire_timeout!r}")
        sync_interval_min = _validate_optional_finite_float(
            sync_interval_min, "--sync-interval-min", min_value=0.0, strict_min=True
        )
        timeout_s = _validate_optional_finite_float(
            timeout_s, "--timeout-s", min_value=0.0, strict_min=True
        )
        params["cmd"] = resolved_cmd
        params["backend"] = backend
        params["request_id"] = request_id
        if gpu is not None:
            params["gpu"] = gpu
        if min_vram_gb is not None:
            params["min_vram_gb"] = float(min_vram_gb)
        if acquire_timeout is not None:
            params["acquire_timeout_s"] = float(acquire_timeout)
        if detach:
            params["detach"] = True
        if upload:
            params["upload"] = list(upload)
        if download:
            params["download"] = list(download)
        if checkpoint_dir is not None:
            params["checkpoint_dir"] = checkpoint_dir
        if sync_dir is not None:
            params["sync_dir"] = sync_dir
        if sync_interval_min is not None:
            params["sync_interval_min"] = float(sync_interval_min)
        if allow_high_burn:
            params["allow_high_burn"] = True
        if fresh_lease:
            params["fresh_lease"] = True
        if timeout_s is not None:
            params["timeout_s"] = float(timeout_s)
        if cwd is not None:
            params["cwd"] = cwd
    else:
        if not resolved_job_id:
            raise _fail(f"`weave exec --action {resolved_action}` requires --job-id")
        params["job_id"] = resolved_job_id
        if resolved_action == "logs":
            params["offset"] = offset
            params["max_bytes"] = max_bytes

    norm_backend = backend.strip().lower()
    if resolved_action == "run" and detach:
        client_timeout_s: float | None = None
    elif resolved_action == "run" and not detach:
        if timeout_s is None:
            client_timeout_s = None
        elif norm_backend == "local" or (
            acquire_timeout is not None and float(acquire_timeout) == 0.0
        ):
            client_timeout_s = max(300.0, float(timeout_s) + 30.0)
        elif acquire_timeout is not None:
            client_timeout_s = max(300.0, float(timeout_s) + float(acquire_timeout) + 60.0)
        else:
            client_timeout_s = None
    else:
        client_timeout_s = 300.0

    try:
        client = _build_broker_client(broker_sock, broker_token, timeout_s=client_timeout_s)
        result = client.call("exec", params)
    except KeyboardInterrupt:
        if resolved_action == "run":
            with contextlib.suppress(Exception):
                cancel_client = _build_broker_client(broker_sock, broker_token, timeout_s=2.0)
                cancel_client.call(
                    "exec",
                    {"action": "cancel_wait", "request_id": request_id},
                )
        raise typer.Exit(code=130) from None
    except (BrokerClientError, ValueError) as exc:
        raise _fail(str(exc)) from exc

    if json_out:
        typer.echo(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
    elif resolved_action == "run":
        if result.get("detached"):
            _console().print(
                f"Detached job started: job_id={result.get('job_id')} "
                f"backend={result.get('backend')} state={result.get('state')}"
            )
            ttl_warning = result.get("ttl_warning")
            if ttl_warning:
                Console(stderr=True).print(f"[yellow]Warning:[/yellow] {ttl_warning}")
        else:
            out_text = str(result.get("output") or "")
            if out_text:
                sys.stdout.write(out_text)
                if not out_text.endswith("\n"):
                    sys.stdout.write("\n")
                sys.stdout.flush()
            if result.get("error"):
                Console(stderr=True).print(f"[red]{result['error']}[/red]")
    elif resolved_action == "logs":
        out_text = str(result.get("output") or "")
        if out_text:
            sys.stdout.write(out_text)
            if not out_text.endswith("\n"):
                sys.stdout.write("\n")
            sys.stdout.flush()
    else:
        _console().print(json.dumps(result, indent=2, sort_keys=True))

    if resolved_action == "run" and not result.get("detached"):
        rc = int(result.get("returncode", 0))
        if rc != 0:
            raise typer.Exit(code=rc)


# ---------------------------------------------------------------------------
# Subcommand 5: weave eval (sandboxed UDS client)
# ---------------------------------------------------------------------------


@app.command("eval")
def eval_cmd(
    checkpoint: Annotated[
        str | None, typer.Option("--checkpoint", help="Checkpoint path or `remote:<path>`.")
    ] = None,
    preds: Annotated[
        str | None, typer.Option("--preds", help="Predictions file (public-val-inputs only).")
    ] = None,
    phase: Annotated[
        str | None, typer.Option("--phase", help="Evaluation phase (research|baseline).")
    ] = None,
    backend: Annotated[
        str,
        typer.Option("--backend", help="Evaluation backend (local|local_gpu|slurm|colab|ssh)."),
    ] = "local",
    gpu: Annotated[
        str | None,
        typer.Option(
            "--gpu",
            help=(
                "Requested GPU/TPU shape or ordered comma-separated pool "
                "(e.g. G4,A100+HM,A100,H100)."
            ),
        ),
    ] = None,
    min_vram_gb: Annotated[
        float | None,
        typer.Option(
            "--min-vram-gb",
            help=(
                "Minimum GPU VRAM in GB "
                "(auto-sorted cheapest-first within policy.allowed_gpus)."
            ),
        ),
    ] = None,
    acquire_timeout: Annotated[
        float | None,
        typer.Option(
            "--acquire-timeout",
            help=(
                "Optional capacity wait timeout in seconds "
                "(default: wait until allocated or cancelled)."
            ),
        ),
    ] = None,
    oof_score: Annotated[
        float | None,
        typer.Option("--oof-score", help="Local OOF score (required for thresholdout)."),
    ] = None,
    separate_eval_vm: Annotated[
        bool,
        typer.Option("--separate-eval-vm", help="Force ephemeral isolated remote VM for eval."),
    ] = False,
    broker_sock: Annotated[
        str | None,
        typer.Option("--broker-sock", envvar="WEAVE_BROKER_SOCK", help="Broker UDS socket path."),
    ] = None,
    broker_token: Annotated[
        str | None,
        typer.Option("--broker-token", envvar="WEAVE_BROKER_TOKEN", help="Broker auth token."),
    ] = None,
    json_out: Annotated[bool, typer.Option("--json", help="Emit JSON output.")] = False,
) -> None:
    """Submit a checkpoint or predictions for blinded Zone 1/Zone 3 evaluation."""
    if gpu is not None and min_vram_gb is not None:
        raise _fail("Cannot specify both --gpu and --min-vram-gb")
    if gpu is not None:
        try:
            parse_gpu_pool(gpu)
        except ValueError as exc:
            raise _fail(str(exc)) from exc
    if min_vram_gb is not None and (
        isinstance(min_vram_gb, bool)
        or not math.isfinite(float(min_vram_gb))
        or float(min_vram_gb) <= 0.0
    ):
        raise _fail(f"--min-vram-gb must be finite and > 0, got {min_vram_gb!r}")
    if acquire_timeout is not None and (
        isinstance(acquire_timeout, bool)
        or not math.isfinite(float(acquire_timeout))
        or float(acquire_timeout) < 0.0
    ):
        raise _fail(f"--acquire-timeout must be finite and >= 0, got {acquire_timeout!r}")
    oof_score = _validate_optional_finite_float(oof_score, "--oof-score")

    request_id = f"req-{uuid.uuid4().hex[:12]}"
    params: dict[str, Any] = {"backend": backend, "request_id": request_id}
    if checkpoint is not None:
        params["checkpoint"] = checkpoint
    if preds is not None:
        params["preds"] = preds
    if phase is not None:
        norm_phase = phase.strip().lower()
        if norm_phase not in {"research", "baseline"}:
            raise _fail(f"--phase must be 'research' or 'baseline', got {phase!r}")
        params["phase"] = norm_phase
    if gpu is not None:
        params["gpu"] = gpu
    if min_vram_gb is not None:
        params["min_vram_gb"] = float(min_vram_gb)
    if acquire_timeout is not None:
        params["acquire_timeout_s"] = float(acquire_timeout)
    if oof_score is not None:
        params["oof_score"] = float(oof_score)
    if separate_eval_vm:
        params["separate_eval_vm"] = True

    try:
        client = _build_broker_client(broker_sock, broker_token, timeout_s=None)
        receipt = client.call("eval", params)
    except KeyboardInterrupt:
        with contextlib.suppress(Exception):
            cancel_client = _build_broker_client(broker_sock, broker_token, timeout_s=2.0)
            cancel_client.call(
                "exec",
                {"action": "cancel_wait", "request_id": request_id},
            )
        raise typer.Exit(code=130) from None
    except (BrokerClientError, ValueError) as exc:
        raise _fail(str(exc)) from exc

    if json_out:
        typer.echo(json.dumps(receipt, indent=2, sort_keys=True, allow_nan=False))
    else:
        render_eval_receipt(_console(), receipt)


# ---------------------------------------------------------------------------
# Subcommand 6: weave decide (sandboxed UDS client)
# ---------------------------------------------------------------------------


@app.command("decide")
def decide_cmd(
    action: Annotated[
        DecisionAction, typer.Argument(help="Decision action (keep|pivot|discard|stop).")
    ],
    rationale: Annotated[
        str, typer.Option("--rationale", "-r", help="Scientific rationale for decision.")
    ] = "",
    eval_id: Annotated[
        int | None, typer.Option("--eval-id", min=1, help="Linked evaluation ID.")
    ] = None,
    promote: Annotated[
        bool,
        typer.Option(
            "--promote", help="Explicitly promote eval_id as best_eval (requires rationale)."
        ),
    ] = False,
    broker_sock: Annotated[
        str | None,
        typer.Option("--broker-sock", envvar="WEAVE_BROKER_SOCK", help="Broker UDS socket path."),
    ] = None,
    broker_token: Annotated[
        str | None,
        typer.Option("--broker-token", envvar="WEAVE_BROKER_TOKEN", help="Broker auth token."),
    ] = None,
    json_out: Annotated[bool, typer.Option("--json", help="Emit JSON output.")] = False,
) -> None:
    """Record a git checkpoint, rollback, or campaign stop via the Zone 1 broker."""
    params: dict[str, Any] = {
        "action": action.value,
        "rationale": rationale,
        "promote": promote,
    }
    if eval_id is not None:
        params["eval_id"] = eval_id

    try:
        client = _build_broker_client(broker_sock, broker_token)
        record = client.call("decide", params)
    except (BrokerClientError, ValueError) as exc:
        raise _fail(str(exc)) from exc

    if json_out:
        typer.echo(json.dumps(record, indent=2, sort_keys=True, allow_nan=False))
    else:
        render_decision_record(_console(), record)


# ---------------------------------------------------------------------------
# Subcommand 6b: weave portfolio (Coordinator-only UDS client subcommand group)
# ---------------------------------------------------------------------------


def _call_portfolio_rpc(
    params: dict[str, Any],
    *,
    broker_sock: str | None,
    broker_token: str | None,
) -> dict[str, Any]:
    try:
        client = _build_broker_client(broker_sock, broker_token, timeout_s=300.0)
        return client.call("portfolio", params)
    except (BrokerClientError, ValueError) as exc:
        raise _fail(str(exc)) from exc


@portfolio_app.command("create-branch")
def portfolio_create_branch_cmd(
    branch_id: Annotated[
        str,
        typer.Option(
            "--id",
            "--branch-id",
            help="Unique branch identifier (alphanumeric, `_`, `-`).",
        ),
    ],
    name: Annotated[
        str,
        typer.Option("--name", help="Human-readable branch display name."),
    ],
    family: Annotated[
        str,
        typer.Option("--family", help="Architecture family identifier."),
    ],
    budget_cap: Annotated[
        float,
        typer.Option("--budget-cap", min=0.0, help="Per-round compute budget cap."),
    ],
    eval_cap: Annotated[
        int,
        typer.Option("--eval-cap", min=0, help="Per-round validation evaluation cap."),
    ],
    hypothesis: Annotated[
        str,
        typer.Option("--hypothesis", help="Scientific hypothesis for this branch."),
    ] = "",
    round_id: Annotated[
        int | None,
        typer.Option("--round", min=1, help="Optional target round number."),
    ] = None,
    parent_branch: Annotated[
        str | None,
        typer.Option("--parent-branch", help="Optional parent branch ID to fork from."),
    ] = None,
    parent_commit: Annotated[
        str | None,
        typer.Option("--parent-commit", help="Optional parent git commit SHA/ref to fork from."),
    ] = None,
    secondary_parents: Annotated[
        list[str] | None,
        typer.Option(
            "--secondary-parents",
            help=(
                "Optional CSV/repeatable secondary parent branch IDs mounted read-only "
                "at /lab/parents/<id>/ for multi-parent crossover."
            ),
        ),
    ] = None,
    parents: Annotated[
        str | None,
        typer.Option(
            "--parents",
            help="Shorthand CSV 'primary,secondary1,secondary2' for multi-parent crossover fork.",
        ),
    ] = None,
    directives: Annotated[
        str,
        typer.Option("--directives", help="Optional directives for the branch researcher."),
    ] = "",
    model: Annotated[
        str | None,
        typer.Option("--model", help="Optional explicit LLM model override for this branch."),
    ] = None,
    model_tier: Annotated[
        str | None,
        typer.Option(
            "--model-tier",
            help="Optional configured branch model tier name (from policy.branch_model_tiers).",
        ),
    ] = None,
    max_turns: Annotated[
        int | None,
        typer.Option("--max-turns", min=1, max=500, help="Optional sprint turn cap for the round."),
    ] = None,
    time_limit_s: Annotated[
        float | None,
        typer.Option(
            "--time-limit-s",
            help="Optional wall-clock round time limit in seconds (> 0).",
        ),
    ] = None,
    broker_sock: Annotated[
        str | None,
        typer.Option("--broker-sock", envvar="WEAVE_BROKER_SOCK", help="Broker UDS socket path."),
    ] = None,
    broker_token: Annotated[
        str | None,
        typer.Option("--broker-token", envvar="WEAVE_BROKER_TOKEN", help="Broker auth token."),
    ] = None,
    json_out: Annotated[bool, typer.Option("--json", help="Emit JSON output.")] = False,
) -> None:
    """Create or fork an isolated portfolio branch worktree (Coordinator-only)."""
    if not math.isfinite(budget_cap):
        raise _fail(f"--budget-cap must be a finite number >= 0, got {budget_cap!r}")
    if time_limit_s is not None and (not math.isfinite(time_limit_s) or time_limit_s <= 0.0):
        raise _fail(f"--time-limit-s must be a finite number > 0, got {time_limit_s!r}")

    params: dict[str, Any] = {
        "action": "create_branch",
        "branch_id": branch_id,
        "display_name": name,
        "architecture_family": family,
        "hypothesis": hypothesis,
        "budget_cap": float(budget_cap),
        "eval_cap": int(eval_cap),
        "directives": directives,
    }
    if model is not None:
        params["model"] = model
    if model_tier is not None:
        params["model_tier"] = model_tier
    if max_turns is not None:
        params["max_turns"] = int(max_turns)
    if time_limit_s is not None:
        params["time_limit_s"] = float(time_limit_s)
    if round_id is not None:
        params["round_id"] = int(round_id)
    if parent_branch is not None:
        params["parent_branch_id"] = parent_branch
    if parent_commit is not None:
        params["parent_commit"] = parent_commit
    parsed_secondary = _parse_csv_list(secondary_parents)
    if parsed_secondary:
        params["secondary_parent_ids"] = parsed_secondary
    if parents is not None:
        parsed_parents = _parse_csv_list([parents])
        if parsed_parents:
            params["parents"] = parsed_parents

    result = _call_portfolio_rpc(params, broker_sock=broker_sock, broker_token=broker_token)
    if json_out:
        typer.echo(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
        return

    raw_branch = result.get("branch")
    branch: Mapping[str, Any] = raw_branch if isinstance(raw_branch, Mapping) else {}
    raw_alloc = result.get("allocation")
    alloc: Mapping[str, Any] = raw_alloc if isinstance(raw_alloc, Mapping) else {}
    table = Table(title=f"Branch Created: {branch.get('branch_id', branch_id)}", show_header=False)
    table.add_column("Field", style="bold cyan")
    table.add_column("Value")
    table.add_row("Branch ID", str(branch.get("branch_id", branch_id)))
    table.add_row("Name", str(branch.get("display_name", name)))
    table.add_row("Family", str(branch.get("architecture_family", family)))
    if branch.get("parent_branch_id"):
        parent_txt = str(branch["parent_branch_id"])
        if branch.get("parent_commit"):
            parent_txt += f" @ {str(branch['parent_commit'])[:12]}"
        table.add_row("Parent", parent_txt)
    if branch.get("secondary_parent_ids"):
        sec_ids = [str(x) for x in branch["secondary_parent_ids"]]
        table.add_row("Secondary Parents", ", ".join(sec_ids))
    if branch.get("base_commit"):
        table.add_row("Base Commit", str(branch["base_commit"])[:12])
    table.add_row(
        "Round Allocation",
        f"round={alloc.get('round_id', '-')}, budget_cap={alloc.get('budget_cap', budget_cap)}, "
        f"eval_cap={alloc.get('eval_cap', eval_cap)}",
    )
    if result.get("worktree_dir"):
        table.add_row("Worktree", str(result["worktree_dir"]))
    _console().print(table)


@portfolio_app.command("allocate-round")
def portfolio_allocate_round_cmd(
    round_id: Annotated[
        int,
        typer.Option("--round", min=1, help="Target round number (>= 1)."),
    ],
    branch_id: Annotated[
        str,
        typer.Option("--branch", "--branch-id", help="Target branch identifier."),
    ],
    budget_cap: Annotated[
        float,
        typer.Option("--budget-cap", min=0.0, help="Per-round compute budget cap."),
    ],
    eval_cap: Annotated[
        int,
        typer.Option("--eval-cap", min=0, help="Per-round validation evaluation cap."),
    ],
    directives: Annotated[
        str,
        typer.Option("--directives", help="Optional round directives for the branch researcher."),
    ] = "",
    max_turns: Annotated[
        int | None,
        typer.Option("--max-turns", min=1, max=500, help="Optional sprint turn cap for the round."),
    ] = None,
    time_limit_s: Annotated[
        float | None,
        typer.Option(
            "--time-limit-s",
            help="Optional wall-clock round time limit in seconds (> 0).",
        ),
    ] = None,
    broker_sock: Annotated[
        str | None,
        typer.Option("--broker-sock", envvar="WEAVE_BROKER_SOCK", help="Broker UDS socket path."),
    ] = None,
    broker_token: Annotated[
        str | None,
        typer.Option("--broker-token", envvar="WEAVE_BROKER_TOKEN", help="Broker auth token."),
    ] = None,
    json_out: Annotated[bool, typer.Option("--json", help="Emit JSON output.")] = False,
) -> None:
    """Assign compute budget, eval cap, and directives for a branch round (Coordinator-only)."""
    if not math.isfinite(budget_cap):
        raise _fail(f"--budget-cap must be a finite number >= 0, got {budget_cap!r}")
    if time_limit_s is not None and (not math.isfinite(time_limit_s) or time_limit_s <= 0.0):
        raise _fail(f"--time-limit-s must be a finite number > 0, got {time_limit_s!r}")

    params: dict[str, Any] = {
        "action": "allocate_round",
        "round_id": int(round_id),
        "branch_id": branch_id,
        "budget_cap": float(budget_cap),
        "eval_cap": int(eval_cap),
        "directives": directives,
    }
    if max_turns is not None:
        params["max_turns"] = int(max_turns)
    if time_limit_s is not None:
        params["time_limit_s"] = float(time_limit_s)
    result = _call_portfolio_rpc(params, broker_sock=broker_sock, broker_token=broker_token)
    if json_out:
        typer.echo(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
        return

    raw_alloc = result.get("allocation")
    alloc: Mapping[str, Any] = raw_alloc if isinstance(raw_alloc, Mapping) else {}
    _console().print(
        f"Allocated round {alloc.get('round_id', round_id)} for "
        f"[bold cyan]{alloc.get('branch_id', branch_id)}[/bold cyan] "
        f"(budget_cap={alloc.get('budget_cap', budget_cap)}, "
        f"eval_cap={alloc.get('eval_cap', eval_cap)})"
    )


@portfolio_app.command("prune-branch")
def portfolio_prune_branch_cmd(
    branch_id: Annotated[
        str,
        typer.Option("--branch", "--branch-id", help="Branch identifier to prune."),
    ],
    rationale: Annotated[
        str,
        typer.Option("--rationale", "-r", help="Scientific rationale for pruning this branch."),
    ],
    broker_sock: Annotated[
        str | None,
        typer.Option("--broker-sock", envvar="WEAVE_BROKER_SOCK", help="Broker UDS socket path."),
    ] = None,
    broker_token: Annotated[
        str | None,
        typer.Option("--broker-token", envvar="WEAVE_BROKER_TOKEN", help="Broker auth token."),
    ] = None,
    json_out: Annotated[bool, typer.Option("--json", help="Emit JSON output.")] = False,
) -> None:
    """Prune an underperforming branch and immediately release its GPU leases (Coordinator-only)."""
    params: dict[str, Any] = {
        "action": "prune_branch",
        "branch_id": branch_id,
        "rationale": rationale,
    }
    result = _call_portfolio_rpc(params, broker_sock=broker_sock, broker_token=broker_token)
    if json_out:
        typer.echo(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
        return

    released = result.get("released_leases", 0)
    _console().print(
        f"Pruned branch [bold cyan]{branch_id}[/bold cyan] "
        f"(released_leases={released}): {rationale}"
    )


@portfolio_app.command("write-shared-findings")
def portfolio_write_shared_findings_cmd(
    file: Annotated[
        Path | None,
        typer.Option("--file", help="Path to UTF-8 Markdown file to publish as shared findings."),
    ] = None,
    text: Annotated[
        str | None,
        typer.Option("--text", help="Inline UTF-8 Markdown text to publish as shared findings."),
    ] = None,
    broker_sock: Annotated[
        str | None,
        typer.Option("--broker-sock", envvar="WEAVE_BROKER_SOCK", help="Broker UDS socket path."),
    ] = None,
    broker_token: Annotated[
        str | None,
        typer.Option("--broker-token", envvar="WEAVE_BROKER_TOKEN", help="Broker auth token."),
    ] = None,
    json_out: Annotated[bool, typer.Option("--json", help="Emit JSON output.")] = False,
) -> None:
    """Publish read-only architecture-agnostic shared findings (Coordinator-only)."""
    if (file is None) == (text is None):
        raise _fail("Exactly one of --file or --text must be provided")

    if file is not None:
        try:
            resolved = _validate_existing_input_path(file, "Shared findings file")
            with _open_regular_nofollow(resolved) as handle:
                content = handle.read().decode("utf-8")
        except Exception as exc:
            raise _fail(str(exc)) from exc
    else:
        assert text is not None
        content = text

    result = _call_portfolio_rpc(
        {"action": "write_shared_findings", "content": content},
        broker_sock=broker_sock,
        broker_token=broker_token,
    )
    if json_out:
        typer.echo(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
        return

    _console().print(
        f"Updated shared findings ({result.get('bytes', 0)} bytes, "
        f"sha256={str(result.get('sha256', ''))[:12]}...) -> {result.get('path', '-')}"
    )


@portfolio_app.command("status")
def portfolio_status_cmd(
    broker_sock: Annotated[
        str | None,
        typer.Option("--broker-sock", envvar="WEAVE_BROKER_SOCK", help="Broker UDS socket path."),
    ] = None,
    broker_token: Annotated[
        str | None,
        typer.Option("--broker-token", envvar="WEAVE_BROKER_TOKEN", help="Broker auth token."),
    ] = None,
    json_out: Annotated[bool, typer.Option("--json", help="Emit JSON output.")] = False,
) -> None:
    """Display portfolio branch states, best evals, budgets, and allocations (Coordinator-only)."""
    result = _call_portfolio_rpc(
        {"action": "status"},
        broker_sock=broker_sock,
        broker_token=broker_token,
    )
    if json_out:
        typer.echo(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
        return

    console = _console()
    render_portfolio_table(console, result)
    unit = str(result.get("budget_unit") or "ccu")
    rem_budget = result.get("remaining_budget")
    rem_evals = result.get("remaining_evals")
    findings = result.get("shared_findings_path")
    parts: list[str] = []
    if isinstance(rem_budget, (int, float)) and not isinstance(rem_budget, bool):
        parts.append(f"remaining_budget={float(rem_budget):.4g} {unit}")
    if rem_evals is not None:
        parts.append(f"remaining_evals={rem_evals}")
    if findings:
        parts.append(f"shared_findings={findings}")
    if parts:
        console.print(" | ".join(parts))


# ---------------------------------------------------------------------------
# Subcommand 6b: weave ensemble (host-only OOF-CV diversity ensembling)
# ---------------------------------------------------------------------------


@app.command("ensemble")
def ensemble_cmd(
    lab_id: Annotated[str | None, typer.Option("--lab-id", help="Lab identifier.")] = None,
    lab_home: Annotated[
        Path | None, typer.Option("--lab-home", help="Explicit lab home directory.")
    ] = None,
    labs: Annotated[
        list[str] | None,
        typer.Option(
            "--labs",
            help=(
                "Optional CSV/repeatable multi-island lab IDs under --labs-root/labs "
                "sharing identical val splits to build a cross-island diversity ensemble."
            ),
        ),
    ] = None,
    labs_root: Annotated[
        Path | None, typer.Option("--labs-root", help="Root Weave directory.")
    ] = None,
    method: Annotated[
        str,
        typer.Option("--method", help="Blending method (caruana|simplex|equal)."),
    ] = "caruana",
    max_members: Annotated[
        int,
        typer.Option("--max-members", min=1, help="Max diverse models in the ensemble."),
    ] = 5,
    eval_ids: Annotated[
        list[str] | None,
        typer.Option(
            "--eval-ids",
            "--eval-id",
            help="Optional explicit eval IDs (CSV or repeatable).",
        ),
    ] = None,
    include_baseline: Annotated[
        bool,
        typer.Option("--include-baseline", help="Include baseline evals in candidate pool."),
    ] = False,
    include_limit_violators: Annotated[
        bool,
        typer.Option(
            "--include-limit-violators",
            help="Allow evals that violated eval_limits into the candidate pool.",
        ),
    ] = False,
    cv_folds: Annotated[
        int,
        typer.Option("--cv-folds", min=2, help="Number of grouped/block OOF-CV folds."),
    ] = 5,
    ensemble_id: Annotated[
        str | None,
        typer.Option("--ensemble-id", help="Optional custom ensemble identifier."),
    ] = None,
    update_latest: Annotated[
        bool,
        typer.Option(
            "--update-latest/--no-update-latest",
            help="Update ensembles/latest.json pointer (default: true).",
        ),
    ] = True,
    seed: Annotated[int, typer.Option("--seed", help="Deterministic CV fold seed.")] = 42,
    out: Annotated[
        Path | None,
        typer.Option("--out", help="Optional path to also write EnsembleSpec JSON."),
    ] = None,
    json_out: Annotated[bool, typer.Option("--json", help="Emit JSON output.")] = False,
) -> None:
    """Host-only OOF-CV diversity-weighted ensembling over archived validation predictions."""
    norm_method = method.strip().lower()
    if norm_method not in {"caruana", "simplex", "equal"}:
        raise _fail(f"--method must be 'caruana', 'simplex', or 'equal', got {method!r}")
    parsed_labs = _parse_csv_list(labs)
    if labs is not None and not parsed_labs:
        raise _fail("--labs requires at least one non-empty lab ID")
    try:
        parsed_eval_ids = _parse_positive_int_csv(eval_ids, flag_name="--eval-ids")
    except Exception as exc:
        raise _fail(str(exc)) from exc

    if parsed_labs:
        if parsed_eval_ids:
            raise _fail("--eval-ids is not supported together with multi-island --labs")
        wh = _resolve_weave_home(labs_root)
        labs_parent = (wh / "labs").resolve()
        island_paths: list[LabPaths] = []
        for raw_island in parsed_labs:
            try:
                if "/" in raw_island or "\\" in raw_island or raw_island.startswith("."):
                    cand = Path(raw_island).expanduser()
                    if os.path.islink(cand):
                        raise SymlinkViolationError(f"Symlink disallowed for island lab: {cand}")
                    resolved_cand = cand.resolve()
                    if resolved_cand.parent != labs_parent:
                        raise ValueError(
                            f"Island lab path {cand} must reside directly under {labs_parent} "
                            "for cross-island sealed replay containment"
                        )
                    lp = LabPaths(cand, weave_home=wh)
                else:
                    lp = LabPaths.for_lab(raw_island, weave_home=wh)
                    raw_lab_home = wh / "labs" / raw_island
                    if os.path.islink(raw_lab_home):
                        raise SymlinkViolationError(
                            f"Symlink disallowed at island lab_home: {raw_lab_home}"
                        )
                if os.path.islink(lp.lab_home):
                    raise SymlinkViolationError(
                        f"Symlink disallowed at island lab_home: {lp.lab_home}"
                    )
            except Exception as exc:
                raise _fail(f"Invalid --labs entry {raw_island!r}: {exc}") from exc
            if not lp.policy_path.is_file():
                raise _fail(f"Island lab policy not found at {lp.policy_path}")
            island_paths.append(lp)
        if lab_id is not None or lab_home is not None:
            try:
                paths = _resolve_host_lab_paths(
                    lab_id=lab_id, lab_home=lab_home, labs_root=labs_root
                )
            except Exception as exc:
                raise _fail(str(exc)) from exc
        else:
            paths = island_paths[0]
        try:
            spec = build_multi_lab_diversity_ensemble(
                island_paths,
                output_lab_paths=paths,
                method=cast(Any, norm_method),
                max_members=max_members,
                include_baseline=include_baseline,
                include_limit_violators=include_limit_violators,
                n_cv_folds=cv_folds,
                ensemble_id=ensemble_id,
                seed=seed,
                persist=True,
                update_latest=update_latest,
            )
        except Exception as exc:
            raise _fail(str(exc)) from exc
    else:
        try:
            paths = _resolve_host_lab_paths(
                lab_id=lab_id, lab_home=lab_home, labs_root=labs_root
            )
        except Exception as exc:
            raise _fail(str(exc)) from exc
        if not paths.policy_path.is_file():
            raise _fail(f"Lab policy not found at {paths.policy_path}")

        try:
            spec = build_diversity_ensemble(
                paths,
                method=cast(Any, norm_method),
                max_members=max_members,
                eval_ids=parsed_eval_ids or None,
                include_baseline=include_baseline,
                include_limit_violators=include_limit_violators,
                n_cv_folds=cv_folds,
                ensemble_id=ensemble_id,
                seed=seed,
                persist=True,
                update_latest=update_latest,
            )
        except Exception as exc:
            raise _fail(str(exc)) from exc

    serialized = spec.model_dump_json(indent=2) + "\n"
    if out is not None:
        try:
            out_path = _validate_output_path_no_symlinks(out, "--out")
            atomic_write_text(out_path, serialized)
        except Exception as exc:
            raise _fail(str(exc)) from exc

    if json_out:
        sys.stdout.write(serialized)
        sys.stdout.flush()
    else:
        render_ensemble_spec(_console(), spec)
        saved_path = paths.ensembles_dir / f"{spec.ensemble_id}.json"
        _console().print(f"Saved ensemble spec to {saved_path}")
        if out is not None:
            _console().print(f"Also wrote ensemble spec to {out.expanduser().resolve()}")


# ---------------------------------------------------------------------------
# Subcommand 6b2: weave distill-label (host-only Zone 3 augmented pool labeling)
# ---------------------------------------------------------------------------


@app.command("distill-label")
def distill_label_cmd(
    teachers: Annotated[
        str,
        typer.Option(
            "--teachers",
            help=(
                "Teacher source (ensemble spec JSON path, teacher lab home, "
                "or teacher lab ID under --labs-root)."
            ),
        ),
    ],
    inputs: Annotated[
        Path,
        typer.Option(
            "--inputs",
            help="Unlabeled augmented sequence pool (Parquet, CSV, TSV, NPZ, or .init.yaml).",
        ),
    ],
    out: Annotated[
        Path | None,
        typer.Option(
            "--out",
            help=(
                "Output directory for read-only teacher targets + manifest "
                "(mutually exclusive with --lab-id / --lab-home)."
            ),
        ),
    ] = None,
    lab_id: Annotated[
        str | None,
        typer.Option(
            "--lab-id",
            help=(
                "Target student lab ID to stage read-only augmented targets "
                "into /lab/data/train/."
            ),
        ),
    ] = None,
    lab_home: Annotated[
        Path | None,
        typer.Option("--lab-home", help="Explicit target student lab home directory."),
    ] = None,
    labs_root: Annotated[
        Path | None, typer.Option("--labs-root", help="Root Weave directory.")
    ] = None,
    teacher_max_members: Annotated[
        int | None,
        typer.Option(
            "--teacher-max-members",
            min=1,
            help="Max teachers when auto-building an ensemble from a source lab.",
        ),
    ] = None,
    teacher_eval_ids: Annotated[
        list[str] | None,
        typer.Option(
            "--teacher-eval-ids",
            help="Optional CSV/repeatable eval IDs from the source teacher lab.",
        ),
    ] = None,
    teacher_backend: Annotated[
        str,
        typer.Option(
            "--teacher-backend",
            help="Backend for teacher inference (local|local_gpu|slurm|colab|ssh).",
        ),
    ] = "local",
    teacher_gpu: Annotated[
        str | None,
        typer.Option("--teacher-gpu", help="Optional GPU shape for remote teacher inference."),
    ] = None,
    teacher_separate_eval_vm: Annotated[
        bool,
        typer.Option(
            "--teacher-separate-eval-vm",
            help=(
                "Force a dedicated ephemeral VM for remote teacher inference "
                "(also automatic when --teacher-allow-over-budget is active, the default)."
            ),
        ),
    ] = False,
    teacher_allow_over_budget: Annotated[
        bool,
        typer.Option(
            "--teacher-allow-over-budget/--no-teacher-allow-over-budget",
            help=(
                "Permit remote teacher inference after source lab budget exhaustion "
                "(uses one ephemeral VM torn down after labeling; reserve floor still enforced)."
            ),
        ),
    ] = True,
    teacher_parallel_workers: Annotated[
        int | None,
        typer.Option(
            "--teacher-parallel-workers",
            min=1,
            help="Max concurrent GPU workers for cluster teacher inference (slurm|local_gpu).",
        ),
    ] = None,
    teacher_timeout_s: Annotated[
        float,
        typer.Option(
            "--teacher-timeout-s",
            help="Per-teacher prediction timeout in seconds (default: 1800).",
        ),
    ] = 1800.0,
    output_prefix: Annotated[
        str,
        typer.Option(
            "--output-prefix",
            help="Output filename stem (default: teacher_aug_targets).",
        ),
    ] = "teacher_aug_targets",
    sandbox_backend: Annotated[
        str, typer.Option("--sandbox-backend", help="Sandbox backend (auto|bwrap|apptainer).")
    ] = "auto",
    sandbox_sif: Annotated[
        Path | None,
        typer.Option(
            "--sandbox-sif",
            help="Optional Apptainer SIF image path (defaults to WEAVE_SANDBOX_SIF).",
        ),
    ] = None,
    json_out: Annotated[bool, typer.Option("--json", help="Emit JSON output.")] = False,
) -> None:
    """Host-only Zone 3 labeling of an unlabeled augmented sequence pool with verified teachers."""
    if not math.isfinite(teacher_timeout_s) or teacher_timeout_s <= 0.0:
        raise _fail(f"--teacher-timeout-s must be a finite number > 0, got {teacher_timeout_s!r}")
    norm_sb = sandbox_backend.strip().lower()
    if norm_sb not in {"auto", "bwrap", "apptainer"}:
        raise _fail(
            f"--sandbox-backend must be 'auto', 'bwrap', or 'apptainer', got {sandbox_backend!r}"
        )

    has_target_lab = lab_id is not None or lab_home is not None
    if has_target_lab and out is not None:
        raise _fail("Provide either --out or --lab-id/--lab-home, not both")
    if not has_target_lab and out is None:
        raise _fail("Provide either --out <dir> or --lab-id/--lab-home")

    try:
        extra_in_path = _validate_existing_input_path(inputs, "Augmented inputs")
        parsed_eval_ids = _parse_positive_int_csv(
            teacher_eval_ids, flag_name="--teacher-eval-ids"
        )
    except Exception as exc:
        raise _fail(str(exc)) from exc

    target_paths: LabPaths | None = None
    target_policy: CampaignPolicy | None = None
    target_prepared: Any | None = None
    output_dir: Path
    weave_home = _resolve_weave_home(labs_root)
    daemon_lock_fd: int | None = None
    daemon_lock_path: Path | None = None

    try:
        if has_target_lab:
            try:
                target_paths = _resolve_host_lab_paths(
                    lab_id=lab_id, lab_home=lab_home, labs_root=labs_root
                )
                from weave.lab.engine import _acquire_daemon_lock, _probe_control_sock_active

                daemon_lock = target_paths.run_dir / "daemon.lock"
                control_sock = target_paths.run_dir / "control.sock"
                try:
                    daemon_lock_fd = _acquire_daemon_lock(daemon_lock)
                except RuntimeError as exc:
                    raise RuntimeError(
                        f"Cannot stage augmented teacher targets into lab "
                        f"{target_paths.lab_home.name!r} while a daemon or another "
                        "distill-label operation is actively running; stop the active "
                        "campaign or wait for the lock first."
                    ) from exc
                daemon_lock_path = daemon_lock

                if _probe_control_sock_active(control_sock):
                    raise RuntimeError(
                        f"Cannot stage augmented teacher targets into lab "
                        f"{target_paths.lab_home.name!r} while a daemon is actively running; "
                        "stop the active campaign first."
                    )

                verified_pol, integrity = verify_lab_integrity(target_paths)
                if verified_pol is None or not integrity.get("policy_ok"):
                    raise RuntimeError(
                        str(
                            integrity.get("policy_error")
                            or f"Invalid or tampered policy at {target_paths.policy_path}"
                        )
                    )
                if not integrity.get("ledger_ok"):
                    raise RuntimeError(
                        "Refusing to stage augmented teacher targets on corrupted ledger: "
                        f"{integrity.get('ledger_error')}"
                    )
                if integrity.get("sanitized_ledger_ok") is False:
                    raise RuntimeError(
                        "Refusing to stage augmented teacher targets on corrupted sanitized "
                        f"ledger: {integrity.get('sanitized_ledger_error')}"
                    )
                target_policy = verified_pol
                from weave.tasks.base import PreparedSplitFiles

                db = LabDB(target_paths.db_path)
                try:
                    raw_prep = db.get_meta("prepared_splits")
                finally:
                    db.close()
                if isinstance(raw_prep, dict):
                    target_prepared = PreparedSplitFiles.model_validate(raw_prep)
                else:
                    with _open_regular_nofollow(
                        target_paths.sealed_dir / "prepared_splits.json"
                    ) as fh:
                        target_prepared = PreparedSplitFiles.model_validate_json(
                            fh.read().decode("utf-8")
                        )
                output_dir = target_prepared.train_path.parent
                weave_home = target_paths.catalog_dir.parent
            except Exception as exc:
                raise _fail(str(exc)) from exc
        else:
            assert out is not None
            output_dir = out.expanduser().resolve()

        eff_sif = sandbox_sif.expanduser() if sandbox_sif is not None else None
        if eff_sif is None:
            env_sif = os.environ.get("WEAVE_SANDBOX_SIF", "").strip()
            if env_sif:
                eff_sif = Path(env_sif)

        try:
            sb = select_sandbox_backend(norm_sb, sif_path=eff_sif)
            manifest = materialize_augmented_teacher_targets(
                source=teachers.strip(),
                extra_inputs=extra_in_path,
                output_dir=output_dir,
                target_paths=target_paths,
                target_policy=target_policy,
                target_prepared=target_prepared,
                sandbox=sb,
                weave_home=weave_home,
                max_members=teacher_max_members,
                eval_ids=parsed_eval_ids or None,
                backend=teacher_backend,
                gpu=teacher_gpu,
                separate_eval_vm=teacher_separate_eval_vm,
                allow_over_budget=teacher_allow_over_budget,
                sandbox_sif=eff_sif,
                predict_timeout_s=teacher_timeout_s,
                output_prefix=output_prefix,
                parallel_workers=teacher_parallel_workers,
                _preacquired_lock_path=daemon_lock_path,
            )
            if (
                target_paths is not None
                and target_prepared is not None
                and target_policy is not None
            ):
                old_dataset_sha = target_prepared.dataset_sha256
                new_dataset_sha = hash_directory_tree(output_dir)
                refreshed = target_prepared.model_copy(
                    update={"dataset_sha256": new_dataset_sha}
                )
                atomic_write_text(
                    target_paths.sealed_dir / "prepared_splits.json",
                    refreshed.model_dump_json(indent=2) + "\n",
                    mode=0o600,
                )
                manifest_payload = manifest.model_dump(mode="json")
                db = LabDB(target_paths.db_path)
                try:
                    db.set_meta("prepared_splits", refreshed.model_dump(mode="json"))
                    legacy_single = db.get_meta("teacher_aug_manifest")
                    existing_raw = db.get_meta("teacher_aug_manifests")
                    manifests_list: list[dict[str, Any]] = (
                        [dict(item) for item in existing_raw if isinstance(item, dict)]
                        if isinstance(existing_raw, list)
                        else (
                            [dict(legacy_single)]
                            if isinstance(legacy_single, dict)
                            else []
                        )
                    )
                    manifests_list = [
                        item
                        for item in manifests_list
                        if item.get("targets_file") != manifest.targets_file
                    ]
                    manifests_list.append(manifest_payload)
                    db.set_meta("teacher_aug_manifest", manifest_payload)
                    db.set_meta("teacher_aug_manifests", manifests_list)
                    ledger = LedgerStore(target_paths, db, target_policy.feedback_mode)
                    ledger.append_event(
                        "event",
                        target_policy.lab_id,
                        {
                            "event": "augmented_teacher_targets_staged",
                            "output_prefix": output_prefix,
                            "source_lab_id": manifest.source_lab_id,
                            "source_ensemble_id": manifest.source_ensemble_id,
                            "teacher_eval_ids": list(manifest.teacher_eval_ids),
                            "targets_file": manifest.targets_file,
                            "targets_sha256": manifest.targets_sha256,
                            "inputs_file": manifest.inputs_file,
                            "inputs_sha256": manifest.inputs_sha256,
                            "n_rows": manifest.n_rows,
                            "old_dataset_sha256": old_dataset_sha,
                            "new_dataset_sha256": new_dataset_sha,
                        },
                        isolation_tier=target_policy.isolation_tier,
                    )
                finally:
                    db.close()
        except Exception as exc:
            raise _fail(str(exc)) from exc
    finally:
        if daemon_lock_fd is not None:
            import fcntl

            with contextlib.suppress(OSError):
                fcntl.flock(daemon_lock_fd, fcntl.LOCK_UN)
            with contextlib.suppress(OSError):
                os.close(daemon_lock_fd)

    if json_out:
        typer.echo(manifest.model_dump_json(indent=2))
        return

    table = Table(title="Teacher Augmented Pool Labeled", show_header=False)
    table.add_column("Field", style="bold cyan")
    table.add_column("Value")
    table.add_row(
        "Source Lab / Ensemble",
        f"{manifest.source_lab_id} / {manifest.source_ensemble_id}",
    )
    teacher_ids = ", ".join(f"#{e}" for e in manifest.teacher_eval_ids)
    table.add_row("Teachers", f"{manifest.n_teachers} ({teacher_ids})")
    table.add_row("Task", manifest.task_name)
    table.add_row("Output Dir", str(output_dir))
    table.add_row("Targets File", f"{manifest.targets_file} ({manifest.n_rows} rows)")
    if manifest.inputs_file:
        table.add_row("Inputs File", manifest.inputs_file)
    table.add_row("SHA-256", manifest.targets_sha256[:16] + "...")
    _console().print(table)


# ---------------------------------------------------------------------------
# Subcommand 6c: weave catalog (opt-in local prior architecture catalog)
# ---------------------------------------------------------------------------


@catalog_app.command("publish")
def catalog_publish_cmd(
    lab_id: Annotated[str | None, typer.Option("--lab-id", help="Source lab identifier.")] = None,
    lab_home: Annotated[
        Path | None, typer.Option("--lab-home", help="Explicit source lab home directory.")
    ] = None,
    labs_root: Annotated[
        Path | None, typer.Option("--labs-root", help="Root Weave directory.")
    ] = None,
    catalog_dir: Annotated[
        Path | None,
        typer.Option("--catalog-dir", help="Optional local catalog directory override."),
    ] = None,
    eval_id: Annotated[
        int | None,
        typer.Option("--eval-id", min=1, help="Specific eval ID to publish (defaults to best)."),
    ] = None,
    entry_id: Annotated[
        str | None,
        typer.Option("--entry-id", help="Optional custom catalog entry ID."),
    ] = None,
    summary: Annotated[
        str,
        typer.Option("--summary", help="Optional short scientific summary of the architecture."),
    ] = "",
    family: Annotated[
        str | None,
        typer.Option("--family", help="Optional architecture family label."),
    ] = None,
    tags: Annotated[
        list[str] | None,
        typer.Option("--tag", "--tags", help="Optional tags (CSV or repeatable)."),
    ] = None,
    overwrite: Annotated[
        bool,
        typer.Option("--overwrite", help="Overwrite an existing entry with the same ID."),
    ] = False,
    allow_raw_scores: Annotated[
        bool,
        typer.Option(
            "--allow-raw-scores/--no-raw-scores",
            help="Include raw validation scores for non-FULL feedback labs.",
        ),
    ] = True,
    json_out: Annotated[bool, typer.Option("--json", help="Emit JSON output.")] = False,
) -> None:
    """Sanitize and publish an archived lab architecture into the local prior catalog."""
    try:
        paths = _resolve_host_lab_paths(lab_id=lab_id, lab_home=lab_home, labs_root=labs_root)
    except Exception as exc:
        raise _fail(str(exc)) from exc
    if not paths.policy_path.is_file():
        raise _fail(f"Lab policy not found at {paths.policy_path}")

    eff_catalog_dir = (
        catalog_dir.expanduser().resolve() if catalog_dir is not None else paths.catalog_dir
    )
    parsed_tags = _parse_csv_list(tags)
    try:
        entry = publish_lab_to_catalog(
            paths,
            eval_id=eval_id,
            entry_id=entry_id,
            summary=summary,
            tags=parsed_tags,
            catalog_dir=eff_catalog_dir,
            overwrite=overwrite,
            allow_raw_scores=allow_raw_scores,
            architecture_family=family,
        )
    except Exception as exc:
        raise _fail(str(exc)) from exc

    if json_out:
        typer.echo(entry.model_dump_json(indent=2))
        return

    _, files = inspect_catalog_entry(entry.entry_id, catalog_dir=eff_catalog_dir)
    render_catalog_entry(_console(), entry, files)


@catalog_app.command("list")
def catalog_list_cmd(
    labs_root: Annotated[
        Path | None, typer.Option("--labs-root", help="Root Weave directory.")
    ] = None,
    catalog_dir: Annotated[
        Path | None,
        typer.Option("--catalog-dir", help="Optional local catalog directory override."),
    ] = None,
    task: Annotated[
        str | None, typer.Option("--task", help="Filter entries by task name.")
    ] = None,
    tag: Annotated[
        str | None, typer.Option("--tag", help="Filter entries by tag (case-insensitive).")
    ] = None,
    json_out: Annotated[bool, typer.Option("--json", help="Emit JSON output.")] = False,
) -> None:
    """List verified entries in the local prior architecture catalog."""
    eff_catalog_dir = (
        catalog_dir.expanduser().resolve()
        if catalog_dir is not None
        else default_catalog_dir(_resolve_weave_home(labs_root))
    )
    try:
        entries = list_catalog_entries(
            catalog_dir=eff_catalog_dir,
            task_name=task,
            tag=tag,
        )
    except Exception as exc:
        raise _fail(str(exc)) from exc

    if json_out:
        typer.echo(
            json.dumps(
                [e.model_dump(mode="json") for e in entries],
                indent=2,
                sort_keys=True,
                allow_nan=False,
            )
        )
        return

    render_catalog_list(_console(), entries)


@catalog_app.command("inspect")
def catalog_inspect_cmd(
    entry_id: Annotated[str, typer.Argument(help="Catalog entry ID to inspect and verify.")],
    labs_root: Annotated[
        Path | None, typer.Option("--labs-root", help="Root Weave directory.")
    ] = None,
    catalog_dir: Annotated[
        Path | None,
        typer.Option("--catalog-dir", help="Optional local catalog directory override."),
    ] = None,
    json_out: Annotated[bool, typer.Option("--json", help="Emit JSON output.")] = False,
) -> None:
    """Verify integrity and inspect a local prior catalog entry."""
    eff_catalog_dir = (
        catalog_dir.expanduser().resolve()
        if catalog_dir is not None
        else default_catalog_dir(_resolve_weave_home(labs_root))
    )
    try:
        entry, files = inspect_catalog_entry(entry_id, catalog_dir=eff_catalog_dir)
    except Exception as exc:
        raise _fail(str(exc)) from exc

    if json_out:
        typer.echo(
            json.dumps(
                {"entry": entry.model_dump(mode="json"), "files": files},
                indent=2,
                sort_keys=True,
                allow_nan=False,
            )
        )
        return

    render_catalog_entry(_console(), entry, files)


@catalog_app.command("remove")
def catalog_remove_cmd(
    entry_id: Annotated[str, typer.Argument(help="Catalog entry ID to remove.")],
    labs_root: Annotated[
        Path | None, typer.Option("--labs-root", help="Root Weave directory.")
    ] = None,
    catalog_dir: Annotated[
        Path | None,
        typer.Option("--catalog-dir", help="Optional local catalog directory override."),
    ] = None,
    json_out: Annotated[bool, typer.Option("--json", help="Emit JSON output.")] = False,
) -> None:
    """Remove an entry from the local prior architecture catalog."""
    eff_catalog_dir = (
        catalog_dir.expanduser().resolve()
        if catalog_dir is not None
        else default_catalog_dir(_resolve_weave_home(labs_root))
    )
    try:
        removed = remove_catalog_entry(entry_id, catalog_dir=eff_catalog_dir)
    except Exception as exc:
        raise _fail(str(exc)) from exc

    if json_out:
        typer.echo(
            json.dumps(
                {"entry_id": entry_id, "removed": removed},
                indent=2,
                sort_keys=True,
                allow_nan=False,
            )
        )
        return

    if removed:
        _console().print(f"Removed catalog entry [bold cyan]{entry_id}[/bold cyan].")
    else:
        _console().print(f"Catalog entry [bold cyan]{entry_id}[/bold cyan] was not found.")


# ---------------------------------------------------------------------------
# Subcommand 7: weave eval-test (host-only sealed OOD/test grading)
# ---------------------------------------------------------------------------


@app.command("eval-test")
def eval_test_cmd(
    eval_id: Annotated[
        int | None,
        typer.Option("--eval-id", min=1, help="Archived evaluation ID to replay."),
    ] = None,
    ensemble: Annotated[
        str | None,
        typer.Option(
            "--ensemble",
            help=(
                "Ensemble spec ID, 'latest', or JSON file path to replay and blend "
                "on sealed suites."
            ),
        ),
    ] = None,
    lab_id: Annotated[str | None, typer.Option("--lab-id", help="Lab identifier.")] = None,
    lab_home: Annotated[
        Path | None, typer.Option("--lab-home", help="Explicit lab home directory.")
    ] = None,
    labs_root: Annotated[
        Path | None, typer.Option("--labs-root", help="Root Weave directory.")
    ] = None,
    suite: Annotated[
        list[str] | None,
        typer.Option("--suite", help="OOD suite mapping <name>=<path> (repeatable)."),
    ] = None,
    ood_group_col: Annotated[
        list[str] | None,
        typer.Option(
            "--ood-group-col",
            help="OOD group column override <suite>=<col> or <suite>=<col1>+<col2> (repeatable).",
        ),
    ] = None,
    ood_role_col: Annotated[
        list[str] | None,
        typer.Option(
            "--ood-role-col",
            help="OOD role column override <suite>=<col> for WT/MUT delta scoring (repeatable).",
        ),
    ] = None,
    backend: Annotated[
        str,
        typer.Option(
            "--backend",
            help="Replay backend (local|local_gpu|slurm|colab|ssh).",
        ),
    ] = "local",
    gpu: Annotated[
        str | None, typer.Option("--gpu", help="Optional GPU shape for remote replay.")
    ] = None,
    separate_eval_vm: Annotated[
        bool,
        typer.Option("--separate-eval-vm", help="Use ephemeral isolated VM for remote replay."),
    ] = False,
    allow_over_budget: Annotated[
        bool,
        typer.Option(
            "--allow-over-budget/--no-allow-over-budget",
            help=(
                "Host-only override to allow post-campaign remote replay above "
                "max_compute_budget (reserve_budget floor still enforced)."
            ),
        ),
    ] = False,
    parallel_workers: Annotated[
        int | None,
        typer.Option(
            "--parallel-workers",
            min=1,
            help=(
                "Max concurrent GPU workers for parallel ensemble replay on cluster "
                "backends (slurm|local_gpu)."
            ),
        ),
    ] = None,
    acquire_retries: Annotated[
        int | None,
        typer.Option(
            "--acquire-retries",
            min=0,
            help="Retries when remote GPU provisioning hits transient capacity/timeout errors.",
        ),
    ] = None,
    acquire_interval_s: Annotated[
        float | None,
        typer.Option(
            "--acquire-interval-s",
            min=0.0,
            help="Seconds to wait between remote GPU acquisition retries.",
        ),
    ] = None,
    out: Annotated[Path | None, typer.Option("--out", help="Write JSON results to file.")] = None,
    json_out: Annotated[bool, typer.Option("--json", help="Emit JSON output.")] = False,
) -> None:
    """Host-only sealed OOD/test replay grading for an archived evaluation or ensemble."""
    if (eval_id is None) == (ensemble is None):
        raise _fail("Provide exactly one of --eval-id or --ensemble")

    acquire_interval_s = _validate_optional_finite_float(
        acquire_interval_s, "--acquire-interval-s", min_value=0.0
    )
    try:
        paths = _resolve_host_lab_paths(lab_id=lab_id, lab_home=lab_home, labs_root=labs_root)
    except Exception as exc:
        raise _fail(str(exc)) from exc
    if not paths.policy_path.is_file():
        raise _fail(f"Lab policy not found at {paths.policy_path}")

    try:
        parsed_suites = _parse_suite_mappings(suite)
        parsed_ood_group_cols = _parse_kv_mappings(ood_group_col, flag_name="--ood-group-col")
        parsed_ood_role_cols = _parse_kv_mappings(ood_role_col, flag_name="--ood-role-col")
    except Exception as exc:
        raise _fail(str(exc)) from exc

    task_config_overrides: dict[str, Any] = {}
    if parsed_ood_group_cols:
        task_config_overrides["ood_group_cols"] = parsed_ood_group_cols
    if parsed_ood_role_cols:
        task_config_overrides["ood_role_cols"] = parsed_ood_role_cols

    try:
        daemon = LabDaemon(
            paths,
            acquire_retries=acquire_retries,
            acquire_interval_s=acquire_interval_s,
        )
        engine = CampaignEngine(daemon)
        if ensemble is not None:
            spec = load_ensemble_spec(ensemble, paths=paths)
            result = engine.run_sealed_ensemble_test(
                spec,
                suites=parsed_suites or None,
                backend=backend,
                gpu=gpu,
                separate_eval_vm=separate_eval_vm,
                allow_over_budget=allow_over_budget,
                parallel_replay_workers=parallel_workers,
                task_config_overrides=task_config_overrides or None,
            )
        else:
            assert eval_id is not None
            result = engine.run_sealed_test(
                eval_id,
                suites=parsed_suites or None,
                backend=backend,
                gpu=gpu,
                separate_eval_vm=separate_eval_vm,
                allow_over_budget=allow_over_budget,
                task_config_overrides=task_config_overrides or None,
            )
    except Exception as exc:
        raise _fail(str(exc)) from exc

    serialized = json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if out is not None:
        out_path = _validate_output_path_no_symlinks(out, "--out")
        atomic_write_text(out_path, serialized)

    if json_out:
        sys.stdout.write(serialized)
        sys.stdout.flush()
    else:
        if ensemble is not None:
            render_sealed_ensemble_report(_console(), result)
        else:
            render_sealed_test_report(_console(), result)
        if out is not None:
            _console().print(f"Saved sealed OOD results to {out.expanduser().resolve()}")


# ---------------------------------------------------------------------------
# Subcommand 8: weave status
# ---------------------------------------------------------------------------


@app.command("status")
def status_cmd(
    lab_id: Annotated[str | None, typer.Option("--lab-id", help="Lab identifier.")] = None,
    lab_home: Annotated[
        Path | None, typer.Option("--lab-home", help="Explicit lab home directory.")
    ] = None,
    labs_root: Annotated[
        Path | None, typer.Option("--labs-root", help="Root Weave directory.")
    ] = None,
    broker_sock: Annotated[
        str | None,
        typer.Option("--broker-sock", envvar="WEAVE_BROKER_SOCK", help="Optional broker UDS sock."),
    ] = None,
    broker_token: Annotated[
        str | None,
        typer.Option("--broker-token", envvar="WEAVE_BROKER_TOKEN", help="Optional broker token."),
    ] = None,
    json_out: Annotated[bool, typer.Option("--json", help="Emit JSON output.")] = False,
) -> None:
    """Display lab policy, anchors, best eval, budgets, leases, mirrors, and ledger integrity."""
    norm_sock = _normalize_optional_path(broker_sock)
    norm_token = _normalize_optional_str(broker_token)
    use_broker = (
        lab_home is None
        and labs_root is None
        and (norm_sock is not None or norm_token is not None)
    )
    if use_broker:
        try:
            payload = _build_broker_client(norm_sock, norm_token).call("status", {})
        except (BrokerClientError, ValueError) as exc:
            raise _fail(str(exc)) from exc
    else:
        try:
            paths = _resolve_host_lab_paths(lab_id=lab_id, lab_home=lab_home, labs_root=labs_root)
            payload = build_lab_status_payload(paths)
        except Exception as exc:
            raise _fail(str(exc)) from exc

    if json_out:
        typer.echo(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False))
    else:
        render_status_panel(_console(), payload)


# ---------------------------------------------------------------------------
# Subcommand 9: weave report
# ---------------------------------------------------------------------------


@app.command("report")
def report_cmd(
    lab_id: Annotated[str | None, typer.Option("--lab-id", help="Lab identifier.")] = None,
    lab_home: Annotated[
        Path | None, typer.Option("--lab-home", help="Explicit lab home directory.")
    ] = None,
    labs_root: Annotated[
        Path | None, typer.Option("--labs-root", help="Root Weave directory.")
    ] = None,
    fmt: Annotated[str, typer.Option("--format", help="Output format (md|json|both).")] = "md",
    out: Annotated[
        Path | None, typer.Option("--out", help="Output file path/prefix or directory.")
    ] = None,
) -> None:
    """Generate a self-contained Markdown and/or JSON campaign report from Zone 1 records."""
    norm_fmt = fmt.strip().lower()
    if norm_fmt not in _VALID_REPORT_FORMATS:
        raise _fail(f"--format must be 'md', 'json', or 'both', got {fmt!r}")
    if norm_fmt == "markdown":
        norm_fmt = "md"

    try:
        paths = _resolve_host_lab_paths(lab_id=lab_id, lab_home=lab_home, labs_root=labs_root)
        report_data = build_campaign_report_data(paths)
    except Exception as exc:
        raise _fail(str(exc)) from exc

    md_text = render_campaign_report_markdown(report_data) if norm_fmt in {"md", "both"} else None
    json_text = render_campaign_report_json(report_data) if norm_fmt in {"json", "both"} else None

    if out is None:
        if md_text is not None:
            sys.stdout.write(md_text)
        if md_text is not None and json_text is not None:
            sys.stdout.write("\n")
        if json_text is not None:
            sys.stdout.write(json_text)
        sys.stdout.flush()
        return

    out_resolved = out.expanduser().resolve()
    treat_as_dir = out_resolved.is_dir() or str(out).endswith(("/", os.sep))
    written: list[Path] = []
    if norm_fmt == "md":
        md_dest = out_resolved / "report.md" if treat_as_dir else out_resolved
        assert md_text is not None
        atomic_write_text(md_dest, md_text)
        written.append(md_dest)
    elif norm_fmt == "json":
        json_dest = out_resolved / "report.json" if treat_as_dir else out_resolved
        assert json_text is not None
        atomic_write_text(json_dest, json_text)
        written.append(json_dest)
    else:
        if treat_as_dir:
            md_dest = out_resolved / "report.md"
            json_dest = out_resolved / "report.json"
        else:
            base_out = (
                out_resolved.with_suffix("")
                if out_resolved.suffix.lower() in {".md", ".json"}
                else out_resolved
            )
            md_dest = Path(f"{base_out}.md")
            json_dest = Path(f"{base_out}.json")
        assert md_text is not None and json_text is not None
        atomic_write_text(md_dest, md_text)
        atomic_write_text(json_dest, json_text)
        written.extend([md_dest, json_dest])

    for dest in written:
        _console().print(f"Wrote {dest}")


# ---------------------------------------------------------------------------
# Subcommand 10: weave web
# ---------------------------------------------------------------------------


@app.command("web")
def web_cmd(
    labs_root: Annotated[
        Path | None, typer.Option("--labs-root", help="Root Weave directory.")
    ] = None,
    lab_id: Annotated[
        str | None, typer.Option("--lab-id", help="Optional initial lab ID.")
    ] = None,
    host: Annotated[
        str, typer.Option("--host", help="Bind host (127.0.0.1 recommended).")
    ] = "127.0.0.1",
    port: Annotated[
        int | None,
        typer.Option(
            "--port",
            min=0,
            max=65535,
            help=(
                "HTTP listen port (defaults to 8765 with automatic fallback if busy; "
                "0 = ephemeral)."
            ),
        ),
    ] = None,
    allow_remote: Annotated[
        bool,
        typer.Option(
            "--allow-remote",
            help="Explicitly allow binding a non-loopback host (disabled by default).",
        ),
    ] = False,
) -> None:
    """Launch the local `weave web` laboratory dashboard."""
    if lab_id is not None:
        try:
            _validate_lab_id(lab_id)
        except ValueError as exc:
            raise _fail(str(exc)) from exc
    weave_home = _resolve_weave_home(labs_root)
    try:
        web_url, _token, stop_web = _launch_web_dashboard(
            weave_home,
            host=host,
            port=port,
            lab_id=lab_id,
            allow_remote=allow_remote,
        )
    except Exception as exc:
        raise _fail(str(exc)) from exc

    typer.echo(f"Weave web dashboard: {web_url}")
    try:
        _wait_for_web_shutdown()
    finally:
        with contextlib.suppress(Exception):
            stop_web()


# ---------------------------------------------------------------------------
# Subcommand 11: weave doctor
# ---------------------------------------------------------------------------


def _probe_host_tmp_non_interference(
    *,
    bwrap_bin: str | None,
    apptainer_bin: str | None,
) -> dict[str, Any]:
    details: list[str] = []
    tmp_rejected = False
    try:
        validate_mounts_forbid_host_tmp(
            [MountSpec(host_path=Path("/tmp"), container_path="/tmp")]
        )
    except SandboxMountError:
        tmp_rejected = True
    details.append(f"mount_guard_rejects_tmp={tmp_rejected}")

    bwrap_ok = True
    if bwrap_bin is not None:
        bwrap_sb = BwrapSandbox(binary=bwrap_bin)
        argv = bwrap_sb.build_argv(SandboxSpec(cmd=["true"], cwd="/workspace", network_none=True))
        has_tmpfs_tmp = "--tmpfs" in argv and "/tmp" in argv
        has_tmpfs_vartmp = "/var/tmp" in argv
        no_bind_tmp = not any(
            argv[i] in {"--bind", "--ro-bind"} and argv[i + 1] in {"/tmp", "/var/tmp"}
            for i in range(len(argv) - 2)
        )
        bwrap_ok = has_tmpfs_tmp and has_tmpfs_vartmp and no_bind_tmp
        details.append(f"bwrap_private_tmpfs={bwrap_ok}")

    apptainer_ok = True
    if apptainer_bin is not None:
        fake_scratch = Path("/var/lib/weave/doctor_probe_scratch")
        app_sb = ApptainerSandbox(Path("/nonexistent.sif"), binary=apptainer_bin)
        argv_a = app_sb.build_argv(
            SandboxSpec(
                cmd=["true"],
                cwd="/workspace",
                network_none=True,
                scratch_dir=fake_scratch,
            )
        )
        has_no_mount_tmp = "--no-mount" in argv_a and "tmp" in argv_a
        has_containall = "--containall" in argv_a
        apptainer_ok = has_no_mount_tmp and has_containall
        details.append(f"apptainer_no_mount_tmp={apptainer_ok}")

    ready = tmp_rejected and bwrap_ok and apptainer_ok
    return {"ready": ready, "details": ", ".join(details)}


def _probe_bwrap_unshare(bwrap_bin: str | None) -> tuple[bool, str | None]:
    if not bwrap_bin:
        return False, "bwrap binary not found on PATH"
    try:
        proc = subprocess.run(
            [
                bwrap_bin,
                "--unshare-all",
                "--ro-bind",
                "/",
                "/",
                "--dev",
                "/dev",
                "--proc",
                "/proc",
                "--",
                "true",
            ],
            capture_output=True,
            text=True,
            timeout=5.0,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return False, str(exc)
    if proc.returncode == 0:
        return True, None
    detail = (proc.stderr or proc.stdout or "").strip() or f"rc={proc.returncode}"
    return False, detail.splitlines()[0]


@app.command("doctor")
def doctor_cmd(
    json_out: Annotated[bool, typer.Option("--json", help="Emit JSON diagnostics.")] = False,
    sandbox_sif: Annotated[
        Path | None,
        typer.Option(
            "--sandbox-sif",
            help="Optional Apptainer sandbox SIF image path (defaults to WEAVE_SANDBOX_SIF).",
        ),
    ] = None,
) -> None:
    """Probe host sandbox isolation, compute assets, entry points, and `/tmp` readiness."""
    bwrap_bin = shutil.which("bwrap")
    apptainer_bin = shutil.which("apptainer")
    systemd_bin = shutil.which("systemd-run")
    tmux_bin = shutil.which("tmux")
    rsync_bin = shutil.which("rsync")
    colab_bin = shutil.which("colab")

    bwrap_ver = _run_version_probe(bwrap_bin, ["--version"])
    bwrap_unshare_ok, bwrap_unshare_err = _probe_bwrap_unshare(bwrap_bin)
    apptainer_ver = _run_version_probe(apptainer_bin, ["--version"])
    tmux_ver = _run_version_probe(tmux_bin, ["-V"])
    rsync_ver = _run_version_probe(rsync_bin, ["--version"])
    systemd_ver = _run_version_probe(systemd_bin, ["--version"])
    systemd_ready = is_systemd_run_available(systemd_bin) if systemd_bin else False

    env_sandbox_sif = os.environ.get("WEAVE_SANDBOX_SIF", "").strip()
    resolved_sandbox_sif = (
        sandbox_sif.expanduser()
        if sandbox_sif is not None
        else (Path(env_sandbox_sif).expanduser() if env_sandbox_sif else None)
    )
    sandbox_sif_exists = bool(
        resolved_sandbox_sif is not None and resolved_sandbox_sif.is_file()
    )
    bwrap_ready = (bwrap_bin is not None) and bwrap_unshare_ok
    apptainer_ready = (apptainer_bin is not None) and sandbox_sif_exists

    colab_sif = resolve_colab_sif()
    colab_budget = resolve_colab_budget_script()
    tmp_probe = _probe_host_tmp_non_interference(
        bwrap_bin=bwrap_bin, apptainer_bin=apptainer_bin
    )

    py_ok = sys.version_info >= (3, 12)
    diagnostics: dict[str, Any] = {
        "ok": bool(
            py_ok and (bwrap_ready or apptainer_ready) and tmp_probe["ready"]
        ),
        "python": {
            "ok": py_ok,
            "version": sys.version.split()[0],
            "executable": sys.executable,
        },
        "bwrap": {
            "available": bwrap_bin is not None,
            "path": bwrap_bin,
            "version": bwrap_ver,
            "unshare_ok": bwrap_unshare_ok,
            "unshare_error": bwrap_unshare_err,
        },
        "apptainer": {
            "available": apptainer_bin is not None,
            "path": apptainer_bin,
            "version": apptainer_ver,
            "sandbox_sif": str(resolved_sandbox_sif) if resolved_sandbox_sif is not None else None,
            "sandbox_sif_exists": sandbox_sif_exists,
            "sandbox_ready": apptainer_ready,
        },
        "systemd_run": {
            "available": systemd_bin is not None,
            "path": systemd_bin,
            "version": systemd_ver,
            "user_scope_ready": systemd_ready,
        },
        "tmux": {
            "available": tmux_bin is not None,
            "path": tmux_bin,
            "version": tmux_ver,
        },
        "rsync": {
            "available": rsync_bin is not None,
            "path": rsync_bin,
            "version": rsync_ver,
        },
        "colab_assets": {
            "cli_available": colab_bin is not None,
            "cli_path": colab_bin,
            "native_watchdog": True,
            "sif_path": str(colab_sif) if colab_sif is not None else None,
            "sif_exists": bool(colab_sif is not None and colab_sif.is_file()),
            "budget_script": str(colab_budget) if colab_budget is not None else None,
            "budget_script_exists": bool(colab_budget is not None and colab_budget.is_file()),
        },
        "entry_points": {
            "tasks": list_tasks(),
            "connectors": list_connectors(),
            "agents": list_agents(),
        },
        "host_tmp_non_interference": tmp_probe,
    }

    if json_out:
        typer.echo(json.dumps(diagnostics, indent=2, sort_keys=True, allow_nan=False))
    else:
        render_doctor_report(_console(), diagnostics)

    if not diagnostics["ok"]:
        raise typer.Exit(code=1)


# ---------------------------------------------------------------------------
# Subcommand 12: weave reap
# ---------------------------------------------------------------------------


def _select_reap_local_sandbox() -> tuple[Any | None, str | None]:
    """Select BwrapSandbox or ApptainerSandbox (via WEAVE_SANDBOX_SIF) for local reap."""
    bwrap_err: str | None = None
    try:
        bwrap = BwrapSandbox()
        if bwrap.is_available():
            return bwrap, None
    except Exception as exc:
        bwrap_err = str(exc)

    env_sif = os.environ.get("WEAVE_SANDBOX_SIF", "").strip()
    if env_sif:
        try:
            sif_path = Path(env_sif).expanduser()
            apptainer = ApptainerSandbox(sif_path=sif_path)
            if apptainer.is_available():
                return apptainer, None
            apptainer_err = f"ApptainerSandbox unavailable for WEAVE_SANDBOX_SIF={sif_path}"
        except Exception as exc:
            apptainer_err = f"ApptainerSandbox init failed for {env_sif!r}: {exc}"
    else:
        apptainer_err = "WEAVE_SANDBOX_SIF is not set"

    detail = (
        f"BwrapSandbox unavailable ({bwrap_err}); {apptainer_err}"
        if bwrap_err
        else f"BwrapSandbox unavailable; {apptainer_err}"
    )
    return None, detail


def _build_reap_connectors(
    backends: set[str],
    weave_home: Path,
    *,
    errors: dict[str, str] | None = None,
) -> dict[str, ComputeConnector]:
    connectors: dict[str, ComputeConnector] = {}
    err_map = errors if errors is not None else {}
    for backend in sorted(backends):
        if backend in {"local", "local_gpu"}:
            sandbox, sandbox_err = _select_reap_local_sandbox()
            if sandbox is None:
                err_map[backend] = sandbox_err or "No local sandbox backend available"
                continue
            try:
                if backend == "local":
                    connectors["local"] = get_connector(
                        "local",
                        sandbox,
                        state_root=weave_home / "reap_scratch",
                    )
                else:
                    connectors["local_gpu"] = get_connector(
                        "local_gpu",
                        sandbox,
                    )
            except Exception as exc:
                err_map[backend] = str(exc)
            continue
        try:
            connectors[backend] = get_connector(backend)
        except Exception as exc:
            err_map[backend] = str(exc)
    return connectors


_LIVE_LEASE_STATES = frozenset(
    {
        LeaseState.PROVISIONING,
        LeaseState.ACTIVE,
        LeaseState.IDLE,
        LeaseState.TERMINATING,
    }
)


def _ro_list_live_leases(
    global_leases_db: Path, *, lab_id: str | None = None
) -> list[LeaseRecord]:
    conn = _open_ro_sqlite(global_leases_db)
    if conn is None:
        return []
    try:
        tables = _ro_table_names(conn)
        if "leases" not in tables:
            return []
        sql = "SELECT record_json FROM leases"
        params: tuple[Any, ...] = ()
        if lab_id is not None:
            sql += " WHERE lab_id = ?"
            params = (lab_id,)
        sql += " ORDER BY created_at ASC, lease_id ASC"
        out: list[LeaseRecord] = []
        with contextlib.suppress(sqlite3.Error):
            for row in conn.execute(sql, params).fetchall():
                with contextlib.suppress(Exception):
                    rec = LeaseRecord.model_validate_json(str(row["record_json"]))
                    if rec.state in _LIVE_LEASE_STATES:
                        out.append(rec)
        return out
    finally:
        conn.close()


def _ro_find_reapable_lease_ids(
    leases: Sequence[LeaseRecord], *, now: datetime | None = None
) -> set[str]:
    ref_now = now if now is not None else datetime.now(UTC)
    ref_now = ref_now.replace(tzinfo=UTC) if ref_now.tzinfo is None else ref_now.astimezone(UTC)
    reapable: set[str] = set()
    for lease in leases:
        created = (
            lease.created_at.replace(tzinfo=UTC)
            if lease.created_at.tzinfo is None
            else lease.created_at.astimezone(UTC)
        )
        last_act = (
            lease.last_activity_at.replace(tzinfo=UTC)
            if lease.last_activity_at.tzinfo is None
            else lease.last_activity_at.astimezone(UTC)
        )
        age_s = (ref_now - created).total_seconds()
        idle_s = (ref_now - last_act).total_seconds()
        if (lease.state != LeaseState.PROVISIONING and age_s >= lease.hard_ttl_s) or (
            lease.state == LeaseState.IDLE and idle_s >= lease.idle_reap_s
        ):
            reapable.add(lease.lease_id)
    return reapable


def _candidate_control_socks_for_reap(
    lid: str,
    leases: Sequence[LeaseRecord],
    *,
    weave_home: Path,
    explicit_lab_paths: LabPaths | None = None,
) -> list[Path]:
    candidates: list[Path] = []
    seen: set[Path] = set()

    def _add(cand: Path) -> None:
        if os.path.islink(cand):
            return
        resolved = cand.expanduser().resolve()
        if resolved not in seen:
            seen.add(resolved)
            candidates.append(resolved)

    for lease in leases:
        meta = lease.metadata if isinstance(lease.metadata, Mapping) else {}
        raw_sock = meta.get("control_sock")
        if isinstance(raw_sock, str) and raw_sock.strip():
            _add(Path(raw_sock.strip()))
        raw_lh = meta.get("lab_home")
        if isinstance(raw_lh, str) and raw_lh.strip():
            _add(Path(raw_lh.strip()) / "run" / "control.sock")

    if explicit_lab_paths is not None:
        _add(explicit_lab_paths.run_dir / "control.sock")

    with contextlib.suppress(ValueError):
        _add(LabPaths.for_lab(lid, weave_home=weave_home).run_dir / "control.sock")
    return candidates


@app.command("reap")
def reap_cmd(
    labs_root: Annotated[
        Path | None, typer.Option("--labs-root", help="Root Weave directory.")
    ] = None,
    lab_home: Annotated[
        Path | None,
        typer.Option(
            "--lab-home",
            help="Explicit Zone 1 lab home directory (probes its control.sock / lab_id).",
        ),
    ] = None,
    lab_id: Annotated[
        str | None, typer.Option("--lab-id", help="Filter leases to one lab ID.")
    ] = None,
    dry_run: Annotated[
        bool, typer.Option("--dry-run", help="Inspect reapable leases without mutating.")
    ] = False,
    force_db_only: Annotated[
        bool,
        typer.Option(
            "--force-db-only",
            help=(
                "Allow transitioning leases to TERMINATED in global_leases.db even when "
                "their backend connector cannot be instantiated."
            ),
        ),
    ] = False,
    json_out: Annotated[bool, typer.Option("--json", help="Emit JSON output.")] = False,
) -> None:
    """Reconcile `global_leases.db` and terminate orphaned or expired leases."""
    explicit_lab_paths: LabPaths | None = None
    effective_lab_id = lab_id
    if lab_home is not None:
        wh = _resolve_weave_home(labs_root) if labs_root is not None else None
        resolved_lh = lab_home.expanduser().resolve()
        try:
            persisted_wt = _read_persisted_worktree_dir(resolved_lh)
        except SymlinkViolationError:
            persisted_wt = None
        explicit_lab_paths = LabPaths(resolved_lh, weave_home=wh, worktree_dir=persisted_wt)
        weave_home = explicit_lab_paths.global_leases_db.parent
        global_leases_db = explicit_lab_paths.global_leases_db
        if effective_lab_id is None:
            pol_path = explicit_lab_paths.policy_path
            if pol_path.is_file() and not os.path.islink(pol_path):
                with contextlib.suppress(Exception):
                    effective_lab_id = CampaignPolicy.model_validate_json(
                        pol_path.read_text(encoding="utf-8")
                    ).lab_id
            if effective_lab_id is None:
                effective_lab_id = resolved_lh.name
    else:
        weave_home = _resolve_weave_home(labs_root)
        global_leases_db = weave_home / "global_leases.db"

    if not global_leases_db.is_file():
        empty_payload: dict[str, Any] = {
            "global_leases_db": str(global_leases_db),
            "lab_id": effective_lab_id,
            "dry_run": dry_run,
            "live_leases_before": 0,
            "reapable_lease_ids": [],
            "reaped_lease_ids": [],
            "skipped_active_lease_ids": [],
            "remaining_live_leases": 0,
        }
        if json_out:
            typer.echo(json.dumps(empty_payload, indent=2, sort_keys=True, allow_nan=False))
        else:
            render_reap_report(_console(), empty_payload)
        return

    if dry_run:
        live_leases = _ro_list_live_leases(global_leases_db, lab_id=effective_lab_id)
        by_lab: dict[str, list[LeaseRecord]] = {}
        for lease in live_leases:
            by_lab.setdefault(lease.lab_id, []).append(lease)

        reapable_ids: list[str] = []
        skipped_active_ids: list[str] = []
        for lid, leases in sorted(by_lab.items()):
            candidates = _candidate_control_socks_for_reap(
                lid,
                leases,
                weave_home=weave_home,
                explicit_lab_paths=explicit_lab_paths,
            )
            daemon_alive = any(_probe_control_sock(cs, "ping") is not None for cs in candidates)
            if daemon_alive:
                expired = _ro_find_reapable_lease_ids(leases)
                for lease in leases:
                    if lease.lease_id in expired:
                        reapable_ids.append(lease.lease_id)
                    else:
                        skipped_active_ids.append(lease.lease_id)
            else:
                reapable_ids.extend(lease.lease_id for lease in leases)

        dry_payload: dict[str, Any] = {
            "global_leases_db": str(global_leases_db),
            "lab_id": effective_lab_id,
            "dry_run": True,
            "live_leases_before": len(live_leases),
            "reapable_lease_ids": reapable_ids,
            "reaped_lease_ids": [],
            "skipped_active_lease_ids": skipped_active_ids,
            "remaining_live_leases": len(live_leases),
        }
        if json_out:
            typer.echo(json.dumps(dry_payload, indent=2, sort_keys=True, allow_nan=False))
        else:
            render_reap_report(_console(), dry_payload)
        return

    gdb = GlobalLeaseDB(global_leases_db)
    try:
        live_leases = gdb.list_live_leases(lab_id=effective_lab_id)
        by_lab_rw: dict[str, list[Any]] = {}
        for lease in live_leases:
            by_lab_rw.setdefault(lease.lab_id, []).append(lease)

        reaped_ids: list[str] = []
        skipped_active_ids = []
        skipped_connector_error_ids: list[str] = []
        connector_errors: dict[str, str] = {}

        for lid, leases in sorted(by_lab_rw.items()):
            candidates = _candidate_control_socks_for_reap(
                lid,
                leases,
                weave_home=weave_home,
                explicit_lab_paths=explicit_lab_paths,
            )
            live_ctrl_sock: Path | None = None
            for cs in candidates:
                if _probe_control_sock(cs, "ping") is not None:
                    live_ctrl_sock = cs
                    break

            if live_ctrl_sock is not None:
                resp = _probe_control_sock(live_ctrl_sock, "reap", timeout_s=60.0)
                daemon_reaped = list(resp.get("reaped", [])) if resp else []
                reaped_ids.extend(daemon_reaped)
                daemon_reaped_set = set(daemon_reaped)
                for lease in leases:
                    if lease.lease_id not in daemon_reaped_set:
                        skipped_active_ids.append(lease.lease_id)
                continue

            # No live LabDaemon owns this lab -> every live lease is orphaned.
            lab_connector_errors: dict[str, str] = {}
            connectors = _build_reap_connectors(
                {lease.backend for lease in leases},
                weave_home,
                errors=lab_connector_errors,
            )
            connector_errors.update(lab_connector_errors)
            mgr = LeaseManager(
                gdb,
                lid,
                connectors,
                max_budget=max(
                    sum(max(float(ls.max_budget), float(ls.estimated_cost)) for ls in leases),
                    1.0,
                ),
                reserve_budget=0.0,
                auto_start_reaper=False,
            )
            for lease in leases:
                if lease.backend not in connectors and not force_db_only:
                    connector_errors.setdefault(
                        lease.backend,
                        f"Backend connector {lease.backend!r} unavailable",
                    )
                    skipped_connector_error_ids.append(lease.lease_id)
                    continue
                if mgr.terminate_lease(
                    lease.lease_id,
                    final_state=LeaseState.TERMINATED,
                    allow_db_only=force_db_only,
                ):
                    reaped_ids.append(lease.lease_id)

        remaining = len(gdb.list_live_leases(lab_id=effective_lab_id))
        payload: dict[str, Any] = {
            "ok": len(skipped_connector_error_ids) == 0,
            "global_leases_db": str(global_leases_db),
            "lab_id": effective_lab_id,
            "dry_run": False,
            "force_db_only": force_db_only,
            "live_leases_before": len(live_leases),
            "reapable_lease_ids": reaped_ids,
            "reaped_lease_ids": reaped_ids,
            "skipped_active_lease_ids": skipped_active_ids,
            "skipped_connector_error_lease_ids": skipped_connector_error_ids,
            "connector_errors": connector_errors,
            "remaining_live_leases": remaining,
        }
    finally:
        gdb.close()

    if json_out:
        typer.echo(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False))
    else:
        render_reap_report(_console(), payload)

    if skipped_connector_error_ids:
        raise typer.Exit(code=1)


# ---------------------------------------------------------------------------
# Subcommand 13: weave clean-splits
# ---------------------------------------------------------------------------


@app.command("clean-splits")
def clean_splits_cmd(
    train: Annotated[Path, typer.Option("--train", help="Path to raw training split table.")],
    val: Annotated[Path, typer.Option("--val", help="Path to frozen validation split table.")],
    out: Annotated[Path, typer.Option("--out", help="Output path for cleaned training split.")],
    manifest: Annotated[
        Path | None, typer.Option("--manifest", help="Optional JSON audit manifest output path.")
    ] = None,
    task_name: Annotated[
        str, typer.Option("--task", help="Registered task name.")
    ] = "seq2function",
    seq_col: Annotated[str, typer.Option("--seq-col", help="Sequence column name.")] = "sequence",
    group_col: Annotated[
        str | None,
        typer.Option("--group-col", help="Locus/feature group column to deduplicate against val."),
    ] = "feat_id",
    chrom_col: Annotated[
        str | None,
        typer.Option("--chrom-col", help="Chromosome column to deduplicate against val."),
    ] = "chrom",
    homology_threshold: Annotated[
        float,
        typer.Option(
            "--homology-threshold", help="MinHash Jaccard homology drop threshold (0, 1]."
        ),
    ] = 0.5,
    strand_aware: Annotated[
        bool,
        typer.Option(
            "--strand-aware/--no-strand-aware",
            help="Preserve RC-only matches and drop forward-strand homologs only.",
        ),
    ] = False,
    json_out: Annotated[bool, typer.Option("--json", help="Emit JSON output.")] = False,
) -> None:
    """Drop leaky train rows against a frozen validation split (host staging utility)."""
    if not (0.0 < homology_threshold <= 1.0):
        raise _fail(f"--homology-threshold must be in (0, 1], got {homology_threshold}")

    try:
        train_path = _validate_existing_input_path(train, "Training dataset")
        val_path = _validate_existing_input_path(val, "Validation dataset")
        out_path = _validate_output_path_no_symlinks(out, "--out")
        manifest_path = (
            _validate_output_path_no_symlinks(manifest, "--manifest")
            if manifest is not None
            else None
        )
    except Exception as exc:
        raise _fail(str(exc)) from exc
    if not train_path.is_file():
        raise _fail(f"Training dataset not found: {train_path}")
    if not val_path.is_file():
        raise _fail(f"Validation dataset not found: {val_path}")

    try:
        task = get_task(task_name)
    except Exception as exc:
        raise _fail(f"Failed to load task {task_name!r}: {exc}") from exc

    clean_fn = getattr(task, "clean_splits", None)
    if not callable(clean_fn):
        raise _fail(f"Task {task_name!r} does not implement clean_splits()")

    task_config: dict[str, Any] = {
        "seq_col": seq_col,
        "group_col": _normalize_optional_col(group_col),
        "chrom_col": _normalize_optional_col(chrom_col),
        "homology_threshold": homology_threshold,
        "strand_aware": strand_aware,
    }
    try:
        report = clean_fn(
            train_path,
            val_path,
            out_path,
            task_config=task_config,
            homology_threshold=homology_threshold,
            manifest_path=manifest_path,
        )
    except Exception as exc:
        raise _fail(f"Split cleaning failed: {exc}") from exc

    payload = report.model_dump(mode="json")
    if json_out:
        typer.echo(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False))
    else:
        _console().print(
            f"[green]Cleaned train split:[/green] {payload['n_train_before']:,} -> "
            f"{payload['n_train_after']:,} rows (dropped {payload['dropped_total']:,}: "
            f"exact={payload['dropped_exact']}, rc={payload['dropped_rc']}, "
            f"group={payload['dropped_group']}, chrom={payload['dropped_chrom']}, "
            f"homology={payload['dropped_homology']}; k={payload['kmer_size']}, "
            f"elapsed={payload['elapsed_s']:.2f}s) -> {payload['output_path']}"
        )


# ---------------------------------------------------------------------------
# Subcommand 14: weave export-submission (host-only EPIC `.txt.gz` / `.bed.gz`)
# ---------------------------------------------------------------------------


def _decode_str_items(raw: np.ndarray) -> list[str]:
    out: list[str] = []
    for item in np.asarray(raw).tolist():
        if isinstance(item, (bytes, np.bytes_)):
            out.append(bytes(item).decode("utf-8"))
        elif item is None:
            out.append("")
        else:
            out.append(str(item))
    return out


def _load_preds_for_export(pred_path: Path) -> np.ndarray:
    """Load 1D or `(1, N)` predictions safely (`O_NOFOLLOW`, `allow_pickle=False`, `.npy` magic)."""
    resolved = _validate_existing_input_path(pred_path, "Predictions file")
    with _open_regular_nofollow(resolved) as handle:
        magic = handle.read(len(_NPY_MAGIC))
        handle.seek(0)
        if magic == _NPY_MAGIC:
            arr = np.asarray(np.load(handle, allow_pickle=False))
        else:
            with np.load(handle, allow_pickle=False) as zf:
                if "preds" not in zf.files:
                    raise ValueError(
                        f"Predictions archive {resolved} missing required 'preds' array "
                        f"(found: {zf.files})"
                    )
                arr = np.asarray(zf["preds"])

    if arr.dtype == object or not np.issubdtype(arr.dtype, np.floating):
        raise ValueError(
            f"Predictions must have floating-point dtype (float32/float64), got {arr.dtype}"
        )
    if not np.isfinite(arr).all():
        raise ValueError("Predictions contain non-finite (NaN or Inf) values")

    if arr.ndim == 1:
        return arr
    if arr.ndim == 2:
        if arr.shape[0] == 1:
            return arr[0]
        raise ValueError(
            f"Multi-track predictions with shape {arr.shape} (T={arr.shape[0]} > 1) "
            "cannot be exported without single-track selection"
        )
    raise ValueError(
        f"Expected 1D (N,) or single-track (1, N) predictions for export, got shape {arr.shape}"
    )


def _normalize_species_slices(raw_slices: Any) -> list[dict[str, Any]]:
    if not isinstance(raw_slices, Sequence) or isinstance(raw_slices, (str, bytes)):
        return []
    out: list[dict[str, Any]] = []
    for item in raw_slices:
        if not isinstance(item, Mapping):
            continue
        sp = str(item.get("species") or "").strip()
        if not sp or "start" not in item or "end" not in item:
            continue
        out.append({"species": sp, "start": int(item["start"]), "end": int(item["end"])})
    return out


def _resolve_species_slices(
    paths: LabPaths | None,
    pred_path: Path,
) -> list[dict[str, Any]]:
    """Resolve `species_slices` from `prepared_splits`, `val_labels.npz`, or `dataset_meta.json`."""
    val_labels_candidate: Path | None = None

    if paths is not None:
        prep_json = paths.sealed_dir / "prepared_splits.json"
        if os.path.lexists(prep_json):
            with _open_regular_nofollow(prep_json) as handle:
                prep_doc = json.loads(handle.read().decode("utf-8"))
            if isinstance(prep_doc, Mapping):
                meta = prep_doc.get("metadata")
                if isinstance(meta, Mapping):
                    slices = _normalize_species_slices(meta.get("species_slices"))
                    if slices:
                        return slices
                raw_vl = prep_doc.get("val_labels_path")
                if isinstance(raw_vl, str) and raw_vl:
                    val_labels_candidate = Path(raw_vl)

        if paths.db_path.is_file() and not os.path.islink(paths.db_path):
            prep_meta: Any = None
            ro_conn = _open_ro_sqlite(paths.db_path)
            if ro_conn is not None:
                try:
                    tables = _ro_table_names(ro_conn)
                    if "campaign_meta" in tables:
                        with contextlib.suppress(Exception):
                            row = ro_conn.execute(
                                "SELECT value_json FROM campaign_meta WHERE key = 'prepared_splits'"
                            ).fetchone()
                            if row is not None:
                                prep_meta = json.loads(str(row["value_json"]))
                finally:
                    ro_conn.close()
            if isinstance(prep_meta, Mapping):
                meta = prep_meta.get("metadata")
                if isinstance(meta, Mapping):
                    slices = _normalize_species_slices(meta.get("species_slices"))
                    if slices:
                        return slices
                if val_labels_candidate is None and isinstance(
                    prep_meta.get("val_labels_path"), str
                ):
                    val_labels_candidate = Path(str(prep_meta["val_labels_path"]))

        if val_labels_candidate is None:
            val_labels_candidate = paths.sealed_dir / "val_labels.npz"
        if os.path.lexists(val_labels_candidate):
            with _open_regular_nofollow(val_labels_candidate) as handle, np.load(
                handle, allow_pickle=False
            ) as vl:
                if "species_slices_json" in vl.files:
                    raw_json = str(np.asarray(vl["species_slices_json"]).item())
                    slices = _normalize_species_slices(json.loads(raw_json))
                    if slices:
                        return slices
                if (
                    "species_slice_names" in vl.files
                    and "species_slice_starts" in vl.files
                    and "species_slice_ends" in vl.files
                ):
                    names = _decode_str_items(vl["species_slice_names"])
                    starts = np.asarray(vl["species_slice_starts"], dtype=np.int64).tolist()
                    ends = np.asarray(vl["species_slice_ends"], dtype=np.int64).tolist()
                    slices = [
                        {"species": sp, "start": int(s), "end": int(e)}
                        for sp, s, e in zip(names, starts, ends, strict=True)
                    ]
                    if slices:
                        return slices

        pub_meta = paths.lab_home / "public" / "dataset_meta.json"
        if os.path.lexists(pub_meta):
            with _open_regular_nofollow(pub_meta) as handle:
                meta_doc = json.loads(handle.read().decode("utf-8"))
            if isinstance(meta_doc, Mapping):
                slices = _normalize_species_slices(meta_doc.get("species_slices"))
                if slices:
                    return slices

    local_meta = pred_path.parent / "dataset_meta.json"
    if os.path.lexists(local_meta):
        with _open_regular_nofollow(local_meta) as handle:
            local_doc = json.loads(handle.read().decode("utf-8"))
        if isinstance(local_doc, Mapping):
            slices = _normalize_species_slices(local_doc.get("species_slices"))
            if slices:
                return slices

    return []


def _resolve_archived_preds_path(paths: LabPaths, eval_id: int) -> Path:
    eval_dir = paths.archive_dir / f"eval_{eval_id:04d}"
    if not os.path.lexists(eval_dir):
        raise FileNotFoundError(
            f"Archived evaluation directory not found for eval_id={eval_id}: {eval_dir}"
        )
    assert_no_symlinks(eval_dir)

    candidates: list[Path] = []
    prep_json = paths.sealed_dir / "prepared_splits.json"
    if os.path.lexists(prep_json):
        with _open_regular_nofollow(prep_json) as handle:
            prep_doc = json.loads(handle.read().decode("utf-8"))
        if isinstance(prep_doc, Mapping):
            ext = str(prep_doc.get("prediction_file_ext") or ".npz")
            if ext:
                candidates.append(eval_dir / f"val_preds_unpermuted{ext}")
    npz_default = eval_dir / "val_preds_unpermuted.npz"
    if npz_default not in candidates:
        candidates.append(npz_default)

    for cand in candidates:
        if os.path.lexists(cand):
            assert_no_symlinks(cand)
            if cand.is_file():
                return cand
    raise FileNotFoundError(
        f"Archived val_preds_unpermuted.npz not found for eval_id={eval_id} in {eval_dir}"
    )


@app.command("export-submission")
def export_submission_cmd(
    template_bed: Annotated[
        Path, typer.Option("--template-bed", help="Template 6-column BED[.gz] file.")
    ],
    output: Annotated[
        Path, typer.Option("--output", help="Output EPIC submission path (.txt.gz or .txt).")
    ],
    eval_id: Annotated[
        int | None,
        typer.Option(
            "--eval-id",
            min=1,
            help="Archived evaluation ID to export (required unless --preds is provided).",
        ),
    ] = None,
    lab_id: Annotated[str | None, typer.Option("--lab-id", help="Lab identifier.")] = None,
    lab_home: Annotated[
        Path | None, typer.Option("--lab-home", help="Explicit Zone 1 lab home directory.")
    ] = None,
    labs_root: Annotated[
        Path | None,
        typer.Option("--labs-root", help="Root Weave directory (defaults to ~/.weave)."),
    ] = None,
    preds: Annotated[
        Path | None,
        typer.Option("--preds", help="Explicit predictions .npz or .npy path (optional override)."),
    ] = None,
    bed_out: Annotated[
        Path | None,
        typer.Option("--bed-out", help="Optional RLE 6-column BED[.gz] track output path."),
    ] = None,
    skip_zeros: Annotated[
        bool,
        typer.Option("--skip-zeros", help="Omit zero-score intervals when writing --bed-out."),
    ] = False,
    species: Annotated[
        str | None,
        typer.Option(
            "--species",
            help="Slice a single species from concatenated multi-species predictions.",
        ),
    ] = None,
    score_scale: Annotated[
        int,
        typer.Option("--score-scale", min=1, help="Fixed-point quantization scale."),
    ] = 100_000,
    json_out: Annotated[bool, typer.Option("--json", help="Emit JSON output.")] = False,
) -> None:
    """Export, quantize, validate, and optionally BED-convert EPIC 1D profile predictions."""
    from weave.tasks.seq2initiation.data import read_template_bed
    from weave.tasks.seq2initiation.submission import (
        convert_submission_to_bed,
        validate_epic_submission,
        write_epic_submission,
    )

    if preds is None and eval_id is None:
        raise _fail("Either --eval-id or --preds must be provided")

    paths: LabPaths | None = None
    has_lab_hint = lab_id is not None or lab_home is not None or labs_root is not None
    if preds is None or has_lab_hint:
        try:
            paths = _resolve_host_lab_paths(lab_id=lab_id, lab_home=lab_home, labs_root=labs_root)
        except Exception as exc:
            raise _fail(str(exc)) from exc
        if not paths.policy_path.is_file():
            raise _fail(f"Lab policy not found at {paths.policy_path}")
    elif species is not None:
        with contextlib.suppress(Exception):
            cand_paths = _resolve_host_lab_paths()
            if cand_paths.policy_path.is_file():
                paths = cand_paths

    try:
        template_bed_path = _validate_existing_input_path(template_bed, "Template BED")
        intervals = read_template_bed(template_bed_path)
        expected_length = sum(iv.length for iv in intervals)

        if preds is not None:
            pred_path = _validate_existing_input_path(preds, "Predictions file")
        else:
            assert paths is not None and eval_id is not None
            pred_path = _resolve_archived_preds_path(paths, eval_id)

        preds_1d = _load_preds_for_export(pred_path)

        if species is not None:
            slices = _resolve_species_slices(paths, pred_path)
            if not slices:
                raise ValueError(
                    f"--species {species!r} requested, but no species_slices metadata was found "
                    "(pass --lab-id / --lab-home / --labs-root)"
                )
            matched = [s for s in slices if s["species"] == species]
            if not matched:
                available = [s["species"] for s in slices]
                raise ValueError(
                    f"Unknown species {species!r}; available species_slices: {available}"
                )
            start = int(matched[0]["start"])
            end = int(matched[0]["end"])
            if start < 0 or end < start or end > len(preds_1d):
                raise ValueError(
                    f"Species slice [{start}, {end}) for {species!r} is out of bounds for "
                    f"predictions length {len(preds_1d)}"
                )
            preds_1d = preds_1d[start:end]

        if len(preds_1d) != expected_length:
            raise ValueError(
                f"Predictions length ({len(preds_1d)}) does not match template BED "
                f"total positions ({expected_length})"
            )

        out_expanded = output.expanduser()
        if os.path.islink(out_expanded):
            raise SymlinkViolationError(f"Symlink disallowed for --output path: {out_expanded}")
        output_path = out_expanded.resolve()
        write_info = write_epic_submission(preds_1d, output_path, score_scale=score_scale)
        validation = validate_epic_submission(output_path, expected_length)

        bed_out_path: Path | None = None
        bed_rows: int | None = None
        if bed_out is not None:
            bed_expanded = bed_out.expanduser()
            if os.path.islink(bed_expanded):
                raise SymlinkViolationError(
                    f"Symlink disallowed for --bed-out path: {bed_expanded}"
                )
            bed_out_path = bed_expanded.resolve()
            bed_rows = convert_submission_to_bed(
                output_path, template_bed_path, bed_out_path, skip_zeros=skip_zeros
            )
    except Exception as exc:
        raise _fail(str(exc)) from exc

    payload: dict[str, Any] = {
        "output": str(output_path),
        "template_bed": str(template_bed_path),
        "preds_source": str(pred_path),
        "eval_id": eval_id,
        "species": species,
        "score_scale": int(score_scale),
        "n_positions": int(write_info["n_positions"]),
        "n_nonzero": int(write_info["n_nonzero"]),
        "uncompressed_bytes": int(validation["uncompressed_bytes"]),
        "compressed_bytes": int(validation["compressed_bytes"]),
        "valid": bool(validation["valid"]),
        "min_value": validation["min_value"],
        "max_value": validation["max_value"],
        "bed_out": str(bed_out_path) if bed_out_path is not None else None,
        "bed_rows": bed_rows,
        "skip_zeros": skip_zeros,
    }

    if json_out:
        typer.echo(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False))
        return

    table = Table(title="EPIC Submission Exported", show_header=False)
    table.add_column("Field", style="bold cyan")
    table.add_column("Value")
    table.add_row("Output", str(output_path))
    table.add_row("Template BED", str(template_bed_path))
    if eval_id is not None:
        table.add_row("Eval ID", str(eval_id))
    if species is not None:
        table.add_row("Species", species)
    table.add_row(
        "Positions",
        f"{payload['n_positions']:,} (nonzero={payload['n_nonzero']:,})",
    )
    table.add_row(
        "Size",
        f"{payload['compressed_bytes']:,} B gz ({payload['uncompressed_bytes']:,} B raw)",
    )
    if bed_out_path is not None and bed_rows is not None:
        table.add_row("BED Track", f"{bed_out_path} ({bed_rows:,} runs, skip_zeros={skip_zeros})")
    _console().print(table)


# ---------------------------------------------------------------------------
# Subcommand 15 & 16: weave note / weave steer (host-only live steering inbox)
# ---------------------------------------------------------------------------


def _run_host_steer(
    *,
    lab_id: str | None,
    lab_home: Path | None,
    labs_root: Path | None,
    note: str | None,
    branch: str | None,
    author: str | None,
    add_budget: float | None,
    max_compute_budget: float | None,
    add_evals: int | None,
    max_val_evals: int | None,
    reason: str | None,
    json_out: bool,
) -> None:
    if note is not None and not note.strip():
        raise _fail("Steering note cannot be empty")
    if add_budget is not None and max_compute_budget is not None:
        raise _fail("Specify either --add-budget or --max-compute-budget, not both")
    if add_evals is not None and max_val_evals is not None:
        raise _fail("Specify either --add-evals or --max-val-evals, not both")
    if add_budget is not None and (not math.isfinite(add_budget) or add_budget <= 0.0):
        raise _fail(f"--add-budget must be finite and > 0, got {add_budget!r}")
    if max_compute_budget is not None and (
        not math.isfinite(max_compute_budget) or max_compute_budget <= 0.0
    ):
        raise _fail(
            f"--max-compute-budget must be finite and > 0, got {max_compute_budget!r}"
        )

    has_topup = any(
        v is not None for v in (add_budget, max_compute_budget, add_evals, max_val_evals)
    )
    if note is None and not has_topup:
        raise _fail(
            "Must provide --note/-m and/or a budget/eval top-up "
            "(--add-budget, --max-compute-budget, --add-evals, --max-val-evals)"
        )

    try:
        paths = _resolve_host_lab_paths(lab_id=lab_id, lab_home=lab_home, labs_root=labs_root)
    except Exception as exc:
        raise _fail(str(exc)) from exc
    if not paths.policy_path.is_file():
        raise _fail(f"Lab policy not found at {paths.policy_path}")

    ctrl_sock = paths.run_dir / "control.sock"
    client = LabControlClient(ctrl_sock, timeout_s=10.0)
    resp = client.steer(
        note=note,
        author=author if note is not None else None,
        target_branch=branch,
        add_budget=add_budget,
        max_compute_budget=max_compute_budget,
        add_evals=add_evals,
        max_val_evals=max_val_evals,
        reason=reason if reason else None,
    )
    if not resp.get("ok"):
        raise _fail(str(resp.get("error") or f"No live LabDaemon responded on {ctrl_sock}"))

    if json_out:
        typer.echo(json.dumps(resp, indent=2, sort_keys=True, allow_nan=False))
        return

    parts: list[str] = []
    if resp.get("note_recorded"):
        nid = resp.get("note_id")
        seq = resp.get("note_ledger_seq")
        b_suffix = f" (branch={branch})" if branch else ""
        parts.append(f"Recorded steering note #{nid}{b_suffix} (ledger seq #{seq})")
    if resp.get("amended"):
        parts.append(
            f"Amended ceilings: compute {resp.get('old_max_compute_budget', 0):.4g} -> "
            f"{resp.get('new_max_compute_budget', 0):.4g}, "
            f"val_evals {resp.get('old_max_val_evals')} -> {resp.get('new_max_val_evals')}"
        )
    elif has_topup:
        parts.append("No budget/eval ceiling change needed")
    _console().print("; ".join(parts) or f"Steered lab '{resp.get('lab_id', paths.lab_home.name)}'")


@app.command("note")
def note_cmd(
    message: Annotated[str, typer.Argument(help="Human operator steering note message.")],
    lab_id: Annotated[str | None, typer.Option("--lab-id", help="Lab identifier.")] = None,
    lab_home: Annotated[
        Path | None, typer.Option("--lab-home", help="Explicit lab home directory.")
    ] = None,
    labs_root: Annotated[
        Path | None, typer.Option("--labs-root", help="Root Weave directory.")
    ] = None,
    branch: Annotated[
        str | None,
        typer.Option("--branch", help="Optional target branch ID (portfolio mode)."),
    ] = None,
    author: Annotated[
        str,
        typer.Option("--author", help="Operator author label recorded in the ledger."),
    ] = "operator",
    json_out: Annotated[bool, typer.Option("--json", help="Emit JSON output.")] = False,
) -> None:
    """Send an audited human steering note to a live lab daemon via Zone 1 control.sock."""
    _run_host_steer(
        lab_id=lab_id,
        lab_home=lab_home,
        labs_root=labs_root,
        note=message,
        branch=branch,
        author=author,
        add_budget=None,
        max_compute_budget=None,
        add_evals=None,
        max_val_evals=None,
        reason=None,
        json_out=json_out,
    )


@app.command("steer")
def steer_cmd(
    note: Annotated[
        str | None,
        typer.Option("--note", "-m", help="Optional human operator steering note."),
    ] = None,
    branch: Annotated[
        str | None,
        typer.Option("--branch", help="Optional target branch ID (portfolio mode)."),
    ] = None,
    author: Annotated[
        str,
        typer.Option("--author", help="Operator author label recorded with --note."),
    ] = "operator",
    add_budget: Annotated[
        float | None,
        typer.Option(
            "--add-budget",
            help="Add fresh compute budget on top of max(current ceiling, current spend).",
        ),
    ] = None,
    max_compute_budget: Annotated[
        float | None,
        typer.Option(
            "--max-compute-budget",
            help="Raise the absolute compute budget ceiling (monotonic increase only).",
        ),
    ] = None,
    add_evals: Annotated[
        int | None,
        typer.Option(
            "--add-evals",
            min=1,
            help="Add extra validation evals on top of max(current ceiling, used evals).",
        ),
    ] = None,
    max_val_evals: Annotated[
        int | None,
        typer.Option(
            "--max-val-evals",
            min=1,
            help="Raise the absolute validation eval ceiling (monotonic increase only).",
        ),
    ] = None,
    reason: Annotated[
        str,
        typer.Option(
            "--reason",
            help="Operator rationale recorded in the ledger when raising ceilings.",
        ),
    ] = "",
    lab_id: Annotated[str | None, typer.Option("--lab-id", help="Lab identifier.")] = None,
    lab_home: Annotated[
        Path | None, typer.Option("--lab-home", help="Explicit lab home directory.")
    ] = None,
    labs_root: Annotated[
        Path | None, typer.Option("--labs-root", help="Root Weave directory.")
    ] = None,
    json_out: Annotated[bool, typer.Option("--json", help="Emit JSON output.")] = False,
) -> None:
    """Send a live steering note and/or monotonic budget/eval top-up to a running LabDaemon."""
    _run_host_steer(
        lab_id=lab_id,
        lab_home=lab_home,
        labs_root=labs_root,
        note=note,
        branch=branch,
        author=author,
        add_budget=add_budget,
        max_compute_budget=max_compute_budget,
        add_evals=add_evals,
        max_val_evals=max_val_evals,
        reason=reason,
        json_out=json_out,
    )


def main() -> None:
    """Console script entry point registered in `pyproject.toml`."""
    app()


__all__ = ["app", "main"]
