"""Hardened Google Colab compute connector with Apptainer isolation, CCU watchdog, and recovery."""

from __future__ import annotations

import base64
import contextlib
import fcntl
import json
import math
import os
import posixpath
import re
import shlex
import shutil
import subprocess
import sys
import threading
import time
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from weave.connectors._remote import (
    build_checkpoint_probe,
    build_job_status,
    parse_marked_json,
    render_remote_cache_check_and_copy_code,
    render_remote_clean_pgids_code,
    render_remote_eval_dir_code,
    render_remote_launch_code,
    render_remote_pack_chunks_code,
    render_remote_poll_code,
    render_remote_probe_ckpt_code,
    render_remote_rmdir_code,
    render_remote_tail_code,
    render_remote_unpack_chunks_code,
    resolve_job_cwd,
    sanitize_session_name,
    validate_cache_sha256,
    validate_remote_path,
)
from weave.connectors.base import (
    _AUTH_FAIL_FAST_PATTERNS,
    _INVALID_SKU_FAIL_FAST_PATTERNS,
    CapacityQuote,
    CapacityUnavailableError,
    ConnectorAuthError,
    ConnectorCancelledError,
    ConnectorError,
    ConnectorPolicyError,
    HeartbeatStatus,
    InvalidSkuError,
    JobRef,
    JobSpec,
    JobState,
    JobStatus,
    ProcessRegistry,
    StageManifest,
    SyncIntegrityError,
    VerifiedManifest,
    WorkerHandle,
    WorkerPreemptedError,
    is_fail_fast_connector_error,
)
from weave.connectors.supervisor import render_remote_supervisor_script
from weave.connectors.sync import (
    DEFAULT_IGNORE_SUFFIXES,
    CheckpointMirrorWorker,
    RemoteCheckpointProbe,
    _sha256_regular_file,
    pack_chunked_archive,
    probe_checkpoint_directory,
    unpack_and_verify_chunks,
)
from weave.paths import (
    PathContainmentError,
    SymlinkViolationError,
    assert_contained_within,
    assert_no_symlinks,
    atomic_replace_file_nofollow,
    default_weave_home,
    hash_directory_tree,
    open_dir_nofollow,
)
from weave.types import (
    COLAB_GPU_CATALOG,
    CampaignPolicy,
    CheckpointMirrorRecord,
    ResourceSpec,
    normalize_gpu_shape,
)

AGY_STRIPPED_ENV_VARS: tuple[str, ...] = (
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "ALL_PROXY",
    "NO_PROXY",
    "http_proxy",
    "https_proxy",
    "all_proxy",
    "no_proxy",
    "SSL_CERT_FILE",
    "REQUESTS_CA_BUNDLE",
    "CURL_CA_BUNDLE",
    "NODE_EXTRA_CA_CERTS",
    "GIT_SSL_CAINFO",
    "PIP_CERT",
    "AWS_CA_BUNDLE",
    "GRPC_DEFAULT_SSL_ROOTS_FILE_PATH",
    "npm_config_cafile",
)

DEFAULT_COLAB_SIF: Path | None = None
DEFAULT_COLAB_BUDGET_SCRIPT: Path | None = None
DEFAULT_CHUNK_THRESHOLD_BYTES = 10 * 1024 * 1024
MAX_COLAB_CHUNK_BYTES = 12 * 1024 * 1024
MAX_MANIFEST_CHUNKS = 10_000

_CHUNK_FILENAME_RE = re.compile(r"^chunk_[0-9]{5}\.bin$")

_DEFAULT_PROFILE_RATES: dict[str, float] = {
    shape: info.default_burn_rate_per_hr for shape, info in COLAB_GPU_CATALOG.items()
}

_USAGE_BALANCE_RE = re.compile(r"Current balance:\s*([0-9,]+(?:\.[0-9]+)?)\s+compute units")
_USAGE_RATE_RE = re.compile(r"Usage rate:\s*([0-9,]+(?:\.[0-9]+)?)/hr")
_ENDPOINT_OUT_RE = re.compile(r"(?i)\bendpoint\s*[:=]\s*([A-Za-z0-9][A-Za-z0-9._-]*)")

_TRANSIENT_HTTP_PATTERNS: tuple[str, ...] = (
    "429 client error",
    "http 429",
    "too many requests",
    "http 502",
    "502 bad gateway",
    "502 server error",
    "http 503",
    "503 service unavailable",
    "503 server error",
    "service unavailable",
    "http 504",
    "504 gateway timeout",
    "504 server error",
    "temporarily unavailable",
)

_WS_DROP_PATTERNS: tuple[str, ...] = (
    "connection was lost",
    "websocket",
    "timeout waiting for output",
    "colab cli timed out",
    "timed out",
    "broken pipe",
    "connection reset",
    *_TRANSIENT_HTTP_PATTERNS,
)
_PREEMPT_PATTERNS: tuple[str, ...] = (
    "not found",
    "no active",
    "does not exist",
    "preempt",
    "reclaim",
    "unassigned",
    "runtime disconnected",
    "runtime terminated",
    "http 404",
    "http 410",
    "404",
    "410",
)


def _is_preemption_detail(detail: str) -> bool:
    """Return True when CLI output signals VM/session loss rather than a transient 5xx/429 error."""
    if _matches_any(detail, _TRANSIENT_HTTP_PATTERNS):
        return False
    return _matches_any(detail, _PREEMPT_PATTERNS)

_TRANSIENT_PROVISION_PATTERNS: tuple[str, ...] = (
    "allocation refused",
    "precondition failed",
    "http 412",
    "status 412",
    "412 precondition",
    "too many active sessions",
    "temporary usage or capacity limit",
    "capacity limit",
    "timed out",
    "timeout",
    "rate limit",
    "too many requests",
    "429 client error",
    "http 429",
    "http 502",
    "502 bad gateway",
    "http 503",
    "503 service unavailable",
    "http 504",
    "504 gateway timeout",
    "temporarily unavailable",
    "try again",
)

_ABUSE_CIRCUIT_BREAKER_PATTERNS: tuple[str, ...] = (
    '"outcome": 5',
    '"outcome":5',
    "outcome: 5",
    "outcome=5",
    "denylist",
    "account has been temporarily restricted",
)

_DEFINITE_NO_VM_PATTERNS: tuple[str, ...] = (
    "http 503",
    "503 service unavailable",
    "503 server error",
    "service unavailable",
    "http 412",
    "status 412",
    "412 precondition",
    "allocation refused",
    "too many active sessions",
    "backend rejected accelerator",
    "http 400",
    "http 401",
    "http 403",
    *_ABUSE_CIRCUIT_BREAKER_PATTERNS,
)

_COLAB_BATCH_UPLOAD_UNSUPPORTED = "WEAVE_COLAB_BATCH_UNSUPPORTED"
_COLAB_POOL_PROBE_UNSUPPORTED = "WEAVE_COLAB_POOL_PROBE_UNSUPPORTED"

_COLAB_POOL_PROBE_SCRIPT = """
import contextlib, json, logging, os, sys, uuid
from logging.handlers import RotatingFileHandler
from pathlib import Path

spec_path = Path(sys.argv[1])
snapshot_path = Path(sys.argv[2])
spec = json.loads(spec_path.read_text(encoding="utf-8"))

auth_mode = str(spec["auth_mode"])
config_path = spec.get("config_path") or None
assign_retries = int(spec.get("assign_retries", 0))
reserve_ccu = spec.get("reserve_ccu")
candidates = list(spec["candidates"])
protected_endpoints = {str(ep) for ep in (spec.get("protected_endpoints") or []) if ep}

os.environ["COLAB_CLI_ASSIGN_RETRIES"] = str(max(0, assign_retries))

# Quiet rotating logging during pool probes (prevents unbounded DEBUG HTML 503 log bloat).
root_logger = logging.getLogger()
root_logger.setLevel(logging.WARNING)
for _h in list(root_logger.handlers):
    root_logger.removeHandler(_h)
try:
    log_dir = Path.home() / ".config" / "colab-cli"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / "colab.log"
    rh = RotatingFileHandler(str(log_file), maxBytes=5 * 1024 * 1024, backupCount=2)
    rh.setLevel(logging.WARNING)
    root_logger.addHandler(rh)
except OSError:
    root_logger.addHandler(logging.NullHandler())
logging.getLogger("urllib3").setLevel(logging.WARNING)

try:
    import requests
    from colab_cli.auth import AuthProvider
    from colab_cli.client import (
        Assignment,
        ColabRequestError,
        PostAssignmentResponse,
        TooManyAssignmentsError,
        get_status_code,
    )
    from colab_cli.commands.session import SessionState, resolve_runtime_options
    from colab_cli.common import state
    state.auth_provider = AuthProvider(auth_mode)
    if config_path:
        state.config_path = config_path
except (ImportError, AttributeError, TypeError) as exc:
    print(f"WEAVE_COLAB_POOL_PROBE_UNSUPPORTED: {exc}", flush=True)
    raise SystemExit(78)

ABUSE_PATTERNS = (
    '"outcome": 5',
    '"outcome":5',
    "outcome: 5",
    "outcome=5",
    "denylist",
    "account has been temporarily restricted",
)


def _extract_error_detail(exc):
    parts = [str(exc)]
    resp = getattr(exc, "response", None)
    if resp is not None:
        text = getattr(resp, "text", None)
        if isinstance(text, str) and text.strip():
            parts.append(text.strip()[:400])
    return " | ".join(p for p in parts if p)


def _reconcile_leaked(client, before_eps):
    reaped = []
    with contextlib.suppress(Exception):
        for item in client.list_assignments():
            ep = getattr(item, "endpoint", None)
            if ep and ep not in before_eps:
                with contextlib.suppress(Exception):
                    client.unassign(ep)
                    reaped.append(ep)
    return reaped


def _emit(payload):
    print("WEAVE_JSON:" + json.dumps(payload), flush=True)


# 1) Single authenticated client + single ccu-info + single list_assignments snapshot.
try:
    client = state.client
    ccu = client.get_consumption_user_info()
    balance_cu = float(ccu.paid_compute_units_balance)
    live_rate = float(ccu.consumption_rate_hourly)
    assignments_count = int(ccu.assignments_count)
    before_assignments = client.list_assignments()
    before_endpoints = sorted(
        {str(a.endpoint) for a in before_assignments if getattr(a, "endpoint", None)}
    )
except Exception as exc:
    detail = _extract_error_detail(exc)
    status = get_status_code(exc) if isinstance(exc, ColabRequestError) else None
    lower = detail.lower()
    if status in (401, 403) or any(
        k in lower
        for k in (
            "invalid_grant",
            "unauthorized",
            "invalid credentials",
            "re-authenticate",
            "http 401",
            "http 403",
        )
    ):
        _emit({"status": "fail_fast", "kind": "auth", "detail": detail})
        raise SystemExit(0)
    _emit({"status": "unavailable", "detail": detail, "attempts": []})
    raise SystemExit(0)

# Write before_endpoints snapshot BEFORE first assign() so host can reap orphans even on SIGKILL.
tmp_snap = snapshot_path.parent / (snapshot_path.name + ".tmp")
fd = os.open(str(tmp_snap), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
try:
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        fh.write(
            json.dumps(
                {
                    "before_endpoints": before_endpoints,
                    "balance_cu": balance_cu,
                    "assignments_count": assignments_count,
                }
            )
        )
except BaseException:
    with contextlib.suppress(OSError):
        tmp_snap.unlink()
    raise
os.replace(tmp_snap, snapshot_path)

if reserve_ccu is not None and balance_cu <= float(reserve_ccu) + 1e-12:
    _emit(
        {
            "status": "reserve_exhausted",
            "balance_cu": balance_cu,
            "reserve_ccu": float(reserve_ccu),
            "assignments_count": assignments_count,
            "detail": f"Colab CCU balance {balance_cu:.2f} <= reserve {float(reserve_ccu):.2f}",
        }
    )
    raise SystemExit(0)

before_set = set(before_endpoints) | protected_endpoints
attempts = []
concurrency_412 = False
last_error = ""

for cand in candidates:
    gpu_shape = cand["gpu_shape"]
    session_name = cand["session_name"]
    gpu_arg = cand.get("gpu_arg")
    tpu_arg = cand.get("tpu_arg")
    high_mem = bool(cand.get("high_mem", False))
    try:
        variant, accelerator, shape = resolve_runtime_options(
            gpu_arg, tpu_arg, high_mem=high_mem
        )
    except Exception as exc:
        _emit(
            {
                "status": "fail_fast",
                "kind": "invalid_sku",
                "gpu_shape": gpu_shape,
                "detail": str(exc),
                "attempts": attempts,
            }
        )
        raise SystemExit(0)

    try:
        res = client.assign(
            uuid.uuid4(), variant=variant, accelerator=accelerator, shape=shape
        )
    except TooManyAssignmentsError as exc:
        detail = f"HTTP 412 allocation refused for {gpu_shape}: {_extract_error_detail(exc)}"
        last_error = detail
        attempts.append({"gpu_shape": gpu_shape, "status": "412", "detail": detail})
        if assignments_count >= 1:
            concurrency_412 = True
            break
        continue
    except requests.exceptions.ReadTimeout as exc:
        reaped = _reconcile_leaked(client, before_set)
        detail = f"Allocation request for {gpu_shape} timed out: {exc} (reaped={reaped})"
        last_error = detail
        attempts.append({"gpu_shape": gpu_shape, "status": "timeout", "detail": detail})
        continue
    except ColabRequestError as exc:
        status = get_status_code(exc)
        detail = f"HTTP {status} while allocating {gpu_shape}: {_extract_error_detail(exc)}"
        lower = detail.lower()
        if any(p in lower for p in ABUSE_PATTERNS):
            _emit(
                {
                    "status": "fail_fast",
                    "kind": "abuse",
                    "gpu_shape": gpu_shape,
                    "detail": detail,
                    "attempts": attempts,
                }
            )
            raise SystemExit(0)
        if status in (401, 403):
            _emit(
                {
                    "status": "fail_fast",
                    "kind": "auth",
                    "gpu_shape": gpu_shape,
                    "detail": detail,
                    "attempts": attempts,
                }
            )
            raise SystemExit(0)
        if status == 400:
            _emit(
                {
                    "status": "fail_fast",
                    "kind": "invalid_sku",
                    "gpu_shape": gpu_shape,
                    "detail": detail,
                    "attempts": attempts,
                }
            )
            raise SystemExit(0)
        if status in (429, 502, 503, 504):
            last_error = detail
            attempts.append({"gpu_shape": gpu_shape, "status": str(status), "detail": detail})
            continue
        reaped = _reconcile_leaked(client, before_set)
        last_error = f"{detail} (reaped={reaped})"
        attempts.append(
            {"gpu_shape": gpu_shape, "status": str(status or "err"), "detail": last_error}
        )
        continue
    except Exception as exc:
        reaped = _reconcile_leaked(client, before_set)
        detail = f"Allocation error for {gpu_shape}: {exc} (reaped={reaped})"
        last_error = detail
        attempts.append({"gpu_shape": gpu_shape, "status": "error", "detail": detail})
        continue

    # Success! Persist session state identically to `colab new`.
    if isinstance(res, PostAssignmentResponse):
        token = res.runtime_proxy_info.token
        url = res.runtime_proxy_info.url
        endpoint = res.endpoint
        token_expires_at = res.runtime_proxy_info.expires_at()
    else:
        token = (
            res.runtime_proxy_info.token
            if hasattr(res, "runtime_proxy_info")
            else getattr(res, "runtime_proxy_token", "")
        )
        url = res.runtime_proxy_info.url if hasattr(res, "runtime_proxy_info") else ""
        endpoint = res.endpoint
        token_expires_at = (
            res.runtime_proxy_info.expires_at() if hasattr(res, "runtime_proxy_info") else None
        )

    s = SessionState(
        name=session_name,
        token=token,
        url=url,
        endpoint=endpoint,
        token_expires_at=token_expires_at,
        variant=variant.value,
        accelerator=accelerator.value,
        machine_shape=shape.name,
    )
    state.store.add(s)
    with contextlib.suppress(Exception):
        state.history.log_event(
            session_name,
            "session_created",
            {
                "endpoint": endpoint,
                "variant": variant.value,
                "accelerator": accelerator.value,
                "machine_shape": s.machine_shape,
            },
        )
    _emit(
        {
            "status": "acquired",
            "gpu_shape": gpu_shape,
            "session_name": session_name,
            "endpoint": endpoint,
            "balance_cu": balance_cu,
            "live_rate": live_rate,
            "assignments_count": assignments_count,
            "attempts": attempts,
        }
    )
    raise SystemExit(0)

_emit(
    {
        "status": "unavailable",
        "balance_cu": balance_cu,
        "live_rate": live_rate,
        "assignments_count": assignments_count,
        "concurrency_412": concurrency_412,
        "attempts": attempts,
        "detail": last_error or "No GPU capacity available across requested pool",
    }
)
""".strip()

_COLAB_RECONCILE_ORPHANS_SCRIPT = """
import contextlib, json, logging, sys
from pathlib import Path

auth_mode = sys.argv[1]
before_eps = set(json.loads(sys.argv[2]))
config_path = sys.argv[3] if len(sys.argv) > 3 and sys.argv[3] else None

logging.getLogger().setLevel(logging.ERROR)
try:
    from colab_cli.auth import AuthProvider
    from colab_cli.common import state
    state.auth_provider = AuthProvider(auth_mode)
    if config_path:
        state.config_path = config_path
    client = state.client
    reaped = []
    for item in client.list_assignments():
        ep = getattr(item, "endpoint", None)
        if ep and ep not in before_eps:
            with contextlib.suppress(Exception):
                client.unassign(ep)
                reaped.append(ep)
    print("WEAVE_JSON:" + json.dumps({"reaped": reaped}), flush=True)
except Exception as exc:
    print("WEAVE_JSON:" + json.dumps({"reaped": [], "error": str(exc)}), flush=True)
""".strip()

_COLAB_BATCH_TRANSFER_SCRIPT = """
import contextlib, json, sys, time
from pathlib import Path

mode = sys.argv[1]
auth_mode = sys.argv[2]
session_name = sys.argv[3]
spec_path = Path(sys.argv[4])
config_path = sys.argv[5] if len(sys.argv) > 5 and sys.argv[5] else None

try:
    import requests
    import colab_cli.contents as _cc
    from colab_cli.auth import AuthProvider
    from colab_cli.common import state, setup_logging
    from colab_cli.contents import ContentsClient
    if not hasattr(_cc, "requests") or not hasattr(ContentsClient, mode):
        raise AttributeError(f"Unsupported ContentsClient API for mode={mode!r}")
    state.auth_provider = AuthProvider(auth_mode)
    if config_path:
        state.config_path = config_path
    setup_logging(False)
except (ImportError, AttributeError, TypeError) as exc:
    print(f"WEAVE_COLAB_BATCH_UNSUPPORTED: {exc}", flush=True)
    raise SystemExit(78)

pairs = json.loads(spec_path.read_text(encoding="utf-8"))
orig_requests = _cc.requests
http_session = requests.Session()
try:
    _cc.requests = http_session
    try:
        resolved_name = state.resolve_session(session_name)
        contents = ContentsClient(state.get_session(resolved_name))
    except (KeyboardInterrupt, SystemExit):
        raise
    except BaseException as exc:
        print(
            f"Failed to initialize Colab session {session_name!r}: {exc}",
            file=sys.stderr,
            flush=True,
        )
        raise SystemExit(1)

    transferred = 0
    for idx, (src_path, dst_path) in enumerate(pairs):
        last_exc = None
        for attempt in range(3):
            try:
                if mode == "upload":
                    contents.upload(src_path, dst_path)
                else:
                    contents.download(src_path, dst_path)
                transferred += 1
                last_exc = None
                break
            except (KeyboardInterrupt, SystemExit):
                raise
            except BaseException as exc:
                last_exc = exc
                if attempt < 2:
                    with contextlib.suppress(Exception):
                        http_session.close()
                    http_session = requests.Session()
                    _cc.requests = http_session
                    time.sleep(1.0 * (attempt + 1))
                    with contextlib.suppress(BaseException):
                        contents = ContentsClient(state.get_session(resolved_name))
        if last_exc is not None:
            msg = f"Chunk {idx + 1}/{len(pairs)} ({src_path} -> {dst_path}) {mode} failed: "
            print(f"{msg}{last_exc}", file=sys.stderr, flush=True)
            raise SystemExit(1)
    payload = {"transferred": transferred, "total": len(pairs)}
    if mode == "upload":
        payload["uploaded"] = transferred
    else:
        payload["downloaded"] = transferred
    print("WEAVE_JSON:" + json.dumps(payload), flush=True)
finally:
    _cc.requests = orig_requests
    with contextlib.suppress(Exception):
        http_session.close()
""".strip()

_COLAB_BATCH_UPLOAD_SCRIPT = _COLAB_BATCH_TRANSFER_SCRIPT


@dataclass(frozen=True)
class ColabConfig:
    """Configuration for `ColabConnector` and its Apptainer / `colab_budget.py` assets."""

    sif_path: Path | None = None
    budget_script: Path | None = None
    auth_mode: str = "adc"
    state_dir: Path | None = None
    config_path: Path | None = None
    colab_cmd: str | None = None
    max_ccu: float | None = None
    reserve_ccu: float | None = None
    eval_grace_ccu: float = 1.5
    watchdog_interval_s: float = 180.0
    auto_watchdog: bool = False
    keepalive_interval_s: float = 480.0
    checkpoint_sync_interval_s: float = 600.0
    checkpoint_mirror_keep_last: int = 2
    max_preempt_retries: int = 2
    acquire_retries: int = 0
    acquire_interval_s: float = 15.0
    assign_retries: int = 0
    probe_cache_ttl_s: float = 20.0
    batch_pool_probe: bool = True
    batch_chunk_upload: bool = True
    chunk_threshold_bytes: int = DEFAULT_CHUNK_THRESHOLD_BYTES
    max_chunk_bytes: int = DEFAULT_CHUNK_THRESHOLD_BYTES
    staging_root: Path | None = None
    provision_lock_path: Path | None = None
    command_timeout_s: float = 180.0
    archive_timeout_s: float = 900.0
    provision_timeout_s: float = 300.0
    control_timeout_s: float = 45.0
    poll_interval_s: float = 5.0

    def __post_init__(self) -> None:
        if self.auth_mode not in {"adc", "oauth2"}:
            raise ValueError(f"Unsupported Colab auth_mode {self.auth_mode!r}; use 'adc'/'oauth2'")
        if self.chunk_threshold_bytes < 1:
            raise ValueError("chunk_threshold_bytes must be >= 1")
        if not 1 <= self.max_chunk_bytes <= MAX_COLAB_CHUNK_BYTES:
            raise ValueError(
                f"max_chunk_bytes must be between 1 and {MAX_COLAB_CHUNK_BYTES}, "
                f"got {self.max_chunk_bytes}"
            )
        if not math.isfinite(self.eval_grace_ccu) or self.eval_grace_ccu < 0:
            raise ValueError("eval_grace_ccu must be finite and >= 0")
        if not math.isfinite(self.watchdog_interval_s) or self.watchdog_interval_s <= 0:
            raise ValueError("watchdog_interval_s must be finite and > 0")
        if not math.isfinite(self.keepalive_interval_s) or self.keepalive_interval_s < 0:
            raise ValueError("keepalive_interval_s must be finite and >= 0")
        if (
            not math.isfinite(self.checkpoint_sync_interval_s)
            or self.checkpoint_sync_interval_s <= 0
        ):
            raise ValueError("checkpoint_sync_interval_s must be finite and > 0")
        if self.checkpoint_mirror_keep_last < 1:
            raise ValueError("checkpoint_mirror_keep_last must be >= 1")
        if self.max_preempt_retries < 0:
            raise ValueError("max_preempt_retries must be >= 0")
        if self.acquire_retries < 0:
            raise ValueError("acquire_retries must be >= 0")
        if not math.isfinite(self.acquire_interval_s) or self.acquire_interval_s < 0:
            raise ValueError("acquire_interval_s must be finite and >= 0")
        if self.assign_retries < 0:
            raise ValueError("assign_retries must be >= 0")
        if not math.isfinite(self.probe_cache_ttl_s) or self.probe_cache_ttl_s < 0:
            raise ValueError("probe_cache_ttl_s must be finite and >= 0")
        if not math.isfinite(self.command_timeout_s) or self.command_timeout_s <= 0:
            raise ValueError("command_timeout_s must be finite and > 0")
        if not math.isfinite(self.archive_timeout_s) or self.archive_timeout_s <= 0:
            raise ValueError("archive_timeout_s must be finite and > 0")
        if not math.isfinite(self.provision_timeout_s) or self.provision_timeout_s <= 0:
            raise ValueError("provision_timeout_s must be finite and > 0")
        if not math.isfinite(self.control_timeout_s) or self.control_timeout_s <= 0:
            raise ValueError("control_timeout_s must be finite and > 0")
        if not math.isfinite(self.poll_interval_s) or self.poll_interval_s < 0:
            raise ValueError("poll_interval_s must be finite and >= 0")


def resolve_colab_sif(configured: Path | None = None) -> Path | None:
    """Resolve `Colab` Apptainer SIF via explicit config, `WEAVE_COLAB_SIF`, or disk fallback."""
    if configured is not None:
        return configured.expanduser()
    env_sif = os.environ.get("WEAVE_COLAB_SIF", "").strip()
    if env_sif:
        return Path(env_sif).expanduser()
    if DEFAULT_COLAB_SIF is not None and DEFAULT_COLAB_SIF.is_file():
        return DEFAULT_COLAB_SIF
    return None


def resolve_colab_budget_script(configured: Path | None = None) -> Path | None:
    """Resolve `colab_budget.py` via config, `WEAVE_COLAB_BUDGET_SCRIPT`, or disk fallback."""
    if configured is not None:
        return configured.expanduser()
    env_script = os.environ.get("WEAVE_COLAB_BUDGET_SCRIPT", "").strip()
    if env_script:
        return Path(env_script).expanduser()
    if DEFAULT_COLAB_BUDGET_SCRIPT is not None and DEFAULT_COLAB_BUDGET_SCRIPT.is_file():
        return DEFAULT_COLAB_BUDGET_SCRIPT
    return None


def _parse_gpu_options(gpu: str | None) -> tuple[str, str | None, str | None, bool]:
    """Split optional GPU/TPU string into `(profile_key, gpu_arg, tpu_arg, high_mem)`."""
    if not gpu:
        return "CPU", None, None, False
    raw = gpu.strip().upper()
    high_mem = False
    if raw.endswith("+HM"):
        high_mem = True
        raw = raw[:-3]
    if raw in {"V5E1", "V6E1"}:
        return (f"{raw}+HM" if high_mem else raw), None, raw.lower(), high_mem
    if raw == "CPU":
        return ("CPU+HM" if high_mem else "CPU"), None, None, high_mem
    return (f"{raw}+HM" if high_mem else raw), raw, None, high_mem


def _parse_gpu_spec(gpu: str | None) -> tuple[str, list[str]]:
    """Split optional GPU/TPU string (e.g. `A100+hm`, `v5e1`) into profile key + CLI flags."""
    profile_key, gpu_arg, tpu_arg, high_mem = _parse_gpu_options(gpu)
    flags: list[str] = []
    if tpu_arg is not None:
        flags = ["--tpu", tpu_arg]
    elif gpu_arg is not None:
        flags = ["--gpu", gpu_arg]
    if high_mem:
        flags.append("--high-mem")
    return profile_key, flags


def _matches_any(text: str, patterns: tuple[str, ...]) -> bool:
    lower = text.lower()
    return any(pat in lower for pat in patterns)


def _safe_float(val: Any) -> float | None:
    if val is None:
        return None
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


def _effective_reserve_ccu(*floors: float | None) -> float | None:
    """Return the strictest (maximum) account balance reserve floor across policy and plan."""
    valid = [float(v) for v in floors if v is not None]
    return max(valid) if valid else None


class ColabConnector:
    """Hardened Google Colab `ComputeConnector` with zero-leak teardown and preemption resume."""

    _accepts_protected_endpoints: bool = True
    _accepts_protected_endpoints_fn: bool = True

    def __init__(
        self,
        config: ColabConfig | None = None,
        *,
        process_registry: ProcessRegistry | None = None,
    ) -> None:
        self._config = config or ColabConfig()
        self._sif_path = resolve_colab_sif(self._config.sif_path)
        self._budget_script = resolve_colab_budget_script(self._config.budget_script)
        self._registry = process_registry or ProcessRegistry()
        self._teardown_registry = ProcessRegistry()
        self._stop_event = threading.Event()
        self._lock = threading.RLock()
        self._provision_serial_lock = threading.Lock()
        self._provision_lock_path: Path | None = self._config.provision_lock_path
        self._session_locks: dict[str, threading.RLock] = {}

        self._leases: dict[str, WorkerHandle] = {}
        self._terminated_leases: set[str] = set()
        self._lease_sessions: dict[str, str] = {}
        self._session_pending: dict[str, str] = {}
        self._session_active: dict[str, str] = {}
        self._cleanly_refused_leases: set[str] = set()
        self._probe_cache: tuple[float, dict[str, Any]] | None = None
        self._jobs: dict[str, JobRef] = {}
        self._job_pgids: dict[str, int] = {}
        self._lease_jobs: dict[str, list[str]] = {}
        self._initial_balances: dict[str, float] = {}
        self._lease_started_mono: dict[str, float] = {}
        self._lease_saw_concurrent: set[str] = set()
        self._lease_specs: dict[str, ResourceSpec] = {}
        self._session_last_exec_mono: dict[str, float] = {}
        self._active_detached_jobs: dict[str, set[str]] = {}
        self._active_eval_leases: dict[str, int] = {}
        self._mirror_workers: dict[str, list[CheckpointMirrorWorker]] = {}

        self._watchdog_stops: dict[str, threading.Event] = {}
        self._watchdog_threads: dict[str, threading.Thread] = {}
        self._watchdog_missing_counts: dict[str, int] = {}
        self._keepalive_stops: dict[str, threading.Event] = {}
        self._keepalive_threads: dict[str, threading.Thread] = {}
        self._budget_tripped_reason: str | None = None
        self._on_budget_trip: Callable[[str], None] | None = None
        self._prior_spend_fn: Callable[[str], float] | None = None

    def configure_callbacks(
        self,
        *,
        on_budget_trip: Callable[[str], None] | None = None,
        prior_spend_fn: Callable[[str], float] | None = None,
    ) -> None:
        """Register daemon callbacks for budget trips and cross-lease prior lab spend."""
        with self._lock:
            if on_budget_trip is not None:
                self._on_budget_trip = on_budget_trip
            if prior_spend_fn is not None:
                self._prior_spend_fn = prior_spend_fn

    def configure_acquisition(
        self,
        *,
        acquire_retries: int | None = None,
        acquire_interval_s: float | None = None,
    ) -> None:
        """Override GPU acquisition retry count and polling interval on this connector."""
        with self._lock:
            new_retries = (
                self._config.acquire_retries
                if acquire_retries is None
                else int(acquire_retries)
            )
            new_interval = (
                self._config.acquire_interval_s
                if acquire_interval_s is None
                else float(acquire_interval_s)
            )
            self._config = replace(
                self._config,
                acquire_retries=new_retries,
                acquire_interval_s=new_interval,
            )

    def configure_provision_lock(self, lock_path: Path) -> None:
        """Configure cross-process `flock` path next to `global_leases.db` unless pinned."""
        resolved = lock_path.expanduser().resolve()
        with self._lock:
            if self._config.provision_lock_path is None:
                self._provision_lock_path = resolved

    def _effective_provision_lock_path(self) -> Path:
        with self._lock:
            explicit = self._provision_lock_path
        if explicit is not None:
            return explicit.expanduser().resolve()
        return (default_weave_home() / "colab_provision.lock").resolve()

    def update_budget_ceiling(self, max_budget: float) -> None:
        """Update live CCU budget ceiling (`config.max_ccu`) without restarting watchdogs."""
        if (
            isinstance(max_budget, bool)
            or not isinstance(max_budget, (int, float))
            or not math.isfinite(float(max_budget))
            or float(max_budget) < 0.0
        ):
            raise ValueError(f"max_budget must be finite and >= 0, got {max_budget!r}")
        val = float(max_budget)
        with self._lock:
            self._config = replace(self._config, max_ccu=val)

    @classmethod
    def from_policy(
        cls,
        policy: CampaignPolicy,
        *,
        acquire_retries: int | None = None,
        acquire_interval_s: float | None = None,
    ) -> ColabConnector:
        """Construct a `ColabConnector` configured with policy budgets, mirroring, and watchdog."""
        max_ccu = float(policy.max_compute_budget)
        reserve_ccu = float(policy.reserve_budget) if policy.reserve_budget > 0.0 else None
        eff_retries = acquire_retries
        if eff_retries is None:
            raw_r = os.environ.get("WEAVE_COLAB_ACQUIRE_RETRIES", "").strip()
            if raw_r:
                with contextlib.suppress(ValueError):
                    eff_retries = max(0, int(raw_r))
            if eff_retries is None:
                eff_retries = 0
        eff_interval = acquire_interval_s
        if eff_interval is None:
            raw_i = os.environ.get("WEAVE_COLAB_ACQUIRE_INTERVAL_S", "").strip()
            if raw_i:
                with contextlib.suppress(ValueError):
                    parsed_i = float(raw_i)
                    if math.isfinite(parsed_i) and parsed_i >= 0.0:
                        eff_interval = parsed_i
            if eff_interval is None:
                eff_interval = 15.0
        cfg = ColabConfig(
            max_ccu=max_ccu,
            reserve_ccu=reserve_ccu,
            checkpoint_sync_interval_s=float(policy.checkpoint_sync_interval_s),
            checkpoint_mirror_keep_last=int(policy.checkpoint_mirror_keep_last),
            max_preempt_retries=int(policy.max_preempt_retries),
            acquire_retries=int(eff_retries),
            acquire_interval_s=float(eff_interval),
            auto_watchdog=True,
        )
        return cls(config=cfg)

    @property
    def name(self) -> str:
        return "colab"

    @property
    def config(self) -> ColabConfig:
        return self._config

    @property
    def recommended_poll_interval_s(self) -> float:
        return float(self._config.poll_interval_s)

    def _session_lock(self, session_name: str) -> threading.RLock:
        with self._lock:
            lock = self._session_locks.get(session_name)
            if lock is None:
                lock = threading.RLock()
                self._session_locks[session_name] = lock
            return lock

    @property
    def sif_path(self) -> Path | None:
        return self._sif_path

    @property
    def budget_script(self) -> Path | None:
        return self._budget_script

    @property
    def process_registry(self) -> ProcessRegistry:
        return self._registry

    @property
    def teardown_registry(self) -> ProcessRegistry:
        return self._teardown_registry

    @property
    def is_stop_requested(self) -> bool:
        return self._stop_event.is_set() or self._registry.is_stop_requested

    @property
    def budget_tripped_reason(self) -> str | None:
        return self._budget_tripped_reason

    def _stop_reason_message(self, default: str = "Colab connector stop requested") -> str:
        reason = self._budget_tripped_reason
        if reason:
            return f"Colab connector stopped ({reason})"
        return default

    def _staging_root(self) -> Path:
        if self._config.staging_root is not None:
            root = self._config.staging_root.expanduser().resolve()
        else:
            root = (default_weave_home() / "colab_staging").resolve()
        root.mkdir(parents=True, exist_ok=True)
        with contextlib.suppress(OSError):
            os.chmod(root, 0o700)
        return root

    @staticmethod
    def _write_private_text(path: Path, text: str) -> None:
        fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(text)
        except BaseException:
            path.unlink(missing_ok=True)
            raise

    def _sanitized_env(self) -> dict[str, str]:
        env = os.environ.copy()
        for key in AGY_STRIPPED_ENV_VARS:
            env.pop(key, None)
        # Prevent nested colab-cli retries (default 3 = 193s/shape); Weave owns pool retry loops.
        env["COLAB_CLI_ASSIGN_RETRIES"] = str(max(0, int(self._config.assign_retries)))
        return env

    def _invalidate_probe_cache(self) -> None:
        with self._lock:
            self._probe_cache = None

    def _known_active_endpoints(self) -> set[str]:
        """Collect all active Colab VM endpoints currently owned by this connector."""
        with self._lock:
            endpoints: set[str] = set()
            for handle in self._leases.values():
                ep = handle.metadata.get("endpoint")
                if isinstance(ep, str) and ep.strip():
                    endpoints.add(ep.strip())
            return endpoints

    @contextlib.contextmanager
    def _acquire_provision_serial_lock(self, cancel_msg: str) -> Any:
        """Serialize Colab VM allocations across threads and processes while cancellable."""
        while True:
            if self.is_stop_requested:
                raise ConnectorCancelledError(self._stop_reason_message(cancel_msg))
            if self._provision_serial_lock.acquire(timeout=0.05):
                break
        lock_fd: int | None = None
        try:
            if self.is_stop_requested:
                raise ConnectorCancelledError(self._stop_reason_message(cancel_msg))
            lock_path = self._effective_provision_lock_path()
            lock_path.parent.mkdir(parents=True, exist_ok=True)
            if os.path.islink(lock_path):
                raise SymlinkViolationError(
                    f"Symlink disallowed at Colab provision lock path: {lock_path}"
                )
            lock_fd = os.open(
                str(lock_path),
                os.O_CREAT | os.O_RDWR | getattr(os, "O_NOFOLLOW", 0),
                0o600,
            )
            while True:
                if self.is_stop_requested:
                    raise ConnectorCancelledError(self._stop_reason_message(cancel_msg))
                try:
                    fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    time.sleep(0.05)
            if self.is_stop_requested:
                raise ConnectorCancelledError(self._stop_reason_message(cancel_msg))
            yield
        finally:
            if lock_fd is not None:
                with contextlib.suppress(OSError):
                    fcntl.flock(lock_fd, fcntl.LOCK_UN)
                with contextlib.suppress(OSError):
                    os.close(lock_fd)
            self._provision_serial_lock.release()

    def estimate_max_pool_burn_rate(self, target_gpus: Sequence[str | None]) -> float:
        """Return the highest default hourly CCU burn rate across `target_gpus`."""
        max_rate = 0.0
        for gpu in target_gpus:
            profile_key, _, _, _ = _parse_gpu_options(gpu)
            rate = _DEFAULT_PROFILE_RATES.get(profile_key, 1.13)
            if rate > max_rate:
                max_rate = rate
        return max_rate

    @staticmethod
    def _validate_apptainer_bind_dir(path: Path) -> Path:
        resolved = path.expanduser().resolve()
        bind_dir = resolved.parent if resolved.is_file() else resolved
        raw = str(bind_dir)
        if any(ch in raw for ch in (":", ",", "\x00", "\n", "\r")):
            raise ConnectorError(
                f"Apptainer bind path contains unsupported character: {raw!r}",
                retryable=False,
            )
        return bind_dir

    def _apptainer_prefix(self, extra_binds: Sequence[Path] = ()) -> list[str]:
        assert self._sif_path is not None
        cmd = ["apptainer", "exec"]
        candidates: list[Path] = []
        if self._config.auth_mode == "oauth2":
            runtime_dir = Path(f"/run/user/{os.getuid()}")
            if runtime_dir.exists():
                candidates.append(runtime_dir)
        if self._config.config_path is not None:
            cfg_parent = self._config.config_path.expanduser().resolve().parent
            if cfg_parent.exists():
                candidates.append(cfg_parent)
        if self._config.state_dir is not None:
            st_dir = self._config.state_dir.expanduser().resolve()
            if st_dir.exists():
                candidates.append(st_dir)
        for path in extra_binds:
            bind_dir = self._validate_apptainer_bind_dir(path)
            if bind_dir.exists():
                candidates.append(bind_dir)

        seen_binds: list[Path] = []
        for cand in candidates:
            cand_dir = self._validate_apptainer_bind_dir(cand)
            if cand_dir == Path("/"):
                continue
            if any(
                cand_dir == existing or existing in cand_dir.parents
                for existing in seen_binds
            ):
                continue
            seen_binds = [
                existing for existing in seen_binds if cand_dir not in existing.parents
            ]
            seen_binds.append(cand_dir)

        for bind_dir in seen_binds:
            bind_str = str(bind_dir)
            cmd.extend(["-B", f"{bind_str}:{bind_str}"])
        cmd.append(str(self._sif_path))
        return cmd

    def _build_colab_argv(
        self,
        sub_args: Sequence[str],
        *,
        extra_binds: Sequence[Path] = (),
    ) -> list[str]:
        global_flags: list[str] = ["--auth", self._config.auth_mode]
        if self._config.config_path is not None:
            global_flags.extend(["--config", str(self._config.config_path)])

        if self._config.colab_cmd:
            return [*shlex.split(self._config.colab_cmd), *global_flags, *sub_args]
        if self._sif_path is not None:
            return [
                *self._apptainer_prefix(extra_binds=extra_binds),
                "colab",
                *global_flags,
                *sub_args,
            ]
        if shutil.which("colab"):
            return ["colab", *global_flags, *sub_args]
        raise CapacityUnavailableError(
            "No Colab Apptainer SIF (WEAVE_COLAB_SIF) or `colab` CLI binary available",
            retryable=False,
        )

    def _build_budget_argv(self, sub_args: Sequence[str]) -> list[str]:
        if self._budget_script is None:
            raise ConnectorError(
                "No colab_budget.py script configured or discovered",
                retryable=False,
            )
        global_flags: list[str] = ["--auth", self._config.auth_mode]
        if self._config.state_dir is not None:
            global_flags.extend(["--state-dir", str(self._config.state_dir)])
        if self._config.config_path is not None:
            global_flags.extend(["--colab-config", str(self._config.config_path)])
        if self._config.colab_cmd is not None:
            global_flags.extend(["--colab-cmd", self._config.colab_cmd])

        if self._sif_path is not None:
            return [
                *self._apptainer_prefix(extra_binds=(self._budget_script.parent,)),
                "python3",
                str(self._budget_script),
                *global_flags,
                *sub_args,
            ]
        return [sys.executable, str(self._budget_script), *global_flags, *sub_args]

    def _run_cli(
        self,
        argv: Sequence[str],
        *,
        allow_during_stop: bool = False,
        timeout_s: float | None = None,
    ) -> tuple[int, str, str]:
        if not allow_during_stop and self.is_stop_requested:
            raise ConnectorCancelledError(self._stop_reason_message())
        registry = self._teardown_registry if allow_during_stop else self._registry
        try:
            proc = registry.spawn(
                argv,
                env=self._sanitized_env(),
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
        except OSError as exc:
            raise ConnectorError(f"Failed to execute Colab CLI {list(argv)!r}: {exc}") from exc

        eff_timeout = timeout_s if timeout_s is not None else self._config.command_timeout_s
        try:
            raw_out, raw_err = proc.communicate(timeout=eff_timeout)
        except subprocess.TimeoutExpired as exc:
            registry.kill_proc(proc, grace_s=1.0)
            if not allow_during_stop and self.is_stop_requested:
                raise ConnectorCancelledError(
                    self._stop_reason_message("Colab CLI aborted due to stop request")
                ) from exc
            raise ConnectorError(f"Colab CLI timed out after {eff_timeout}s: {list(argv)}") from exc
        except BaseException:
            registry.kill_proc(proc, grace_s=1.0)
            raise
        finally:
            registry.unregister(proc)

        if not allow_during_stop and self.is_stop_requested:
            raise ConnectorCancelledError(
                self._stop_reason_message("Colab CLI aborted due to stop request")
            )

        rc = proc.returncode if proc.returncode is not None else -1
        out_str = raw_out.decode("utf-8", errors="replace")
        err_str = raw_err.decode("utf-8", errors="replace")
        return int(rc), out_str, err_str

    def _run_colab_exec_script(
        self,
        session_name: str,
        python_code: str,
        *,
        allow_during_stop: bool = False,
        timeout_s: float | None = None,
    ) -> tuple[int, str, str]:
        tmp_dir = self._staging_root() / "exec_scripts"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        with contextlib.suppress(OSError):
            os.chmod(tmp_dir, 0o700)
        script_path = tmp_dir / f"weave_exec_{uuid.uuid4().hex[:12]}.py"
        self._write_private_text(script_path, python_code)
        eff_timeout = timeout_s if timeout_s is not None else self._config.control_timeout_s
        try:
            argv = self._build_colab_argv(
                ["exec", "-s", session_name, "--timeout", "0", "-f", str(script_path)],
                extra_binds=(tmp_dir,),
            )
            with self._session_lock(session_name):
                try:
                    rc, out, err = self._run_cli(
                        argv,
                        allow_during_stop=allow_during_stop,
                        timeout_s=eff_timeout,
                    )
                    if rc == 0:
                        with self._lock:
                            self._session_last_exec_mono[session_name] = time.monotonic()
                    return rc, out, err
                except ConnectorError as exc:
                    if "timed out" in str(exc).lower():
                        return 124, "", str(exc)
                    raise
        finally:
            script_path.unlink(missing_ok=True)

    def _exec_marked_json(
        self,
        session_name: str,
        python_code: str,
        *,
        retry_ws_drop: bool = True,
        allow_during_stop: bool = False,
        timeout_s: float | None = None,
        max_retries: int = 2,
    ) -> dict[str, Any]:
        attempts = (max_retries + 1) if retry_ws_drop else 1
        rc = -1
        out = ""
        err = ""
        for attempt in range(attempts):
            rc, out, err = self._run_colab_exec_script(
                session_name,
                python_code,
                allow_during_stop=allow_during_stop,
                timeout_s=timeout_s,
            )
            if rc == 0:
                return parse_marked_json(out)
            if (
                attempt + 1 < attempts
                and retry_ws_drop
                and _matches_any(f"{out}\n{err}", _WS_DROP_PATTERNS)
            ):
                if not allow_during_stop and self.is_stop_requested:
                    raise ConnectorCancelledError(self._stop_reason_message())
                time.sleep(min(1.0, 0.25 * (attempt + 1)))
                continue
            break

        detail = (err or out).strip()
        if "symlink" in detail.lower():
            raise SymlinkViolationError(detail)
        if "missing remote path" in detail.lower():
            raise FileNotFoundError(detail)
        if _is_preemption_detail(detail):
            raise WorkerPreemptedError(f"Colab session {session_name!r} lost: {detail}")
        raise ConnectorError(f"colab exec failed (rc={rc}) for {session_name!r}: {detail}")

    def request_stop(self, *, grace_s: float = 3.0) -> int:
        """Abort all tracked Colab subprocess groups and stop background watchdogs/mirrors."""
        self._stop_event.set()
        cur = threading.current_thread()
        with self._lock:
            wd_stops = list(self._watchdog_stops.values())
            wd_threads = list(self._watchdog_threads.values())
            ka_stops = list(self._keepalive_stops.values())
            ka_threads = list(self._keepalive_threads.values())
            mirror_lists = list(self._mirror_workers.values())
        for ev in wd_stops:
            ev.set()
        for ev in ka_stops:
            ev.set()
        for workers in mirror_lists:
            for worker in workers:
                worker.stop(timeout_s=1.0)
        killed = self._registry.request_stop(grace_s=grace_s)
        for th in (*wd_threads, *ka_threads):
            if th is not cur and th.is_alive():
                th.join(timeout=1.0)
        return killed

    def reset_stop(self) -> None:
        """Clear stop flags so the connector may issue new subprocesses again."""
        self._stop_event.clear()
        self._registry.reset_stop()
        self._budget_tripped_reason = None

    def _has_cli_runtime(self) -> bool:
        return bool(self._config.colab_cmd or self._sif_path is not None or shutil.which("colab"))

    def _run_budget_json(
        self, sub_args: Sequence[str], *, allow_during_stop: bool = False
    ) -> dict[str, Any]:
        argv = self._build_budget_argv(sub_args)
        rc, out, err = self._run_cli(argv, allow_during_stop=allow_during_stop)
        if rc != 0:
            detail = (err or out).strip()
            raise ConnectorError(f"colab_budget.py {list(sub_args)!r} failed (rc={rc}): {detail}")
        return parse_marked_json(out, marker="__UNUSED_MARKER__")

    def _validate_requested_gpu(self, gpu: str | None) -> str | None:
        norm = normalize_gpu_shape(gpu)
        if norm is not None and norm not in COLAB_GPU_CATALOG:
            valid_skus = ", ".join(COLAB_GPU_CATALOG)
            raise InvalidSkuError(
                f"Unknown Colab GPU/TPU SKU {gpu!r}; valid SKUs: {valid_skus}"
            )
        return norm

    @staticmethod
    def _classify_fail_fast_error(
        message: str, *, detail: str | None = None, cause: BaseException | None = None
    ) -> ConnectorError:
        if isinstance(cause, (ConnectorAuthError, InvalidSkuError)):
            return cause
        sample = f"{message} {detail or ''}".lower()
        if any(pat in sample for pat in _AUTH_FAIL_FAST_PATTERNS):
            return ConnectorAuthError(message)
        if any(pat in sample for pat in _INVALID_SKU_FAIL_FAST_PATTERNS):
            return InvalidSkuError(message)
        return ConnectorError(message, retryable=False)

    @staticmethod
    def _classify_provision_error(message: str, detail: str) -> ConnectorError:
        lower = detail.lower()
        if any(pat in lower for pat in _AUTH_FAIL_FAST_PATTERNS):
            return ConnectorAuthError(message)
        if any(pat in lower for pat in _INVALID_SKU_FAIL_FAST_PATTERNS):
            return InvalidSkuError(message)
        if any(pat in lower for pat in _ABUSE_CIRCUIT_BREAKER_PATTERNS):
            return ConnectorError(
                f"Colab anti-abuse circuit breaker tripped (non-retryable): {message}",
                retryable=False,
            )
        return CapacityUnavailableError(message)

    def _fetch_budget_status_cached(self) -> dict[str, Any]:
        ttl = float(self._config.probe_cache_ttl_s)
        now = time.monotonic()
        if ttl > 0.0:
            with self._lock:
                if self._probe_cache is not None and (now - self._probe_cache[0]) <= ttl:
                    return self._probe_cache[1]
        payload = self._run_budget_json(["status", "--json"])
        if ttl > 0.0:
            live = payload.get("live", {})
            plan = payload.get("plan", {})
            bal = _safe_float(live.get("balance_cu") if isinstance(live, dict) else None)
            res_floor = _effective_reserve_ccu(
                self._config.reserve_ccu,
                _safe_float(plan.get("reserve_ccu") if isinstance(plan, dict) else None),
            )
            # Never cache a reserve-exhausted snapshot so CCU top-ups take effect immediately.
            if bal is None or res_floor is None or bal > res_floor + 1e-12:
                with self._lock:
                    self._probe_cache = (time.monotonic(), payload)
            else:
                self._invalidate_probe_cache()
        return payload

    def _quote_from_budget_payload(
        self, spec: ResourceSpec, profile_key: str, payload: dict[str, Any]
    ) -> CapacityQuote:
        default_rate = _DEFAULT_PROFILE_RATES.get(profile_key, 1.13)
        live = payload.get("live", {})
        balance = _safe_float(live.get("balance_cu") if isinstance(live, dict) else None)
        rate = default_rate
        est_table = payload.get("estimated_hours_by_profile")
        if isinstance(est_table, list):
            for row in est_table:
                if (
                    isinstance(row, dict)
                    and str(row.get("profile", "")).upper() == profile_key
                    and _safe_float(row.get("rate_cu_hr")) is not None
                ):
                    rate = float(row["rate_cu_hr"])
                    break
        plan = payload.get("plan", {})
        sessions = payload.get("sessions", {})
        return CapacityQuote(
            backend="colab",
            available=True,
            gpu_shape=spec.gpu,
            estimated_burn_rate_per_hr=rate,
            available_budget=balance,
            budget_unit="ccu",
            metadata={
                "profile": profile_key,
                "reserve_ccu": plan.get("reserve_ccu") if isinstance(plan, dict) else None,
                "active_assignments": (
                    live.get("active_assignments") if isinstance(live, dict) else None
                ),
                "orphan_count": (
                    sessions.get("orphan_count") if isinstance(sessions, dict) else None
                ),
            },
        )

    def probe(self, spec: ResourceSpec) -> CapacityQuote:
        """Probe Colab CCU balance and burn rate without allocating a VM."""
        if spec.backend not in {"colab", ""}:
            return CapacityQuote(
                backend="colab",
                available=False,
                gpu_shape=spec.gpu,
                reason=f"ColabConnector handles backend 'colab', got {spec.backend!r}",
                metadata={"retryable": False},
            )
        self._validate_requested_gpu(spec.gpu)
        if not self._has_cli_runtime():
            return CapacityQuote(
                backend="colab",
                available=False,
                gpu_shape=spec.gpu,
                reason="Colab Apptainer SIF / CLI binary is unavailable",
                metadata={"retryable": False},
            )

        profile_key, _ = _parse_gpu_spec(spec.gpu)
        default_rate = _DEFAULT_PROFILE_RATES.get(profile_key, 1.13)

        if self._budget_script is not None:
            try:
                payload = self._fetch_budget_status_cached()
            except ConnectorCancelledError:
                raise
            except FileNotFoundError as exc:
                raise ConnectorError(
                    f"Colab budget script unavailable: {exc}", retryable=False
                ) from exc
            except ConnectorError as exc:
                msg_lower = str(exc).lower()
                if (
                    is_fail_fast_connector_error(exc)
                    or "no such file" in msg_lower
                    or "can't open file" in msg_lower
                ):
                    raise self._classify_fail_fast_error(str(exc), cause=exc) from exc
                return CapacityQuote(
                    backend="colab",
                    available=False,
                    gpu_shape=spec.gpu,
                    reason=str(exc),
                    metadata={"retryable": True},
                )
            return self._quote_from_budget_payload(spec, profile_key, payload)

        rc, out, err = self._run_cli(self._build_colab_argv(["usage"]))
        if rc != 0:
            detail = (err or out).strip()
            if is_fail_fast_connector_error(ConnectorError(detail), reason=detail):
                raise self._classify_fail_fast_error(detail)
            return CapacityQuote(
                backend="colab",
                available=False,
                gpu_shape=spec.gpu,
                reason=detail,
                metadata={"retryable": True},
            )
        m_bal = _USAGE_BALANCE_RE.search(out)
        m_rate = _USAGE_RATE_RE.search(out)
        balance_val = float(m_bal.group(1).replace(",", "")) if m_bal else None
        live_rate = float(m_rate.group(1).replace(",", "")) if m_rate else None
        probe_meta: dict[str, Any] = {"profile": profile_key}
        if live_rate is not None:
            probe_meta["live_rate"] = live_rate
        return CapacityQuote(
            backend="colab",
            available=True,
            gpu_shape=spec.gpu,
            estimated_burn_rate_per_hr=default_rate,
            available_budget=balance_val,
            budget_unit="ccu",
            metadata=probe_meta,
        )

    def _discover_session_endpoint(
        self,
        session_name: str,
        cli_out: str,
        *,
        extra: Mapping[str, Any] | None = None,
    ) -> str | None:
        """Best-effort extract Colab VM endpoint from CLI output or local session store."""
        if extra is not None:
            raw_ep = extra.get("endpoint")
            if isinstance(raw_ep, str) and raw_ep.strip():
                return raw_ep.strip()
        for line in reversed(cli_out.splitlines()):
            stripped = line.strip()
            if stripped.startswith("{"):
                with contextlib.suppress(Exception):
                    parsed = json.loads(stripped)
                    if isinstance(parsed, dict):
                        ep_val = parsed.get("endpoint")
                        if isinstance(ep_val, str) and ep_val.strip():
                            return ep_val.strip()
        m_ep = _ENDPOINT_OUT_RE.search(cli_out)
        if m_ep:
            cand = m_ep.group(1).strip()
            if cand and cand.lower() not in {"none", "null"}:
                return cand

        store_candidates: list[Path] = []
        if self._config.config_path is not None:
            store_candidates.append(self._config.config_path.expanduser().parent / "sessions.json")
        if self._config.state_dir is not None:
            store_candidates.append(self._config.state_dir.expanduser() / "sessions.json")
        store_candidates.append(Path.home() / ".config" / "colab-cli" / "sessions.json")
        for store_path in store_candidates:
            with contextlib.suppress(Exception):
                if os.path.islink(store_path) or not store_path.is_file():
                    continue
                data = json.loads(store_path.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    entry = data.get(session_name)
                    if isinstance(entry, dict) and isinstance(entry.get("endpoint"), str):
                        ep = entry["endpoint"].strip()
                        if ep:
                            return ep
                    sessions = data.get("sessions")
                    if isinstance(sessions, dict):
                        s_entry = sessions.get(session_name)
                        if isinstance(s_entry, dict) and isinstance(s_entry.get("endpoint"), str):
                            ep = s_entry["endpoint"].strip()
                            if ep:
                                return ep
                    elif isinstance(sessions, list):
                        for item in sessions:
                            if (
                                isinstance(item, dict)
                                and item.get("name") == session_name
                                and isinstance(item.get("endpoint"), str)
                                and item["endpoint"].strip()
                            ):
                                return item["endpoint"].strip()
                elif isinstance(data, list):
                    for item in data:
                        if (
                            isinstance(item, dict)
                            and item.get("name") == session_name
                            and isinstance(item.get("endpoint"), str)
                            and item["endpoint"].strip()
                        ):
                            return item["endpoint"].strip()
        return None

    def provision(
        self,
        spec: ResourceSpec,
        *,
        lease_id: str,
        hard_ttl_s: int = 43200,
        idle_reap_s: int = 900,
    ) -> WorkerHandle:
        """Provision a persistent Colab session (`colab new`) with write-ahead pending guard."""
        if self.is_stop_requested:
            raise ConnectorCancelledError(
                self._stop_reason_message("Colab connector stop requested before provision")
            )
        if spec.backend not in {"colab", ""}:
            raise CapacityUnavailableError(
                f"ColabConnector handles backend 'colab', got {spec.backend!r}",
                retryable=False,
            )
        self._validate_requested_gpu(spec.gpu)
        if not self._has_cli_runtime():
            raise CapacityUnavailableError(
                "Colab Apptainer SIF / CLI binary is unavailable for provisioning",
                retryable=False,
            )

        profile_key, hw_flags = _parse_gpu_spec(spec.gpu)
        session_name = sanitize_session_name(lease_id)

        initial_balance: float | None = None
        pre_existing_sessions = 0
        burn_rate = _DEFAULT_PROFILE_RATES.get(profile_key, 1.13)

        should_probe = (
            self._budget_script is not None
            or self._config.auto_watchdog
            or self._config.reserve_ccu is not None
            or self._config.max_ccu is not None
        )
        if should_probe:
            quote = self.probe(spec)
            if not quote.available:
                reason = quote.reason or "Colab capacity unavailable"
                if quote.metadata.get("retryable") is False or is_fail_fast_connector_error(
                    CapacityUnavailableError(reason), reason=reason
                ):
                    raise self._classify_fail_fast_error(reason)
                raise CapacityUnavailableError(reason)
            burn_rate = quote.estimated_burn_rate_per_hr
            initial_balance = quote.available_budget
            raw_pre_active = quote.metadata.get("active_assignments")
            try:
                if raw_pre_active is not None:
                    pre_existing_sessions = max(0, int(raw_pre_active))
            except (TypeError, ValueError):
                pre_existing_sessions = 0
            reserve = _effective_reserve_ccu(
                self._config.reserve_ccu,
                _safe_float(quote.metadata.get("reserve_ccu")),
            )
            if (
                reserve is not None
                and initial_balance is not None
                and initial_balance <= reserve + 1e-12
            ):
                raise CapacityUnavailableError(
                    f"Colab CCU balance {initial_balance:.2f} <= reserve {reserve:.2f}"
                )

        with self._lock:
            self._terminated_leases.discard(lease_id)
            self._lease_sessions[lease_id] = session_name
            self._session_pending[lease_id] = session_name
            self._lease_specs[lease_id] = spec
            self._cleanly_refused_leases.discard(lease_id)
            if initial_balance is not None:
                self._initial_balances[lease_id] = initial_balance
            if pre_existing_sessions >= 1 or len(self._leases) >= 1:
                self._lease_saw_concurrent.add(lease_id)
                self._lease_saw_concurrent.update(self._leases.keys())

        cleanly_refused = False
        stopped_in_lock = False
        try:
            new_argv = self._build_colab_argv(["new", "-s", session_name, *hw_flags])
            provision_timeout = max(
                float(self._config.provision_timeout_s),
                float(self._config.command_timeout_s),
            )
            max_attempts = max(1, int(self._config.acquire_retries) + 1)
            for attempt in range(max_attempts):
                if self.is_stop_requested:
                    raise ConnectorCancelledError(
                        self._stop_reason_message(
                            "Colab connector stop requested during provision"
                        )
                    )
                retry_after_sleep = False
                retry_cause: BaseException | None = None
                with self._acquire_provision_serial_lock(
                    "Colab connector stop requested during provision"
                ):
                    try:
                        rc, out, err = self._run_cli(new_argv, timeout_s=provision_timeout)
                    except ConnectorCancelledError:
                        self._best_effort_stop_session(session_name, stop_budget=True)
                        stopped_in_lock = True
                        raise
                    except (TimeoutError, ConnectorError) as exc:
                        is_transient_exc = isinstance(exc, TimeoutError) or _matches_any(
                            str(exc), _TRANSIENT_PROVISION_PATTERNS
                        )
                        if attempt + 1 < max_attempts and is_transient_exc:
                            self._best_effort_stop_session(session_name, stop_budget=False)
                            retry_after_sleep = True
                            retry_cause = exc
                        else:
                            self._best_effort_stop_session(session_name, stop_budget=True)
                            stopped_in_lock = True
                            raise
                    else:
                        if rc == 0:
                            self._invalidate_probe_cache()
                            start_rec: dict[str, Any] | None = None
                            if self._budget_script is not None:
                                log_start_args = [
                                    "log-start",
                                    "--session",
                                    session_name,
                                    *hw_flags,
                                    "--json",
                                ]
                                with contextlib.suppress(Exception):
                                    start_rec = self._run_budget_json(log_start_args)
                                    if _safe_float(start_rec.get("balance_cu")) is not None:
                                        initial_balance = float(start_rec["balance_cu"])
                                        with self._lock:
                                            self._initial_balances[lease_id] = initial_balance

                            endpoint = self._discover_session_endpoint(
                                session_name, out, extra=start_rec
                            )
                            handle_meta: dict[str, Any] = {
                                "session_name": session_name,
                                "profile": profile_key,
                                "hard_ttl_s": hard_ttl_s,
                                "idle_reap_s": idle_reap_s,
                                "initial_balance_cu": initial_balance,
                            }
                            if endpoint is not None:
                                handle_meta["endpoint"] = endpoint

                            with self._lock:
                                self._session_pending.pop(lease_id, None)
                                self._session_active[lease_id] = session_name
                                now_mono = time.monotonic()
                                self._lease_started_mono[lease_id] = now_mono
                                self._session_last_exec_mono[session_name] = now_mono
                                handle = WorkerHandle(
                                    lease_id=lease_id,
                                    backend="colab",
                                    worker_ref=session_name,
                                    gpu_shape=spec.gpu,
                                    work_dir="/content/weave",
                                    burn_rate_per_hr=burn_rate,
                                    metadata=handle_meta,
                                )
                                self._leases[lease_id] = handle
                                self._lease_jobs.setdefault(lease_id, [])
                                if len(self._leases) > 1 or pre_existing_sessions >= 1:
                                    self._lease_saw_concurrent.update(self._leases.keys())
                            return handle
                        detail = (err or out).strip()
                        is_transient = _matches_any(detail, _TRANSIENT_PROVISION_PATTERNS)
                        if attempt + 1 < max_attempts and is_transient:
                            self._best_effort_stop_session(session_name, stop_budget=False)
                            retry_after_sleep = True
                        else:
                            if rc > 0 and _matches_any(detail, _DEFINITE_NO_VM_PATTERNS):
                                cleanly_refused = True
                            else:
                                self._best_effort_stop_session(session_name, stop_budget=True)
                                stopped_in_lock = True
                            err_exc = self._classify_provision_error(
                                f"colab new -s {session_name} failed (rc={rc}): {detail}",
                                detail,
                            )
                            if pre_existing_sessions >= 1 and _matches_any(
                                detail,
                                (
                                    "http 412",
                                    "412 precondition",
                                    "allocation refused",
                                    "too many active sessions",
                                ),
                            ):
                                err_exc.concurrency_412 = True  # type: ignore[attr-defined]
                            raise err_exc
                if retry_after_sleep:
                    if self._config.acquire_interval_s > 0.0 and self._stop_event.wait(
                        timeout=self._config.acquire_interval_s
                    ):
                        cancel_err = ConnectorCancelledError(
                            self._stop_reason_message(
                                "Colab connector stop requested while polling GPU capacity"
                            )
                        )
                        if retry_cause is not None:
                            raise cancel_err from retry_cause
                        raise cancel_err
                    continue
        except BaseException:
            if cleanly_refused:
                with self._lock:
                    self._session_pending.pop(lease_id, None)
                    self._cleanly_refused_leases.add(lease_id)
                    if len(self._cleanly_refused_leases) > 512:
                        self._cleanly_refused_leases.clear()
                        self._cleanly_refused_leases.add(lease_id)
            else:
                # Best-effort teardown even if killed mid-provision before _session_active is set.
                if not stopped_in_lock:
                    self._best_effort_stop_session(session_name, stop_budget=True)
                with self._lock:
                    self._session_pending.pop(lease_id, None)
            raise

        raise CapacityUnavailableError(
            f"colab new -s {session_name} exhausted acquisition attempts"
        )

    def _resolve_session_name(self, handle: WorkerHandle) -> str:
        with self._lock:
            for mapping in (self._lease_sessions, self._session_pending, self._session_active):
                if handle.lease_id in mapping:
                    return mapping[handle.lease_id]
        meta_sess = handle.metadata.get("session_name")
        if isinstance(meta_sess, str) and meta_sess.strip():
            return meta_sess.strip()
        if handle.worker_ref and not handle.worker_ref.startswith("colab:"):
            return handle.worker_ref
        return sanitize_session_name(handle.lease_id)

    def _require_session(self, handle: WorkerHandle) -> str:
        if self.is_stop_requested:
            raise ConnectorCancelledError("Colab connector stop requested")
        with self._lock:
            if handle.lease_id in self._session_active:
                return self._session_active[handle.lease_id]
            if handle.lease_id in self._session_pending:
                return self._session_pending[handle.lease_id]
        meta_sess = handle.metadata.get("session_name")
        if isinstance(meta_sess, str) and meta_sess.strip():
            return meta_sess.strip()
        if handle.worker_ref and not handle.worker_ref.startswith("colab:"):
            return handle.worker_ref
        raise ConnectorError(f"Unknown or terminated Colab lease: {handle.lease_id}")

    def _best_effort_stop_session(
        self, session_name: str, *, stop_budget: bool = True
    ) -> None:
        with contextlib.suppress(Exception):
            stop_argv = self._build_colab_argv(["stop", "-s", session_name])
            self._run_cli(stop_argv, allow_during_stop=True, timeout_s=30.0)
        if stop_budget and self._budget_script is not None:
            with contextlib.suppress(Exception):
                log_stop_argv = self._build_budget_argv(
                    ["log-stop", "--session", session_name, "--json"]
                )
                self._run_cli(log_stop_argv, allow_during_stop=True, timeout_s=30.0)

    def _can_batch_pool_probe_in_sif(self) -> bool:
        if not self._config.batch_pool_probe or self._config.colab_cmd is not None:
            return False
        if self._sif_path is None:
            return False
        try:
            if not self._sif_path.is_file():
                return False
            with self._sif_path.open("rb") as fh:
                head = fh.read(64)
            return b"SIF_MAGIC" in head
        except OSError:
            return False

    def can_batch_pool_probe(self) -> bool:
        """Return True when this connector can sweep a GPU pool in a single Apptainer call."""
        # Never bypass subclass or instance overrides of `provision` / `probe`.
        if (
            type(self).provision is not ColabConnector.provision
            or type(self).probe is not ColabConnector.probe
            or "provision" in self.__dict__
            or "probe" in self.__dict__
        ):
            return False
        return self._can_batch_pool_probe_in_sif()

    def _reconcile_leaked_endpoints(
        self,
        before_endpoints: Sequence[str],
        *,
        protected_endpoints: Sequence[str] = (),
    ) -> list[str]:
        """Unassign server-side Colab endpoints absent from `before_endpoints` and active leases."""
        if not self._can_batch_pool_probe_in_sif():
            return []
        keep_eps = sorted(
            {str(ep) for ep in before_endpoints if ep}
            | self._known_active_endpoints()
            | {str(ep) for ep in protected_endpoints if ep}
        )
        argv = [
            *self._apptainer_prefix(),
            "python3",
            "-c",
            _COLAB_RECONCILE_ORPHANS_SCRIPT,
            self._config.auth_mode,
            json.dumps(keep_eps),
            str(self._config.config_path or ""),
        ]
        try:
            rc, out, _err = self._run_cli(argv, allow_during_stop=True, timeout_s=35.0)
            if rc != 0:
                return []
            payload = parse_marked_json(out)
            reaped = payload.get("reaped", [])
            return [str(x) for x in reaped] if isinstance(reaped, list) else []
        except Exception:
            return []

    def provision_pool_round(
        self,
        target_gpus: Sequence[str | None],
        *,
        lease_id: str,
        hard_ttl_s: int = 43200,
        idle_reap_s: int = 900,
        max_burn_rate_per_hr: float | None = None,
        reserve_budget: float | None = None,
        protected_endpoints: Sequence[str] | None = None,
        protected_endpoints_fn: Callable[[], Sequence[str]] | None = None,
    ) -> WorkerHandle | None:
        """Probe and provision across `target_gpus` in one Apptainer launch.

        Serializes Colab pool allocations across parallel portfolio branches via
        `_provision_serial_lock` and excludes all known active endpoints during
        orphan reconciliation so one branch timing out can never reap another
        branch's freshly assigned VM. Returns `None` only if the container lacks
        required `colab_cli` internals (exit 78), signaling the caller to fall
        back cleanly to per-candidate `probe()` + `provision()`.
        """
        if self.is_stop_requested:
            raise ConnectorCancelledError(
                self._stop_reason_message("Colab connector stop requested before pool probe")
            )
        if not self._can_batch_pool_probe_in_sif():
            return None

        session_name = sanitize_session_name(lease_id)
        candidates_spec: list[dict[str, Any]] = []
        rate_by_gpu: dict[str | None, float] = {}
        profile_by_gpu: dict[str | None, str] = {}
        for gpu in target_gpus:
            self._validate_requested_gpu(gpu)
            profile_key, gpu_arg, tpu_arg, high_mem = _parse_gpu_options(gpu)
            rate = _DEFAULT_PROFILE_RATES.get(profile_key, 1.13)
            if max_burn_rate_per_hr is not None and gpu is not None and rate > max_burn_rate_per_hr:
                raise ConnectorPolicyError(
                    f"Disallowed by policy: colab/{gpu} burn rate "
                    f"{rate:.2f}/hr > max_burn_rate_per_hr {max_burn_rate_per_hr:.2f}/hr "
                    "(allow_high_burn=False)"
                )
            rate_by_gpu[gpu] = rate
            profile_by_gpu[gpu] = profile_key
            candidates_spec.append(
                {
                    "gpu_shape": gpu,
                    "session_name": session_name,
                    "gpu_arg": gpu_arg,
                    "tpu_arg": tpu_arg,
                    "high_mem": high_mem,
                }
            )

        eff_reserve = _effective_reserve_ccu(self._config.reserve_ccu, reserve_budget)
        extra_protected = tuple(str(ep) for ep in (protected_endpoints or ()) if ep)
        probe_dir = self._staging_root() / "pool_probes"
        probe_dir.mkdir(parents=True, exist_ok=True)
        with contextlib.suppress(OSError):
            os.chmod(probe_dir, 0o700)

        with self._acquire_provision_serial_lock(
            "Colab connector stop requested before pool probe"
        ):
            run_tag = uuid.uuid4().hex[:12]
            spec_path = probe_dir / f"spec_{run_tag}.json"
            snapshot_path = probe_dir / f"snap_{run_tag}.json"
            live_protected = set(extra_protected)
            if protected_endpoints_fn is not None:
                with contextlib.suppress(Exception):
                    live_protected |= {str(ep) for ep in protected_endpoints_fn() if ep}
            all_protected = sorted(self._known_active_endpoints() | live_protected)
            spec_payload = {
                "auth_mode": self._config.auth_mode,
                "config_path": (
                    str(self._config.config_path) if self._config.config_path else None
                ),
                "assign_retries": int(self._config.assign_retries),
                "reserve_ccu": eff_reserve,
                "protected_endpoints": all_protected,
                "candidates": candidates_spec,
            }
            self._write_private_text(spec_path, json.dumps(spec_payload))

            with self._lock:
                self._terminated_leases.discard(lease_id)
                self._lease_sessions[lease_id] = session_name
                self._session_pending[lease_id] = session_name
                self._cleanly_refused_leases.discard(lease_id)

            argv = [
                *self._apptainer_prefix(extra_binds=(probe_dir,)),
                "python3",
                "-c",
                _COLAB_POOL_PROBE_SCRIPT,
                str(spec_path),
                str(snapshot_path),
            ]
            per_cand_budget = 65.0 * max(1, int(self._config.assign_retries) + 1)
            round_timeout = max(
                float(self._config.provision_timeout_s),
                60.0 + per_cand_budget * float(len(candidates_spec)),
            )

            cleanly_refused = False
            try:
                rc, out, err = self._run_cli(argv, timeout_s=round_timeout)
                if (
                    rc == 78
                    or _COLAB_POOL_PROBE_UNSUPPORTED in out
                    or _COLAB_POOL_PROBE_UNSUPPORTED in err
                ):
                    cleanly_refused = True
                    with self._lock:
                        self._session_pending.pop(lease_id, None)
                        self._cleanly_refused_leases.add(lease_id)
                    return None
                if rc != 0:
                    detail = (err or out).strip()
                    raise self._classify_provision_error(
                        f"colab pool probe failed (rc={rc}): {detail}", detail
                    )
                payload = parse_marked_json(out)
                status = str(payload.get("status", "unavailable"))
                if status == "reserve_exhausted":
                    cleanly_refused = True
                    detail = str(payload.get("detail") or "Colab CCU balance <= reserve")
                    raise CapacityUnavailableError(detail, retryable=False)
                if status == "fail_fast":
                    cleanly_refused = True
                    kind = str(payload.get("kind", ""))
                    detail = str(payload.get("detail") or "Colab pool probe failed fast")
                    if kind == "auth":
                        raise ConnectorAuthError(detail)
                    if kind == "invalid_sku":
                        raise InvalidSkuError(detail)
                    if kind == "abuse":
                        raise ConnectorError(
                            f"Colab anti-abuse circuit breaker tripped (non-retryable): {detail}",
                            retryable=False,
                        )
                    raise ConnectorError(detail, retryable=False)
                if status != "acquired":
                    cleanly_refused = True
                    detail = str(
                        payload.get("detail") or "No GPU capacity available across pool"
                    )
                    exc = CapacityUnavailableError(detail)
                    if payload.get("concurrency_412"):
                        exc.concurrency_412 = True  # type: ignore[attr-defined]
                    raise exc
            except BaseException:
                if cleanly_refused:
                    with self._lock:
                        self._session_pending.pop(lease_id, None)
                        self._cleanly_refused_leases.add(lease_id)
                        if len(self._cleanly_refused_leases) > 512:
                            self._cleanly_refused_leases.clear()
                            self._cleanly_refused_leases.add(lease_id)
                else:
                    # Killed mid-POST (timeout/cancel/signal): diff endpoints to reap orphans.
                    reaped_any = False
                    if snapshot_path.is_file():
                        with contextlib.suppress(Exception):
                            snap = json.loads(snapshot_path.read_text(encoding="utf-8"))
                            before_eps = snap.get("before_endpoints")
                            if isinstance(before_eps, list):
                                fresh_protected = set(extra_protected)
                                if protected_endpoints_fn is not None:
                                    with contextlib.suppress(Exception):
                                        fresh_protected |= {
                                            str(ep) for ep in protected_endpoints_fn() if ep
                                        }
                                if fresh_protected:
                                    self._reconcile_leaked_endpoints(
                                        before_eps,
                                        protected_endpoints=sorted(fresh_protected),
                                    )
                                else:
                                    self._reconcile_leaked_endpoints(before_eps)
                                reaped_any = True
                    if not reaped_any:
                        self._best_effort_stop_session(session_name, stop_budget=False)
                    with self._lock:
                        self._session_pending.pop(lease_id, None)
                raise
            finally:
                spec_path.unlink(missing_ok=True)
                snapshot_path.unlink(missing_ok=True)

            # Acquired! Register active lease while still holding _provision_serial_lock
            # so any waiting sibling branch sees this endpoint in _known_active_endpoints().
            won_gpu = payload.get("gpu_shape")
            won_spec = ResourceSpec(backend="colab", gpu=won_gpu)
            profile_key, hw_flags = _parse_gpu_spec(won_gpu)
            burn_rate = rate_by_gpu.get(won_gpu, _DEFAULT_PROFILE_RATES.get(profile_key, 1.13))
            initial_balance = _safe_float(payload.get("balance_cu"))
            pre_existing_sessions = int(payload.get("assignments_count") or 0)

            self._invalidate_probe_cache()
            if self._budget_script is not None:
                log_start_args = ["log-start", "--session", session_name, *hw_flags, "--json"]
                with contextlib.suppress(Exception):
                    start_rec = self._run_budget_json(log_start_args)
                    if _safe_float(start_rec.get("balance_cu")) is not None:
                        initial_balance = float(start_rec["balance_cu"])

            with self._lock:
                self._session_pending.pop(lease_id, None)
                self._session_active[lease_id] = session_name
                self._lease_specs[lease_id] = won_spec
                if initial_balance is not None:
                    self._initial_balances[lease_id] = initial_balance
                now_mono = time.monotonic()
                self._lease_started_mono[lease_id] = now_mono
                self._session_last_exec_mono[session_name] = now_mono
                handle = WorkerHandle(
                    lease_id=lease_id,
                    backend="colab",
                    worker_ref=session_name,
                    gpu_shape=won_gpu,
                    work_dir="/content/weave",
                    burn_rate_per_hr=burn_rate,
                    metadata={
                        "session_name": session_name,
                        "profile": profile_key,
                        "endpoint": payload.get("endpoint"),
                        "hard_ttl_s": hard_ttl_s,
                        "idle_reap_s": idle_reap_s,
                        "initial_balance_cu": initial_balance,
                    },
                )
                self._leases[lease_id] = handle
                self._lease_jobs.setdefault(lease_id, [])
                if len(self._leases) > 1 or pre_existing_sessions >= 1:
                    self._lease_saw_concurrent.update(self._leases.keys())
            return handle

    def _can_batch_transfer_in_sif(self) -> bool:
        if not self._config.batch_chunk_upload or self._config.colab_cmd is not None:
            return False
        if self._sif_path is None:
            return False
        try:
            if not self._sif_path.is_file():
                return False
            with self._sif_path.open("rb") as fh:
                head = fh.read(64)
            return b"SIF_MAGIC" in head
        except OSError:
            return False

    def _can_batch_upload_in_sif(self) -> bool:
        return self._can_batch_transfer_in_sif()

    def _upload_files_serial(
        self,
        session_name: str,
        file_pairs: Sequence[tuple[Path, str]],
    ) -> None:
        for local_path, remote_path in file_pairs:
            if self.is_stop_requested:
                raise ConnectorCancelledError("Skipping remaining chunk uploads: stop requested")
            label = local_path.name
            rc, out, err = self._run_cli(
                self._build_colab_argv(
                    ["upload", "-s", session_name, str(local_path), remote_path],
                    extra_binds=(local_path.parent,),
                )
            )
            if rc != 0:
                detail = (err or out).strip()
                if _is_preemption_detail(detail):
                    raise WorkerPreemptedError(
                        f"Colab session {session_name!r} lost during upload {label}: {detail}"
                    )
                raise ConnectorError(f"colab upload {label} failed (rc={rc}): {detail}")

    def _download_files_serial(
        self,
        session_name: str,
        file_pairs: Sequence[tuple[str, Path]],
    ) -> None:
        for remote_path, local_path in file_pairs:
            if self.is_stop_requested:
                raise ConnectorCancelledError("Skipping remaining chunks: stop requested")
            label = local_path.name
            rc, out, err = self._run_cli(
                self._build_colab_argv(
                    ["download", "-s", session_name, remote_path, str(local_path)],
                    extra_binds=(local_path.parent,),
                )
            )
            if rc != 0:
                detail = (err or out).strip()
                if _is_preemption_detail(detail):
                    raise WorkerPreemptedError(
                        f"Colab session {session_name!r} lost during download {label}: {detail}"
                    )
                raise ConnectorError(f"colab chunk download {label} failed (rc={rc}): {detail}")

    def _transfer_files_batch(
        self,
        mode: str,
        session_name: str,
        spec_pairs: Sequence[tuple[str, str]],
        *,
        staging_dir: Path,
        fallback_fn: Callable[[], None],
    ) -> None:
        if not spec_pairs:
            return
        if len(spec_pairs) == 1 or not self._can_batch_transfer_in_sif():
            fallback_fn()
            return

        spec_path = staging_dir / f"_weave_{mode}_batch.json"
        spec_payload = [[src, dst] for src, dst in spec_pairs]
        self._write_private_text(spec_path, json.dumps(spec_payload))
        local_parents = [
            Path(src if mode == "upload" else dst).parent for src, dst in spec_pairs
        ]
        try:
            argv = [
                *self._apptainer_prefix(extra_binds=(staging_dir, *local_parents)),
                "python3",
                "-c",
                _COLAB_BATCH_TRANSFER_SCRIPT,
                mode,
                self._config.auth_mode,
                session_name,
                str(spec_path),
                str(self._config.config_path or ""),
            ]
            batch_timeout = max(
                float(self._config.command_timeout_s),
                300.0,
                60.0 + 45.0 * float(len(spec_pairs)),
            )
            rc, out, err = self._run_cli(argv, timeout_s=batch_timeout)
            if rc == 78 or _COLAB_BATCH_UPLOAD_UNSUPPORTED in out or (
                _COLAB_BATCH_UPLOAD_UNSUPPORTED in err
            ):
                fallback_fn()
                return
            if rc != 0:
                detail = (err or out).strip()
                if _is_preemption_detail(detail):
                    raise WorkerPreemptedError(
                        f"Colab session {session_name!r} lost during batch {mode}: {detail}"
                    )
                raise ConnectorError(f"colab batch chunk {mode} failed (rc={rc}): {detail}")
            try:
                parsed = parse_marked_json(out)
            except Exception as exc:
                raise ConnectorError(
                    f"colab batch chunk {mode} returned malformed output: {exc}"
                ) from exc
            count_key = "uploaded" if mode == "upload" else "downloaded"
            count_raw = parsed.get("transferred", parsed.get(count_key, -1))
            if int(count_raw) != len(spec_pairs):
                raise ConnectorError(
                    f"colab batch chunk {mode} incomplete: expected {len(spec_pairs)}, "
                    f"got {parsed!r}"
                )
        finally:
            spec_path.unlink(missing_ok=True)

    def _upload_files_batch(
        self,
        session_name: str,
        file_pairs: Sequence[tuple[Path, str]],
        *,
        staging_dir: Path,
    ) -> None:
        self._transfer_files_batch(
            "upload",
            session_name,
            [(str(lp), rp) for lp, rp in file_pairs],
            staging_dir=staging_dir,
            fallback_fn=lambda: self._upload_files_serial(session_name, file_pairs),
        )

    def _download_files_batch(
        self,
        session_name: str,
        file_pairs: Sequence[tuple[str, Path]],
        *,
        staging_dir: Path,
    ) -> None:
        self._transfer_files_batch(
            "download",
            session_name,
            [(rp, str(lp)) for rp, lp in file_pairs],
            staging_dir=staging_dir,
            fallback_fn=lambda: self._download_files_serial(session_name, file_pairs),
        )

    def stage_in(
        self,
        handle: WorkerHandle,
        local_src: Path,
        remote_dst: str,
        *,
        cache_sha256: str | None = None,
        exclude_dirs: frozenset[str] = frozenset(),
    ) -> StageManifest:
        """Stage files/directories to Colab using `<=12 MiB` chunks and SHA-256 dataset cache."""
        session_name = self._require_session(handle)
        if not os.path.lexists(local_src):
            raise FileNotFoundError(local_src)
        assert_no_symlinks(local_src, exclude_dirs=exclude_dirs)

        clean_dst = validate_remote_path(remote_dst)
        is_single_file = local_src.is_file()
        if not is_single_file and not local_src.is_dir():
            raise ConnectorError(f"Unsupported source path for stage_in: {local_src}")

        effective_dst = (
            posixpath.join(clean_dst, local_src.name)
            if is_single_file and remote_dst.endswith("/")
            else clean_dst
        )
        if is_single_file:
            total_bytes, src_sha, _ = _sha256_regular_file(local_src)
            file_count = 1
        else:
            src_sha = (
                hash_directory_tree(local_src, exclude_dirs=exclude_dirs)
                if cache_sha256 is not None
                else ""
            )
            total_bytes = 0
            file_count = 0

        with self._session_lock(session_name):
            cache_dir: str | None = None
            if cache_sha256 is not None:
                clean_cache_sha = validate_cache_sha256(cache_sha256)
                cache_dir = f"/content/.weave_cache/datasets/{clean_cache_sha}"
                archive_timeout = max(
                    float(self._config.archive_timeout_s),
                    float(self._config.command_timeout_s),
                )
                cache_res = self._exec_marked_json(
                    session_name,
                    render_remote_cache_check_and_copy_code(
                        cache_dir,
                        src_sha,
                        effective_dst,
                        is_single_file=is_single_file,
                    ),
                    timeout_s=archive_timeout,
                )
                if cache_res.get("cache_hit"):
                    return StageManifest(
                        remote_path=effective_dst,
                        local_path=local_src,
                        sha256=src_sha,
                        total_bytes=int(cache_res.get("total_bytes", total_bytes)),
                        file_count=int(cache_res.get("file_count", file_count)),
                        chunk_count=0,
                        cached_hit=True,
                    )

            if is_single_file and total_bytes <= self._config.chunk_threshold_bytes:
                target_file = effective_dst
                parent_dir = posixpath.dirname(target_file) or "/content"
                self._exec_marked_json(
                    session_name,
                    (
                        f"import json, os; os.makedirs({parent_dir!r}, exist_ok=True); "
                        f"print('WEAVE_JSON:' + json.dumps({{'ok': True}}), flush=True)"
                    ),
                )
                up_rc, up_out, up_err = self._run_cli(
                    self._build_colab_argv(
                        ["upload", "-s", session_name, str(local_src), target_file],
                        extra_binds=(local_src.parent,),
                    )
                )
                if up_rc != 0:
                    detail = (up_err or up_out).strip()
                    if _is_preemption_detail(detail):
                        raise WorkerPreemptedError(
                            f"Colab session {session_name!r} lost during upload: {detail}"
                        )
                    raise ConnectorError(f"colab upload failed (rc={up_rc}): {detail}")
                if cache_dir is not None:
                    self._exec_marked_json(
                        session_name,
                        (
                            f"import json, os, shutil, uuid; "
                            f"os.makedirs({posixpath.dirname(cache_dir)!r}, exist_ok=True); "
                            f"tmp = {cache_dir!r} + '.' + uuid.uuid4().hex[:8] + '.tmp'; "
                            f"shutil.copy2({target_file!r}, tmp); "
                            f"os.replace(tmp, {cache_dir!r}); "
                            f"print('WEAVE_JSON:' + json.dumps({{'cached': True}}), flush=True)"
                        ),
                    )
                return StageManifest(
                    remote_path=target_file,
                    local_path=local_src,
                    sha256=src_sha,
                    total_bytes=total_bytes,
                    file_count=1,
                    chunk_count=1,
                    cached_hit=False,
                )

            local_stage = self._staging_root() / f"up_{uuid.uuid4().hex[:12]}"
            remote_stage = f"/content/.weave_stage/up_{uuid.uuid4().hex[:12]}"
            try:
                manifest_path = pack_chunked_archive(
                    local_src,
                    local_stage,
                    max_chunk_bytes=self._config.max_chunk_bytes,
                    exclude_dirs=exclude_dirs,
                )
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                chunks = manifest["chunks"]
                self._exec_marked_json(
                    session_name,
                    (
                        f"import json, os; os.makedirs({remote_stage!r}, exist_ok=True); "
                        f"print('WEAVE_JSON:' + json.dumps({{'ok': True}}), flush=True)"
                    ),
                )
                upload_pairs: list[tuple[Path, str]] = [
                    (
                        local_stage / str(entry["filename"]),
                        posixpath.join(remote_stage, str(entry["filename"])),
                    )
                    for entry in chunks
                ]
                upload_pairs.append(
                    (manifest_path, posixpath.join(remote_stage, "manifest.sha256"))
                )
                self._upload_files_batch(session_name, upload_pairs, staging_dir=local_stage)

                archive_timeout = max(
                    float(self._config.archive_timeout_s),
                    float(self._config.command_timeout_s),
                )
                self._exec_marked_json(
                    session_name,
                    render_remote_unpack_chunks_code(
                        remote_stage,
                        clean_dst,
                        cache_dir=cache_dir,
                        dst_is_file=(is_single_file and not remote_dst.endswith("/")),
                    ),
                    timeout_s=archive_timeout,
                )
                return StageManifest(
                    remote_path=effective_dst,
                    local_path=local_src,
                    sha256=str(manifest["tree_sha256"]),
                    total_bytes=int(manifest.get("payload_bytes", 0)),
                    file_count=int(manifest.get("file_count", 0)),
                    chunk_count=len(chunks),
                    cached_hit=False,
                )
            finally:
                shutil.rmtree(local_stage, ignore_errors=True)

    def submit(self, handle: WorkerHandle, job: JobSpec) -> JobRef:
        """Launch a detached remote supervisor job resilient to `colab exec` WebSocket drops."""
        session_name = self._require_session(handle)
        job_cwd = resolve_job_cwd(handle.work_dir, job.cwd)
        worker_root = validate_remote_path(handle.work_dir)
        state_dir = posixpath.join(worker_root, ".weave_jobs", job.job_id)
        state_path = posixpath.join(state_dir, "state.json")
        log_path = posixpath.join(state_dir, "job.log")

        sup_script = render_remote_supervisor_script(
            job_id=job.job_id,
            cmd=list(job.cmd),
            work_dir=job_cwd,
            heartbeat_s=job.heartbeat_s,
            idle_self_destruct_s=job.idle_self_destruct_s,
            hard_ttl_s=job.hard_ttl_s,
            state_dir=state_dir,
        )
        launch_code = render_remote_launch_code(sup_script, job.env, state_dir)

        with self._session_lock(session_name):
            rc, out, err = self._run_colab_exec_script(session_name, launch_code)
            if rc != 0:
                detail = (err or out).strip()
                if _matches_any(detail, _WS_DROP_PATTERNS):
                    # Reconnect cleanly: if supervisor already started before WS drop, adopt it!
                    probe = self._exec_marked_json(
                        session_name, render_remote_poll_code(state_path), retry_ws_drop=True
                    )
                    if not probe.get("exists"):
                        self._exec_marked_json(session_name, launch_code, retry_ws_drop=True)
                elif _is_preemption_detail(detail):
                    raise WorkerPreemptedError(f"Colab VM preempted on submit: {detail}")
                else:
                    raise ConnectorError(f"Colab job launch failed (rc={rc}): {detail}")
            else:
                parse_marked_json(out)

        ref = JobRef(
            job_id=job.job_id,
            lease_id=handle.lease_id,
            backend="colab",
            worker_ref=session_name,
            work_dir=job_cwd,
            log_path=log_path,
            state_path=state_path,
            metadata={"checkpoint_dir": job.checkpoint_dir} if job.checkpoint_dir else {},
        )
        with self._lock:
            self._jobs[job.job_id] = ref
            self._lease_jobs.setdefault(handle.lease_id, []).append(job.job_id)
            if job.detach:
                self._active_detached_jobs.setdefault(handle.lease_id, set()).add(job.job_id)
        if self._config.auto_watchdog:
            self.start_watchdog(handle)
        if job.detach and self._config.keepalive_interval_s > 0:
            self.start_keepalive(handle)
        return ref

    def _session_still_listed(self, session_name: str) -> bool:
        rc, out, err = self._run_cli(
            self._build_colab_argv(["sessions"]),
            allow_during_stop=True,
            timeout_s=30.0,
        )
        if rc != 0:
            detail = f"{out}\n{err}".strip()
            return not _is_preemption_detail(detail)
        for raw_line in out.splitlines():
            line = raw_line.strip()
            if not line:
                continue
            lower = line.lower()
            if (
                lower.startswith("no active sessions")
                or lower.startswith("update available")
                or lower.startswith("a new version")
                or lower.startswith("[colab]")
                or line.startswith(("┌", "├", "└", "─", "╭", "╰", "┏", "┡", "┗", "━", "=="))
            ):
                continue
            cleaned = line.lstrip("│| ").strip()
            if not cleaned:
                continue
            tok = re.split(r"[\s│|]+", cleaned)[0]
            if tok.startswith("[") and tok.endswith("]") and len(tok) > 2:
                tok = tok[1:-1].strip()
            if tok == session_name:
                return True
        return False

    def _mark_job_terminal(self, ref: JobRef) -> None:
        stop_ka = False
        with self._lock:
            active_set = self._active_detached_jobs.get(ref.lease_id)
            if active_set is not None and ref.job_id in active_set:
                active_set.discard(ref.job_id)
                if not active_set:
                    self._active_detached_jobs.pop(ref.lease_id, None)
                    stop_ka = True
        if stop_ka:
            self.stop_keepalive(ref.lease_id)

    def poll(self, ref: JobRef) -> JobStatus:
        """Reconnect if needed and read remote `state.json`, distinguishing `PREEMPTED`."""
        if self.is_stop_requested:
            return JobStatus(
                job_id=ref.job_id,
                state=JobState.CANCELLED,
                error=self._stop_reason_message(),
            )
        state_path = ref.state_path or posixpath.join(
            ref.work_dir, ".weave_jobs", ref.job_id, "state.json"
        )
        rc, out, err = self._run_colab_exec_script(
            ref.worker_ref, render_remote_poll_code(state_path)
        )
        if rc != 0:
            detail = (err or out).strip()
            if _matches_any(detail, _WS_DROP_PATTERNS):
                for retry_i in range(2):
                    if self.is_stop_requested:
                        return JobStatus(
                            job_id=ref.job_id,
                            state=JobState.CANCELLED,
                            error=self._stop_reason_message(),
                        )
                    time.sleep(0.25 * (retry_i + 1))
                    rc2, out2, err2 = self._run_colab_exec_script(
                        ref.worker_ref, render_remote_poll_code(state_path)
                    )
                    if rc2 == 0:
                        payload = parse_marked_json(out2)
                        if not payload.get("exists", True):
                            return JobStatus(job_id=ref.job_id, state=JobState.PENDING)
                        status = build_job_status(ref.job_id, payload)
                        if status.pgid is not None:
                            with self._lock:
                                self._job_pgids[ref.job_id] = status.pgid
                        if status.state in {
                            JobState.SUCCEEDED,
                            JobState.FAILED,
                            JobState.CANCELLED,
                            JobState.PREEMPTED,
                        }:
                            self._mark_job_terminal(ref)
                        return status
                    detail = (err2 or out2 or detail).strip()
                    if not _matches_any(detail, _WS_DROP_PATTERNS):
                        break

            if _is_preemption_detail(detail) or not self._session_still_listed(
                ref.worker_ref
            ):
                self._mark_job_terminal(ref)
                return JobStatus(
                    job_id=ref.job_id,
                    state=JobState.PREEMPTED,
                    preempted=True,
                    error=detail or "Colab session reclaimed",
                )
            raise ConnectorError(f"Failed polling Colab job {ref.job_id}: {detail}")

        payload = parse_marked_json(out)
        if not payload.get("exists", True):
            return JobStatus(job_id=ref.job_id, state=JobState.PENDING)
        status = build_job_status(ref.job_id, payload)
        if status.pgid is not None:
            with self._lock:
                self._job_pgids[ref.job_id] = status.pgid
        if status.state in {
            JobState.SUCCEEDED,
            JobState.FAILED,
            JobState.CANCELLED,
            JobState.PREEMPTED,
        }:
            self._mark_job_terminal(ref)
        return status

    def tail_logs(
        self,
        ref: JobRef,
        *,
        offset: int = 0,
        max_bytes: int = 65536,
    ) -> tuple[bytes, int]:
        """Read remote `job.log` incrementally by byte offset across reconnects."""
        if offset < 0:
            raise ValueError(f"offset must be >= 0, got {offset}")
        if max_bytes < 0:
            raise ValueError(f"max_bytes must be >= 0, got {max_bytes}")
        if self.is_stop_requested:
            raise ConnectorCancelledError(self._stop_reason_message())
        log_path = ref.log_path or posixpath.join(
            ref.work_dir, ".weave_jobs", ref.job_id, "job.log"
        )
        payload = self._exec_marked_json(
            ref.worker_ref, render_remote_tail_code(log_path, offset, max_bytes)
        )
        raw = base64.b64decode(str(payload.get("b64", "")).encode("ascii"))
        next_offset = int(payload.get("next_offset", offset + len(raw)))
        return raw, next_offset

    def stage_out(
        self,
        handle: WorkerHandle,
        remote_src: str,
        local_dst: Path,
        *,
        anchor_root: Path | None = None,
    ) -> VerifiedManifest:
        """Download remote artifact with `<=12 MiB` chunking and SHA-256 verification."""
        return self._stage_out_impl(handle, remote_src, local_dst, anchor_root=anchor_root)

    def _stage_out_impl(
        self,
        handle: WorkerHandle,
        remote_src: str,
        local_dst: Path,
        *,
        ignore_suffixes: Sequence[str] = (),
        anchor_root: Path | None = None,
    ) -> VerifiedManifest:
        if self.is_stop_requested:
            raise ConnectorCancelledError("Skipping post-cancel download: stop requested")
        session_name = self._require_session(handle)
        clean_src = validate_remote_path(remote_src)
        expanded_dst = local_dst.expanduser()
        if anchor_root is not None and not expanded_dst.is_absolute():
            abs_dst = Path(
                os.path.abspath(str(anchor_root.expanduser().resolve() / expanded_dst))
            )
        else:
            abs_dst = Path(os.path.abspath(str(expanded_dst)))
        if os.path.islink(local_dst) or os.path.islink(abs_dst):
            raise SymlinkViolationError(f"Destination path cannot be a symlink: {local_dst}")

        remote_stage = f"/content/.weave_stage/dl_{uuid.uuid4().hex[:12]}"
        archive_timeout = max(
            float(self._config.archive_timeout_s),
            float(self._config.command_timeout_s),
        )
        with self._session_lock(session_name):
            pack_info = self._exec_marked_json(
                session_name,
                render_remote_pack_chunks_code(
                    clean_src,
                    remote_stage,
                    max_chunk_bytes=self._config.max_chunk_bytes,
                    threshold_bytes=self._config.chunk_threshold_bytes,
                    ignore_suffixes=ignore_suffixes,
                ),
                timeout_s=archive_timeout,
            )

        if pack_info.get("mode") == "direct_file":
            if self.is_stop_requested:
                raise ConnectorCancelledError("Skipping post-cancel download: stop requested")
            expected_sha = str(pack_info["sha256"])
            is_existing_dir = False
            if os.path.lexists(abs_dst) and abs_dst.is_dir():
                dir_fd = open_dir_nofollow(abs_dst, create=False, anchor_root=anchor_root)
                os.close(dir_fd)
                is_existing_dir = True
            target_file = (
                abs_dst / posixpath.basename(clean_src)
                if is_existing_dir
                else abs_dst
            )
            stage_dl_dir = self._staging_root() / f"dlf_{uuid.uuid4().hex[:12]}"
            stage_dl_dir.mkdir(parents=True, exist_ok=True)
            with contextlib.suppress(OSError):
                os.chmod(stage_dl_dir, 0o700)
            tmp_dl = stage_dl_dir / f"dl_{posixpath.basename(clean_src)}_{uuid.uuid4().hex[:8]}.tmp"
            try:
                rc, out, err = self._run_cli(
                    self._build_colab_argv(
                        ["download", "-s", session_name, clean_src, str(tmp_dl)],
                        extra_binds=(stage_dl_dir,),
                    )
                )
                if rc != 0:
                    detail = (err or out).strip()
                    if _is_preemption_detail(detail):
                        raise WorkerPreemptedError(
                            f"Colab session {session_name!r} lost during download: {detail}"
                        )
                    raise ConnectorError(f"colab download failed (rc={rc}): {detail}")
                total_bytes, actual_sha, _ = _sha256_regular_file(tmp_dl)
                if actual_sha != expected_sha:
                    raise SyncIntegrityError(
                        f"Downloaded file SHA-256 mismatch: {actual_sha} != {expected_sha}"
                    )
                atomic_replace_file_nofollow(tmp_dl, target_file, anchor_root=anchor_root)
                return VerifiedManifest(
                    remote_path=clean_src,
                    local_path=target_file,
                    sha256=actual_sha,
                    total_bytes=total_bytes,
                    file_count=1,
                    chunk_count=1,
                    verified=True,
                )
            finally:
                shutil.rmtree(stage_dl_dir, ignore_errors=True)

        local_stage = self._staging_root() / f"dl_{uuid.uuid4().hex[:12]}"
        local_stage.mkdir(parents=True, exist_ok=True)
        with contextlib.suppress(OSError):
            os.chmod(local_stage, 0o700)
        try:
            if self.is_stop_requested:
                raise ConnectorCancelledError("Skipping post-cancel download: stop requested")
            remote_manifest = posixpath.join(remote_stage, "manifest.sha256")
            local_manifest = local_stage / "manifest.sha256"
            rc, out, err = self._run_cli(
                self._build_colab_argv(
                    ["download", "-s", session_name, remote_manifest, str(local_manifest)],
                    extra_binds=(local_stage,),
                )
            )
            if rc != 0:
                detail = (err or out).strip()
                if _is_preemption_detail(detail):
                    raise WorkerPreemptedError(
                        f"Colab session {session_name!r} lost during manifest download: {detail}"
                    )
                raise ConnectorError(f"colab manifest download failed (rc={rc}): {detail}")

            try:
                manifest_data = json.loads(local_manifest.read_text(encoding="utf-8"))
            except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise SyncIntegrityError(
                    f"Malformed Colab manifest.sha256: {exc}"
                ) from exc

            if not isinstance(manifest_data, dict):
                raise SyncIntegrityError("Colab manifest.sha256 must be a JSON object")
            chunks = manifest_data.get("chunks")
            if not isinstance(chunks, list) or not (1 <= len(chunks) <= MAX_MANIFEST_CHUNKS):
                raise SyncIntegrityError(
                    f"Colab manifest.sha256 has invalid chunk count "
                    f"(must be 1..{MAX_MANIFEST_CHUNKS})"
                )

            clean_remote_stage = validate_remote_path(remote_stage)
            remote_prefix = clean_remote_stage.rstrip("/") + "/"
            resolved_local_stage = local_stage.resolve()
            download_pairs: list[tuple[str, Path]] = []
            for expected_idx, entry in enumerate(chunks):
                if not isinstance(entry, dict):
                    raise SyncIntegrityError(
                        f"Invalid chunk entry at index {expected_idx} in manifest.sha256"
                    )
                entry_idx = entry.get("index")
                if type(entry_idx) is not int or entry_idx != expected_idx:
                    raise SyncIntegrityError(
                        f"Non-contiguous chunk index {entry_idx!r} != {expected_idx}"
                    )
                fn = entry.get("filename")
                if not isinstance(fn, str) or not fn:
                    raise SyncIntegrityError(
                        f"Invalid chunk filename at index {expected_idx}: {fn!r}"
                    )
                if "/" in fn or "\\" in fn or "\x00" in fn or fn in {".", ".."}:
                    raise PathContainmentError(
                        f"Illegal chunk filename {fn!r} in manifest.sha256"
                    )
                if _CHUNK_FILENAME_RE.fullmatch(fn) is None:
                    raise SyncIntegrityError(
                        f"Chunk filename {fn!r} does not match {_CHUNK_FILENAME_RE.pattern}"
                    )
                local_chunk = assert_contained_within(local_stage / fn, local_stage)
                if local_chunk.parent != resolved_local_stage:
                    raise PathContainmentError(
                        f"Chunk local path {local_chunk} escapes {resolved_local_stage}"
                    )
                remote_chunk = validate_remote_path(posixpath.join(clean_remote_stage, fn))
                if not remote_chunk.startswith(remote_prefix):
                    raise PathContainmentError(
                        f"Chunk remote path {remote_chunk} escapes {clean_remote_stage}"
                    )
                download_pairs.append((remote_chunk, local_chunk))

            self._download_files_batch(session_name, download_pairs, staging_dir=local_stage)

            source_kind = str(manifest_data.get("source_kind", "dir"))
            if source_kind == "file":
                unpack_tmp = local_stage / "unpacked_file"
                unpack_and_verify_chunks(local_manifest, unpack_tmp)
                extracted = list(unpack_tmp.iterdir())
                if len(extracted) != 1 or not extracted[0].is_file():
                    raise SyncIntegrityError("Expected single file in unpacked archive")
                is_existing_dir = False
                if os.path.lexists(abs_dst) and abs_dst.is_dir():
                    dir_fd = open_dir_nofollow(abs_dst, create=False, anchor_root=anchor_root)
                    os.close(dir_fd)
                    is_existing_dir = True
                target_file = (
                    abs_dst / extracted[0].name
                    if is_existing_dir
                    else abs_dst
                )
                atomic_replace_file_nofollow(
                    extracted[0], target_file, anchor_root=anchor_root
                )
                out_local = target_file
            else:
                unpack_and_verify_chunks(local_manifest, local_dst, anchor_root=anchor_root)
                out_local = local_dst

            return VerifiedManifest(
                remote_path=clean_src,
                local_path=out_local,
                sha256=str(manifest_data["tree_sha256"]),
                total_bytes=int(manifest_data.get("payload_bytes", 0)),
                file_count=int(manifest_data.get("file_count", 0)),
                chunk_count=len(chunks),
                verified=True,
            )
        finally:
            shutil.rmtree(local_stage, ignore_errors=True)
            if not self.is_stop_requested:
                with contextlib.suppress(Exception):
                    self._exec_marked_json(
                        session_name,
                        render_remote_rmdir_code(remote_stage),
                        allow_during_stop=True,
                    )

    def _rehydrate_live_handle(self, handle: WorkerHandle, session_name: str) -> None:
        """Re-register a live handle recovered from `global_leases.db` across restarts."""
        now_mono = time.monotonic()
        with self._lock:
            if handle.lease_id in self._terminated_leases:
                return
            self._lease_sessions.setdefault(handle.lease_id, session_name)
            self._session_active.setdefault(handle.lease_id, session_name)
            self._leases.setdefault(handle.lease_id, handle)
            self._lease_jobs.setdefault(handle.lease_id, [])
            self._lease_started_mono.setdefault(handle.lease_id, now_mono)
            self._session_last_exec_mono.setdefault(session_name, now_mono)
            init_bal = _safe_float(handle.metadata.get("initial_balance_cu"))
            if init_bal is not None:
                self._initial_balances.setdefault(handle.lease_id, init_bal)
            if len(self._leases) > 1:
                self._lease_saw_concurrent.update(self._leases.keys())

    def heartbeat(self, handle: WorkerHandle) -> HeartbeatStatus:
        """Verify live Colab session availability and GPU shape, rehydrating across restarts."""
        session_name = self._resolve_session_name(handle)
        rc, out, err = self._run_cli(
            self._build_colab_argv(["status", "-s", session_name]),
            allow_during_stop=True,
            timeout_s=30.0,
        )
        if rc != 0:
            detail = (err or out).strip()
            if _matches_any(detail, _WS_DROP_PATTERNS):
                for retry_i in range(2):
                    if self.is_stop_requested:
                        break
                    time.sleep(0.25 * (retry_i + 1))
                    rc2, out2, err2 = self._run_cli(
                        self._build_colab_argv(["status", "-s", session_name]),
                        allow_during_stop=True,
                        timeout_s=30.0,
                    )
                    if rc2 == 0:
                        self._rehydrate_live_handle(handle, session_name)
                        return HeartbeatStatus(
                            lease_id=handle.lease_id,
                            alive=True,
                            preempted=False,
                            gpu_shape=handle.gpu_shape,
                            burn_rate_per_hr=handle.burn_rate_per_hr,
                            message=out2.strip() or "colab runtime active",
                        )
                    detail = (err2 or out2 or detail).strip()
                    if not _matches_any(detail, _WS_DROP_PATTERNS):
                        break
            preempted = _is_preemption_detail(detail) or not self._session_still_listed(
                session_name
            )
            return HeartbeatStatus(
                lease_id=handle.lease_id,
                alive=False,
                preempted=preempted,
                gpu_shape=handle.gpu_shape,
                burn_rate_per_hr=handle.burn_rate_per_hr,
                message=detail or "Colab session inactive",
            )
        self._rehydrate_live_handle(handle, session_name)
        return HeartbeatStatus(
            lease_id=handle.lease_id,
            alive=True,
            preempted=False,
            gpu_shape=handle.gpu_shape,
            burn_rate_per_hr=handle.burn_rate_per_hr,
            message=out.strip() or "colab runtime active",
        )

    def terminate(self, handle: WorkerHandle) -> None:
        """Stop Colab VM and ledger session unconditionally — even when still pending."""
        self.stop_watchdog(handle.lease_id)
        self.stop_keepalive(handle.lease_id)
        with self._lock:
            workers = self._mirror_workers.pop(handle.lease_id, [])
            session_name = self._resolve_session_name(handle)
            was_active = handle.lease_id in self._session_active
            was_clean_refusal = (
                not was_active and handle.lease_id in self._cleanly_refused_leases
            )
            self._terminated_leases.add(handle.lease_id)
            self._cleanly_refused_leases.discard(handle.lease_id)
            self._session_pending.pop(handle.lease_id, None)
            self._session_active.pop(handle.lease_id, None)
            self._leases.pop(handle.lease_id, None)
            self._lease_jobs.pop(handle.lease_id, None)
            self._lease_started_mono.pop(handle.lease_id, None)
            self._lease_saw_concurrent.discard(handle.lease_id)
            self._active_detached_jobs.pop(handle.lease_id, None)
            self._active_eval_leases.pop(handle.lease_id, None)
            self._watchdog_missing_counts.pop(handle.lease_id, None)
            self._session_last_exec_mono.pop(session_name, None)

        for worker in workers:
            worker.stop(timeout_s=2.0)

        if was_clean_refusal:
            return

        self._invalidate_probe_cache()
        self._best_effort_stop_session(session_name)

    def list_leases(self) -> list[WorkerHandle]:
        with self._lock:
            return list(self._leases.values())

    def begin_eval_grace(self, lease_id: str) -> None:
        """Grant a bounded soft-cap grace window while an already-admitted `weave eval` runs."""
        with self._lock:
            self._active_eval_leases[lease_id] = self._active_eval_leases.get(lease_id, 0) + 1

    def end_eval_grace(self, lease_id: str) -> None:
        """Release the bounded `weave eval` soft-cap grace window for `lease_id`."""
        with self._lock:
            remaining = self._active_eval_leases.get(lease_id, 0) - 1
            if remaining <= 0:
                self._active_eval_leases.pop(lease_id, None)
            else:
                self._active_eval_leases[lease_id] = remaining

    @contextlib.contextmanager
    def eval_budget_grace(self, lease_id: str) -> Any:
        """Context manager bracketing an active `weave eval` with bounded `eval_grace_ccu`."""
        self.begin_eval_grace(lease_id)
        try:
            yield
        finally:
            self.end_eval_grace(lease_id)

    def _probe_budget_single(self, handle: WorkerHandle) -> dict[str, Any]:
        """Run EXACTLY ONE budget probe subprocess call per watchdog tick."""
        session_name = self._resolve_session_name(handle)
        with self._lock:
            spec = self._lease_specs.get(handle.lease_id)
        profile_key, hw_flags = _parse_gpu_spec(
            spec.gpu if spec is not None else handle.gpu_shape
        )
        if self._budget_script is None:
            rc, out, err = self._run_cli(self._build_colab_argv(["usage"]))
            if rc != 0:
                detail = (err or out).strip()
                raise ConnectorError(f"colab usage failed (rc={rc}): {detail}")
            m_bal = _USAGE_BALANCE_RE.search(out)
            m_rate = _USAGE_RATE_RE.search(out)
            balance_val = float(m_bal.group(1).replace(",", "")) if m_bal else None
            default_rate = _DEFAULT_PROFILE_RATES.get(profile_key, 1.13)
            parsed_live_rate = float(m_rate.group(1).replace(",", "")) if m_rate else None
            return {
                "balance_cu": balance_val,
                "rate_cu_hr": (
                    parsed_live_rate
                    if (parsed_live_rate is not None and parsed_live_rate > 0.0)
                    else default_rate
                ),
                "live_rate_cu_hr": parsed_live_rate,
            }
        if session_name:
            return self._run_budget_json(
                ["log-probe", "--session", session_name, *hw_flags, "--json"]
            )
        return self._run_budget_json(["status", "--json"])

    def watchdog_tick(
        self,
        handle: WorkerHandle,
        *,
        max_ccu: float | None = None,
        reserve_ccu: float | None = None,
    ) -> bool:
        """Execute a single-probe CCU check and trigger immediate stop+teardown on overshoot."""
        payload = self._probe_budget_single(handle)
        live = payload.get("live")
        balance = _safe_float(
            payload.get("balance_cu")
            if payload.get("balance_cu") is not None
            else (live.get("balance_cu") if isinstance(live, dict) else None)
        )
        if balance is None:
            return False

        # Track whether this specific Colab session disappeared externally (preempted/reclaimed).
        session_listed = payload.get("session_listed")
        if session_listed is False:
            with self._lock:
                misses = self._watchdog_missing_counts.get(handle.lease_id, 0) + 1
                self._watchdog_missing_counts[handle.lease_id] = misses
            if misses >= 2:
                self.stop_keepalive(handle.lease_id)
                self.stop_watchdog(handle.lease_id)
                return False
        elif session_listed is True:
            with self._lock:
                self._watchdog_missing_counts.pop(handle.lease_id, None)

        with self._lock:
            initial = self._initial_balances.get(handle.lease_id)
            if initial is None:
                meta_init = _safe_float(handle.metadata.get("initial_balance_cu"))
                initial = meta_init if meta_init is not None else balance
                self._initial_balances[handle.lease_id] = initial
            started_mono = self._lease_started_mono.get(handle.lease_id)
            if started_mono is None:
                started_mono = time.monotonic()
                self._lease_started_mono[handle.lease_id] = started_mono
            prior_spend_fn = self._prior_spend_fn

        prior_lab_spend = 0.0
        if prior_spend_fn is not None:
            with contextlib.suppress(Exception):
                prior_lab_spend = max(0.0, float(prior_spend_fn(handle.lease_id)))

        raw_active = (
            payload.get("active_assignments")
            if payload.get("active_assignments") is not None
            else (live.get("active_assignments") if isinstance(live, dict) else None)
        )
        try:
            active_assignments = int(raw_active) if raw_active is not None else None
        except (TypeError, ValueError):
            active_assignments = None

        live_rate = _safe_float(
            payload.get("live_rate_cu_hr")
            if payload.get("live_rate_cu_hr") is not None
            else (
                payload.get("rate_cu_hr")
                if payload.get("rate_cu_hr") is not None
                else (live.get("rate_cu_hr") if isinstance(live, dict) else None)
            )
        )

        with self._lock:
            has_multi_local = len(self._leases) > 1
            external_rate_concurrent = (
                live_rate is not None
                and handle.burn_rate_per_hr > 0.0
                and live_rate > float(handle.burn_rate_per_hr) * 1.1
            )
            if (
                has_multi_local
                or (active_assignments is not None and active_assignments > 1)
                or external_rate_concurrent
            ):
                self._lease_saw_concurrent.add(handle.lease_id)
                self._lease_saw_concurrent.update(self._leases.keys())
            saw_concurrent = handle.lease_id in self._lease_saw_concurrent
            live_handles_snapshot = dict(self._leases)
            started_mono_snapshot = dict(self._lease_started_mono)

        explicit_session_spent = _safe_float(payload.get("spent_ccu"))
        realized_delta = _safe_float(payload.get("realized_delta_cu"))
        if explicit_session_spent is not None:
            spent_ccu = prior_lab_spend + max(0.0, explicit_session_spent)
        elif saw_concurrent:
            # Multiple Colab sessions overlapped during this lease's lifetime: both
            # `initial - balance` and account-wide `realized_delta_cu` permanently include
            # sibling/external burn even after `active_assignments` drops back to 1. Sum
            # clamped live elapsed burn across ALL live leases owned by this lab connector
            # so external sessions never cause false trips while concurrent lab branches
            # cannot overshoot lab-wide `max_ccu`.
            now_mono = time.monotonic()
            live_handles_snapshot.setdefault(handle.lease_id, handle)
            total_live_burn = 0.0
            for lid, lh in live_handles_snapshot.items():
                l_start = started_mono_snapshot.get(
                    lid, started_mono if lid == handle.lease_id else now_mono
                )
                l_elapsed_s = max(0.0, now_mono - l_start)
                raw_ttl = _safe_float(lh.metadata.get("hard_ttl_s"))
                if raw_ttl is not None and raw_ttl > 0.0:
                    l_elapsed_s = min(l_elapsed_s, raw_ttl)
                l_burn = float(lh.burn_rate_per_hr) if lh.burn_rate_per_hr > 0.0 else 0.0
                total_live_burn += (l_elapsed_s / 3600.0) * l_burn
            spent_ccu = prior_lab_spend + total_live_burn
        elif realized_delta is not None:
            spent_ccu = prior_lab_spend + max(0.0, realized_delta)
        else:
            spent_ccu = prior_lab_spend + max(0.0, initial - balance)

        plan = payload.get("plan")
        with self._lock:
            cfg = self._config
            in_eval_grace = self._active_eval_leases.get(handle.lease_id, 0) > 0
        eff_reserve = _effective_reserve_ccu(
            reserve_ccu,
            cfg.reserve_ccu,
            _safe_float(plan.get("reserve_ccu")) if isinstance(plan, dict) else None,
        )
        over_budget_exempt = bool(handle.metadata.get("allow_over_budget"))
        eff_max = (
            None
            if over_budget_exempt and max_ccu is None
            else (max_ccu if max_ccu is not None else cfg.max_ccu)
        )
        if eff_max is not None and in_eval_grace and cfg.eval_grace_ccu > 0.0:
            eff_max = eff_max + cfg.eval_grace_ccu

        trip_reason: str | None = None
        if eff_reserve is not None and balance <= eff_reserve + 1e-12:
            trip_reason = f"CCU balance {balance:.2f} <= reserve_ccu {eff_reserve:.2f}"
        elif eff_max is not None and spent_ccu >= eff_max - 1e-12:
            trip_reason = f"CCU spend {spent_ccu:.2f} >= max_ccu {eff_max:.2f}"

        if trip_reason is None:
            return False

        self._budget_tripped_reason = trip_reason
        self.request_stop()
        self.terminate(handle)
        return True

    def start_watchdog(
        self,
        handle: WorkerHandle,
        *,
        interval_s: float | None = None,
        max_ccu: float | None = None,
        reserve_ccu: float | None = None,
        on_trip: Callable[[str], None] | None = None,
    ) -> None:
        """Start single-probe background CCU watchdog thread for `handle`."""
        eff_interval = float(interval_s or self._config.watchdog_interval_s)
        with self._lock:
            existing = self._watchdog_threads.get(handle.lease_id)
            if existing is not None and existing.is_alive():
                return
            stop_ev = threading.Event()
            self._watchdog_stops[handle.lease_id] = stop_ev
            eff_on_trip = on_trip if on_trip is not None else self._on_budget_trip

            def _loop() -> None:
                while not stop_ev.is_set() and not self.is_stop_requested:
                    if stop_ev.wait(timeout=eff_interval):
                        break
                    if stop_ev.is_set() or self.is_stop_requested:
                        break
                    try:
                        tripped = self.watchdog_tick(
                            handle, max_ccu=max_ccu, reserve_ccu=reserve_ccu
                        )
                    except ConnectorCancelledError:
                        break
                    except Exception:
                        continue
                    if tripped:
                        cb = eff_on_trip
                        if cb is None:
                            with self._lock:
                                cb = self._on_budget_trip
                        if cb is not None and self._budget_tripped_reason is not None:
                            with contextlib.suppress(Exception):
                                cb(self._budget_tripped_reason)
                        break

            thread = threading.Thread(
                target=_loop,
                name=f"weave-colab-watchdog-{handle.lease_id}",
                daemon=True,
            )
            self._watchdog_threads[handle.lease_id] = thread
            thread.start()

    def start_keepalive(
        self,
        handle: WorkerHandle,
        *,
        interval_s: float | None = None,
    ) -> None:
        """Send periodic lightweight Jupyter keepalives while detached jobs run on Colab."""
        eff_interval = (
            float(interval_s)
            if interval_s is not None
            else float(self._config.keepalive_interval_s)
        )
        if eff_interval <= 0:
            return
        with self._lock:
            existing = self._keepalive_threads.get(handle.lease_id)
            if existing is not None and existing.is_alive():
                return
            stop_ev = threading.Event()
            self._keepalive_stops[handle.lease_id] = stop_ev

            def _loop() -> None:
                session_name = self._resolve_session_name(handle)
                keepalive_code = (
                    "import json; "
                    "print('WEAVE_JSON:' + json.dumps({'keepalive': True}), flush=True)"
                )
                while not stop_ev.is_set() and not self.is_stop_requested:
                    with self._lock:
                        if handle.lease_id not in self._session_active:
                            break
                        last_exec = self._session_last_exec_mono.get(session_name, 0.0)
                    elapsed = time.monotonic() - last_exec
                    wait_s = max(0.05, eff_interval - elapsed)
                    if stop_ev.wait(timeout=wait_s):
                        break
                    if stop_ev.is_set() or self.is_stop_requested:
                        break
                    with self._lock:
                        if handle.lease_id not in self._session_active:
                            break
                        last_exec_now = self._session_last_exec_mono.get(session_name, 0.0)
                    if (time.monotonic() - last_exec_now) < (eff_interval * 0.85):
                        continue
                    try:
                        self._exec_marked_json(
                            session_name,
                            keepalive_code,
                            retry_ws_drop=True,
                            timeout_s=self._config.control_timeout_s,
                            max_retries=1,
                        )
                    except (ConnectorCancelledError, WorkerPreemptedError):
                        break
                    except Exception:
                        continue

            thread = threading.Thread(
                target=_loop,
                name=f"weave-colab-keepalive-{handle.lease_id}",
                daemon=True,
            )
            self._keepalive_threads[handle.lease_id] = thread
            thread.start()

    def stop_keepalive(self, lease_id: str | None = None) -> None:
        """Stop one or all background Jupyter keepalive threads cleanly."""
        cur = threading.current_thread()
        with self._lock:
            targets = [lease_id] if lease_id is not None else list(self._keepalive_stops)
            events = [self._keepalive_stops.pop(lid, None) for lid in targets]
            threads = [self._keepalive_threads.pop(lid, None) for lid in targets]
        for ev in events:
            if ev is not None:
                ev.set()
        for th in threads:
            if th is not None and th is not cur and th.is_alive():
                th.join(timeout=2.0)

    def stop_watchdog(self, lease_id: str | None = None) -> None:
        """Stop one or all background CCU watchdog threads cleanly."""
        cur = threading.current_thread()
        with self._lock:
            targets = [lease_id] if lease_id is not None else list(self._watchdog_stops)
            events = [self._watchdog_stops.pop(lid, None) for lid in targets]
            threads = [self._watchdog_threads.pop(lid, None) for lid in targets]
        for ev in events:
            if ev is not None:
                ev.set()
        for th in threads:
            if th is not None and th is not cur and th.is_alive():
                th.join(timeout=2.0)

    def probe_remote_checkpoints(
        self, handle: WorkerHandle, remote_checkpoint_dir: str
    ) -> RemoteCheckpointProbe | None:
        """Probe remote checkpoint directory SHA-256 fingerprint while ignoring `.tmp`/`.part`."""
        session_name = self._require_session(handle)
        payload = self._exec_marked_json(
            session_name,
            render_remote_probe_ckpt_code(
                remote_checkpoint_dir, ignore_suffixes=DEFAULT_IGNORE_SUFFIXES
            ),
        )
        return build_checkpoint_probe(payload)

    def create_checkpoint_mirror_worker(
        self,
        handle: WorkerHandle,
        remote_checkpoint_dir: str,
        local_target_dir: Path,
        mirror_archive_dir: Path,
        *,
        interval_s: float | None = None,
        keep_last: int | None = None,
        job_id: str = "job",
        lab_id: str = "default",
        on_mirror: Callable[[CheckpointMirrorRecord], None] | None = None,
        on_error: Callable[[Exception], None] | None = None,
        lease_expires_at_mono: float | None = None,
        pre_expiry_sync_s: float = 600.0,
        anchor_root: Path | None = None,
    ) -> CheckpointMirrorWorker:
        """Create a lock-safe periodic `CheckpointMirrorWorker` bound to `handle`."""
        eff_interval = float(interval_s or self._config.checkpoint_sync_interval_s)
        eff_keep = int(keep_last or self._config.checkpoint_mirror_keep_last)

        def _probe() -> RemoteCheckpointProbe | None:
            return self.probe_remote_checkpoints(handle, remote_checkpoint_dir)

        def _pull(staging_dir: Path) -> VerifiedManifest:
            return self._stage_out_impl(
                handle,
                remote_checkpoint_dir,
                staging_dir,
                ignore_suffixes=DEFAULT_IGNORE_SUFFIXES,
            )

        worker = CheckpointMirrorWorker(
            interval_s=eff_interval,
            remote_probe_fn=_probe,
            pull_fn=_pull,
            local_target_dir=local_target_dir,
            mirror_archive_dir=mirror_archive_dir,
            keep_last=eff_keep,
            on_mirror=on_mirror,
            lab_id=lab_id,
            job_id=job_id,
            lease_id=handle.lease_id,
            remote_path=remote_checkpoint_dir,
            on_error=on_error,
            lease_expires_at_mono=lease_expires_at_mono,
            pre_expiry_sync_s=pre_expiry_sync_s,
            anchor_root=anchor_root,
        )
        with self._lock:
            self._mirror_workers.setdefault(handle.lease_id, []).append(worker)
        return worker

    def run_with_preemption_resume(
        self,
        spec: ResourceSpec,
        job_factory: Callable[[int, Path | None], JobSpec] | JobSpec,
        *,
        lease_id_prefix: str = "lease",
        local_checkpoint_dir: Path,
        mirror_archive_dir: Path,
        remote_checkpoint_dir: str,
        checkpoint_sync_interval_s: float | None = None,
        checkpoint_mirror_keep_last: int | None = None,
        max_preempt_retries: int | None = None,
        auto_resume_on_preempt: bool = True,
        poll_interval_s: float = 0.2,
        stage_in_items: Sequence[tuple[Path, str, str | None]] = (),
        on_mirror: Callable[[CheckpointMirrorRecord], None] | None = None,
        budget_check_fn: Callable[[CapacityQuote], None] | None = None,
        max_budget: float | None = None,
        reserve_budget: float | None = None,
        lab_id: str = "default",
        hard_ttl_s: int = 43200,
        idle_reap_s: int = 900,
    ) -> tuple[WorkerHandle, JobRef, JobStatus]:
        """Run a job with periodic checkpoint mirroring and automatic `PREEMPTED` VM resume."""
        retries_limit = (
            self._config.max_preempt_retries
            if max_preempt_retries is None
            else int(max_preempt_retries)
        )
        eff_reserve = _effective_reserve_ccu(reserve_budget, self._config.reserve_ccu)
        eff_max_budget = max_budget if max_budget is not None else self._config.max_ccu
        initial_account_balance: float | None = None
        resume_from_local: Path | None = None
        if local_checkpoint_dir.is_dir() and probe_checkpoint_directory(local_checkpoint_dir):
            resume_from_local = local_checkpoint_dir

        for attempt in range(retries_limit + 1):
            if self.is_stop_requested:
                raise ConnectorCancelledError("Colab run aborted due to stop request")

            if (
                self._budget_script is not None
                or budget_check_fn is not None
                or eff_reserve is not None
                or eff_max_budget is not None
            ):
                quote = self.probe(spec)
                if not quote.available:
                    raise CapacityUnavailableError(quote.reason or "Colab capacity unavailable")
                if initial_account_balance is None and quote.available_budget is not None:
                    initial_account_balance = quote.available_budget
                bound_reserve = _effective_reserve_ccu(
                    eff_reserve, _safe_float(quote.metadata.get("reserve_ccu"))
                )
                if (
                    bound_reserve is not None
                    and quote.available_budget is not None
                    and quote.available_budget <= bound_reserve + 1e-12
                ):
                    raise CapacityUnavailableError(
                        f"Colab CCU balance {quote.available_budget:.2f} <= "
                        f"reserve {bound_reserve:.2f}"
                    )
                if (
                    eff_max_budget is not None
                    and initial_account_balance is not None
                    and quote.available_budget is not None
                    and (initial_account_balance - quote.available_budget) >= eff_max_budget - 1e-12
                ):
                    raise CapacityUnavailableError(
                        f"Colab campaign spend reached max_budget {eff_max_budget:.2f}"
                    )
                if budget_check_fn is not None:
                    budget_check_fn(quote)

            lease_id = f"{lease_id_prefix}-{attempt}"
            handle = self.provision(
                spec, lease_id=lease_id, hard_ttl_s=hard_ttl_s, idle_reap_s=idle_reap_s
            )
            preempted_error: WorkerPreemptedError | None = None
            status: JobStatus | None = None
            ref: JobRef | None = None
            mirror_worker: CheckpointMirrorWorker | None = None
            terminated = False
            last_job_id = lease_id
            try:
                for local_path, remote_dst, cache_sha in stage_in_items:
                    self.stage_in(handle, local_path, remote_dst, cache_sha256=cache_sha)

                if resume_from_local is not None and resume_from_local.is_dir():
                    self.stage_in(handle, resume_from_local, remote_checkpoint_dir)

                base_job = (
                    job_factory(attempt, resume_from_local)
                    if callable(job_factory)
                    else job_factory
                )
                merged_env = dict(base_job.env)
                if resume_from_local is not None:
                    merged_env.setdefault("WEAVE_RESUME_DIR", remote_checkpoint_dir)
                job = base_job.model_copy(
                    update={
                        "job_id": (
                            base_job.job_id if attempt == 0 else f"{base_job.job_id}-r{attempt}"
                        ),
                        "env": merged_env,
                    }
                )
                last_job_id = job.job_id

                mirror_worker = self.create_checkpoint_mirror_worker(
                    handle,
                    remote_checkpoint_dir,
                    local_checkpoint_dir,
                    mirror_archive_dir,
                    interval_s=checkpoint_sync_interval_s,
                    keep_last=checkpoint_mirror_keep_last,
                    job_id=job.job_id,
                    lab_id=lab_id,
                    on_mirror=on_mirror,
                    lease_expires_at_mono=(
                        time.monotonic() + float(hard_ttl_s) if hard_ttl_s > 0 else None
                    ),
                )
                mirror_worker.start()
                ref = self.submit(handle, job)
                while True:
                    status = self.poll(ref)
                    if status.state in {
                        JobState.SUCCEEDED,
                        JobState.FAILED,
                        JobState.PREEMPTED,
                        JobState.CANCELLED,
                    }:
                        break
                    time.sleep(poll_interval_s)
                if status.state == JobState.SUCCEEDED:
                    with contextlib.suppress(Exception):
                        mirror_worker.sync_once()
            except WorkerPreemptedError as exc:
                preempted_error = exc
            except BaseException:
                if mirror_worker is not None:
                    mirror_worker.stop(timeout_s=2.0)
                with contextlib.suppress(Exception):
                    self.terminate(handle)
                terminated = True
                raise
            finally:
                if mirror_worker is not None and not terminated:
                    mirror_worker.stop(timeout_s=2.0)

            if (
                preempted_error is None
                and status is not None
                and status.state != JobState.PREEMPTED
            ):
                assert ref is not None
                return handle, ref, status

            if not terminated:
                with contextlib.suppress(Exception):
                    self.terminate(handle)

            if not auto_resume_on_preempt or attempt >= retries_limit:
                if preempted_error is not None:
                    raise preempted_error
                raise WorkerPreemptedError(
                    f"Colab job {last_job_id} preempted after {attempt} retry attempt(s)"
                )
            if local_checkpoint_dir.is_dir() and probe_checkpoint_directory(local_checkpoint_dir):
                resume_from_local = local_checkpoint_dir

        raise WorkerPreemptedError("Colab job exceeded maximum preemption retries")

    def clean_remote_pgids(
        self, handle: WorkerHandle, *, allow_during_stop: bool = False
    ) -> int:
        """Terminate any lingering remote training subprocess PGIDs before blinded eval."""
        session_name = (
            self._resolve_session_name(handle)
            if allow_during_stop
            else self._require_session(handle)
        )
        with self._lock:
            job_ids = list(self._lease_jobs.get(handle.lease_id, ()))
            pgids = [self._job_pgids[jid] for jid in job_ids if jid in self._job_pgids]
        payload = self._exec_marked_json(
            session_name,
            render_remote_clean_pgids_code(handle.work_dir, pgids),
            allow_during_stop=allow_during_stop,
        )
        killed = payload.get("killed_pgids", [])
        killed_sups = payload.get("killed_supervisor_pids", [])
        unique_killed: set[int] = set()
        if isinstance(killed, list):
            unique_killed.update(int(x) for x in killed if isinstance(x, int))
        if isinstance(killed_sups, list):
            unique_killed.update(int(x) for x in killed_sups if isinstance(x, int))
        return len(unique_killed)

    def prepare_isolated_eval_dir(self, handle: WorkerHandle, eval_id: int | str) -> str:
        """Create an isolated `0o700` remote evaluation directory outside agent work_dir."""
        session_name = self._require_session(handle)
        payload = self._exec_marked_json(
            session_name,
            render_remote_eval_dir_code("/content/.weave_evals", eval_id),
        )
        return str(payload["eval_dir"])

    def remove_remote_dir(self, handle: WorkerHandle, remote_dir: str) -> None:
        """Safely remove an isolated remote directory on the Colab worker."""
        session_name = self._require_session(handle)
        clean_target = validate_remote_path(remote_dir, forbid_roots=True)
        if clean_target == validate_remote_path(handle.work_dir):
            raise ValueError(f"Refusing to remove worker root directory: {clean_target}")
        self._exec_marked_json(session_name, render_remote_rmdir_code(clean_target))


__all__ = [
    "AGY_STRIPPED_ENV_VARS",
    "DEFAULT_CHUNK_THRESHOLD_BYTES",
    "DEFAULT_COLAB_BUDGET_SCRIPT",
    "DEFAULT_COLAB_SIF",
    "MAX_COLAB_CHUNK_BYTES",
    "MAX_MANIFEST_CHUNKS",
    "ColabConfig",
    "ColabConnector",
    "resolve_colab_budget_script",
    "resolve_colab_sif",
]
