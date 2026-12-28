"""Shared remote helper utilities and stdlib-only VM payload builders for Colab & SSH connectors."""

from __future__ import annotations

import json
import posixpath
import re
from collections.abc import Mapping, Sequence
from datetime import datetime
from pathlib import PurePosixPath
from typing import Any

from weave.connectors.base import ConnectorError, JobState, JobStatus
from weave.connectors.sync import DEFAULT_IGNORE_SUFFIXES, RemoteCheckpointProbe
from weave.paths import PathContainmentError

WEAVE_JSON_MARKER = "WEAVE_JSON:"

_EVAL_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
_SHA256_RE = re.compile(r"^[0-9a-fA-F]{16,128}$")
_SAFE_SESSION_CHARS_RE = re.compile(r"[^A-Za-z0-9_-]+")
_FORBIDDEN_DELETE_ROOTS: frozenset[str] = frozenset(
    {"/", "/content", "/workspace", "/tmp", "/var", "/var/tmp", "/home", "/root", "/etc"}
)

_REMOTE_SHA_REG_HELPER = """
def _sha_reg(path):
    if os.path.islink(path):
        raise RuntimeError(f"Symlink disallowed: {path}")
    fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise RuntimeError(f"Non-regular file disallowed: {path}")
        h = hashlib.sha256()
        sz = 0
        while True:
            b = os.read(fd, 65536)
            if not b:
                break
            sz += len(b)
            h.update(b)
        return sz, h.hexdigest(), stat.S_IMODE(st.st_mode), st.st_mtime_ns
    finally:
        os.close(fd)
""".strip()

_REMOTE_WALK_HASH_HELPER = """
def _hash_dir(root, ignore_suffixes=()):
    def _ignored(name):
        return bool(ignore_suffixes) and any(name.endswith(s) for s in ignore_suffixes)
    entries = []
    for dp, dns, fns in os.walk(root, followlinks=False):
        kept = []
        for d in sorted(dns):
            if _ignored(d):
                continue
            cand = os.path.join(dp, d)
            if os.path.islink(cand):
                raise RuntimeError(f"Symlink disallowed: {cand}")
            kept.append(d)
        dns[:] = kept
        rel_d = os.path.relpath(dp, root).replace(os.sep, "/")
        if rel_d != ".":
            entries.append((rel_d, True, dp))
        for f in sorted(fns):
            if _ignored(f):
                continue
            cand = os.path.join(dp, f)
            if os.path.islink(cand):
                raise RuntimeError(f"Symlink disallowed: {cand}")
            rel_f = os.path.relpath(cand, root).replace(os.sep, "/")
            entries.append((rel_f, False, cand))
    entries.sort(key=lambda x: (x[0], 0 if x[1] else 1))
    th = hashlib.sha256()
    files = {}
    tb = 0
    fc = 0
    for rp, is_d, fp in entries:
        rb = rp.encode("utf-8")
        if is_d:
            th.update(b"D\\x00" + rb + b"\\x00")
            continue
        sz, fhex, _, mtime_ns = _sha_reg(fp)
        th.update(
            b"F\\x00" + rb + b"\\x00" + str(sz).encode("ascii")
            + b"\\x00" + bytes.fromhex(fhex) + b"\\x00"
        )
        tb += sz
        fc += 1
        files[rp] = {"path": rp, "size": sz, "sha256": fhex, "mtime_ns": mtime_ns}
    return th.hexdigest(), tb, fc, files
""".strip()

_REMOTE_ATOMIC_SWAP_HELPER = """
def _atomic_swap_dir(src_stage, dst_dir):
    parent = os.path.dirname(dst_dir) or "."
    os.makedirs(parent, exist_ok=True)
    if not os.path.lexists(dst_dir):
        os.replace(src_stage, dst_dir)
        return
    bak = os.path.join(parent, f".{os.path.basename(dst_dir)}.bak_{uuid.uuid4().hex[:8]}")
    os.replace(dst_dir, bak)
    try:
        os.replace(src_stage, dst_dir)
    except BaseException:
        if not os.path.lexists(dst_dir) and os.path.exists(bak):
            os.replace(bak, dst_dir)
        raise
    shutil.rmtree(bak, ignore_errors=True)

def _copy_safe_dir(src, dst):
    os.makedirs(dst, exist_ok=True)
    for dp, dns, fns in os.walk(src, followlinks=False):
        dns[:] = sorted(dns)
        rel = os.path.relpath(dp, src)
        td = dst if rel == "." else os.path.join(dst, rel)
        os.makedirs(td, exist_ok=True)
        for fn in sorted(fns):
            sf = os.path.join(dp, fn)
            df = os.path.join(td, fn)
            _, _, mode, _ = _sha_reg(sf)
            shutil.copyfile(sf, df)
            os.chmod(df, mode)
""".strip()


def sanitize_session_name(raw: str, *, prefix: str = "weave") -> str:
    """Return a CLI-safe session identifier containing only `[A-Za-z0-9_-]`."""
    cleaned = _SAFE_SESSION_CHARS_RE.sub("-", raw).strip("-")
    if not cleaned:
        cleaned = "session"
    if prefix and not cleaned.startswith(prefix):
        return f"{prefix}-{cleaned}"
    return cleaned


def validate_remote_path(remote_path: str, *, forbid_roots: bool = False) -> str:
    """Validate a POSIX remote path, rejecting control bytes, backslashes, and `..` traversal."""
    if not isinstance(remote_path, str) or not remote_path:
        raise PathContainmentError(f"Remote path must be non-empty: {remote_path!r}")
    if any(ch in remote_path for ch in ("\x00", "\n", "\r", "\\")):
        raise PathContainmentError(f"Illegal control character in remote path: {remote_path!r}")
    parts = PurePosixPath(remote_path).parts
    if ".." in parts:
        raise PathContainmentError(f"Path traversal disallowed in remote path: {remote_path!r}")
    normalized = posixpath.normpath(remote_path)
    if normalized.startswith("//"):
        normalized = "/" + normalized.lstrip("/")
    if normalized == "." or normalized == ".." or normalized.startswith("../"):
        raise PathContainmentError(f"Illegal normalized remote path: {remote_path!r}")
    if forbid_roots and normalized in _FORBIDDEN_DELETE_ROOTS:
        raise PathContainmentError(f"Refusing to operate on protected remote root: {normalized!r}")
    return normalized


def validate_eval_id(eval_id: int | str) -> str:
    """Validate an evaluation identifier for safe remote eval directory naming."""
    raw = str(eval_id).strip()
    if raw in {".", ".."} or not _EVAL_ID_RE.fullmatch(raw):
        raise ValueError(f"Invalid eval_id {eval_id!r}: must match {_EVAL_ID_RE.pattern}")
    return raw


def validate_cache_sha256(sha256: str) -> str:
    """Validate a hex SHA-256 digest used for remote dataset cache directory names."""
    if not _SHA256_RE.fullmatch(sha256):
        raise ValueError(f"Invalid cache_sha256 digest: {sha256!r}")
    return sha256.lower()


def resolve_job_cwd(worker_work_dir: str, requested_cwd: str | None) -> str:
    """Map `JobSpec.cwd` (default `/workspace`) onto the remote worker's `work_dir`."""
    clean_base = validate_remote_path(worker_work_dir)
    if not requested_cwd or requested_cwd == "/workspace":
        return clean_base
    if requested_cwd.startswith("/workspace/"):
        rel = requested_cwd.removeprefix("/workspace/")
        return validate_remote_path(posixpath.join(clean_base, rel))
    return validate_remote_path(requested_cwd)


def parse_marked_json(stdout: str, *, marker: str = WEAVE_JSON_MARKER) -> dict[str, Any]:
    """Extract the last marked JSON object (or standalone JSON dict) from stdout."""
    lines = stdout.splitlines()
    for line in reversed(lines):
        stripped = line.strip()
        if stripped.startswith(marker):
            payload_str = stripped[len(marker) :].strip()
            try:
                parsed = json.loads(payload_str)
            except json.JSONDecodeError as exc:
                raise ConnectorError(f"Invalid marked JSON payload: {exc}") from exc
            if not isinstance(parsed, dict):
                raise ConnectorError(f"Expected JSON object in {marker} output, got {type(parsed)}")
            return parsed

    stripped_all = stdout.strip()
    if stripped_all:
        candidates = [stripped_all, *[ln.strip() for ln in reversed(lines) if ln.strip()]]
        for cand in candidates:
            if not cand.startswith("{"):
                continue
            try:
                parsed = json.loads(cand)
            except json.JSONDecodeError:
                continue
            if isinstance(parsed, dict):
                return parsed

    snippet = stripped_all[:250]
    raise ConnectorError(f"Expected {marker} JSON payload in command output, got: {snippet!r}")


def _parse_iso_dt(raw: Any) -> datetime | None:
    if not isinstance(raw, str) or not raw.strip():
        return None
    try:
        return datetime.fromisoformat(raw.strip().replace("Z", "+00:00"))
    except ValueError:
        return None


def build_job_status(job_id: str, payload: Mapping[str, Any]) -> JobStatus:
    """Convert remote supervisor `state.json` payload into a typed `JobStatus`."""
    raw_state = str(payload.get("state", "RUNNING")).upper()
    try:
        state = JobState(raw_state)
    except ValueError as exc:
        raise ConnectorError(f"Unknown remote job state {raw_state!r} for {job_id}") from exc

    exit_code_raw = payload.get("exit_code")
    exit_code = int(exit_code_raw) if exit_code_raw is not None else None
    pid_raw = (
        payload.get("child_pid") if payload.get("child_pid") is not None else payload.get("pid")
    )
    pgid_raw = (
        payload.get("child_pgid") if payload.get("child_pgid") is not None else payload.get("pgid")
    )
    reason = payload.get("reason")
    error_val = payload.get("error")
    if error_val is None and state in {JobState.FAILED, JobState.PREEMPTED, JobState.CANCELLED}:
        error_val = str(reason) if reason is not None else None

    raw_gpu_stats = payload.get("gpu_stats")
    gpu_stats = dict(raw_gpu_stats) if isinstance(raw_gpu_stats, Mapping) else {}

    meta: dict[str, Any] = {}
    if reason is not None:
        meta["reason"] = reason
    if payload.get("supervisor_pid") is not None:
        meta["supervisor_pid"] = payload.get("supervisor_pid")
    if payload.get("last_log_bytes") is not None:
        meta["last_log_bytes"] = payload.get("last_log_bytes")

    return JobStatus(
        job_id=job_id,
        state=state,
        exit_code=exit_code,
        pid=int(pid_raw) if pid_raw is not None else None,
        pgid=int(pgid_raw) if pgid_raw is not None else None,
        started_at=_parse_iso_dt(payload.get("started_at")),
        finished_at=_parse_iso_dt(payload.get("finished_at")),
        heartbeat_at=_parse_iso_dt(payload.get("heartbeat_at")),
        error=str(error_val) if error_val is not None else None,
        preempted=(state == JobState.PREEMPTED),
        gpu_stats=gpu_stats,
        metadata=meta,
    )


def build_checkpoint_probe(payload: Mapping[str, Any]) -> RemoteCheckpointProbe | None:
    """Parse marked JSON from `render_remote_probe_ckpt_code` into `RemoteCheckpointProbe`."""
    if not payload.get("exists", False):
        return None
    return RemoteCheckpointProbe.model_validate(
        {
            "fingerprint": payload["fingerprint"],
            "tree_sha256": payload.get("tree_sha256"),
            "total_bytes": payload.get("total_bytes", 0),
            "file_count": payload.get("file_count", 0),
            "files": payload.get("files", {}),
        }
    )


def render_remote_launch_code(
    supervisor_script: str,
    job_env: Mapping[str, str],
    state_dir: str,
) -> str:
    """Build stdlib-only Python code that writes `supervisor.py` and starts it with `--daemon`."""
    clean_state_dir = validate_remote_path(state_dir)
    env_json = json.dumps({str(k): str(v) for k, v in job_env.items()}, sort_keys=True)
    return "\n".join(
        [
            "import json, os, subprocess, sys, tempfile",
            f"_STATE_DIR = {clean_state_dir!r}",
            f"_SUPERVISOR_SRC = {supervisor_script!r}",
            f"_JOB_ENV = json.loads({env_json!r})",
            "os.makedirs(_STATE_DIR, exist_ok=True)",
            "_sup_path = os.path.join(_STATE_DIR, 'supervisor.py')",
            "_tmp = None",
            "try:",
            "    with tempfile.NamedTemporaryFile(",
            "        'w', encoding='utf-8', dir=_STATE_DIR,",
            "        prefix='.sup.', suffix='.tmp', delete=False",
            "    ) as fh:",
            "        _tmp = fh.name",
            "        fh.write(_SUPERVISOR_SRC)",
            "        fh.flush()",
            "        os.fsync(fh.fileno())",
            "    os.chmod(_tmp, 0o700)",
            "    os.replace(_tmp, _sup_path)",
            "    _tmp = None",
            "finally:",
            "    if _tmp and os.path.exists(_tmp):",
            "        os.unlink(_tmp)",
            "_env = os.environ.copy()",
            "_env.update(_JOB_ENV)",
            "_proc = subprocess.run(",
            "    [sys.executable, _sup_path, '--daemon'],",
            "    env=_env, capture_output=True, text=True, check=False,",
            ")",
            "if _proc.returncode != 0:",
            "    sys.stderr.write(_proc.stderr or _proc.stdout)",
            "    raise SystemExit(_proc.returncode)",
            "_out = _proc.stdout.strip().splitlines()[-1]",
            "_info = json.loads(_out)",
            f"print({WEAVE_JSON_MARKER!r} + json.dumps(_info, sort_keys=True), flush=True)",
        ]
    )


def render_remote_poll_code(state_path: str) -> str:
    """Build stdlib-only Python code that reads remote `state.json` and checks liveness."""
    clean_path = validate_remote_path(state_path)
    return "\n".join(
        [
            "import json, os",
            f"_STATE_PATH = {clean_path!r}",
            "def _pid_alive(pid):",
            "    if pid is None:",
            "        return False",
            "    try:",
            "        os.kill(int(pid), 0)",
            "        return True",
            "    except ProcessLookupError:",
            "        return False",
            "    except PermissionError:",
            "        return True",
            "if not os.path.exists(_STATE_PATH):",
            f"    print({WEAVE_JSON_MARKER!r} + json.dumps({{'exists': False}}), flush=True)",
            "else:",
            "    with open(_STATE_PATH, 'r', encoding='utf-8') as fh:",
            "        data = json.load(fh)",
            "    if data.get('state') == 'RUNNING':",
            "        sup_pid = data.get('supervisor_pid')",
            "        child_pid = data.get('child_pid')",
            "        if not _pid_alive(sup_pid) and not _pid_alive(child_pid):",
            "            with open(_STATE_PATH, 'r', encoding='utf-8') as fh2:",
            "                data = json.load(fh2)",
            "            if (",
            "                data.get('state') == 'RUNNING'",
            "                and not _pid_alive(data.get('supervisor_pid'))",
            "                and not _pid_alive(data.get('child_pid'))",
            "            ):",
            "                data['state'] = 'PREEMPTED'",
            "                data['reason'] = 'remote_supervisor_vanished'",
            "    data['exists'] = True",
            f"    print({WEAVE_JSON_MARKER!r} + json.dumps(data, sort_keys=True), flush=True)",
        ]
    )


def render_remote_tail_code(log_path: str, offset: int, max_bytes: int) -> str:
    """Build stdlib-only Python code reading `max_bytes` from `log_path` starting at `offset`."""
    clean_path = validate_remote_path(log_path)
    return "\n".join(
        [
            "import base64, json, os",
            f"_LOG_PATH = {clean_path!r}",
            f"_OFFSET = {int(offset)}",
            f"_MAX = {int(max_bytes)}",
            "if not os.path.exists(_LOG_PATH):",
            "    out = {'b64': '', 'next_offset': _OFFSET}",
            "else:",
            "    with open(_LOG_PATH, 'rb') as fh:",
            "        fh.seek(_OFFSET)",
            "        chunk = fh.read(_MAX)",
            "    out = {",
            "        'b64': base64.b64encode(chunk).decode('ascii'),",
            "        'next_offset': _OFFSET + len(chunk),",
            "    }",
            f"print({WEAVE_JSON_MARKER!r} + json.dumps(out, sort_keys=True), flush=True)",
        ]
    )


def render_remote_sha_probe_code(
    remote_path: str,
    *,
    is_dir: bool,
    ignore_suffixes: Sequence[str] = (),
) -> str:
    """Build stdlib-only Python code hashing a remote file or tree while banning symlinks."""
    clean_path = validate_remote_path(remote_path)
    suffixes = tuple(str(s) for s in ignore_suffixes)
    return "\n".join(
        [
            "import hashlib, json, os, stat, sys",
            f"_P = {clean_path!r}",
            f"_IS_DIR = {bool(is_dir)!r}",
            f"_IGNORE = {suffixes!r}",
            _REMOTE_SHA_REG_HELPER,
            _REMOTE_WALK_HASH_HELPER,
            "if not os.path.lexists(_P):",
            "    sys.stderr.write(f'Missing remote path: {_P}\\n')",
            "    raise SystemExit(3)",
            "if os.path.islink(_P):",
            "    sys.stderr.write(f'Symlink disallowed: {_P}\\n')",
            "    raise SystemExit(2)",
            "if os.path.isfile(_P) and not _IS_DIR:",
            "    sz, fhex, _, _ = _sha_reg(_P)",
            "    out = {'kind': 'file', 'sha256': fhex, 'total_bytes': sz, 'file_count': 1}",
            f"    print({WEAVE_JSON_MARKER!r} + json.dumps(out, sort_keys=True), flush=True)",
            "elif os.path.isdir(_P):",
            "    tsha, tb, fc, _ = _hash_dir(_P, _IGNORE)",
            "    out = {'kind': 'dir', 'sha256': tsha, 'total_bytes': tb, 'file_count': fc}",
            f"    print({WEAVE_JSON_MARKER!r} + json.dumps(out, sort_keys=True), flush=True)",
            "else:",
            "    sys.stderr.write(f'Unexpected remote path type: {_P}\\n')",
            "    raise SystemExit(2)",
        ]
    )


def render_remote_probe_ckpt_code(
    remote_dir: str,
    *,
    ignore_suffixes: Sequence[str] = DEFAULT_IGNORE_SUFFIXES,
) -> str:
    """Build stdlib-only Python code producing a `RemoteCheckpointProbe`-compatible JSON dict."""
    clean_dir = validate_remote_path(remote_dir)
    suffixes = tuple(str(s) for s in ignore_suffixes)
    return "\n".join(
        [
            "import hashlib, json, os, stat, sys",
            f"_ROOT = {clean_dir!r}",
            f"_IGNORE = {suffixes!r}",
            _REMOTE_SHA_REG_HELPER,
            _REMOTE_WALK_HASH_HELPER,
            "if not os.path.lexists(_ROOT):",
            f"    print({WEAVE_JSON_MARKER!r} + json.dumps({{'exists': False}}), flush=True)",
            "elif os.path.islink(_ROOT):",
            "    sys.stderr.write(f'Symlink disallowed at checkpoint root: {_ROOT}\\n')",
            "    raise SystemExit(2)",
            "elif not os.path.isdir(_ROOT):",
            "    sys.stderr.write(f'Not a directory: {_ROOT}\\n')",
            "    raise SystemExit(2)",
            "else:",
            "    try:",
            "        tsha, tb, fc, files = _hash_dir(_ROOT, _IGNORE)",
            "    except RuntimeError as exc:",
            "        sys.stderr.write(str(exc) + '\\n')",
            "        raise SystemExit(2)",
            "    if not files:",
            f"        print({WEAVE_JSON_MARKER!r} + json.dumps({{'exists': False}}), flush=True)",
            "    else:",
            "        fp_payload = [",
            "            {'path': it['path'], 'size': it['size'], 'sha256': it['sha256']}",
            "            for it in sorted(files.values(), key=lambda x: x['path'])",
            "        ]",
            "        fp_raw = json.dumps(",
            "            fp_payload, sort_keys=True, separators=(',', ':'), allow_nan=False",
            "        )",
            "        fp = hashlib.sha256(fp_raw.encode('utf-8')).hexdigest()",
            "        out = {",
            "            'exists': True,",
            "            'fingerprint': fp,",
            "            'tree_sha256': tsha,",
            "            'total_bytes': tb,",
            "            'file_count': fc,",
            "            'files': files,",
            "        }",
            f"        print({WEAVE_JSON_MARKER!r} + json.dumps(out, sort_keys=True), flush=True)",
        ]
    )


def render_remote_clean_pgids_code(work_dir: str, tracked_pgids: Sequence[int] = ()) -> str:
    """Build stdlib-only Python code terminating lingering job PGIDs on the remote worker."""
    clean_work = validate_remote_path(work_dir)
    pgids_list = [int(p) for p in tracked_pgids if int(p) > 1]
    return "\n".join(
        [
            "import contextlib, glob, json, os, signal, time",
            f"_WORK_DIR = {clean_work!r}",
            f"_TRACKED = set({pgids_list!r})",
            "_SELF_PID = os.getpid()",
            "_SELF_PGID = os.getpgrp()",
            "_JOBS_DIR = os.path.join(_WORK_DIR, '.weave_jobs')",
            "_PGID_TARGETS = set(_TRACKED)",
            "_PID_TARGETS = set()",
            "for spath in glob.glob(os.path.join(_JOBS_DIR, '*', 'state.json')):",
            "    with contextlib.suppress(Exception):",
            "        with open(spath, 'r', encoding='utf-8') as fh:",
            "            st = json.load(fh)",
            "        if st.get('state') in ('RUNNING', 'PENDING'):",
            "            jdir = os.path.dirname(spath)",
            "            with contextlib.suppress(OSError):",
            "                sf_path = os.path.join(jdir, 'stop.flag')",
            "                with open(sf_path, 'w', encoding='utf-8') as sf:",
            "                    sf.write('STOP\\n')",
            "            for key in ('child_pgid', 'child_pid'):",
            "                val = st.get(key)",
            "                if isinstance(val, int) and val > 1:",
            "                    _PGID_TARGETS.add(val)",
            "            sup_pid = st.get('supervisor_pid')",
            "            if isinstance(sup_pid, int) and sup_pid > 1:",
            "                _PID_TARGETS.add(sup_pid)",
            "_PGID_TARGETS.discard(_SELF_PID)",
            "_PGID_TARGETS.discard(_SELF_PGID)",
            "_PID_TARGETS.discard(_SELF_PID)",
            "killed_pgids = []",
            "for pgid in sorted(_PGID_TARGETS):",
            "    try:",
            "        os.killpg(pgid, signal.SIGTERM)",
            "        killed_pgids.append(pgid)",
            "    except (ProcessLookupError, PermissionError):",
            "        pass",
            "killed_pids = []",
            "for pid in sorted(_PID_TARGETS):",
            "    try:",
            "        os.kill(pid, signal.SIGTERM)",
            "        killed_pids.append(pid)",
            "    except (ProcessLookupError, PermissionError):",
            "        pass",
            "if killed_pgids or killed_pids:",
            "    time.sleep(0.3)",
            "    for pgid in killed_pgids:",
            "        with contextlib.suppress(ProcessLookupError, PermissionError):",
            "            os.killpg(pgid, signal.SIGKILL)",
            "    for pid in killed_pids:",
            "        with contextlib.suppress(ProcessLookupError, PermissionError):",
            "            os.kill(pid, signal.SIGKILL)",
            "out = {'killed_pgids': killed_pgids, 'killed_supervisor_pids': killed_pids}",
            f"print({WEAVE_JSON_MARKER!r} + json.dumps(out, sort_keys=True), flush=True)",
        ]
    )


def render_remote_eval_dir_code(eval_root: str, eval_id: int | str) -> str:
    """Build stdlib-only Python code creating an isolated `0o700` eval directory."""
    clean_root = validate_remote_path(eval_root)
    clean_eval = validate_eval_id(eval_id)
    return "\n".join(
        [
            "import json, os, shutil, uuid",
            f"_EVAL_ROOT = {clean_root!r}",
            f"_EVAL_ID = {clean_eval!r}",
            "os.makedirs(_EVAL_ROOT, mode=0o700, exist_ok=True)",
            "target = os.path.join(_EVAL_ROOT, f'eval_{_EVAL_ID}_{uuid.uuid4().hex[:8]}')",
            "if os.path.lexists(target):",
            "    if os.path.islink(target):",
            "        os.unlink(target)",
            "    else:",
            "        shutil.rmtree(target, ignore_errors=True)",
            "os.makedirs(target, mode=0o700, exist_ok=True)",
            "os.chmod(target, 0o700)",
            "out = {'eval_dir': target}",
            f"print({WEAVE_JSON_MARKER!r} + json.dumps(out, sort_keys=True), flush=True)",
        ]
    )


def render_remote_rmdir_code(remote_dir: str) -> str:
    """Build stdlib-only Python code safely removing a remote directory without symlinks."""
    clean_dir = validate_remote_path(remote_dir, forbid_roots=True)
    return "\n".join(
        [
            "import json, os, shutil, sys",
            f"_TARGET = {clean_dir!r}",
            "if os.path.islink(_TARGET):",
            "    sys.stderr.write(f'Refusing to remove symlink: {_TARGET}\\n')",
            "    raise SystemExit(2)",
            "if os.path.exists(_TARGET):",
            "    if os.path.isdir(_TARGET):",
            "        shutil.rmtree(_TARGET)",
            "    else:",
            "        os.unlink(_TARGET)",
            "out = {'removed': _TARGET}",
            f"print({WEAVE_JSON_MARKER!r} + json.dumps(out, sort_keys=True), flush=True)",
        ]
    )


def render_remote_cache_check_and_copy_code(
    cache_dir: str,
    expected_sha256: str,
    remote_dst: str,
    *,
    is_single_file: bool = False,
) -> str:
    """Check remote dataset cache SHA-256 and copy cleanly to `remote_dst` if valid."""
    clean_cache = validate_remote_path(cache_dir)
    clean_sha = validate_cache_sha256(expected_sha256)
    clean_dst = validate_remote_path(remote_dst)
    return "\n".join(
        [
            "import hashlib, json, os, shutil, stat, uuid",
            f"_CACHE = {clean_cache!r}",
            f"_EXPECTED = {clean_sha!r}",
            f"_DST = {clean_dst!r}",
            f"_IS_FILE = {bool(is_single_file)!r}",
            _REMOTE_SHA_REG_HELPER,
            _REMOTE_WALK_HASH_HELPER,
            _REMOTE_ATOMIC_SWAP_HELPER,
            "hit = False",
            "total_bytes = 0",
            "file_count = 0",
            "try:",
            "    if os.path.lexists(_DST) and not os.path.islink(_DST):",
            "        if _IS_FILE and os.path.isfile(_DST):",
            "            sz, fhex, _, _ = _sha_reg(_DST)",
            "            if fhex == _EXPECTED:",
            "                hit = True",
            "                total_bytes = sz",
            "                file_count = 1",
            "        elif not _IS_FILE and os.path.isdir(_DST):",
            "            dsha, tb, fc, _ = _hash_dir(_DST)",
            "            if dsha == _EXPECTED:",
            "                hit = True",
            "                total_bytes = tb",
            "                file_count = fc",
            "    if not hit and os.path.lexists(_CACHE) and not os.path.islink(_CACHE):",
            "        if _IS_FILE and os.path.isfile(_CACHE):",
            "            sz, fhex, mode, _ = _sha_reg(_CACHE)",
            "            if fhex == _EXPECTED:",
            "                hit = True",
            "                total_bytes = sz",
            "                file_count = 1",
            "                if os.path.normpath(_DST) != os.path.normpath(_CACHE):",
            "                    dparent = os.path.dirname(_DST) or '.'",
            "                    os.makedirs(dparent, exist_ok=True)",
            "                    tname = f'.{os.path.basename(_DST)}.{uuid.uuid4().hex[:8]}.tmp'",
            "                    tmpf = os.path.join(dparent, tname)",
            "                    shutil.copyfile(_CACHE, tmpf)",
            "                    os.chmod(tmpf, mode)",
            "                    os.replace(tmpf, _DST)",
            "        elif not _IS_FILE and os.path.isdir(_CACHE):",
            "            dsha, tb, fc, _ = _hash_dir(_CACHE)",
            "            if dsha == _EXPECTED:",
            "                hit = True",
            "                total_bytes = tb",
            "                file_count = fc",
            "                if os.path.normpath(_DST) != os.path.normpath(_CACHE):",
            "                    parent = os.path.dirname(_DST) or '.'",
            "                    os.makedirs(parent, exist_ok=True)",
            "                    st_dir = os.path.join(parent, f'.stage_{uuid.uuid4().hex[:8]}')",
            "                    try:",
            "                        _copy_safe_dir(_CACHE, st_dir)",
            "                        _atomic_swap_dir(st_dir, _DST)",
            "                    finally:",
            "                        shutil.rmtree(st_dir, ignore_errors=True)",
            "except Exception:",
            "    hit = False",
            "out = {",
            "    'cache_hit': hit,",
            "    'sha256': _EXPECTED,",
            "    'total_bytes': total_bytes,",
            "    'file_count': file_count,",
            "}",
            f"print({WEAVE_JSON_MARKER!r} + json.dumps(out, sort_keys=True), flush=True)",
        ]
    )


def render_remote_unpack_chunks_code(
    stage_dir: str,
    remote_dst: str,
    *,
    cache_dir: str | None = None,
    dst_is_file: bool = False,
) -> str:
    """Verify uploaded chunks on remote VM, extract atomically, and optionally populate cache."""
    clean_stage = validate_remote_path(stage_dir)
    clean_dst = validate_remote_path(remote_dst)
    clean_cache = validate_remote_path(cache_dir) if cache_dir is not None else None
    return "\n".join(
        [
            "import hashlib, json, os, posixpath, shutil, stat, sys, tarfile, uuid",
            "from pathlib import PurePosixPath",
            f"_STAGE = {clean_stage!r}",
            f"_DST = {clean_dst!r}",
            f"_CACHE = {clean_cache!r}",
            f"_DST_IS_FILE = {bool(dst_is_file)!r}",
            _REMOTE_SHA_REG_HELPER,
            _REMOTE_WALK_HASH_HELPER,
            _REMOTE_ATOMIC_SWAP_HELPER,
            "manifest_path = os.path.join(_STAGE, 'manifest.sha256')",
            "with open(manifest_path, 'r', encoding='utf-8') as mf:",
            "    manifest = json.load(mf)",
            "chunks = manifest['chunks']",
            "assembled = os.path.join(_STAGE, 'archive.tar.gz')",
            "extract_dir = os.path.join(_STAGE, 'extracted')",
            "os.makedirs(extract_dir, exist_ok=True)",
            "try:",
            "    ah = hashlib.sha256()",
            "    total = 0",
            "    with open(assembled, 'wb') as out:",
            "        for idx, entry in enumerate(chunks):",
            "            if entry['index'] != idx:",
            "                raise RuntimeError('Chunk index mismatch')",
            "            fn = entry['filename']",
            "            if '/' in fn or '\\\\' in fn or fn in ('.', '..'):",
            "                raise RuntimeError(f'Illegal chunk filename {fn}')",
            "            cpath = os.path.join(_STAGE, fn)",
            "            sz, csha, _, _ = _sha_reg(cpath)",
            "            if sz != entry['size'] or csha != entry['sha256']:",
            "                raise RuntimeError(f'Chunk {fn} integrity mismatch')",
            "            with open(cpath, 'rb') as cf:",
            "                while True:",
            "                    d = cf.read(65536)",
            "                    if not d:",
            "                        break",
            "                    ah.update(d)",
            "                    out.write(d)",
            "            total += sz",
            "    exp_bytes = manifest['total_bytes']",
            "    exp_asha = manifest['archive_sha256']",
            "    if total != exp_bytes or ah.hexdigest() != exp_asha:",
            "        raise RuntimeError('Assembled archive integrity mismatch')",
            "    with tarfile.open(assembled, 'r:gz') as tf:",
            "        members = tf.getmembers()",
            "        resolved_ex = os.path.realpath(extract_dir)",
            "        for m in members:",
            "            if m.issym() or m.islnk() or not (m.isreg() or m.isdir()):",
            "                raise RuntimeError(f'Disallowed tar member {m.name}')",
            "            parts = PurePosixPath(m.name).parts",
            "            bad_name = not m.name or m.name.startswith('/') or '\\\\' in m.name",
            "            if bad_name or '..' in parts:",
            "                raise RuntimeError(f'Traversal tar member {m.name}')",
            "            norm = posixpath.normpath(m.name)",
            "            if norm.startswith('../') or norm == '..' or norm.startswith('/'):",
            "                raise RuntimeError(f'Traversal tar member {m.name}')",
            "            cand = os.path.realpath(os.path.join(resolved_ex, norm))",
            "            if not (cand == resolved_ex or cand.startswith(resolved_ex + os.sep)):",
            "                raise RuntimeError(f'Escaping tar member {m.name}')",
            "        if sys.version_info >= (3, 12):",
            "            tf.extractall(extract_dir, members=members, filter='data')",
            "        else:",
            "            tf.extractall(extract_dir, members=members)",
            "    exp_tree = manifest.get('tree_sha256')",
            "    kind = manifest.get('source_kind', 'dir')",
            "    if kind == 'file':",
            "        items = os.listdir(extract_dir)",
            "        if len(items) != 1:",
            "            raise RuntimeError('Expected single file')",
            "        src_file = os.path.join(extract_dir, items[0])",
            "        _, fsha, mode, _ = _sha_reg(src_file)",
            "        if exp_tree and fsha != exp_tree:",
            "            raise RuntimeError('File SHA mismatch')",
            "        if _CACHE:",
            "            cparent = os.path.dirname(_CACHE) or '.'",
            "            os.makedirs(cparent, exist_ok=True)",
            "            cname = f'.{os.path.basename(_CACHE)}.{uuid.uuid4().hex[:8]}.tmp'",
            "            ctmp = os.path.join(cparent, cname)",
            "            shutil.copyfile(src_file, ctmp)",
            "            os.chmod(ctmp, mode)",
            "            os.replace(ctmp, _CACHE)",
            "        if _DST_IS_FILE:",
            "            dparent = os.path.dirname(_DST) or '.'",
            "            os.makedirs(dparent, exist_ok=True)",
            "            dname = f'.{os.path.basename(_DST)}.{uuid.uuid4().hex[:8]}.tmp'",
            "            dtmp = os.path.join(dparent, dname)",
            "            shutil.copyfile(src_file, dtmp)",
            "            os.chmod(dtmp, mode)",
            "            os.replace(dtmp, _DST)",
            "        else:",
            "            os.makedirs(_DST, exist_ok=True)",
            "            target_f = os.path.join(_DST, items[0])",
            "            dtmp = os.path.join(_DST, f'.{items[0]}.{uuid.uuid4().hex[:8]}.tmp')",
            "            shutil.copyfile(src_file, dtmp)",
            "            os.chmod(dtmp, mode)",
            "            os.replace(dtmp, target_f)",
            "    else:",
            "        actual_tree, _, _, _ = _hash_dir(extract_dir)",
            "        if exp_tree and actual_tree != exp_tree:",
            "            raise RuntimeError('Directory SHA mismatch')",
            "        if _CACHE:",
            "            cparent = os.path.dirname(_CACHE) or '.'",
            "            os.makedirs(cparent, exist_ok=True)",
            "            cstage = os.path.join(cparent, f'.cache_{uuid.uuid4().hex[:8]}')",
            "            _copy_safe_dir(extract_dir, cstage)",
            "            _atomic_swap_dir(cstage, _CACHE)",
            "        _atomic_swap_dir(extract_dir, _DST)",
            "    res = {'ok': True, 'sha256': exp_tree}",
            f"    print({WEAVE_JSON_MARKER!r} + json.dumps(res, sort_keys=True), flush=True)",
            "finally:",
            "    shutil.rmtree(_STAGE, ignore_errors=True)",
        ]
    )


def render_remote_pack_chunks_code(
    src_path: str,
    stage_dir: str,
    *,
    max_chunk_bytes: int,
    threshold_bytes: int,
    ignore_suffixes: Sequence[str] = (),
) -> str:
    """Build stdlib-only Python code packing remote `src_path` into `<= max_chunk_bytes` parts."""
    clean_src = validate_remote_path(src_path)
    clean_stage = validate_remote_path(stage_dir)
    suffixes = tuple(str(s) for s in ignore_suffixes)
    return "\n".join(
        [
            "import gzip, hashlib, json, os, shutil, stat, sys, tarfile, uuid",
            f"_SRC = {clean_src!r}",
            f"_STAGE = {clean_stage!r}",
            f"_MAX_CHUNK = {int(max_chunk_bytes)}",
            f"_THRESHOLD = {int(threshold_bytes)}",
            f"_IGNORE = {suffixes!r}",
            _REMOTE_SHA_REG_HELPER,
            "def _ignored(name):",
            "    return bool(_IGNORE) and any(name.endswith(s) for s in _IGNORE)",
            "def _add_file(tf, fp, arcname):",
            "    fd = os.open(fp, os.O_RDONLY | getattr(os, 'O_NOFOLLOW', 0))",
            "    try:",
            "        st = os.fstat(fd)",
            "        if not stat.S_ISREG(st.st_mode):",
            "            raise RuntimeError(f'Non-regular file: {fp}')",
            "        info = tarfile.TarInfo(name=arcname)",
            "        info.type = tarfile.REGTYPE",
            "        info.size = st.st_size",
            "        info.mode = stat.S_IMODE(st.st_mode)",
            "        info.mtime = 0",
            "        info.uid = 0",
            "        info.gid = 0",
            "        info.uname = ''",
            "        info.gname = ''",
            "        with os.fdopen(fd, 'rb', closefd=False) as fobj:",
            "            tf.addfile(info, fileobj=fobj)",
            "        return int(st.st_size)",
            "    finally:",
            "        os.close(fd)",
            "if not os.path.lexists(_SRC):",
            "    sys.stderr.write(f'Missing remote path: {_SRC}\\n')",
            "    raise SystemExit(3)",
            "if os.path.islink(_SRC):",
            "    sys.stderr.write(f'Symlink disallowed: {_SRC}\\n')",
            "    raise SystemExit(2)",
            "if os.path.isfile(_SRC):",
            "    sz, fhex, _, _ = _sha_reg(_SRC)",
            "    if sz <= _THRESHOLD:",
            "        out = {",
            "            'mode': 'direct_file',",
            "            'remote_file': _SRC,",
            "            'sha256': fhex,",
            "            'total_bytes': sz,",
            "            'file_count': 1,",
            "        }",
            f"        print({WEAVE_JSON_MARKER!r} + json.dumps(out, sort_keys=True), flush=True)",
            "        raise SystemExit(0)",
            "os.makedirs(_STAGE, exist_ok=True)",
            "arc_tmp = os.path.join(_STAGE, f'.arc_{uuid.uuid4().hex[:8]}.tmp')",
            "payload_bytes = 0",
            "file_count = 0",
            "try:",
            "    with (",
            "        open(arc_tmp, 'wb') as raw_out,",
            "        gzip.GzipFile(",
            "            filename='', mode='wb', fileobj=raw_out, compresslevel=1, mtime=0",
            "        ) as gz_out,",
            "        tarfile.open(fileobj=gz_out, mode='w') as tf,",
            "    ):",
            "        if os.path.isfile(_SRC):",
            "            source_kind = 'file'",
            "            payload_bytes += _add_file(tf, _SRC, os.path.basename(_SRC))",
            "            file_count = 1",
            "            _, tree_sha, _, _ = _sha_reg(_SRC)",
            "        elif os.path.isdir(_SRC):",
            "            source_kind = 'dir'",
            "            entries = []",
            "            for dp, dns, fns in os.walk(_SRC, followlinks=False):",
            "                kept = []",
            "                for d in sorted(dns):",
            "                    if _ignored(d):",
            "                        continue",
            "                    cand = os.path.join(dp, d)",
            "                    if os.path.islink(cand):",
            "                        sys.stderr.write(f'Symlink disallowed: {cand}\\n')",
            "                        raise SystemExit(2)",
            "                    kept.append(d)",
            "                dns[:] = kept",
            "                rel_d = os.path.relpath(dp, _SRC).replace(os.sep, '/')",
            "                if rel_d != '.':",
            "                    entries.append((rel_d, True, dp))",
            "                for f in sorted(fns):",
            "                    if _ignored(f):",
            "                        continue",
            "                    cand = os.path.join(dp, f)",
            "                    if os.path.islink(cand):",
            "                        sys.stderr.write(f'Symlink disallowed: {cand}\\n')",
            "                        raise SystemExit(2)",
            "                    rel_f = os.path.relpath(cand, _SRC).replace(os.sep, '/')",
            "                    entries.append((rel_f, False, cand))",
            "            entries.sort(key=lambda x: (x[0], 0 if x[1] else 1))",
            "            th = hashlib.sha256()",
            "            for rp, is_d, fp in entries:",
            "                rb = rp.encode('utf-8')",
            "                if is_d:",
            "                    th.update(b'D\\x00' + rb + b'\\x00')",
            "                    di = tarfile.TarInfo(name=rp)",
            "                    di.type = tarfile.DIRTYPE",
            "                    di.mode = 0o755",
            "                    di.mtime = 0",
            "                    tf.addfile(di)",
            "                else:",
            "                    sz, fhex, _, _ = _sha_reg(fp)",
            "                    th.update(",
            "                        b'F\\x00' + rb + b'\\x00' + str(sz).encode('ascii')",
            "                        + b'\\x00' + bytes.fromhex(fhex) + b'\\x00'",
            "                    )",
            "                    payload_bytes += _add_file(tf, fp, rp)",
            "                    file_count += 1",
            "            tree_sha = th.hexdigest()",
            "        else:",
            "            sys.stderr.write(f'Unsupported remote path: {_SRC}\\n')",
            "            raise SystemExit(2)",
            "    arc_size = os.path.getsize(arc_tmp)",
            "    ah = hashlib.sha256()",
            "    chunks = []",
            "    with open(arc_tmp, 'rb') as ain:",
            "        idx = 0",
            "        while True:",
            "            data = ain.read(_MAX_CHUNK)",
            "            if not data and idx > 0:",
            "                break",
            "            cname = f'chunk_{idx:05d}.bin'",
            "            cpath = os.path.join(_STAGE, cname)",
            "            with open(cpath, 'wb') as ch:",
            "                ch.write(data)",
            "            ah.update(data)",
            "            chunks.append({",
            "                'index': idx,",
            "                'filename': cname,",
            "                'size': len(data),",
            "                'sha256': hashlib.sha256(data).hexdigest(),",
            "            })",
            "            idx += 1",
            "            if not data:",
            "                break",
            "    manifest = {",
            "        'version': 1,",
            "        'archive_name': 'archive.tar.gz',",
            "        'archive_sha256': ah.hexdigest(),",
            "        'tree_sha256': tree_sha,",
            "        'source_kind': source_kind,",
            "        'total_bytes': arc_size,",
            "        'payload_bytes': payload_bytes,",
            "        'file_count': file_count,",
            "        'max_chunk_bytes': _MAX_CHUNK,",
            "        'chunks': chunks,",
            "    }",
            "    mpath = os.path.join(_STAGE, 'manifest.sha256')",
            "    with open(mpath, 'w', encoding='utf-8') as mf:",
            "        json.dump(manifest, mf, indent=2, sort_keys=True)",
            "        mf.write('\\n')",
            "    res = {",
            "        'mode': 'chunked',",
            "        'stage_dir': _STAGE,",
            "        'manifest_path': mpath,",
            "        'source_kind': source_kind,",
            "        'tree_sha256': tree_sha,",
            "        'total_bytes': arc_size,",
            "        'payload_bytes': payload_bytes,",
            "        'file_count': file_count,",
            "        'chunks': chunks,",
            "    }",
            f"    print({WEAVE_JSON_MARKER!r} + json.dumps(res, sort_keys=True), flush=True)",
            "finally:",
            "    if os.path.exists(arc_tmp):",
            "        os.unlink(arc_tmp)",
        ]
    )
