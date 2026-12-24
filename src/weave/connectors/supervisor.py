"""Detached remote job supervisor script generator (`setsid`, atomic `state.json`, PGID kill)."""

from __future__ import annotations

import json
import posixpath

_SUPERVISOR_TEMPLATE = """#!/usr/bin/env python3
\"\"\"Weave detached remote job supervisor (stdlib-only, zero external deps).\"\"\"
from __future__ import annotations

import contextlib
from datetime import datetime, timezone
import json
import os
import signal
import subprocess
import sys
import tempfile
import time

_CONFIG = json.loads(__CONFIG_JSON__)

_STOP_SIGNAL: str | None = None


def _utc_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _handle_signal(signum: int, _frame: object) -> None:
    global _STOP_SIGNAL
    if _STOP_SIGNAL is None:
        try:
            _STOP_SIGNAL = signal.Signals(signum).name
        except ValueError:
            _STOP_SIGNAL = f"SIG_{signum}"


def _atomic_write_json(path: str, payload: dict[str, object]) -> None:
    parent = os.path.dirname(path) or "."
    os.makedirs(parent, exist_ok=True)
    tmp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=parent,
            prefix=f".{os.path.basename(path)}.",
            suffix=".tmp",
            delete=False,
        ) as fh:
            tmp_path = fh.name
            json.dump(payload, fh, sort_keys=True)
            fh.write("\\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
        tmp_path = None
    finally:
        if tmp_path is not None and os.path.exists(tmp_path):
            with contextlib.suppress(OSError):
                os.unlink(tmp_path)


def _probe_gpu_stats() -> dict[str, object]:
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=uuid,name,memory.used,memory.total,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=2.0,
            check=False,
        )
    except (FileNotFoundError, OSError, subprocess.TimeoutExpired):
        return {}
    if proc.returncode != 0 or not proc.stdout.strip():
        return {}
    gpus: list[dict[str, object]] = []
    for line in proc.stdout.splitlines():
        if not line.strip():
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 5:
            continue
        entry: dict[str, object] = {
            "gpu_uuid": parts[0],
            "gpu_name": parts[1],
        }
        for key, raw in (
            ("vram_used_mb", parts[2]),
            ("vram_total_mb", parts[3]),
            ("gpu_util_pct", parts[4]),
        ):
            with contextlib.suppress(ValueError):
                entry[key] = float(raw)
        gpus.append(entry)
    if not gpus:
        return {}
    _, primary = max(
        enumerate(gpus),
        key=lambda item: (
            float(item[1].get("gpu_util_pct") or 0.0),
            float(item[1].get("vram_used_mb") or 0.0),
            -item[0],
        ),
    )
    stats: dict[str, object] = {}
    for key in ("gpu_name", "vram_used_mb", "vram_total_mb", "gpu_util_pct"):
        if key in primary:
            stats[key] = primary[key]
    stats["gpus"] = gpus
    return stats


def _signal_pgid(pgid: int, sig: int) -> None:
    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.killpg(pgid, sig)


def _terminate_child_pgid(
    child: subprocess.Popen[bytes],
    pgid: int,
    grace_s: float,
) -> None:
    if child.poll() is not None:
        return
    _signal_pgid(pgid, signal.SIGTERM)
    deadline = time.monotonic() + max(0.0, grace_s)
    while child.poll() is None:
        left = deadline - time.monotonic()
        if left <= 0:
            break
        time.sleep(min(0.05, left))
    if child.poll() is None:
        _signal_pgid(pgid, signal.SIGKILL)
        with contextlib.suppress(subprocess.TimeoutExpired):
            child.wait(timeout=5.0)


def _daemonize_and_report(state_path: str, log_path: str) -> None:
    r_fd, w_fd = os.pipe()
    first_pid = os.fork()
    if first_pid > 0:
        os.close(w_fd)
        raw = b""
        while chunk := os.read(r_fd, 4096):
            raw += chunk
        os.close(r_fd)
        with contextlib.suppress(ChildProcessError):
            os.waitpid(first_pid, 0)
        daemon_pid = int(raw.decode("utf-8").strip())
        print(
            json.dumps(
                {"pid": daemon_pid, "state_path": state_path, "log_path": log_path},
                sort_keys=True,
            ),
            flush=True,
        )
        os._exit(0)

    os.close(r_fd)
    os.setsid()
    second_pid = os.fork()
    if second_pid > 0:
        os.close(w_fd)
        os._exit(0)

    devnull_r = os.open(os.devnull, os.O_RDONLY)
    devnull_w = os.open(os.devnull, os.O_WRONLY)
    try:
        os.dup2(devnull_r, 0)
        os.dup2(devnull_w, 1)
        os.dup2(devnull_w, 2)
    finally:
        if devnull_r > 2:
            os.close(devnull_r)
        if devnull_w > 2:
            os.close(devnull_w)

    os.write(w_fd, f"{os.getpid()}\\n".encode("utf-8"))
    os.close(w_fd)


def _pgid_pids_and_cpu_ticks(child_pid: int, target_pgid: int) -> tuple[set[int], int | None]:
    if not os.path.isdir("/proc"):
        return ({child_pid}, None)
    pids: set[int] = set()
    total_ticks = 0
    found_any = False
    try:
        entries = os.listdir("/proc")
    except OSError:
        return ({child_pid}, None)
    for name in entries:
        if not name.isdigit():
            continue
        pid = int(name)
        try:
            with open(f"/proc/{pid}/stat", encoding="ascii", errors="replace") as fh:
                raw = fh.read()
        except OSError:
            continue
        rparen = raw.rfind(")")
        if rparen < 0:
            continue
        fields = raw[rparen + 2 :].split()
        # After ')': [0]=state, [1]=ppid, [2]=pgrp, ...,
        # [11]=utime, [12]=stime, [13]=cutime, [14]=cstime
        if len(fields) < 15:
            continue
        try:
            pgrp = int(fields[2])
            if pid != child_pid and pgrp != target_pgid:
                continue
            ticks = int(fields[11]) + int(fields[12]) + int(fields[13]) + int(fields[14])
        except ValueError:
            continue
        pids.add(pid)
        total_ticks += ticks
        found_any = True
    if not found_any:
        return ({child_pid}, None)
    return (pids, total_ticks)


def _pgid_gpu_active(pgid_pids: set[int], gpu_stats: dict[str, object]) -> bool:
    if not pgid_pids:
        return False
    util_by_uuid: dict[str, float] = {}
    raw_gpus = gpu_stats.get("gpus")
    if isinstance(raw_gpus, list):
        for g in raw_gpus:
            if isinstance(g, dict):
                guuid = g.get("gpu_uuid")
                gutil = g.get("gpu_util_pct")
                if isinstance(guuid, str) and guuid and isinstance(gutil, (int, float)):
                    util_by_uuid[guuid] = float(gutil)
    raw_util = gpu_stats.get("gpu_util_pct")
    if util_by_uuid:
        if all(u < 5.0 for u in util_by_uuid.values()):
            return False
    elif not isinstance(raw_util, (int, float)) or raw_util < 5.0:
        return False
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-compute-apps=pid,gpu_uuid",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=2.0,
            check=False,
        )
    except (FileNotFoundError, OSError, subprocess.TimeoutExpired):
        return False
    if proc.returncode != 0:
        return False
    for line in proc.stdout.splitlines():
        if not line.strip():
            continue
        parts = [p.strip() for p in line.split(",")]
        pid_tok = parts[0]
        if not pid_tok.isdigit() or int(pid_tok) not in pgid_pids:
            continue
        gpu_uuid = parts[1] if len(parts) > 1 else ""
        if gpu_uuid in util_by_uuid:
            if util_by_uuid[gpu_uuid] >= 5.0:
                return True
        elif not util_by_uuid:
            if isinstance(raw_util, (int, float)) and raw_util >= 5.0:
                return True
    return False


def _file_size(path: str) -> int:
    try:
        return os.path.getsize(path)
    except OSError:
        return 0


def _file_mtime_ns(path: str) -> int:
    try:
        return os.stat(path).st_mtime_ns
    except OSError:
        return 0


def _run() -> int:
    job_id = str(_CONFIG["job_id"])
    cmd = [str(tok) for tok in _CONFIG["cmd"]]
    work_dir = str(_CONFIG["work_dir"])
    state_dir = str(_CONFIG["state_dir"])
    heartbeat_s = float(_CONFIG["heartbeat_s"])
    idle_self_destruct_s = float(_CONFIG["idle_self_destruct_s"])
    hard_ttl_s = float(_CONFIG["hard_ttl_s"])
    term_grace_s = float(_CONFIG["term_grace_s"])

    state_path = os.path.join(state_dir, "state.json")
    log_path = os.path.join(state_dir, "job.log")
    stop_flag_path = os.path.join(state_dir, "stop.flag")
    keepalive_path = os.path.join(state_dir, "keepalive.touch")

    os.makedirs(work_dir, exist_ok=True)
    os.makedirs(state_dir, exist_ok=True)

    daemon_mode = "--daemon" in sys.argv[1:]
    if daemon_mode:
        _daemonize_and_report(state_path, log_path)
    else:
        with contextlib.suppress(PermissionError, OSError):
            os.setsid()

    signal.signal(signal.SIGHUP, signal.SIG_IGN)
    signal.signal(signal.SIGTERM, _handle_signal)
    signal.signal(signal.SIGINT, _handle_signal)

    started_at = _utc_iso()
    start_mono = time.monotonic()
    last_hb_mono = start_mono
    last_activity_mono = start_mono
    last_log_size = 0
    last_keepalive_mtime = _file_mtime_ns(keepalive_path)

    log_fh = open(log_path, "ab", buffering=0)
    try:
        child = subprocess.Popen(
            cmd,
            cwd=work_dir,
            env=os.environ.copy(),
            stdin=subprocess.DEVNULL,
            stdout=log_fh,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    except OSError as exc:
        err_msg = f"Failed to launch command {cmd!r}: {exc}"
        with contextlib.suppress(OSError):
            log_fh.write((err_msg + "\\n").encode("utf-8", errors="replace"))
        exit_rc = 127 if isinstance(exc, FileNotFoundError) else 126
        now_iso = _utc_iso()
        _atomic_write_json(
            state_path,
            {
                "job_id": job_id,
                "state": "FAILED",
                "exit_code": exit_rc,
                "supervisor_pid": os.getpid(),
                "child_pid": None,
                "child_pgid": None,
                "work_dir": work_dir,
                "log_path": log_path,
                "started_at": started_at,
                "updated_at": now_iso,
                "heartbeat_at": now_iso,
                "finished_at": now_iso,
                "last_log_bytes": _file_size(log_path),
                "reason": f"spawn_error:{type(exc).__name__}: {exc}",
                "gpu_stats": {},
            },
        )
        return exit_rc
    finally:
        log_fh.close()

    try:
        child_pgid = os.getpgid(child.pid)
    except OSError:
        child_pgid = child.pid

    def write_state(
        state_name: str,
        *,
        exit_code: int | None = None,
        finished_at: str | None = None,
        reason: str | None = None,
        gpu_stats: dict[str, object] | None = None,
    ) -> None:
        now_iso = _utc_iso()
        payload: dict[str, object] = {
            "job_id": job_id,
            "state": state_name,
            "exit_code": exit_code,
            "supervisor_pid": os.getpid(),
            "child_pid": child.pid,
            "child_pgid": child_pgid,
            "work_dir": work_dir,
            "log_path": log_path,
            "started_at": started_at,
            "updated_at": now_iso,
            "heartbeat_at": now_iso,
            "finished_at": finished_at,
            "last_log_bytes": _file_size(log_path),
            "reason": reason,
            "gpu_stats": gpu_stats if gpu_stats is not None else {},
        }
        _atomic_write_json(state_path, payload)

    gpu_stats = _probe_gpu_stats()
    write_state("RUNNING", gpu_stats=gpu_stats)

    poll_interval = min(0.2, max(0.05, heartbeat_s / 5.0))
    activity_probe_s = min(heartbeat_s, max(0.5, idle_self_destruct_s / 4.0))
    last_activity_probe_mono = start_mono
    pgid_pids, last_cpu_ticks = _pgid_pids_and_cpu_ticks(child.pid, child_pgid)
    while True:
        rc = child.poll()
        if rc is not None:
            final_state = "SUCCEEDED" if rc == 0 else "FAILED"
            write_state(
                final_state,
                exit_code=rc,
                finished_at=_utc_iso(),
                reason="completed" if rc == 0 else f"exit_{rc}",
                gpu_stats=_probe_gpu_stats(),
            )
            return int(rc)

        stop_reason: str | None = None
        final_status = "FAILED"
        if _STOP_SIGNAL is not None:
            stop_reason = f"signal:{_STOP_SIGNAL.lower()}"
        elif os.path.exists(stop_flag_path):
            flag_text = ""
            with contextlib.suppress(OSError):
                with open(stop_flag_path, encoding="utf-8") as sf:
                    flag_text = sf.read().strip().upper()
            if flag_text.startswith("PREEMPTED"):
                final_status = "PREEMPTED"
                stop_reason = "preempted"
            else:
                stop_reason = "stop_requested"

        now_mono = time.monotonic()
        if stop_reason is None and (now_mono - start_mono) >= hard_ttl_s:
            stop_reason = "hard_ttl_expired"

        cur_log_size = _file_size(log_path)
        cur_keepalive_mtime = _file_mtime_ns(keepalive_path)
        if cur_log_size != last_log_size or cur_keepalive_mtime != last_keepalive_mtime:
            last_log_size = cur_log_size
            last_keepalive_mtime = cur_keepalive_mtime
            last_activity_mono = now_mono

        approaching_idle = (now_mono - last_activity_mono) >= idle_self_destruct_s
        if stop_reason is None and (
            approaching_idle or (now_mono - last_activity_probe_mono) >= activity_probe_s
        ):
            last_activity_probe_mono = now_mono
            pgid_pids, cur_cpu_ticks = _pgid_pids_and_cpu_ticks(child.pid, child_pgid)
            if cur_cpu_ticks is not None:
                if last_cpu_ticks is None or cur_cpu_ticks < last_cpu_ticks:
                    last_cpu_ticks = cur_cpu_ticks
                elif (cur_cpu_ticks - last_cpu_ticks) >= 5:
                    last_activity_mono = now_mono
                    last_cpu_ticks = cur_cpu_ticks
            if (now_mono - last_activity_mono) >= idle_self_destruct_s:
                gpu_stats = _probe_gpu_stats()
                if _pgid_gpu_active(pgid_pids, gpu_stats):
                    last_activity_mono = now_mono

        if stop_reason is None and (now_mono - last_activity_mono) >= idle_self_destruct_s:
            stop_reason = "idle_self_destruct"

        if stop_reason is not None:
            _terminate_child_pgid(child, child_pgid, term_grace_s)
            exit_rc = child.returncode if child.returncode is not None else -15
            write_state(
                final_status,
                exit_code=exit_rc,
                finished_at=_utc_iso(),
                reason=stop_reason,
                gpu_stats=_probe_gpu_stats(),
            )
            return 1 if final_status != "SUCCEEDED" else 0

        if (now_mono - last_hb_mono) >= heartbeat_s:
            last_hb_mono = now_mono
            gpu_stats = _probe_gpu_stats()
            if _pgid_gpu_active(pgid_pids, gpu_stats):
                last_activity_mono = now_mono
            write_state("RUNNING", gpu_stats=gpu_stats)

        time.sleep(poll_interval)


if __name__ == "__main__":
    raise SystemExit(_run())
"""


def _validate_job_id(job_id: str) -> str:
    """Validate `job_id` for safe remote state directory paths, rejecting `.`/`..`."""
    if not job_id or job_id in {".", ".."} or any(ch in job_id for ch in ("/", "\\", "\x00")):
        raise ValueError(f"Invalid job_id for supervisor script: {job_id!r}")
    return job_id


def render_remote_supervisor_script(
    job_id: str,
    cmd: list[str],
    work_dir: str,
    *,
    heartbeat_s: int = 45,
    idle_self_destruct_s: int = 900,
    hard_ttl_s: int = 43200,
    state_dir: str | None = None,
    term_grace_s: float = 3.0,
) -> str:
    """Render a self-contained detached Python supervisor script for remote workers."""
    _validate_job_id(job_id)
    if not cmd:
        raise ValueError("Supervisor cmd must be non-empty")
    if not work_dir:
        raise ValueError("Supervisor work_dir must be non-empty")
    if heartbeat_s < 1:
        raise ValueError(f"heartbeat_s must be >= 1, got {heartbeat_s}")
    if idle_self_destruct_s < 1:
        raise ValueError(f"idle_self_destruct_s must be >= 1, got {idle_self_destruct_s}")
    if hard_ttl_s < 1:
        raise ValueError(f"hard_ttl_s must be >= 1, got {hard_ttl_s}")
    if term_grace_s < 0:
        raise ValueError(f"term_grace_s must be >= 0, got {term_grace_s}")

    resolved_state_dir = state_dir or posixpath.join(work_dir, ".weave_jobs", job_id)
    config_json = json.dumps(
        {
            "job_id": job_id,
            "cmd": list(cmd),
            "work_dir": work_dir,
            "state_dir": resolved_state_dir,
            "heartbeat_s": int(heartbeat_s),
            "idle_self_destruct_s": int(idle_self_destruct_s),
            "hard_ttl_s": int(hard_ttl_s),
            "term_grace_s": float(term_grace_s),
        },
        sort_keys=True,
    )
    return _SUPERVISOR_TEMPLATE.replace("__CONFIG_JSON__", repr(config_json))


__all__ = ["render_remote_supervisor_script"]
