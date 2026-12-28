from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import pytest

from weave.connectors import colab as colab_mod
from weave.connectors._remote import validate_remote_path
from weave.connectors.base import (
    CapacityQuote,
    CapacityUnavailableError,
    ComputeConnector,
    ConnectorCancelledError,
    ConnectorError,
    JobSpec,
    JobState,
    SyncIntegrityError,
    WorkerHandle,
    WorkerPreemptedError,
)
from weave.connectors.colab import (
    AGY_STRIPPED_ENV_VARS,
    ColabConfig,
    ColabConnector,
)
from weave.connectors.registry import get_connector
from weave.connectors.ssh import SshConnector, SshTarget
from weave.paths import PathContainmentError, SymlinkViolationError, hash_directory_tree
from weave.types import CheckpointMirrorRecord, ResourceSpec

_REAL_POPEN = subprocess.Popen


def _real_run(
    argv: list[str] | str,
    *,
    input_bytes: bytes | None = None,
    shell: bool = False,
    timeout: float = 15.0,
) -> tuple[int, bytes, bytes]:
    proc = _REAL_POPEN(
        argv,
        shell=shell,
        stdin=subprocess.PIPE if input_bytes is not None else subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    out, err = proc.communicate(input=input_bytes, timeout=timeout)
    return int(proc.returncode or 0), out, err


def _wait_until(predicate: Callable[[], bool], *, timeout_s: float = 5.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.02)
    raise AssertionError(f"Condition not satisfied within {timeout_s:.1f}s")


class _FakeCompletedPopen:
    """Deterministic fake `subprocess.Popen` supporting `communicate`, `poll`, `wait`, `pid`."""

    _next_pid = 900_000

    def __init__(
        self,
        argv: list[str],
        *,
        returncode: int = 0,
        stdout: bytes = b"",
        stderr: bytes = b"",
        env: dict[str, str] | None = None,
        on_wait: Callable[[], None] | None = None,
    ) -> None:
        _FakeCompletedPopen._next_pid += 1
        self.pid = _FakeCompletedPopen._next_pid
        self.argv = list(argv)
        self.env = dict(env or {})
        self.returncode: int | None = None
        self._final_rc = returncode
        self._stdout = stdout
        self._stderr = stderr
        self._on_wait = on_wait

    def poll(self) -> int | None:
        return self.returncode

    def wait(self, timeout: float | None = None) -> int:
        if self._on_wait is not None:
            self._on_wait()
        self.returncode = self._final_rc
        return self._final_rc

    def communicate(
        self, input: bytes | None = None, timeout: float | None = None
    ) -> tuple[bytes, bytes]:
        if self._on_wait is not None:
            self._on_wait()
        self.returncode = self._final_rc
        return self._stdout, self._stderr

    def send_signal(self, sig: int) -> None:
        self.returncode = -int(sig)


class _StatefulColabHarness:
    """In-process stateful VM simulator routing `colab` and `colab_budget.py` Popen calls."""

    def __init__(self, root: Path, *, initial_balance: float = 200.0) -> None:
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)
        self.balance_cu = initial_balance
        self.rate_cu_hr = 1.13
        self.reserve_ccu = 20.0
        self.calls: list[dict[str, Any]] = []
        self.vms: dict[str, dict[str, Any]] = {}
        self.real_children: list[subprocess.Popen[bytes]] = []
        self.preempt_after_poll: dict[str, int] = {}
        self.poll_counts: dict[str, int] = {}
        self.drop_first_exec_ws: set[str] = set()
        self.drop_exec_counts: dict[str, int] = {}
        self.on_exec_script: Callable[[str, str, Path], tuple[int, bytes, bytes] | None] | None = (
            None
        )
        self.block_new_event: threading.Event | None = None
        self.new_started_event: threading.Event | None = None
        self.budget_probe_scripted: list[dict[str, Any]] = []
        self._lock = threading.Lock()

    def _map_remote(self, session: str, remote_path: str) -> Path:
        vm_root = self.vms[session]["root"]
        if remote_path.startswith(str(vm_root)):
            return Path(remote_path)
        cleaned = remote_path.lstrip("/")
        return vm_root / cleaned

    def popen(
        self,
        argv: Sequence[str],
        *,
        env: dict[str, str] | None = None,
        cwd: str | None = None,
        stdin: int | None = None,
        stdout: int | None = None,
        stderr: int | None = None,
        start_new_session: bool = False,
    ) -> Any:
        argv_list = list(argv)
        call_rec = {
            "argv": argv_list,
            "env": dict(env or {}),
            "start_new_session": start_new_session,
        }
        with self._lock:
            self.calls.append(call_rec)

        # Distinguish colab_budget.py vs colab invocations.
        if any("colab_budget.py" in tok for tok in argv_list):
            return self._handle_budget_cli(argv_list, env)
        return self._handle_colab_cli(argv_list, env)

    def _find_subcommand(
        self, argv: list[str], binary_marker: str
    ) -> tuple[list[str], str, list[str]]:
        idx = next(
            i for i, tok in enumerate(argv) if tok == binary_marker or tok.endswith(binary_marker)
        )
        rest = argv[idx + 1 :]
        global_flags: list[str] = []
        i = 0
        while i < len(rest):
            tok = rest[i]
            if tok.startswith("--"):
                global_flags.append(tok)
                if "=" not in tok and i + 1 < len(rest) and not rest[i + 1].startswith("-"):
                    global_flags.append(rest[i + 1])
                    i += 2
                    continue
                i += 1
                continue
            return global_flags, tok, rest[i + 1 :]
        raise AssertionError(f"No subcommand found in argv={argv}")

    def _handle_budget_cli(
        self, argv: list[str], env: dict[str, str] | None
    ) -> _FakeCompletedPopen:
        marker = next(tok for tok in argv if "colab_budget.py" in tok)
        _, subcmd, _subargs = self._find_subcommand(argv, marker)

        with self._lock:
            if self.budget_probe_scripted and subcmd == "log-probe":
                scripted = self.budget_probe_scripted.pop(0)
                if "balance_cu" in scripted:
                    self.balance_cu = float(scripted["balance_cu"])
                payload = dict(scripted)
                return _FakeCompletedPopen(
                    argv,
                    returncode=0,
                    stdout=(json.dumps(payload) + "\n").encode("utf-8"),
                    env=env,
                )

            active_count = sum(1 for vm in self.vms.values() if vm["alive"])
            if subcmd == "status":
                payload = {
                    "live": {
                        "balance_cu": self.balance_cu,
                        "rate_cu_hr": self.rate_cu_hr if active_count else 0.0,
                        "active_assignments": active_count,
                    },
                    "plan": {"reserve_ccu": self.reserve_ccu},
                    "sessions": {
                        "orphan_count": 0,
                        "tracked_names": [k for k, v in self.vms.items() if v["alive"]],
                    },
                    "estimated_hours_by_profile": [
                        {"profile": "T4", "rate_cu_hr": 1.13},
                        {"profile": "L4", "rate_cu_hr": 1.62},
                        {"profile": "A100", "rate_cu_hr": 5.35},
                    ],
                }
            elif subcmd == "log-start":
                payload = {
                    "event": "pre_flight",
                    "balance_cu": self.balance_cu,
                    "rate_cu_hr": self.rate_cu_hr,
                    "active_assignments": active_count,
                }
            elif subcmd == "log-probe":
                payload = {
                    "event": "active_probe",
                    "balance_cu": self.balance_cu,
                    "rate_cu_hr": self.rate_cu_hr,
                    "active_assignments": active_count,
                    "orphan_count": 0,
                }
            elif subcmd == "log-stop":
                payload = {
                    "event": "post_flight",
                    "balance_cu": self.balance_cu,
                    "active_assignments": active_count,
                    "orphan_detected": False,
                }
            else:
                payload = {"ok": True}
            return _FakeCompletedPopen(
                argv,
                returncode=0,
                stdout=(json.dumps(payload) + "\n").encode("utf-8"),
                env=env,
            )

    @staticmethod
    def _opt_value(args: list[str], *flags: str) -> str | None:
        for i, tok in enumerate(args):
            if tok in flags and i + 1 < len(args):
                return args[i + 1]
            for f in flags:
                if tok.startswith(f + "="):
                    return tok.split("=", 1)[1]
        return None

    @staticmethod
    def _positional_args(args: list[str], value_flags: set[str]) -> list[str]:
        out: list[str] = []
        i = 0
        while i < len(args):
            tok = args[i]
            if tok in value_flags:
                i += 2
                continue
            if tok.startswith("-"):
                i += 1
                continue
            out.append(tok)
            i += 1
        return out

    def _handle_colab_cli(self, argv: list[str], env: dict[str, str] | None) -> Any:
        _, subcmd, subargs = self._find_subcommand(argv, "colab")
        session = self._opt_value(subargs, "-s", "--session")

        if subcmd == "new":
            assert session is not None
            if self.block_new_event is not None:
                # Spawn a real sleeping child process in its own session so PGID kill is genuine.
                real_proc = _REAL_POPEN(
                    [sys.executable, "-c", "import time; time.sleep(30)"],
                    env=env,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    start_new_session=True,
                )
                self.real_children.append(real_proc)
                if self.new_started_event is not None:
                    self.new_started_event.set()
                return real_proc

            vm_root = self.root / f"vm_{session}"
            (vm_root / "content").mkdir(parents=True, exist_ok=True)
            with self._lock:
                self.vms[session] = {"root": vm_root, "alive": True, "jobs": {}}
            return _FakeCompletedPopen(
                argv,
                returncode=0,
                stdout=f"Created session {session}\n".encode(),
                env=env,
            )

        if subcmd == "stop":
            assert session is not None
            with self._lock:
                if session in self.vms:
                    self.vms[session]["alive"] = False
            return _FakeCompletedPopen(argv, returncode=0, stdout=b"Stopped\n", env=env)

        if subcmd == "sessions":
            with self._lock:
                lines = [
                    f"{name} | m-s-{idx} | Hardware: T4 | RUNNING"
                    for idx, (name, vm) in enumerate(self.vms.items())
                    if vm["alive"]
                ]
            out = ("\n".join(lines) + "\n") if lines else "No active sessions.\n"
            return _FakeCompletedPopen(argv, returncode=0, stdout=out.encode("utf-8"), env=env)

        if subcmd == "status":
            assert session is not None
            vm = self.vms.get(session)
            if vm is None or not vm["alive"]:
                return _FakeCompletedPopen(
                    argv,
                    returncode=1,
                    stderr=f"Session '{session}' not found\n".encode(),
                    env=env,
                )
            return _FakeCompletedPopen(
                argv,
                returncode=0,
                stdout=f"{session} RUNNING T4\n".encode(),
                env=env,
            )

        if subcmd == "upload":
            assert session is not None
            vm = self.vms.get(session)
            if vm is None or not vm["alive"]:
                return _FakeCompletedPopen(
                    argv, returncode=1, stderr=b"Session not found\n", env=env
                )
            pos = self._positional_args(subargs, {"-s", "--session"})
            local_src, remote_dst = Path(pos[0]), pos[1]
            data = local_src.read_bytes()
            if len(data) > 12 * 1024 * 1024:
                return _FakeCompletedPopen(
                    argv,
                    returncode=1,
                    stderr=b"HTTP 400: payload exceeds 12 MiB Contents API ceiling\n",
                    env=env,
                )
            dst_path = self._map_remote(session, remote_dst)
            dst_path.parent.mkdir(parents=True, exist_ok=True)
            dst_path.write_bytes(data)
            return _FakeCompletedPopen(argv, returncode=0, stdout=b"Uploaded\n", env=env)

        if subcmd == "download":
            assert session is not None
            vm = self.vms.get(session)
            if vm is None or not vm["alive"]:
                return _FakeCompletedPopen(
                    argv, returncode=1, stderr=b"Session not found\n", env=env
                )
            pos = self._positional_args(subargs, {"-s", "--session"})
            remote_src, local_dst = pos[0], Path(pos[1])
            src_path = self._map_remote(session, remote_src)
            if not src_path.is_file():
                return _FakeCompletedPopen(
                    argv, returncode=1, stderr=f"Missing {remote_src}\n".encode(), env=env
                )
            data = src_path.read_bytes()
            if len(data) > 12 * 1024 * 1024:
                return _FakeCompletedPopen(
                    argv,
                    returncode=1,
                    stderr=b"HTTP 400: download exceeds 12 MiB ceiling\n",
                    env=env,
                )
            local_dst.parent.mkdir(parents=True, exist_ok=True)
            local_dst.write_bytes(data)
            return _FakeCompletedPopen(argv, returncode=0, stdout=b"Downloaded\n", env=env)

        if subcmd == "exec":
            assert session is not None
            vm = self.vms.get(session)
            if vm is None or not vm["alive"]:
                return _FakeCompletedPopen(
                    argv,
                    returncode=1,
                    stderr=f"Session '{session}' not found (reclaimed/preempted)\n".encode(),
                    env=env,
                )
            script_file = self._opt_value(subargs, "-f", "--file")
            assert script_file is not None
            raw_code = Path(script_file).read_text(encoding="utf-8")

            # Optional test hook for custom remote execution simulation.
            if self.on_exec_script is not None:
                custom = self.on_exec_script(session, raw_code, vm["root"])
                if custom is not None:
                    c_rc, c_out, c_err = custom
                    return _FakeCompletedPopen(
                        argv, returncode=c_rc, stdout=c_out, stderr=c_err, env=env
                    )

            # Execute the helper Python script against vm_root/content mapped cleanly.
            vm_content = str(vm["root"] / "content")
            rewritten = raw_code.replace('"/content', f'"{vm_content}').replace(
                "'/content", f"'{vm_content}"
            )
            exec_rc, exec_out, exec_err = _real_run([sys.executable, "-c", rewritten], timeout=15.0)

            # Simulate WebSocket drop AFTER the remote kernel started executing!
            if session in self.drop_first_exec_ws:
                self.drop_exec_counts[session] = self.drop_exec_counts.get(session, 0) + 1
                if self.drop_exec_counts[session] == 1:
                    return _FakeCompletedPopen(
                        argv,
                        returncode=1,
                        stdout=b"",
                        stderr=b"Connection was lost while streaming IOPub\n",
                        env=env,
                    )

            # Simulate VM preemption after N polls if configured.
            if "state.json" in raw_code and session in self.preempt_after_poll:
                self.poll_counts[session] = self.poll_counts.get(session, 0) + 1
                if self.poll_counts[session] >= self.preempt_after_poll[session]:
                    vm["alive"] = False
                    return _FakeCompletedPopen(
                        argv,
                        returncode=1,
                        stdout=b"",
                        stderr=f"Session '{session}' not found: VM preempted\n".encode(),
                        env=env,
                    )

            return _FakeCompletedPopen(
                argv,
                returncode=exec_rc,
                stdout=exec_out,
                stderr=exec_err,
                env=env,
            )

        raise AssertionError(f"Unhandled fake colab subcommand: {subcmd} ({argv})")


def test_colab_connector_strips_agy_proxy_and_ca_env_vars(
    monkeypatch: pytest.MonkeyPatch,
    sandbox_tmp_dir: Path,
) -> None:
    assert len(AGY_STRIPPED_ENV_VARS) == 17
    for idx, var in enumerate(AGY_STRIPPED_ENV_VARS):
        monkeypatch.setenv(var, f"http://127.0.0.1:999{idx}/injected")

    sif_file = sandbox_tmp_dir / "google-colab-cli.sif"
    sif_file.write_text("fake-sif", encoding="utf-8")
    budget_file = sandbox_tmp_dir / "colab_budget.py"
    budget_file.write_text("print('{}')", encoding="utf-8")
    cfg_file = sandbox_tmp_dir / "colab_cfg.json"
    cfg_file.write_text("{}", encoding="utf-8")
    state_dir = sandbox_tmp_dir / "budget_state"

    monkeypatch.setenv("WEAVE_COLAB_SIF", str(sif_file))
    monkeypatch.setenv("WEAVE_COLAB_BUDGET_SCRIPT", str(budget_file))

    harness = _StatefulColabHarness(sandbox_tmp_dir / "vms")
    monkeypatch.setattr(subprocess, "Popen", harness.popen)

    cfg = ColabConfig(
        sif_path=None,
        budget_script=None,
        auth_mode="adc",
        state_dir=state_dir,
        config_path=cfg_file,
    )
    connector = ColabConnector(cfg)
    assert isinstance(connector, ComputeConnector)
    assert connector.sif_path == sif_file
    assert connector.budget_script == budget_file

    quote = connector.probe(ResourceSpec(backend="colab", gpu="T4"))
    assert quote.available is True
    assert quote.available_budget == pytest.approx(200.0)
    assert quote.estimated_burn_rate_per_hr == pytest.approx(1.13)

    handle = connector.provision(ResourceSpec(backend="colab", gpu="T4"), lease_id="lease-env")
    ref = connector.submit(
        handle,
        JobSpec(job_id="job-env", cmd=[sys.executable, "-c", "print('ok')"]),
    )
    _wait_until(lambda: connector.poll(ref).state == JobState.SUCCEEDED)
    connector.terminate(handle)

    assert len(harness.calls) >= 5
    for call in harness.calls:
        argv = call["argv"]
        env = call["env"]
        assert call["start_new_session"] is True
        for stripped in AGY_STRIPPED_ENV_VARS:
            assert stripped not in env

        if "colab" in argv:
            colab_idx = argv.index("colab")
            assert argv[:2] == ["apptainer", "exec"]
            assert str(sif_file) in argv[:colab_idx]
            # Global flags --auth and --config must precede the colab subcommand.
            sub_idx = next(
                i
                for i in range(colab_idx + 1, len(argv))
                if not argv[i].startswith("-") and argv[i - 1] not in {"--auth", "--config"}
            )
            global_slice = argv[colab_idx + 1 : sub_idx]
            assert any(tok == "--auth=adc" or tok == "--auth" for tok in global_slice)
            assert "--config" in global_slice
            if argv[sub_idx] == "exec":
                exec_slice = argv[sub_idx + 1 :]
                assert "--timeout" in exec_slice
                assert exec_slice[exec_slice.index("--timeout") + 1] == "0"

        if str(budget_file) in argv:
            b_idx = argv.index(str(budget_file))
            sub_idx = next(
                i
                for i in range(b_idx + 1, len(argv))
                if not argv[i].startswith("-")
                and argv[i - 1] not in {"--state-dir", "--auth", "--colab-config", "--colab-cmd"}
            )
            global_slice = argv[b_idx + 1 : sub_idx]
            assert "--state-dir" in global_slice
            assert "--auth" in global_slice or "--auth=adc" in global_slice


def test_colab_connector_registers_popen_and_kills_pgid_on_request_stop_mid_provision(
    monkeypatch: pytest.MonkeyPatch,
    sandbox_tmp_dir: Path,
) -> None:
    sif_file = sandbox_tmp_dir / "colab.sif"
    sif_file.write_text("sif", encoding="utf-8")
    budget_file = sandbox_tmp_dir / "colab_budget.py"
    budget_file.write_text("{}", encoding="utf-8")

    harness = _StatefulColabHarness(sandbox_tmp_dir / "vms")
    harness.block_new_event = threading.Event()
    harness.new_started_event = threading.Event()
    monkeypatch.setattr(subprocess, "Popen", harness.popen)

    connector = ColabConnector(ColabConfig(sif_path=sif_file, budget_script=budget_file))
    errors: list[BaseException] = []

    def _run_provision() -> None:
        try:
            connector.provision(ResourceSpec(backend="colab", gpu="T4"), lease_id="lease-mid")
        except BaseException as exc:
            errors.append(exc)

    prov_thread = threading.Thread(target=_run_provision, daemon=True)
    prov_thread.start()

    assert harness.new_started_event.wait(timeout=4.0)
    assert len(harness.real_children) == 1
    blocking_proc = harness.real_children[0]
    assert blocking_proc.poll() is None
    assert connector.process_registry.active_pids() == [blocking_proc.pid]
    assert bool(connector._session_pending)
    assert not bool(connector._session_active)

    # Trigger request_stop() mid-provision from another thread.
    killed_count = connector.request_stop(grace_s=0.2)
    assert killed_count >= 1
    prov_thread.join(timeout=4.0)
    assert not prov_thread.is_alive()
    assert blocking_proc.poll() is not None
    assert errors and isinstance(errors[0], ConnectorCancelledError)

    # Post-cancel download MUST be skipped without spawning colab download.
    pending_handle = WorkerHandle(
        lease_id="lease-mid",
        backend="colab",
        worker_ref="colab:lease-mid",
        gpu_shape="T4",
        work_dir="/content/weave",
    )
    with pytest.raises(ConnectorCancelledError):
        connector.stage_out(pending_handle, "/content/out.bin", sandbox_tmp_dir / "out.bin")
    assert not any("download" in c["argv"] for c in harness.calls)

    # Terminate() STILL runs colab stop + log-stop even when _session_active was never set!
    before_calls = len(harness.calls)
    connector.terminate(pending_handle)
    teardown_calls = harness.calls[before_calls:]
    assert any("stop" in c["argv"] for c in teardown_calls)
    assert any("log-stop" in c["argv"] for c in teardown_calls)


def test_colab_watchdog_single_probe_triggers_budget_stop_without_double_probing(
    monkeypatch: pytest.MonkeyPatch,
    sandbox_tmp_dir: Path,
) -> None:
    sif_file = sandbox_tmp_dir / "colab.sif"
    sif_file.write_text("sif", encoding="utf-8")
    budget_file = sandbox_tmp_dir / "colab_budget.py"
    budget_file.write_text("{}", encoding="utf-8")

    # Case 1: balance <= reserve_ccu trips stop after exact single probe per tick.
    harness = _StatefulColabHarness(sandbox_tmp_dir / "vms1", initial_balance=50.0)
    harness.budget_probe_scripted = [
        {"balance_cu": 35.0, "rate_cu_hr": 5.35, "active_assignments": 1},
        {"balance_cu": 20.0, "rate_cu_hr": 5.35, "active_assignments": 1},
    ]
    monkeypatch.setattr(subprocess, "Popen", harness.popen)

    cfg = ColabConfig(
        sif_path=sif_file,
        budget_script=budget_file,
        reserve_ccu=20.0,
        max_ccu=100.0,
        watchdog_interval_s=0.05,
    )
    connector = ColabConnector(cfg)
    handle = connector.provision(ResourceSpec(backend="colab", gpu="T4"), lease_id="lease-wd1")

    calls_before_tick1 = len(harness.calls)
    tripped1 = connector.watchdog_tick(handle)
    tick1_budget_calls = [
        c["argv"] for c in harness.calls[calls_before_tick1:] if str(budget_file) in c["argv"]
    ]
    assert tripped1 is False
    assert len(tick1_budget_calls) == 1  # MUST be 1, never both log-probe and status!
    assert "log-probe" in tick1_budget_calls[0]
    assert "status" not in tick1_budget_calls[0]

    calls_before_tick2 = len(harness.calls)
    tripped2 = connector.watchdog_tick(handle)
    tick2_calls = harness.calls[calls_before_tick2:]
    tick2_probes = [
        c["argv"]
        for c in tick2_calls
        if str(budget_file) in c["argv"] and ("log-probe" in c["argv"] or "status" in c["argv"])
    ]
    assert tripped2 is True
    assert len(tick2_probes) == 1
    assert connector.is_stop_requested is True
    assert any("stop" in c["argv"] for c in tick2_calls)
    assert any("log-stop" in c["argv"] for c in tick2_calls)

    # Case 2: spent_ccu >= max_ccu trips stop even when balance > reserve_ccu.
    harness2 = _StatefulColabHarness(sandbox_tmp_dir / "vms2", initial_balance=200.0)
    harness2.budget_probe_scripted = [
        {"balance_cu": 197.0, "rate_cu_hr": 5.35, "active_assignments": 1},
        {"balance_cu": 195.0, "rate_cu_hr": 5.35, "active_assignments": 1},
    ]
    monkeypatch.setattr(subprocess, "Popen", harness2.popen)

    trips: list[str] = []
    cfg2 = ColabConfig(
        sif_path=sif_file,
        budget_script=budget_file,
        reserve_ccu=20.0,
        max_ccu=5.0,
        watchdog_interval_s=0.05,
        auto_watchdog=True,
    )
    connector2 = ColabConnector(cfg2)
    handle2 = connector2.provision(ResourceSpec(backend="colab", gpu="A100"), lease_id="lease-wd2")
    calls_after_prov2 = len(harness2.calls)
    connector2.start_watchdog(handle2, interval_s=0.04, on_trip=trips.append)
    _wait_until(lambda: len(trips) >= 1, timeout_s=4.0)
    connector2.stop_watchdog(handle2.lease_id)
    assert connector2.is_stop_requested is True
    probe_calls = [
        c["argv"]
        for c in harness2.calls[calls_after_prov2:]
        if str(budget_file) in c["argv"] and ("log-probe" in c["argv"] or "status" in c["argv"])
    ]
    assert len(probe_calls) == 2  # Exactly 1 probe per tick (spent 3.0 then 5.0 >= 5.0).


def test_colab_connector_uses_chunked_upload_and_download_above_10mb_and_caches_dataset_by_sha256(
    monkeypatch: pytest.MonkeyPatch,
    sandbox_tmp_dir: Path,
) -> None:
    sif_file = sandbox_tmp_dir / "colab.sif"
    sif_file.write_text("sif", encoding="utf-8")

    harness = _StatefulColabHarness(sandbox_tmp_dir / "vms")
    monkeypatch.setattr(subprocess, "Popen", harness.popen)

    # Use deterministic incompressible data > 10 MiB so compressed archive also exceeds 10 MiB.
    connector = ColabConnector(
        ColabConfig(
            sif_path=sif_file,
            budget_script=None,
            staging_root=sandbox_tmp_dir / "stage_tmp",
        )
    )
    handle = connector.provision(ResourceSpec(backend="colab", gpu="T4"), lease_id="lease-chunk")

    data_dir = sandbox_tmp_dir / "dataset_dir"
    data_dir.mkdir()
    rng_bytes = os.urandom(11 * 1024 * 1024)
    (data_dir / "train.bin").write_bytes(rng_bytes)
    (data_dir / "meta.json").write_text('{"n": 100}\n', encoding="utf-8")
    ds_sha = hash_directory_tree(data_dir)

    calls_before_upload = len(harness.calls)
    manifest1 = connector.stage_in(
        handle,
        data_dir,
        "/content/data/train",
        cache_sha256=ds_sha,
    )
    upload_calls_1 = [
        c["argv"] for c in harness.calls[calls_before_upload:] if "upload" in c["argv"]
    ]
    assert manifest1.cached_hit is False
    assert manifest1.sha256 == ds_sha
    assert manifest1.chunk_count >= 2
    assert len(upload_calls_1) == manifest1.chunk_count + 1  # N chunks + manifest.sha256

    # Second stage_in with same cache_sha256 hits remote cache with 0 uploads!
    calls_before_cache_hit = len(harness.calls)
    manifest2 = connector.stage_in(
        handle,
        data_dir,
        "/content/data/train_copy",
        cache_sha256=ds_sha,
    )
    upload_calls_2 = [
        c["argv"] for c in harness.calls[calls_before_cache_hit:] if "upload" in c["argv"]
    ]
    assert manifest2.cached_hit is True
    assert manifest2.sha256 == ds_sha
    assert upload_calls_2 == []

    # Verify cached copy on simulated VM matches exact directory SHA-256.
    vm_cache_dir = harness._map_remote(
        handle.worker_ref, f"/content/.weave_cache/datasets/{ds_sha}"
    )
    vm_copy_dir = harness._map_remote(handle.worker_ref, "/content/data/train_copy")
    assert hash_directory_tree(vm_cache_dir) == ds_sha
    assert hash_directory_tree(vm_copy_dir) == ds_sha

    # stage_out on > 10 MiB remote artifact must chunk-download <= 12 MiB parts and verify SHA-256.
    calls_before_download = len(harness.calls)
    out_dir = sandbox_tmp_dir / "downloaded_dir"
    verified = connector.stage_out(handle, "/content/data/train", out_dir)
    download_calls = [
        c["argv"] for c in harness.calls[calls_before_download:] if "download" in c["argv"]
    ]
    assert verified.verified is True
    assert verified.sha256 == ds_sha
    assert verified.chunk_count >= 2
    assert len(download_calls) == verified.chunk_count + 1
    assert hash_directory_tree(out_dir) == ds_sha

    # Symlink rejection on stage_in.
    bad_dir = sandbox_tmp_dir / "bad_sym"
    bad_dir.mkdir()
    (bad_dir / "escape").symlink_to("/etc/passwd")
    with pytest.raises(SymlinkViolationError):
        connector.stage_in(handle, bad_dir, "/content/bad")

    connector.terminate(handle)


def test_colab_connector_recovers_detached_job_after_websocket_disconnect(
    monkeypatch: pytest.MonkeyPatch,
    sandbox_tmp_dir: Path,
) -> None:
    sif_file = sandbox_tmp_dir / "colab.sif"
    sif_file.write_text("sif", encoding="utf-8")

    harness = _StatefulColabHarness(sandbox_tmp_dir / "vms")
    monkeypatch.setattr(subprocess, "Popen", harness.popen)

    connector = ColabConnector(ColabConfig(sif_path=sif_file))
    handle = connector.provision(ResourceSpec(backend="colab", gpu="T4"), lease_id="lease-ws")

    # Simulate WebSocket dropping during initial `colab exec` launch AFTER supervisor starts!
    harness.drop_first_exec_ws.add(handle.worker_ref)

    job = JobSpec(
        job_id="job-ws-1",
        cmd=[
            sys.executable,
            "-c",
            (
                "import sys, time; "
                "sys.stdout.write('step 1 loss=0.91\\n'); sys.stdout.flush(); "
                "time.sleep(0.25); "
                "sys.stdout.write('step 2 loss=0.42\\n'); sys.stdout.flush()"
            ),
        ],
    )
    ref = connector.submit(handle, job)
    assert ref.state_path is not None
    assert ref.log_path is not None

    # poll() reconnects cleanly and observes RUNNING -> SUCCEEDED while reading byte-offset logs.
    first_status = connector.poll(ref)
    assert first_status.state in {JobState.RUNNING, JobState.SUCCEEDED}

    _wait_until(lambda: connector.poll(ref).state == JobState.SUCCEEDED, timeout_s=5.0)
    final_status = connector.poll(ref)
    assert final_status.state == JobState.SUCCEEDED
    assert final_status.exit_code == 0

    chunk1, off1 = connector.tail_logs(ref, offset=0, max_bytes=12)
    chunk2, off2 = connector.tail_logs(ref, offset=off1, max_bytes=4096)
    combined = (chunk1 + chunk2).decode("utf-8")
    assert off1 == len(chunk1)
    assert off2 == len(chunk1) + len(chunk2)
    assert "step 1 loss=0.91" in combined
    assert "step 2 loss=0.42" in combined

    connector.terminate(handle)


def test_colab_connector_periodic_checkpoint_mirror_survives_vm_preemption_and_auto_resumes_from_local_mirror(  # noqa: E501
    monkeypatch: pytest.MonkeyPatch,
    sandbox_tmp_dir: Path,
) -> None:
    sif_file = sandbox_tmp_dir / "colab.sif"
    sif_file.write_text("sif", encoding="utf-8")
    budget_file = sandbox_tmp_dir / "colab_budget.py"
    budget_file.write_text("{}", encoding="utf-8")

    harness = _StatefulColabHarness(sandbox_tmp_dir / "vms", initial_balance=120.0)
    monkeypatch.setattr(subprocess, "Popen", harness.popen)

    connector = ColabConnector(
        ColabConfig(
            sif_path=sif_file,
            budget_script=budget_file,
            reserve_ccu=20.0,
            checkpoint_sync_interval_s=0.05,
            checkpoint_mirror_keep_last=2,
            max_preempt_retries=2,
            staging_root=sandbox_tmp_dir / "stage",
        )
    )

    local_ckpt = sandbox_tmp_dir / "workspace" / "ckpt"
    mirror_archive = sandbox_tmp_dir / "mirrors" / "job-preempt"
    recorded_mirrors: list[CheckpointMirrorRecord] = []
    seen_attempts: list[tuple[int, str | None]] = []

    def _job_factory(attempt: int, resume_dir: Path | None) -> JobSpec:
        seen_attempts.append((attempt, str(resume_dir) if resume_dir is not None else None))
        if attempt == 0:
            # Emit checkpoint v1 cleanly, then write partial .tmp file before VM gets reclaimed!
            code = (
                "import os, time; from pathlib import Path; "
                "ckpt = Path('/content/work/checkpoints'); "
                "ckpt.mkdir(parents=True, exist_ok=True); "
                "tmp = ckpt / 'weights.pt.tmp'; tmp.write_bytes(b'v1-verified-weights'); "
                "os.replace(tmp, ckpt / 'weights.pt'); "
                "(ckpt / 'step.txt').write_text('100', encoding='utf-8'); "
                "time.sleep(0.25); "
                "(ckpt / 'weights.pt.part').write_bytes(b'corrupt-v2-in-flight'); "
                "time.sleep(10.0)"
            )
        else:
            # Replacement VM must see WEAVE_RESUME_DIR populated with verified v1 weights!
            code = (
                "import os; from pathlib import Path; "
                "rdir = Path(os.environ['WEAVE_RESUME_DIR']); "
                "assert (rdir / 'weights.pt').read_bytes() == b'v1-verified-weights'; "
                "assert (rdir / 'step.txt').read_text(encoding='utf-8') == '100'; "
                "ckpt = Path('/content/work/checkpoints'); "
                "(ckpt / 'step.txt').write_text('200', encoding='utf-8')"
            )
        return JobSpec(
            job_id=f"job-preempt-a{attempt}",
            cmd=[sys.executable, "-c", code],
            cwd="/content/work",
            checkpoint_dir="/content/work/checkpoints",
        )

    # Trigger VM preemption on attempt 0 right after first mirror succeeds & 2nd poll happens.
    def _intercept_exec(session: str, code: str, vm_root: Path) -> tuple[int, bytes, bytes] | None:
        if session.endswith("-0") and "state.json" in code and len(recorded_mirrors) >= 1:
            harness.poll_counts[session] = harness.poll_counts.get(session, 0) + 1
            if harness.poll_counts[session] >= 2:
                harness.vms[session]["alive"] = False
                return (
                    1,
                    b"",
                    f"Session '{session}' not found: preempted by host\n".encode(),
                )
        return None

    harness.on_exec_script = _intercept_exec

    handle_final, _ref_final, status_final = connector.run_with_preemption_resume(
        ResourceSpec(backend="colab", gpu="T4"),
        _job_factory,
        lease_id_prefix="lease-pre",
        local_checkpoint_dir=local_ckpt,
        mirror_archive_dir=mirror_archive,
        remote_checkpoint_dir="/content/work/checkpoints",
        checkpoint_sync_interval_s=0.05,
        max_preempt_retries=2,
        poll_interval_s=0.05,
        on_mirror=recorded_mirrors.append,
    )

    assert status_final.state == JobState.SUCCEEDED
    assert len(seen_attempts) == 2
    assert seen_attempts[0][0] == 0
    assert seen_attempts[1][0] == 1
    assert seen_attempts[1][1] == str(local_ckpt)
    assert len(recorded_mirrors) >= 2
    assert (local_ckpt / "weights.pt").read_bytes() == b"v1-verified-weights"
    assert (local_ckpt / "step.txt").read_text(encoding="utf-8") == "200"
    assert not (local_ckpt / "weights.pt.part").exists()

    # Verify algorithmic failure (non-zero exit on live VM) is NOT misclassified as PREEMPTED.
    fail_job = JobSpec(
        job_id="job-algo-fail",
        cmd=[sys.executable, "-c", "import sys; sys.exit(2)"],
        cwd="/content/work",
    )
    _, _, fail_status = connector.run_with_preemption_resume(
        ResourceSpec(backend="colab", gpu="T4"),
        fail_job,
        lease_id_prefix="lease-fail",
        local_checkpoint_dir=sandbox_tmp_dir / "fail_ckpt",
        mirror_archive_dir=sandbox_tmp_dir / "fail_mirrors",
        remote_checkpoint_dir="/content/work/checkpoints",
        checkpoint_sync_interval_s=0.05,
        max_preempt_retries=2,
        poll_interval_s=0.05,
    )
    assert fail_status.state == JobState.FAILED
    assert fail_status.preempted is False
    assert fail_status.exit_code == 2

    # Verify budget ceiling blocks replacement VM provisioning fail-closed.
    harness.balance_cu = 20.0  # == reserve_ccu
    with pytest.raises(CapacityUnavailableError):
        connector.run_with_preemption_resume(
            ResourceSpec(backend="colab", gpu="T4"),
            fail_job,
            lease_id_prefix="lease-budget-block",
            local_checkpoint_dir=sandbox_tmp_dir / "blk_ckpt",
            mirror_archive_dir=sandbox_tmp_dir / "blk_mirrors",
            remote_checkpoint_dir="/content/work/checkpoints",
            reserve_budget=20.0,
        )

    # Verify WorkerPreemptedError when retries exhausted (max_preempt_retries=0).
    harness.balance_cu = 120.0

    def _always_preempt(session: str, code: str, vm_root: Path) -> tuple[int, bytes, bytes] | None:
        if "state.json" in code:
            harness.vms[session]["alive"] = False
            return 1, b"", b"Session not found (preempted)\n"
        return None

    harness.on_exec_script = _always_preempt
    with pytest.raises(WorkerPreemptedError):
        connector.run_with_preemption_resume(
            ResourceSpec(backend="colab", gpu="T4"),
            JobSpec(
                job_id="job-pre-exhaust",
                cmd=[sys.executable, "-c", "import time; time.sleep(5)"],
            ),
            lease_id_prefix="lease-exhaust",
            local_checkpoint_dir=sandbox_tmp_dir / "exh_ckpt",
            mirror_archive_dir=sandbox_tmp_dir / "exh_mirrors",
            remote_checkpoint_dir="/content/work/checkpoints",
            checkpoint_sync_interval_s=0.05,
            max_preempt_retries=0,
            poll_interval_s=0.05,
        )

    connector.terminate(handle_final)


def test_ssh_connector_builds_controlmaster_rsync_and_detached_supervisor_commands_with_periodic_mirror(  # noqa: E501
    monkeypatch: pytest.MonkeyPatch,
    sandbox_tmp_dir: Path,
) -> None:
    remote_fs = sandbox_tmp_dir / "ssh_remote_fs"
    remote_fs.mkdir(parents=True)
    key_file = sandbox_tmp_dir / "id_ed25519"
    key_file.write_text("dummy-key", encoding="utf-8")
    ctrl_dir = sandbox_tmp_dir / "ssh_ctrl"

    recorded_cmds: list[list[str]] = []

    def _fake_ssh_rsync_popen(
        argv: Sequence[str],
        *,
        env: dict[str, str] | None = None,
        cwd: str | None = None,
        stdin: int | None = None,
        stdout: int | None = None,
        stderr: int | None = None,
        start_new_session: bool = False,
    ) -> Any:
        argv_list = list(argv)
        recorded_cmds.append(argv_list)
        assert start_new_session is True

        exe = Path(argv_list[0]).name
        if exe == "ssh":
            # Support ControlMaster check/exit (`-O exit` / `-O check`) cleanly.
            if "-O" in argv_list:
                return _FakeCompletedPopen(argv_list, returncode=0, stdout=b"", env=env)
            remote_cmd = argv_list[-1]

            class _StdinEchoPopen(_FakeCompletedPopen):
                def communicate(
                    self, input: bytes | None = None, timeout: float | None = None
                ) -> tuple[bytes, bytes]:
                    if "python3 -" in remote_cmd and input is not None:
                        rc, out, err = _real_run(
                            [sys.executable, "-"], input_bytes=input, timeout=15.0
                        )
                        self.returncode = rc
                        return out, err
                    rc, out, err = _real_run(remote_cmd, shell=True, timeout=15.0)
                    self.returncode = rc
                    return out, err

            return _StdinEchoPopen(argv_list, env=env)

        if exe == "rsync":
            # Execute local copy simulating rsync between remote_fs and local paths.
            import fnmatch
            import shutil

            excludes: list[str] = []
            for idx, tok in enumerate(argv_list):
                if tok == "--exclude" and idx + 1 < len(argv_list):
                    excludes.append(argv_list[idx + 1])
                elif tok.startswith("--exclude="):
                    excludes.append(tok.split("=", 1)[1])

            src_arg, dst_arg = argv_list[-2], argv_list[-1]
            src_local = Path(src_arg.split(":", 1)[1] if ":" in src_arg else src_arg)
            dst_local = Path(dst_arg.split(":", 1)[1] if ":" in dst_arg else dst_arg)

            def _ignore(_dir: str, names: list[str]) -> set[str]:
                return {n for n in names if any(fnmatch.fnmatch(n, pat) for pat in excludes)}

            if src_local.is_dir():
                if dst_local.exists():
                    shutil.rmtree(dst_local)
                shutil.copytree(src_local, dst_local, ignore=_ignore)
            else:
                dst_local.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src_local, dst_local)
            return _FakeCompletedPopen(argv_list, returncode=0, stdout=b"", env=env)

        raise AssertionError(f"Unexpected executable: {argv_list}")

    monkeypatch.setattr(subprocess, "Popen", _fake_ssh_rsync_popen)

    target = SshTarget(
        host="gpu-node.internal",
        user="researcher",
        port=2222,
        identity_file=key_file,
        remote_root=str(remote_fs),
        control_dir=ctrl_dir,
        checkpoint_sync_interval_s=0.05,
        staging_root=sandbox_tmp_dir / "ssh_stage",
    )
    connector = SshConnector(target)
    assert isinstance(connector, ComputeConnector)

    quote = connector.probe(ResourceSpec(backend="ssh", gpu="A100"))
    assert quote.available is True

    handle = connector.provision(ResourceSpec(backend="ssh", gpu="A100"), lease_id="lease-ssh-1")

    local_src = sandbox_tmp_dir / "code_dir"
    local_src.mkdir()
    (local_src / "train.py").write_text("print('hi')\n", encoding="utf-8")
    src_sha = hash_directory_tree(local_src)

    st_manifest = connector.stage_in(
        handle, local_src, f"{handle.work_dir}/src", cache_sha256=src_sha
    )
    assert st_manifest.cached_hit is False
    assert st_manifest.sha256 == src_sha

    # Second stage_in with same cache_sha256 hits remote cache with zero rsync calls.
    before_hit = len(recorded_cmds)
    st_hit = connector.stage_in(
        handle, local_src, f"{handle.work_dir}/src_cached", cache_sha256=src_sha
    )
    assert st_hit.cached_hit is True
    assert not any(Path(c[0]).name == "rsync" for c in recorded_cmds[before_hit:])

    # Submit detached supervisor job that emits checkpoint and log output.
    ckpt_remote = f"{handle.work_dir}/checkpoints"
    job = JobSpec(
        job_id="job-ssh-1",
        cmd=[
            sys.executable,
            "-c",
            (
                "import os, sys, time; from pathlib import Path; "
                f"c = Path({ckpt_remote!r}); c.mkdir(parents=True, exist_ok=True); "
                "t = c / 'model.bin.tmp'; t.write_bytes(b'ssh-ckpt-v1'); "
                "os.replace(t, c / 'model.bin'); "
                "(c / 'ignored.part').write_bytes(b'partial'); "
                "sys.stdout.write('ssh-line-1\\n'); sys.stdout.flush(); "
                "time.sleep(0.25); "
                "sys.stdout.write('ssh-line-2\\n'); sys.stdout.flush()"
            ),
        ],
        cwd=handle.work_dir,
        checkpoint_dir=ckpt_remote,
    )
    ref = connector.submit(handle, job)

    local_mirror = sandbox_tmp_dir / "ssh_mirror_target"
    mirror_archive = sandbox_tmp_dir / "ssh_mirror_archive"
    mirrors: list[CheckpointMirrorRecord] = []
    mirror_worker = connector.create_checkpoint_mirror_worker(
        handle,
        ckpt_remote,
        local_mirror,
        mirror_archive,
        interval_s=0.05,
        job_id=job.job_id,
        on_mirror=mirrors.append,
    )
    mirror_worker.start()
    try:
        _wait_until(lambda: len(mirrors) >= 1, timeout_s=5.0)
        _wait_until(lambda: connector.poll(ref).state == JobState.SUCCEEDED, timeout_s=5.0)
    finally:
        mirror_worker.stop()

    assert (local_mirror / "model.bin").read_bytes() == b"ssh-ckpt-v1"
    assert not (local_mirror / "ignored.part").exists()

    log1, off1 = connector.tail_logs(ref, offset=0, max_bytes=11)
    log2, _ = connector.tail_logs(ref, offset=off1, max_bytes=4096)
    assert "ssh-line-1" in (log1 + log2).decode("utf-8")
    assert "ssh-line-2" in (log1 + log2).decode("utf-8")

    # Isolated eval dir helpers + clean_remote_pgids + stage_out.
    eval_dir = connector.prepare_isolated_eval_dir(handle, eval_id=42)
    assert Path(eval_dir).is_dir()
    connector.clean_remote_pgids(handle)
    connector.remove_remote_dir(handle, eval_dir)
    assert not Path(eval_dir).exists()

    out_ckpt = sandbox_tmp_dir / "ssh_stage_out"
    verified_out = connector.stage_out(handle, ckpt_remote, out_ckpt)
    assert verified_out.verified is True
    assert (out_ckpt / "model.bin").read_bytes() == b"ssh-ckpt-v1"

    hb = connector.heartbeat(handle)
    assert hb.alive is True

    connector.terminate(handle)

    ssh_cmds = [c for c in recorded_cmds if Path(c[0]).name == "ssh"]
    rsync_cmds = [c for c in recorded_cmds if Path(c[0]).name == "rsync"]
    assert ssh_cmds and rsync_cmds
    for cmd in ssh_cmds:
        joined = " ".join(cmd)
        assert "ControlMaster=auto" in joined
        assert "ControlPersist=120" in joined
        assert "ServerAliveInterval=30" in joined
        assert "BatchMode=yes" in joined
        assert "-p 2222" in joined
        assert str(key_file) in joined
    for cmd in rsync_cmds:
        assert "--partial" in cmd
        assert "--append-verify" not in cmd
        assert "-e" in cmd
        e_arg = cmd[cmd.index("-e") + 1]
        assert "ControlMaster=auto" in e_arg
        assert "ControlPersist=120" in e_arg
        assert "ServerAliveInterval=30" in e_arg

    # Corrupted rsync stage_out must fail closed without touching existing destination.
    existing_file = sandbox_tmp_dir / "keep_existing.bin"
    existing_file.write_bytes(b"trusted-local-bytes")

    def _corrupt_rsync_popen(
        argv: Sequence[str],
        *,
        env: dict[str, str] | None = None,
        cwd: str | None = None,
        stdin: int | None = None,
        stdout: int | None = None,
        stderr: int | None = None,
        start_new_session: bool = False,
    ) -> Any:
        argv_list = list(argv)
        if Path(argv_list[0]).name == "rsync":
            dst_arg = argv_list[-1]
            dst_local = Path(dst_arg.split(":", 1)[1] if ":" in dst_arg else dst_arg)
            dst_local.parent.mkdir(parents=True, exist_ok=True)
            dst_local.write_bytes(b"corrupted-by-network")
            return _FakeCompletedPopen(argv_list, returncode=0, stdout=b"", env=env)
        return _fake_ssh_rsync_popen(
            argv,
            env=env,
            cwd=cwd,
            stdin=stdin,
            stdout=stdout,
            stderr=stderr,
            start_new_session=start_new_session,
        )

    handle2 = connector.provision(ResourceSpec(backend="ssh", gpu="A100"), lease_id="lease-ssh-2")
    remote_good = Path(handle2.work_dir) / "good.bin"
    remote_good.write_bytes(b"expected-remote-bytes")
    monkeypatch.setattr(subprocess, "Popen", _corrupt_rsync_popen)
    with pytest.raises(SyncIntegrityError):
        connector.stage_out(handle2, str(remote_good), existing_file)
    assert existing_file.read_bytes() == b"trusted-local-bytes"
    connector.terminate(handle2)


def test_colab_connector_single_file_chunking_eval_isolation_and_absent_asset_discovery(
    monkeypatch: pytest.MonkeyPatch,
    sandbox_tmp_dir: Path,
) -> None:
    # Verify absent default assets do NOT fail connector initialization or entry-point loading.
    monkeypatch.delenv("WEAVE_COLAB_SIF", raising=False)
    monkeypatch.delenv("WEAVE_COLAB_BUDGET_SCRIPT", raising=False)
    monkeypatch.setattr(colab_mod, "DEFAULT_COLAB_SIF", sandbox_tmp_dir / "missing.sif")
    monkeypatch.setattr(
        colab_mod, "DEFAULT_COLAB_BUDGET_SCRIPT", sandbox_tmp_dir / "missing_budget.py"
    )
    monkeypatch.setattr("shutil.which", lambda _name: None)

    bare = get_connector("colab")
    assert isinstance(bare, ColabConnector)
    assert bare.sif_path is None
    assert bare.budget_script is None
    quote_unavail = bare.probe(ResourceSpec(backend="colab", gpu="T4"))
    assert quote_unavail.available is False

    ssh_bare = get_connector("ssh")
    assert isinstance(ssh_bare, SshConnector)
    assert ssh_bare.probe(ResourceSpec(backend="ssh")).available is False

    # Now verify single >10 MiB file upload/download + isolated eval dir helpers + heartbeat.
    sif_file = sandbox_tmp_dir / "colab.sif"
    sif_file.write_text("sif", encoding="utf-8")
    harness = _StatefulColabHarness(sandbox_tmp_dir / "vms")
    monkeypatch.setattr(subprocess, "Popen", harness.popen)

    connector = ColabConnector(
        ColabConfig(sif_path=sif_file, staging_root=sandbox_tmp_dir / "stage")
    )
    handle = connector.provision(ResourceSpec(backend="colab", gpu="T4"), lease_id="lease-eval")
    assert connector.heartbeat(handle).alive is True

    big_file = sandbox_tmp_dir / "big_ckpt.pt"
    big_bytes = os.urandom(11 * 1024 * 1024)
    big_file.write_bytes(big_bytes)

    up_manifest = connector.stage_in(handle, big_file, "/content/models/big_ckpt.pt")
    assert up_manifest.chunk_count >= 2

    restored_file = sandbox_tmp_dir / "restored_big_ckpt.pt"
    down_manifest = connector.stage_out(handle, "/content/models/big_ckpt.pt", restored_file)
    assert down_manifest.verified is True
    assert down_manifest.chunk_count >= 2
    assert restored_file.is_file()
    assert restored_file.read_bytes() == big_bytes

    eval_dir = connector.prepare_isolated_eval_dir(handle, eval_id=7)
    mapped_eval_dir = harness._map_remote(handle.worker_ref, eval_dir)
    assert mapped_eval_dir.is_dir()
    assert (mapped_eval_dir.stat().st_mode & 0o777) == 0o700
    assert connector.clean_remote_pgids(handle) == 0

    with pytest.raises(PathContainmentError):
        connector.remove_remote_dir(handle, "/content")
    with pytest.raises(ValueError):
        connector.remove_remote_dir(handle, handle.work_dir)

    connector.remove_remote_dir(handle, eval_dir)
    assert not mapped_eval_dir.exists()
    connector.terminate(handle)
    assert connector.heartbeat(handle).preempted is True


def test_colab_sessions_table_parsing_double_slash_guard_ssh_trailing_slash_cache_and_resume_cleanup(  # noqa: E501
    monkeypatch: pytest.MonkeyPatch,
    sandbox_tmp_dir: Path,
) -> None:
    # 1. Double-slash collapse prevents bypassing protected roots or work_dir guards.
    assert validate_remote_path("//content") == "/content"
    assert validate_remote_path("//content/weave") == "/content/weave"
    assert validate_remote_path("//") == "/"

    sif_file = sandbox_tmp_dir / "colab.sif"
    sif_file.write_text("sif", encoding="utf-8")
    harness = _StatefulColabHarness(sandbox_tmp_dir / "vms")
    monkeypatch.setattr(subprocess, "Popen", harness.popen)

    connector = ColabConnector(
        ColabConfig(sif_path=sif_file, staging_root=sandbox_tmp_dir / "stage")
    )
    h_guard = connector.provision(ResourceSpec(backend="colab", gpu="T4"), lease_id="lease-g")
    with pytest.raises(PathContainmentError):
        connector.remove_remote_dir(h_guard, "//content")
    with pytest.raises(ValueError):
        connector.remove_remote_dir(h_guard, "//content/weave")
    connector.terminate(h_guard)

    # 2. _session_still_listed parses Rich box tables, rejects prefix matches, and handles rc != 0.
    sessions_outputs: list[tuple[int, str, str]] = [
        (0, "┌──────────┬──────────┐\n│ weave-10 │ m-s-10   │\n└──────────┴──────────┘\n", ""),
        (0, "┌──────────┬──────────┐\n│ weave-1  │ m-s-1    │\n└──────────┴──────────┘\n", ""),
        (1, "", "transient network timeout"),
        (1, "", "Session 'weave-1' not found"),
    ]

    def _fake_sessions_run_cli(
        argv: Sequence[str],
        *,
        allow_during_stop: bool = False,
        timeout_s: float | None = None,
    ) -> tuple[int, str, str]:
        return sessions_outputs.pop(0)

    with monkeypatch.context() as mp:
        mp.setattr(connector, "_run_cli", _fake_sessions_run_cli)
        assert connector._session_still_listed("weave-1") is False  # prefix weave-10 no match
        assert connector._session_still_listed("weave-1") is True  # box-drawn │ weave-1 │
        assert connector._session_still_listed("weave-1") is True  # transient rc != 0 -> True
        assert connector._session_still_listed("weave-1") is False  # preempt pattern -> False

    # 3. SshConnector.stage_in single-file cache_sha256 hit with trailing '/' -> <dir>/<file>.
    remote_fs = sandbox_tmp_dir / "ssh_remote"
    remote_fs.mkdir()
    single_file = sandbox_tmp_dir / "weights.bin"
    single_bytes = b"single-file-payload-bytes"
    single_file.write_bytes(single_bytes)
    single_sha = hashlib.sha256(single_bytes).hexdigest()

    ssh_cmds: list[list[str]] = []

    def _fake_ssh_popen(
        argv: Sequence[str],
        *,
        env: dict[str, str] | None = None,
        cwd: str | None = None,
        stdin: int | None = None,
        stdout: int | None = None,
        stderr: int | None = None,
        start_new_session: bool = False,
    ) -> Any:
        argv_list = list(argv)
        ssh_cmds.append(argv_list)
        exe = Path(argv_list[0]).name
        if exe == "ssh":
            if "-O" in argv_list:
                return _FakeCompletedPopen(argv_list, returncode=0, stdout=b"", env=env)
            remote_cmd = argv_list[-1]

            class _StdinPopen(_FakeCompletedPopen):
                def communicate(
                    self, input: bytes | None = None, timeout: float | None = None
                ) -> tuple[bytes, bytes]:
                    if "python3 -" in remote_cmd and input is not None:
                        rc, out, err = _real_run([sys.executable, "-"], input_bytes=input)
                        self.returncode = rc
                        return out, err
                    return b"", b""

            return _StdinPopen(argv_list, env=env)
        if exe == "rsync":
            import shutil

            src_arg, dst_arg = argv_list[-2], argv_list[-1]
            src_local = Path(src_arg.split(":", 1)[1] if ":" in src_arg else src_arg)
            dst_local = Path(dst_arg.split(":", 1)[1] if ":" in dst_arg else dst_arg)
            dst_local.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_local, dst_local)
            return _FakeCompletedPopen(argv_list, returncode=0, stdout=b"", env=env)
        raise AssertionError(argv_list)

    monkeypatch.setattr(subprocess, "Popen", _fake_ssh_popen)
    ssh_conn = SshConnector(
        SshTarget(
            host="gpu.internal",
            remote_root=str(remote_fs),
            control_dir=sandbox_tmp_dir / "ctrl",
            staging_root=sandbox_tmp_dir / "ssh_stage",
        )
    )
    h_ssh = ssh_conn.provision(ResourceSpec(backend="ssh", gpu="T4"), lease_id="lease-sf")
    m1 = ssh_conn.stage_in(
        h_ssh, single_file, f"{h_ssh.work_dir}/first/weights.bin", cache_sha256=single_sha
    )
    assert m1.cached_hit is False
    cmds_before_hit = len(ssh_cmds)
    m2 = ssh_conn.stage_in(
        h_ssh, single_file, f"{h_ssh.work_dir}/trailing_dir/", cache_sha256=single_sha
    )
    assert m2.cached_hit is True
    assert m2.remote_path == f"{h_ssh.work_dir}/trailing_dir/weights.bin"
    assert Path(m2.remote_path).is_file()
    assert Path(m2.remote_path).read_bytes() == single_bytes
    assert not any(Path(c[0]).name == "rsync" for c in ssh_cmds[cmds_before_hit:])
    ssh_conn.terminate(h_ssh)

    # 4. run_with_preemption_resume: cleanup on submit failure, retry on WorkerPreemptedError,
    #    and pre-flight budget check even when budget_script is None & budget_check_fn is None.
    monkeypatch.setattr(subprocess, "Popen", harness.popen)
    conn4 = ColabConnector(ColabConfig(sif_path=sif_file, budget_script=None))
    terminated_ids: list[str] = []
    orig_terminate = conn4.terminate

    def _spy_terminate(h: WorkerHandle) -> None:
        terminated_ids.append(h.lease_id)
        orig_terminate(h)

    monkeypatch.setattr(conn4, "terminate", _spy_terminate)

    # 4a. Non-preemption failure during submit() MUST call terminate() and not leak VM.
    def _boom_submit(h: WorkerHandle, job: JobSpec) -> Any:
        raise ConnectorError("unexpected submit failure")

    with monkeypatch.context() as mp:
        mp.setattr(conn4, "submit", _boom_submit)
        with pytest.raises(ConnectorError, match="unexpected submit failure"):
            conn4.run_with_preemption_resume(
                ResourceSpec(backend="colab", gpu="T4"),
                JobSpec(job_id="job-boom", cmd=[sys.executable, "-c", "print(1)"]),
                lease_id_prefix="lease-boom",
                local_checkpoint_dir=sandbox_tmp_dir / "boom_ckpt",
                mirror_archive_dir=sandbox_tmp_dir / "boom_mir",
                remote_checkpoint_dir="/content/work/ckpt",
            )
    assert terminated_ids == ["lease-boom-0"]
    assert conn4.list_leases() == []

    # 4b. WorkerPreemptedError during submit() triggers preemption retry & terminates old lease.
    terminated_ids.clear()
    submit_calls = 0
    orig_submit = ColabConnector.submit

    def _flaky_submit(h: WorkerHandle, job: JobSpec) -> Any:
        nonlocal submit_calls
        submit_calls += 1
        if submit_calls == 1:
            raise WorkerPreemptedError("preempted during submit")
        return orig_submit(conn4, h, job)

    with monkeypatch.context() as mp:
        mp.setattr(conn4, "submit", _flaky_submit)
        h_ok, _, st_ok = conn4.run_with_preemption_resume(
            ResourceSpec(backend="colab", gpu="T4"),
            JobSpec(job_id="job-pre-sub", cmd=[sys.executable, "-c", "print('ok')"]),
            lease_id_prefix="lease-presub",
            local_checkpoint_dir=sandbox_tmp_dir / "presub_ckpt",
            mirror_archive_dir=sandbox_tmp_dir / "presub_mir",
            remote_checkpoint_dir="/content/work/ckpt",
            checkpoint_sync_interval_s=0.05,
            max_preempt_retries=1,
            poll_interval_s=0.05,
        )
    assert st_ok.state == JobState.SUCCEEDED
    assert submit_calls == 2
    assert "lease-presub-0" in terminated_ids
    orig_terminate(h_ok)

    # 4c. Pre-flight budget check runs when reserve_budget/max_budget is set without budget_script.
    probe_calls: list[ResourceSpec] = []

    def _probe_without_script(spec: ResourceSpec) -> CapacityQuote:
        probe_calls.append(spec)
        return CapacityQuote(backend="colab", available=True, available_budget=15.0)

    monkeypatch.setattr(conn4, "probe", _probe_without_script)
    with pytest.raises(CapacityUnavailableError, match="reserve"):
        conn4.run_with_preemption_resume(
            ResourceSpec(backend="colab", gpu="T4"),
            JobSpec(job_id="job-res", cmd=[sys.executable, "-c", "print(1)"]),
            lease_id_prefix="lease-res",
            local_checkpoint_dir=sandbox_tmp_dir / "res_ckpt",
            mirror_archive_dir=sandbox_tmp_dir / "res_mir",
            remote_checkpoint_dir="/content/work/ckpt",
            reserve_budget=20.0,
        )
    assert len(probe_calls) == 1


def test_final_review_ssh_rsync_delete_rlock_and_colab_chunked_single_file_remote_path(
    sandbox_tmp_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import shutil

    # 1. I3: SshConnector has RLock, passes --delete on directory stage_in (removing stale remote
    #    files so warm-host SHA-256 verification succeeds), and omits --delete on single-file sync.
    remote_fs = sandbox_tmp_dir / "ssh_del_remote"
    remote_fs.mkdir(parents=True, exist_ok=True)
    rsync_invocations: list[list[str]] = []

    def _fake_ssh_del_popen(
        argv: Sequence[str],
        *,
        env: dict[str, str] | None = None,
        stdin: Any = None,
        stdout: Any = None,
        stderr: Any = None,
        **kwargs: Any,
    ) -> Any:
        argv_list = list(argv)
        exe = Path(argv_list[0]).name
        if exe == "ssh":
            if "-O" in argv_list and "exit" in argv_list:
                return _FakeCompletedPopen(argv_list, returncode=0, stdout=b"", env=env)

            class _StdinPopen(_FakeCompletedPopen):
                def communicate(
                    self, input: bytes | None = None, timeout: float | None = None
                ) -> tuple[bytes, bytes]:
                    rc, out, err = _real_run([sys.executable, "-"], input_bytes=input)
                    self.returncode = rc
                    return out, err

            return _StdinPopen(argv_list, env=env)
        if exe == "rsync":
            rsync_invocations.append(argv_list)
            src_arg, dst_arg = argv_list[-2], argv_list[-1]
            src_local = Path(src_arg.split(":", 1)[1] if ":" in src_arg else src_arg)
            dst_local = Path(dst_arg.split(":", 1)[1] if ":" in dst_arg else dst_arg)
            if src_arg.endswith("/") and "--delete" in argv_list and dst_local.exists():
                shutil.rmtree(dst_local)
            if src_local.is_dir():
                shutil.copytree(src_local, dst_local, dirs_exist_ok=True)
            else:
                dst_local.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src_local, dst_local)
            return _FakeCompletedPopen(argv_list, returncode=0, stdout=b"", env=env)
        raise AssertionError(argv_list)

    monkeypatch.setattr(subprocess, "Popen", _fake_ssh_del_popen)
    ssh_conn = SshConnector(
        SshTarget(
            host="gpu.internal",
            remote_root=str(remote_fs),
            control_dir=sandbox_tmp_dir / "ssh_del_ctrl",
            staging_root=sandbox_tmp_dir / "ssh_del_stage",
        )
    )
    assert hasattr(ssh_conn, "_lock")
    ws_src = sandbox_tmp_dir / "ws_sync"
    ws_src.mkdir()
    (ws_src / "keep.py").write_text("x = 1\n", encoding="utf-8")
    (ws_src / "old.py").write_text("y = 2\n", encoding="utf-8")

    h_ssh = ssh_conn.provision(ResourceSpec(backend="ssh", gpu="T4"), lease_id="lease-del")
    try:
        ssh_conn.stage_in(h_ssh, ws_src, h_ssh.work_dir)
        assert "--delete" in rsync_invocations[-1]
        assert (Path(h_ssh.work_dir) / "old.py").is_file()

        # Delete local file and re-stage -> must delete remote stale file & pass SHA-256 check!
        (ws_src / "old.py").unlink()
        ssh_conn.stage_in(h_ssh, ws_src, h_ssh.work_dir)
        assert "--delete" in rsync_invocations[-1]
        assert not (Path(h_ssh.work_dir) / "old.py").exists()

        # Single-file stage_in must NOT pass --delete.
        ssh_conn.stage_in(h_ssh, ws_src / "keep.py", f"{h_ssh.work_dir}/single_copy.py")
        assert "--delete" not in rsync_invocations[-1]
    finally:
        ssh_conn.terminate(h_ssh)

    # 2. I3: ColabConnector chunked (>chunk_threshold_bytes) single-file stage_in to trailing '/'
    #    returns remote_path == effective_dst (with filename appended).
    harness = _StatefulColabHarness(sandbox_tmp_dir / "colab_bigfile_env")
    sif_file = sandbox_tmp_dir / "fake_big.sif"
    sif_file.write_text("sif", encoding="utf-8")
    monkeypatch.setattr(subprocess, "Popen", harness.popen)

    colab_conn = ColabConnector(
        ColabConfig(
            sif_path=sif_file,
            budget_script=None,
            chunk_threshold_bytes=128,
            max_chunk_bytes=256,
            staging_root=sandbox_tmp_dir / "colab_big_stage",
        )
    )
    big_file = sandbox_tmp_dir / "weights_large.bin"
    big_file.write_bytes(b"W" * 512)
    h_colab = colab_conn.provision(ResourceSpec(backend="colab", gpu="T4"), lease_id="lease-bigf")
    try:
        manifest = colab_conn.stage_in(h_colab, big_file, "/content/drop_dir/")
        assert manifest.remote_path == "/content/drop_dir/weights_large.bin"
        assert harness._map_remote(h_colab.worker_ref, manifest.remote_path).is_file()
    finally:
        colab_conn.terminate(h_colab)


def test_colab_reserve_floor_takes_max_of_policy_and_account_plan(
    sandbox_tmp_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sif_file = sandbox_tmp_dir / "colab_floor.sif"
    sif_file.write_text("sif", encoding="utf-8")
    budget_file = sandbox_tmp_dir / "colab_budget.py"
    budget_file.write_text("{}", encoding="utf-8")

    # Account plan floor is 50.0 CCU. A weaker policy floor (10.0) MUST NOT lower it!
    harness = _StatefulColabHarness(sandbox_tmp_dir / "vms_floor1", initial_balance=45.0)
    harness.reserve_ccu = 50.0
    monkeypatch.setattr(subprocess, "Popen", harness.popen)

    weak_policy_conn = ColabConnector(
        ColabConfig(
            sif_path=sif_file,
            budget_script=budget_file,
            reserve_ccu=10.0,
            max_ccu=100.0,
        )
    )
    with pytest.raises(CapacityUnavailableError, match=r"50\.00"):
        weak_policy_conn.provision(ResourceSpec(backend="colab", gpu="T4"), lease_id="lease-f1")

    # Watchdog tick also enforces max(policy_floor=10.0, plan_floor=50.0) == 50.0
    harness2 = _StatefulColabHarness(sandbox_tmp_dir / "vms_floor2", initial_balance=80.0)
    harness2.reserve_ccu = 50.0
    harness2.budget_probe_scripted = [
        {
            "balance_cu": 45.0,
            "rate_cu_hr": 5.35,
            "active_assignments": 1,
            "plan": {"reserve_ccu": 50.0},
        },
    ]
    monkeypatch.setattr(subprocess, "Popen", harness2.popen)
    weak_wd_conn = ColabConnector(
        ColabConfig(
            sif_path=sif_file,
            budget_script=budget_file,
            reserve_ccu=10.0,
            max_ccu=100.0,
        )
    )
    handle2 = weak_wd_conn.provision(ResourceSpec(backend="colab", gpu="T4"), lease_id="lease-f2")
    assert weak_wd_conn.watchdog_tick(handle2, reserve_ccu=10.0) is True
    assert weak_wd_conn.is_stop_requested is True

    # Conversely, a stricter policy floor (200.0 > plan 50.0) tightens the floor to 200.0
    harness3 = _StatefulColabHarness(sandbox_tmp_dir / "vms_floor3", initial_balance=150.0)
    harness3.reserve_ccu = 50.0
    monkeypatch.setattr(subprocess, "Popen", harness3.popen)
    strict_policy_conn = ColabConnector(
        ColabConfig(
            sif_path=sif_file,
            budget_script=budget_file,
            reserve_ccu=200.0,
            max_ccu=25.0,
        )
    )
    with pytest.raises(CapacityUnavailableError, match=r"200\.00"):
        strict_policy_conn.provision(ResourceSpec(backend="colab", gpu="T4"), lease_id="lease-f3")

    # And run_with_preemption_resume enforces max(reserve_budget=10.0, plan=50.0) == 50.0
    harness4 = _StatefulColabHarness(sandbox_tmp_dir / "vms_floor4", initial_balance=45.0)
    harness4.reserve_ccu = 50.0
    monkeypatch.setattr(subprocess, "Popen", harness4.popen)
    resume_conn = ColabConnector(
        ColabConfig(
            sif_path=sif_file,
            budget_script=budget_file,
            reserve_ccu=10.0,
            max_ccu=100.0,
        )
    )
    with pytest.raises(CapacityUnavailableError, match=r"50\.00"):
        resume_conn.run_with_preemption_resume(
            ResourceSpec(backend="colab", gpu="T4"),
            JobSpec(job_id="j-floor", cmd=["python3", "-c", "print(1)"]),
            local_checkpoint_dir=sandbox_tmp_dir / "ckpt_floor",
            mirror_archive_dir=sandbox_tmp_dir / "mir_floor",
            remote_checkpoint_dir="/content/ckpt",
            reserve_budget=10.0,
        )


def test_colab_logical_cache_key_timeout_retry_and_session_serialization(
    sandbox_tmp_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify logical dataset cache_sha256 hits, timeout retries, and per-session serialization."""
    sif_file = sandbox_tmp_dir / "fake.sif"
    sif_file.write_text("sif\n", encoding="utf-8")
    budget_file = sandbox_tmp_dir / "colab_budget.py"
    budget_file.write_text("# budget\n", encoding="utf-8")

    harness = _StatefulColabHarness(sandbox_tmp_dir / "vms_cache_retry", initial_balance=100.0)
    monkeypatch.setattr(subprocess, "Popen", harness.popen)

    connector = ColabConnector(
        ColabConfig(
            sif_path=sif_file,
            budget_script=budget_file,
            staging_root=sandbox_tmp_dir / "stage_cache_retry",
            control_timeout_s=30.0,
            poll_interval_s=5.0,
        )
    )
    assert connector.recommended_poll_interval_s == pytest.approx(5.0)
    handle = connector.provision(ResourceSpec(backend="colab", gpu="L4"), lease_id="lease-cr")

    # 1. Logical cache_sha256 (e.g. aggregate dataset_sha256) differs from hash_directory_tree(dir)
    #    must still produce a remote cache hit with 0 re-uploads on subsequent stage_in calls.
    data_dir = sandbox_tmp_dir / "public_train"
    data_dir.mkdir()
    (data_dir / "train.parquet").write_bytes(b"parquet-bytes" * 64)
    actual_dir_sha = hash_directory_tree(data_dir)
    logical_dataset_sha = "a" * 64
    assert logical_dataset_sha != actual_dir_sha

    m1 = connector.stage_in(
        handle,
        data_dir,
        "/content/weave/data/train",
        cache_sha256=logical_dataset_sha,
    )
    assert m1.cached_hit is False
    assert m1.sha256 == actual_dir_sha

    calls_before_hit = len(harness.calls)
    m2 = connector.stage_in(
        handle,
        data_dir,
        "/content/weave/data/train",
        cache_sha256=logical_dataset_sha,
    )
    uploads_on_hit = [
        c["argv"] for c in harness.calls[calls_before_hit:] if "upload" in c["argv"]
    ]
    assert m2.cached_hit is True
    assert m2.sha256 == actual_dir_sha
    assert uploads_on_hit == []

    # 2. _exec_marked_json retries automatically when _run_cli hits a transient timeout.
    orig_run_cli = connector._run_cli
    seen_timeouts: list[float | None] = []

    def _flaky_run_cli(
        argv: Sequence[str],
        *,
        allow_during_stop: bool = False,
        timeout_s: float | None = None,
    ) -> tuple[int, str, str]:
        seen_timeouts.append(timeout_s)
        if len(seen_timeouts) == 1:
            raise ConnectorError(f"Colab CLI timed out after {timeout_s}s: {list(argv)}")
        return orig_run_cli(argv, allow_during_stop=allow_during_stop, timeout_s=timeout_s)

    with monkeypatch.context() as mp:
        mp.setattr(connector, "_run_cli", _flaky_run_cli)
        res = connector._exec_marked_json(
            handle.worker_ref,
            "import json; print('WEAVE_JSON:' + json.dumps({'ok': True}), flush=True)",
        )
    assert res == {"ok": True}
    assert len(seen_timeouts) == 2
    assert seen_timeouts[0] == pytest.approx(30.0)

    # 3. Concurrent _run_colab_exec_script calls on the same session are serialized.
    overlap_detected = False
    in_flight = 0
    in_flight_lock = threading.Lock()

    def _slow_run_cli(
        argv: Sequence[str],
        *,
        allow_during_stop: bool = False,
        timeout_s: float | None = None,
    ) -> tuple[int, str, str]:
        nonlocal overlap_detected, in_flight
        with in_flight_lock:
            in_flight += 1
            if in_flight > 1:
                overlap_detected = True
        try:
            time.sleep(0.08)
            return orig_run_cli(argv, allow_during_stop=allow_during_stop, timeout_s=timeout_s)
        finally:
            with in_flight_lock:
                in_flight -= 1

    with monkeypatch.context() as mp:
        mp.setattr(connector, "_run_cli", _slow_run_cli)
        t1 = threading.Thread(
            target=connector._exec_marked_json,
            args=(
                handle.worker_ref,
                "import json; print('WEAVE_JSON:' + json.dumps({'n': 1}), flush=True)",
            ),
        )
        t2 = threading.Thread(
            target=connector._exec_marked_json,
            args=(
                handle.worker_ref,
                "import json; print('WEAVE_JSON:' + json.dumps({'n': 2}), flush=True)",
            ),
        )
        t1.start()
        t2.start()
        t1.join(timeout=5.0)
        t2.join(timeout=5.0)
    assert overlap_detected is False


def test_colab_watchdog_multi_session_ccu_isolation_trip_surface_and_detached_keepalive(
    monkeypatch: pytest.MonkeyPatch,
    sandbox_tmp_dir: Path,
) -> None:
    """Multi-session balance drops must not trip max_ccu; detached jobs send keepalives."""
    sif_file = sandbox_tmp_dir / "colab.sif"
    sif_file.write_text("sif", encoding="utf-8")
    budget_file = sandbox_tmp_dir / "colab_budget.py"
    budget_file.write_text("{}", encoding="utf-8")

    # 1. Multi-session overlap (active_assignments=2): unrelated session drains 100.3 CCU
    # from account balance while this lab's own L4 only ran briefly (prior_spend=32.3 < 100.0).
    harness = _StatefulColabHarness(sandbox_tmp_dir / "vms_multi", initial_balance=1544.57)
    harness.budget_probe_scripted = [
        # Account balance dropped 100.3 CCU from another session -> MUST NOT trip max_ccu.
        {
            "balance_cu": 1444.27,
            "rate_cu_hr": 12.32,
            "active_assignments": 2,
            "session_listed": True,
        },
        # Sibling session finishes (active_assignments drops 2 -> 1): initial - balance is
        # still contaminated with sibling burn, so sticky concurrent isolation MUST NOT trip!
        {
            "balance_cu": 1441.50,
            "rate_cu_hr": 2.73,
            "active_assignments": 1,
            "session_listed": True,
        },
        # Still multi-session/sticky, but account balance hits reserve_ccu=50.0 -> MUST trip!
        {
            "balance_cu": 49.50,
            "rate_cu_hr": 2.73,
            "active_assignments": 1,
            "session_listed": True,
        },
    ]
    monkeypatch.setattr(subprocess, "Popen", harness.popen)

    trips: list[str] = []
    cfg = ColabConfig(
        sif_path=sif_file,
        budget_script=budget_file,
        max_ccu=100.0,
        reserve_ccu=50.0,
        watchdog_interval_s=180.0,
        keepalive_interval_s=0.06,
    )
    assert cfg.watchdog_interval_s == 180.0
    connector = ColabConnector(cfg)
    connector.configure_callbacks(
        on_budget_trip=trips.append,
        prior_spend_fn=lambda _lid: 32.30,
    )
    handle = connector.provision(ResourceSpec(backend="colab", gpu="L4"), lease_id="lease-multi1")

    # Tick 1: account dropped 100.3 CCU, but active_assignments=2 -> uses prior + accrued (~32.3).
    assert connector.watchdog_tick(handle) is False
    assert connector.is_stop_requested is False
    assert connector.budget_tripped_reason is None

    # Tick 2: sibling session ends (2 -> 1); sticky isolation still prevents false max_ccu trip!
    assert connector.watchdog_tick(handle) is False
    assert connector.is_stop_requested is False
    assert connector.budget_tripped_reason is None

    # 2. Detached job sends periodic keepalives while running, then stops on terminal poll.
    ref = connector.submit(
        handle,
        JobSpec(
            job_id="job-ka",
            cmd=[sys.executable, "-c", "import time; time.sleep(0.25)"],
            cwd="/content/weave",
            detach=True,
        ),
    )
    calls_after_submit = len(harness.calls)
    _wait_until(
        lambda: any(
            "exec" in c["argv"] for c in harness.calls[calls_after_submit:]
        ),
        timeout_s=3.0,
    )
    # Wait for detached job to complete and verify poll() stops the keepalive cleanly.
    _wait_until(
        lambda: connector.poll(ref).state == JobState.SUCCEEDED,
        timeout_s=5.0,
    )
    assert handle.lease_id not in connector._keepalive_threads

    # Tick 2: reserve floor breached even under multi-session -> trips stop & surfaces exact reason!
    assert connector.watchdog_tick(handle) is True
    assert connector.is_stop_requested is True
    assert connector.budget_tripped_reason is not None
    assert "reserve_ccu" in connector.budget_tripped_reason
    # Subsequent poll() & CLI calls must surface the real trip reason rather than opaque stop error.
    cancelled_status = connector.poll(ref)
    assert cancelled_status.state == JobState.CANCELLED
    assert cancelled_status.error is not None
    assert "reserve_ccu" in cancelled_status.error
    with pytest.raises(ConnectorCancelledError, match="reserve_ccu"):
        connector.tail_logs(ref)

    # 3. External preemption (2 consecutive session_listed=False) stops watchdog cleanly.
    harness2 = _StatefulColabHarness(sandbox_tmp_dir / "vms_missing", initial_balance=500.0)
    harness2.budget_probe_scripted = [
        {"balance_cu": 499.0, "active_assignments": 1, "session_listed": False},
        {"balance_cu": 498.0, "active_assignments": 1, "session_listed": False},
    ]
    monkeypatch.setattr(subprocess, "Popen", harness2.popen)
    conn2 = ColabConnector(
        ColabConfig(
            sif_path=sif_file,
            budget_script=budget_file,
            max_ccu=100.0,
            reserve_ccu=50.0,
            keepalive_interval_s=0.0,
        )
    )
    handle2 = conn2.provision(ResourceSpec(backend="colab", gpu="L4"), lease_id="lease-gone")
    assert conn2.watchdog_tick(handle2) is False
    assert conn2.watchdog_tick(handle2) is False
    assert conn2.is_stop_requested is False
    assert handle2.lease_id not in conn2._watchdog_threads

    # 4. Background start_watchdog fires daemon on_budget_trip when own lab spend >= max_ccu.
    harness3 = _StatefulColabHarness(sandbox_tmp_dir / "vms_own_cap", initial_balance=500.0)
    harness3.budget_probe_scripted = [
        {"balance_cu": 490.0, "active_assignments": 2, "session_listed": True},
    ]
    monkeypatch.setattr(subprocess, "Popen", harness3.popen)
    daemon_trips: list[str] = []
    conn3 = ColabConnector(
        ColabConfig(
            sif_path=sif_file,
            budget_script=budget_file,
            max_ccu=100.0,
            reserve_ccu=50.0,
            watchdog_interval_s=0.03,
            keepalive_interval_s=0.0,
        )
    )
    conn3.configure_callbacks(
        on_budget_trip=daemon_trips.append,
        prior_spend_fn=lambda _lid: 100.5,
    )
    handle3 = conn3.provision(ResourceSpec(backend="colab", gpu="L4"), lease_id="lease-cap")
    conn3.start_watchdog(handle3)
    _wait_until(lambda: len(daemon_trips) == 1, timeout_s=3.0)
    conn3.stop_watchdog(handle3.lease_id)
    assert "max_ccu" in daemon_trips[0]
    assert conn3.is_stop_requested is True


def test_colab_watchdog_respects_over_budget_exempt_while_enforcing_reserve(
    sandbox_tmp_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Host-only allow_over_budget eval handles waive max_ccu but still enforce reserve_ccu."""
    sif_file = sandbox_tmp_dir / "colab.sif"
    sif_file.write_bytes(b"sif")
    budget_file = sandbox_tmp_dir / "colab_budget.py"
    budget_file.write_text("# mock\n", encoding="utf-8")

    harness = _StatefulColabHarness(sandbox_tmp_dir / "vms_over_budget", initial_balance=500.0)
    harness.budget_probe_scripted = [
        {"balance_cu": 495.0, "active_assignments": 1, "session_listed": True},
        {"balance_cu": 49.0, "active_assignments": 1, "session_listed": True},
    ]
    monkeypatch.setattr(subprocess, "Popen", harness.popen)

    conn = ColabConnector(
        ColabConfig(
            sif_path=sif_file,
            budget_script=budget_file,
            max_ccu=100.0,
            reserve_ccu=50.0,
            keepalive_interval_s=0.0,
        )
    )
    conn.configure_callbacks(prior_spend_fn=lambda _lid: 100.5)
    handle = conn.provision(ResourceSpec(backend="colab", gpu="L4"), lease_id="lease-ood-over")
    handle = handle.model_copy(update={"metadata": {**handle.metadata, "allow_over_budget": True}})

    # Tick 1: prior_spend=100.5 > max_ccu=100.0, but allow_over_budget=True -> must NOT trip.
    assert conn.watchdog_tick(handle) is False
    assert conn.is_stop_requested is False

    # Tick 2: account balance 49.0 <= reserve_ccu 50.0 -> MUST still trip immediately!
    assert conn.watchdog_tick(handle) is True
    assert conn.is_stop_requested is True
    assert conn.budget_tripped_reason is not None
    assert "reserve_ccu" in conn.budget_tripped_reason


def test_ssh_connector_concurrent_leases_refcount_control_master_and_atomic_cache(
    sandbox_tmp_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """SSH ControlMaster exits ONLY on last lease teardown; concurrent cache stage_in is atomic."""
    import shutil
    from concurrent.futures import ThreadPoolExecutor

    remote_fs = sandbox_tmp_dir / "ssh_concurrent_remote"
    remote_fs.mkdir(parents=True, exist_ok=True)
    ssh_exit_calls: list[list[str]] = []
    rsync_calls: list[list[str]] = []
    calls_lock = threading.Lock()

    def _fake_ssh_popen(
        argv: Sequence[str],
        *,
        env: dict[str, str] | None = None,
        stdin: Any = None,
        stdout: Any = None,
        stderr: Any = None,
        **kwargs: Any,
    ) -> Any:
        argv_list = list(argv)
        exe = Path(argv_list[0]).name
        if exe == "ssh":
            if "-O" in argv_list and "exit" in argv_list:
                with calls_lock:
                    ssh_exit_calls.append(argv_list)
                return _FakeCompletedPopen(argv_list, returncode=0, stdout=b"", env=env)

            class _StdinPopen(_FakeCompletedPopen):
                def communicate(
                    self, input: bytes | None = None, timeout: float | None = None
                ) -> tuple[bytes, bytes]:
                    rc, out, err = _real_run([sys.executable, "-"], input_bytes=input)
                    self.returncode = rc
                    return out, err

            return _StdinPopen(argv_list, env=env)
        if exe == "rsync":
            with calls_lock:
                rsync_calls.append(argv_list)
            src_arg, dst_arg = argv_list[-2], argv_list[-1]
            src_local = Path(src_arg.split(":", 1)[1] if ":" in src_arg else src_arg)
            dst_local = Path(dst_arg.split(":", 1)[1] if ":" in dst_arg else dst_arg)
            if src_arg.endswith("/") and "--delete" in argv_list and dst_local.exists():
                shutil.rmtree(dst_local)
            if src_local.is_dir():
                shutil.copytree(src_local, dst_local, dirs_exist_ok=True)
            else:
                dst_local.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src_local, dst_local)
            return _FakeCompletedPopen(argv_list, returncode=0, stdout=b"", env=env)
        raise AssertionError(argv_list)

    monkeypatch.setattr(subprocess, "Popen", _fake_ssh_popen)
    ssh_conn = SshConnector(
        SshTarget(
            host="gpu.internal",
            remote_root=str(remote_fs),
            control_dir=sandbox_tmp_dir / "ssh_conc_ctrl",
            staging_root=sandbox_tmp_dir / "ssh_conc_stage",
        )
    )

    h1 = ssh_conn.provision(ResourceSpec(backend="ssh", gpu="L4"), lease_id="lease-b1")
    h2 = ssh_conn.provision(ResourceSpec(backend="ssh", gpu="L4"), lease_id="lease-b2")

    # Concurrent stage_in of the SAME cached dataset across both leases must NOT corrupt cache
    # or fail with FileExistsError; second branch should observe a clean cache hit.
    ds_dir = sandbox_tmp_dir / "shared_ds"
    ds_dir.mkdir()
    (ds_dir / "train.parquet").write_bytes(b"dataset-bytes-0123456789" * 64)
    (ds_dir / "meta.json").write_text('{"rows": 64}\n', encoding="utf-8")
    ds_sha = hash_directory_tree(ds_dir)

    gate = threading.Barrier(2)

    def _stage_branch(handle: WorkerHandle, rel: str) -> Any:
        gate.wait(timeout=5.0)
        return ssh_conn.stage_in(
            handle,
            ds_dir,
            f"{handle.work_dir}/{rel}",
            cache_sha256=ds_sha,
        )

    with ThreadPoolExecutor(max_workers=2) as pool:
        f1 = pool.submit(_stage_branch, h1, "data/train")
        f2 = pool.submit(_stage_branch, h2, "data/train")
        m1 = f1.result(timeout=15.0)
        m2 = f2.result(timeout=15.0)

    assert m1.sha256 == ds_sha
    assert m2.sha256 == ds_sha
    assert hash_directory_tree(Path(h1.work_dir) / "data" / "train") == ds_sha
    assert hash_directory_tree(Path(h2.work_dir) / "data" / "train") == ds_sha
    assert {m1.cached_hit, m2.cached_hit} == {False, True}
    assert len(rsync_calls) == 1

    # Terminating lease 1 MUST NOT execute `ssh -O exit` while lease 2 is still active!
    ssh_conn.terminate(h1)
    assert ssh_exit_calls == []
    assert [h.lease_id for h in ssh_conn.list_leases()] == ["lease-b2"]

    # Terminating lease 2 (the final active lease) MUST execute `ssh -O exit`!
    ssh_conn.terminate(h2)
    assert len(ssh_exit_calls) == 1
    assert ssh_conn.list_leases() == []


def test_colab_provision_uses_dedicated_provision_timeout_above_command_timeout(
    sandbox_tmp_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`colab new` must use provision_timeout_s (>= 300s default) so colab-cli retries finish."""
    sif_file = sandbox_tmp_dir / "colab.sif"
    sif_file.write_bytes(b"sif")
    budget_file = sandbox_tmp_dir / "colab_budget.py"
    budget_file.write_text("# mock\n", encoding="utf-8")

    harness = _StatefulColabHarness(sandbox_tmp_dir / "vms_prov_timeout", initial_balance=500.0)
    monkeypatch.setattr(subprocess, "Popen", harness.popen)

    conn = ColabConnector(
        ColabConfig(
            sif_path=sif_file,
            budget_script=budget_file,
            command_timeout_s=180.0,
            keepalive_interval_s=0.0,
        )
    )
    assert conn.config.provision_timeout_s >= 300.0

    observed_timeouts: list[tuple[list[str], float | None]] = []
    orig_run_cli = conn._run_cli

    def _recording_run_cli(
        argv: Sequence[str],
        *,
        allow_during_stop: bool = False,
        timeout_s: float | None = None,
    ) -> tuple[int, str, str]:
        observed_timeouts.append((list(argv), timeout_s))
        return orig_run_cli(argv, allow_during_stop=allow_during_stop, timeout_s=timeout_s)

    monkeypatch.setattr(conn, "_run_cli", _recording_run_cli)
    handle = conn.provision(ResourceSpec(backend="colab", gpu="A100"), lease_id="lease-prov-to")
    assert handle.lease_id == "lease-prov-to"

    new_calls = [to for argv, to in observed_timeouts if "new" in argv]
    assert len(new_calls) == 1
    assert new_calls[0] is not None
    assert new_calls[0] >= 300.0


_JUPYTER_HTTP_503_TRACEBACK = (
    'Traceback (most recent call last)\n'
    '  File "/usr/local/lib/python3.13/site-packages/jupyter_kernel_client/manager.py", line 45\n'
    '    self.log.warning("Kernel not found at: %s", self.kernel_url)\n'
    '    response.raise_for_status()\n'
    "HTTPError: 503 Server Error: Service Unavailable for url: "
    "https://8080-gpu-l4-s-demo.prod.r.colab.dev/api/kernels/abc-123\n"
)


def test_colab_poll_retries_transient_http_503_with_kernel_not_found_traceback(
    sandbox_tmp_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Transient HTTP 503 poll blip with 'Kernel not found' traceback context must retry."""
    sif_file = sandbox_tmp_dir / "colab.sif"
    sif_file.write_bytes(b"sif")
    budget_file = sandbox_tmp_dir / "colab_budget.py"
    budget_file.write_text("# mock\n", encoding="utf-8")

    harness = _StatefulColabHarness(sandbox_tmp_dir / "vms_503_retry", initial_balance=500.0)
    monkeypatch.setattr(subprocess, "Popen", harness.popen)
    monkeypatch.setattr(colab_mod.time, "sleep", lambda _s: None)

    conn = ColabConnector(
        ColabConfig(
            sif_path=sif_file,
            budget_script=budget_file,
            keepalive_interval_s=0.0,
        )
    )
    handle = conn.provision(ResourceSpec(backend="colab", gpu="L4"), lease_id="lease-503-retry")
    ref = conn.submit(
        handle,
        JobSpec(
            job_id="job-503-retry",
            cmd=[sys.executable, "-c", "import time; time.sleep(10)"],
            detach=True,
        ),
    )

    attempts = {"n": 0}
    orig_exec = conn._run_colab_exec_script

    def _flaky_exec(
        session_name: str,
        python_code: str,
        *,
        allow_during_stop: bool = False,
        timeout_s: float | None = None,
    ) -> tuple[int, str, str]:
        attempts["n"] += 1
        if attempts["n"] == 1:
            return 1, "", _JUPYTER_HTTP_503_TRACEBACK
        return orig_exec(
            session_name,
            python_code,
            allow_during_stop=allow_during_stop,
            timeout_s=timeout_s,
        )

    monkeypatch.setattr(conn, "_run_colab_exec_script", _flaky_exec)
    try:
        status = conn.poll(ref)
        assert attempts["n"] == 2
        assert status.state != JobState.PREEMPTED
        assert status.preempted is False
    finally:
        conn.terminate(handle)


def test_colab_poll_persistent_http_503_does_not_false_preempt_when_session_listed(
    sandbox_tmp_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Persistent HTTP 503 with active session must raise ConnectorError, not PREEMPTED."""
    sif_file = sandbox_tmp_dir / "colab.sif"
    sif_file.write_bytes(b"sif")
    budget_file = sandbox_tmp_dir / "colab_budget.py"
    budget_file.write_text("# mock\n", encoding="utf-8")

    harness = _StatefulColabHarness(sandbox_tmp_dir / "vms_503_persist", initial_balance=500.0)
    monkeypatch.setattr(subprocess, "Popen", harness.popen)
    monkeypatch.setattr(colab_mod.time, "sleep", lambda _s: None)

    conn = ColabConnector(
        ColabConfig(
            sif_path=sif_file,
            budget_script=budget_file,
            keepalive_interval_s=0.0,
        )
    )
    handle = conn.provision(ResourceSpec(backend="colab", gpu="L4"), lease_id="lease-503-persist")
    ref = conn.submit(
        handle,
        JobSpec(
            job_id="job-503-persist",
            cmd=[sys.executable, "-c", "import time; time.sleep(10)"],
            detach=True,
        ),
    )

    attempts = {"n": 0}

    def _always_503(
        session_name: str,
        python_code: str,
        *,
        allow_during_stop: bool = False,
        timeout_s: float | None = None,
    ) -> tuple[int, str, str]:
        attempts["n"] += 1
        return 1, "", _JUPYTER_HTTP_503_TRACEBACK

    monkeypatch.setattr(conn, "_run_colab_exec_script", _always_503)
    try:
        with pytest.raises(ConnectorError, match="503"):
            conn.poll(ref)
        assert attempts["n"] == 3
        # Session was NOT marked terminal / preempted.
        assert ref.job_id in conn._active_detached_jobs.get(ref.lease_id, set())
    finally:
        conn.terminate(handle)


def test_colab_exec_marked_json_http_503_with_not_found_retries_and_avoids_false_preempt(
    sandbox_tmp_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`_exec_marked_json` must retry HTTP 503 and never misclassify persistent 503 as preempted."""
    sif_file = sandbox_tmp_dir / "colab.sif"
    sif_file.write_bytes(b"sif")
    budget_file = sandbox_tmp_dir / "colab_budget.py"
    budget_file.write_text("# mock\n", encoding="utf-8")

    conn = ColabConnector(
        ColabConfig(
            sif_path=sif_file,
            budget_script=budget_file,
            keepalive_interval_s=0.0,
        )
    )
    monkeypatch.setattr(colab_mod.time, "sleep", lambda _s: None)

    # 1. Transient 503 recovers on retry.
    calls = {"n": 0}

    def _flaky_503(*_args: Any, **_kwargs: Any) -> tuple[int, str, str]:
        calls["n"] += 1
        if calls["n"] == 1:
            return 1, "", _JUPYTER_HTTP_503_TRACEBACK
        return 0, 'WEAVE_JSON:{"ok": true}\n', ""

    monkeypatch.setattr(conn, "_run_colab_exec_script", _flaky_503)
    res = conn._exec_marked_json("weave-lease-demo", "print('ok')")
    assert res == {"ok": True}
    assert calls["n"] == 2

    # 2. Persistent 503 raises ConnectorError (NOT WorkerPreemptedError).
    calls["n"] = 0

    def _always_503(*_args: Any, **_kwargs: Any) -> tuple[int, str, str]:
        calls["n"] += 1
        return 1, "", _JUPYTER_HTTP_503_TRACEBACK

    monkeypatch.setattr(conn, "_run_colab_exec_script", _always_503)
    with pytest.raises(ConnectorError) as exc_info:
        conn._exec_marked_json("weave-lease-demo", "print('ok')")
    assert not isinstance(exc_info.value, WorkerPreemptedError)
    assert calls["n"] == 3


def test_colab_heartbeat_retries_transient_http_503_and_preserves_alive(
    sandbox_tmp_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Heartbeat retries transient HTTP 503 and avoids false preemption if session is listed."""
    sif_file = sandbox_tmp_dir / "colab.sif"
    sif_file.write_bytes(b"sif")
    budget_file = sandbox_tmp_dir / "colab_budget.py"
    budget_file.write_text("# mock\n", encoding="utf-8")

    harness = _StatefulColabHarness(sandbox_tmp_dir / "vms_hb_503", initial_balance=500.0)
    monkeypatch.setattr(subprocess, "Popen", harness.popen)
    monkeypatch.setattr(colab_mod.time, "sleep", lambda _s: None)

    conn = ColabConnector(
        ColabConfig(
            sif_path=sif_file,
            budget_script=budget_file,
            keepalive_interval_s=0.0,
        )
    )
    handle = conn.provision(ResourceSpec(backend="colab", gpu="L4"), lease_id="lease-hb-503")

    status_calls = {"n": 0}
    orig_run_cli = conn._run_cli

    def _flaky_status_cli(
        argv: Sequence[str],
        *,
        allow_during_stop: bool = False,
        timeout_s: float | None = None,
    ) -> tuple[int, str, str]:
        if "status" in argv:
            status_calls["n"] += 1
            if status_calls["n"] == 1:
                return 1, "", _JUPYTER_HTTP_503_TRACEBACK
        return orig_run_cli(argv, allow_during_stop=allow_during_stop, timeout_s=timeout_s)

    monkeypatch.setattr(conn, "_run_cli", _flaky_status_cli)
    try:
        hb = conn.heartbeat(handle)
        assert status_calls["n"] == 2
        assert hb.alive is True
        assert hb.preempted is False

        # Persistent 503 with session still listed -> alive=False, preempted=False.
        def _always_503_status(
            argv: Sequence[str],
            *,
            allow_during_stop: bool = False,
            timeout_s: float | None = None,
        ) -> tuple[int, str, str]:
            if "status" in argv:
                return 1, "", _JUPYTER_HTTP_503_TRACEBACK
            return orig_run_cli(argv, allow_during_stop=allow_during_stop, timeout_s=timeout_s)

        monkeypatch.setattr(conn, "_run_cli", _always_503_status)
        hb2 = conn.heartbeat(handle)
        assert hb2.preempted is False
    finally:
        conn.terminate(handle)


def test_remote_and_local_pack_chunks_use_fast_gzip_compresslevel_1(
    sandbox_tmp_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Remote and local archive packing must use fast gzip compresslevel=1 (not slow -9)."""
    import gzip

    from weave.connectors._remote import render_remote_pack_chunks_code
    from weave.connectors.sync import pack_chunked_archive, unpack_and_verify_chunks

    code = render_remote_pack_chunks_code(
        "/content/checkpoints/router",
        "/content/.weave_stage/dl_test",
        max_chunk_bytes=10 * 1024 * 1024,
        threshold_bytes=10 * 1024 * 1024,
    )
    assert "compresslevel=1" in code

    observed_levels: list[int | None] = []
    orig_gzip_file = gzip.GzipFile

    def _spy_gzip_file(*args: Any, **kwargs: Any) -> Any:
        observed_levels.append(kwargs.get("compresslevel"))
        return orig_gzip_file(*args, **kwargs)

    monkeypatch.setattr(gzip, "GzipFile", _spy_gzip_file)

    src_dir = sandbox_tmp_dir / "ckpt_src"
    src_dir.mkdir()
    (src_dir / "weights.bin").write_bytes(b"\x01\x02\x03\x04" * 1024)
    stage_dir = sandbox_tmp_dir / "stage_out"
    manifest_path = pack_chunked_archive(src_dir, stage_dir, max_chunk_bytes=1024 * 1024)
    assert observed_levels == [1]

    restored_dir = sandbox_tmp_dir / "ckpt_restored"
    unpack_and_verify_chunks(manifest_path, restored_dir)
    assert (restored_dir / "weights.bin").read_bytes() == (src_dir / "weights.bin").read_bytes()


def test_colab_stage_out_and_stage_in_use_dedicated_archive_timeout(
    sandbox_tmp_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Multi-GB remote archive pack/unpack/cache-copy must use archive_timeout_s (>= 900s)."""
    sif_file = sandbox_tmp_dir / "colab.sif"
    sif_file.write_bytes(b"sif")
    budget_file = sandbox_tmp_dir / "colab_budget.py"
    budget_file.write_text("# mock\n", encoding="utf-8")

    with pytest.raises(ValueError, match="archive_timeout_s"):
        ColabConfig(sif_path=sif_file, budget_script=budget_file, archive_timeout_s=0.0)
    with pytest.raises(ValueError, match="archive_timeout_s"):
        ColabConfig(sif_path=sif_file, budget_script=budget_file, archive_timeout_s=float("nan"))

    harness = _StatefulColabHarness(sandbox_tmp_dir / "vms_arch_to", initial_balance=500.0)
    monkeypatch.setattr(subprocess, "Popen", harness.popen)

    conn = ColabConnector(
        ColabConfig(
            sif_path=sif_file,
            budget_script=budget_file,
            command_timeout_s=180.0,
            keepalive_interval_s=0.0,
            chunk_threshold_bytes=1024,
            max_chunk_bytes=1024,
        )
    )
    assert conn.config.archive_timeout_s >= 900.0

    observed: list[tuple[str, float | None]] = []
    orig_exec_json = conn._exec_marked_json

    def _spy_exec_json(
        session_name: str,
        python_code: str,
        *,
        allow_during_stop: bool = False,
        timeout_s: float | None = None,
    ) -> dict[str, Any]:
        observed.append((python_code, timeout_s))
        return orig_exec_json(
            session_name,
            python_code,
            allow_during_stop=allow_during_stop,
            timeout_s=timeout_s,
        )

    monkeypatch.setattr(conn, "_exec_marked_json", _spy_exec_json)

    handle = conn.provision(ResourceSpec(backend="colab", gpu="A100"), lease_id="lease-arch-to")
    try:
        src_dir = sandbox_tmp_dir / "big_ckpt"
        src_dir.mkdir()
        (src_dir / "model.pt").write_bytes(b"A" * 4096)

        # Stage-in with cache_sha256 exercises both cache check/copy and remote unpack.
        conn.stage_in(handle, src_dir, "/content/checkpoints/big_ckpt", cache_sha256="a" * 64)
        # Stage-out exercises remote pack chunks.
        out_dir = sandbox_tmp_dir / "pulled_ckpt"
        conn.stage_out(handle, "/content/checkpoints/big_ckpt", out_dir)
        assert (out_dir / "model.pt").read_bytes() == b"A" * 4096

        cache_tos = [to for code, to in observed if ".weave_cache/datasets" in code]
        unpack_tos = [
            to
            for code, to in observed
            if "manifest.sha256" in code and "tarfile.open" in code and "'r:gz'" in code
        ]
        pack_tos = [to for code, to in observed if "compresslevel=1" in code]

        assert cache_tos and all(to is not None and to >= 900.0 for to in cache_tos)
        assert unpack_tos and all(to is not None and to >= 900.0 for to in unpack_tos)
        assert pack_tos and all(to is not None and to >= 900.0 for to in pack_tos)
    finally:
        conn.terminate(handle)


def test_colab_stage_out_rejects_malicious_manifest_before_any_chunk_download(
    sandbox_tmp_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """C2: Invalid schema, >MAX_MANIFEST_CHUNKS, or traversing chunk filenames fail pre-download."""
    sif_file = sandbox_tmp_dir / "colab.sif"
    sif_file.write_bytes(b"sif")
    conn = ColabConnector(
        ColabConfig(
            sif_path=sif_file,
            staging_root=sandbox_tmp_dir / "stage",
            keepalive_interval_s=0.0,
        )
    )
    handle = WorkerHandle(
        lease_id="lease-c2",
        backend="colab",
        worker_ref="weave-lease-c2",
        gpu_shape="T4",
        work_dir="/content/weave",
    )
    with conn._lock:
        conn._session_active[handle.lease_id] = handle.worker_ref

    chunk_download_calls: list[Any] = []

    def _forbid_batch(*args: Any, **kwargs: Any) -> None:
        chunk_download_calls.append(("batch", args, kwargs))
        raise AssertionError("Chunk download helper MUST NOT be called on invalid manifest")

    def _forbid_serial(*args: Any, **kwargs: Any) -> None:
        chunk_download_calls.append(("serial", args, kwargs))
        raise AssertionError("Serial chunk download MUST NOT be called on invalid manifest")

    monkeypatch.setattr(conn, "_download_files_batch", _forbid_batch)
    monkeypatch.setattr(conn, "_download_files_serial", _forbid_serial)
    monkeypatch.setattr(
        conn,
        "_exec_marked_json",
        lambda *_a, **_kw: {"mode": "chunked", "stage_dir": "/content/.weave_stage/dl_x"},
    )

    bad_manifests: list[tuple[str, type[BaseException]]] = [
        ("not-json{", SyncIntegrityError),
        (json.dumps(["not-a-dict"]), SyncIntegrityError),
        (json.dumps({"chunks": []}), SyncIntegrityError),
        (
            json.dumps(
                {
                    "chunks": [
                        {"index": i, "filename": f"chunk_{i:05d}.bin"}
                        for i in range(colab_mod.MAX_MANIFEST_CHUNKS + 1)
                    ]
                }
            ),
            SyncIntegrityError,
        ),
        (
            json.dumps({"chunks": [{"index": 1, "filename": "chunk_00000.bin"}]}),
            SyncIntegrityError,
        ),
        (
            json.dumps({"chunks": [{"index": True, "filename": "chunk_00000.bin"}]}),
            SyncIntegrityError,
        ),
        (
            json.dumps({"chunks": [{"index": 0, "filename": "evil.bin"}]}),
            SyncIntegrityError,
        ),
        (
            json.dumps({"chunks": [{"index": 0, "filename": "../../.ssh/authorized_keys"}]}),
            PathContainmentError,
        ),
        (
            json.dumps({"chunks": [{"index": 0, "filename": "sub/chunk_00000.bin"}]}),
            PathContainmentError,
        ),
    ]

    for idx, (manifest_text, expected_exc) in enumerate(bad_manifests):
        def _fake_run_cli(
            argv: Sequence[str],
            *,
            allow_during_stop: bool = False,
            timeout_s: float | None = None,
            _text: str = manifest_text,
        ) -> tuple[int, str, str]:
            argv_list = list(argv)
            if "download" in argv_list:
                dst = Path(argv_list[-1])
                assert dst.name == "manifest.sha256"
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_text(_text, encoding="utf-8")
                return 0, "ok", ""
            return 0, "", ""

        monkeypatch.setattr(conn, "_run_cli", _fake_run_cli)
        with pytest.raises(expected_exc):
            conn.stage_out(
                handle,
                "/content/weave/out",
                sandbox_tmp_dir / f"dest_{idx}",
            )
        assert chunk_download_calls == []


def test_colab_removes_hardcoded_paths_and_runs_native_usage_watchdog(
    sandbox_tmp_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """H2: Zero hardcoded developer home paths in connectors and native `colab usage` watchdog."""
    from weave.types import CampaignPolicy

    assert colab_mod.DEFAULT_COLAB_SIF is None
    assert colab_mod.DEFAULT_COLAB_BUDGET_SCRIPT is None

    connectors_dir = Path(colab_mod.__file__).resolve().parent
    for py_file in connectors_dir.glob("*.py"):
        text = py_file.read_text(encoding="utf-8")
        assert "/home/" not in text, py_file
        assert "/Users/" not in text, py_file

    monkeypatch.delenv("WEAVE_COLAB_SIF", raising=False)
    monkeypatch.delenv("WEAVE_COLAB_BUDGET_SCRIPT", raising=False)
    assert colab_mod.resolve_colab_sif() is None
    assert colab_mod.resolve_colab_budget_script() is None

    # Policy with budgets enables auto_watchdog even when budget_script is None.
    sif_file = sandbox_tmp_dir / "colab.sif"
    sif_file.write_bytes(b"sif")
    monkeypatch.setenv("WEAVE_COLAB_SIF", str(sif_file))
    policy = CampaignPolicy(
        lab_id="lab-native-wd",
        max_compute_budget=5.0,
        reserve_budget=20.0,
    )
    conn = ColabConnector.from_policy(policy)
    assert conn.budget_script is None
    assert conn.config.auto_watchdog is True

    # 1. provision() enforces reserve_ccu via native `colab usage` before `colab new`.
    usage_text_low = "Current balance: 18.50 compute units\nUsage rate: 2.50/hr\n"
    new_called = False

    def _low_balance_cli(
        argv: Sequence[str],
        *,
        allow_during_stop: bool = False,
        timeout_s: float | None = None,
    ) -> tuple[int, str, str]:
        nonlocal new_called
        if "usage" in argv:
            return 0, usage_text_low, ""
        if "new" in argv:
            new_called = True
        return 0, "", ""

    monkeypatch.setattr(conn, "_run_cli", _low_balance_cli)
    monkeypatch.setattr(conn, "_build_colab_argv", lambda sub: ["colab", *sub])
    with pytest.raises(CapacityUnavailableError, match="reserve"):
        conn.provision(ResourceSpec(backend="colab", gpu="L4"), lease_id="lease-low")
    assert new_called is False

    # 2. Normal balance -> provision populates initial_balance & catalog burn_rate; submit starts
    #    watchdog; native `colab usage` ticks detect max_ccu overshoot and terminate cleanly.
    usage_outputs = [
        "Current balance: 100.00 compute units\nUsage rate: 2.75/hr\n",
        "Current balance: 97.00 compute units\nUsage rate: 1.62/hr\n",
        "Current balance: 94.50 compute units\nUsage rate: 1.62/hr\n",
    ]
    observed_cli_cmds: list[list[str]] = []

    def _native_cli(
        argv: Sequence[str],
        *,
        allow_during_stop: bool = False,
        timeout_s: float | None = None,
    ) -> tuple[int, str, str]:
        argv_list = list(argv)
        observed_cli_cmds.append(argv_list)
        if "usage" in argv_list:
            text = usage_outputs.pop(0) if usage_outputs else (
                "Current balance: 94.50 compute units\nUsage rate: 1.62/hr\n"
            )
            return 0, text, ""
        if "exec" in argv_list:
            return 0, 'WEAVE_JSON:{"pid": 123, "state": "RUNNING"}\n', ""
        return 0, "ok\n", ""

    conn_ok = ColabConnector(
        ColabConfig(
            colab_cmd="colab",
            max_ccu=5.0,
            reserve_ccu=20.0,
            watchdog_interval_s=0.03,
            keepalive_interval_s=0.0,
            auto_watchdog=True,
        )
    )
    trips: list[str] = []
    conn_ok.configure_callbacks(on_budget_trip=trips.append)
    monkeypatch.setattr(conn_ok, "_run_cli", _native_cli)

    handle = conn_ok.provision(ResourceSpec(backend="colab", gpu="L4"), lease_id="lease-nat")
    assert handle.burn_rate_per_hr == pytest.approx(1.62)
    assert handle.metadata["initial_balance_cu"] == pytest.approx(100.0)

    conn_ok.submit(
        handle,
        JobSpec(job_id="job-nat", cmd=[sys.executable, "-c", "print(1)"]),
    )
    assert handle.lease_id in conn_ok._watchdog_threads

    _wait_until(lambda: len(trips) >= 1, timeout_s=4.0)
    conn_ok.stop_watchdog(handle.lease_id)
    assert conn_ok.is_stop_requested is True
    assert "max_ccu" in trips[0]
    assert any("stop" in cmd for cmd in observed_cli_cmds)


def test_ssh_target_validation_env_policy_and_cli_injection_hardening(
    sandbox_tmp_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """H4 + H16 + M4: SshTarget validation, from_env/from_policy, `--`, and rsync `-s --` flags."""
    from weave.types import CampaignPolicy

    # 1. Host & user validation rejects option injection & dangerous characters.
    for bad_host in (
        "",
        "   ",
        "-oProxyCommand=id",
        "-Jjump",
        "bad host",
        "user@host",
        "host;id",
        "host/path",
        "host\nid",
    ):
        with pytest.raises(ValueError, match="Invalid SSH host"):
            SshTarget(host=bad_host)

    for bad_user in ("", "-oProxyCommand=id", "bad user", "user;id", "user/name"):
        with pytest.raises(ValueError, match="Invalid SSH user"):
            SshTarget(host="gpu-node.internal", user=bad_user)

    assert SshTarget(host="[::1]", user="_svc.1").host == "[::1]"

    # 2. from_env() and from_policy() behavior.
    for var in (
        "WEAVE_SSH_HOST",
        "WEAVE_SSH_USER",
        "WEAVE_SSH_PORT",
        "WEAVE_SSH_IDENTITY_FILE",
        "WEAVE_SSH_REMOTE_ROOT",
        "WEAVE_SSH_CONTROL_DIR",
        "WEAVE_SSH_CONNECT_TIMEOUT_S",
    ):
        monkeypatch.delenv(var, raising=False)

    with pytest.raises(ValueError, match="WEAVE_SSH_HOST"):
        SshTarget.from_env()

    policy = CampaignPolicy(
        lab_id="lab-ssh-pol",
        checkpoint_sync_interval_s=120,
        checkpoint_mirror_keep_last=5,
    )
    unconfigured = SshConnector.from_policy(policy)
    assert unconfigured.target is None

    key_path = sandbox_tmp_dir / "ssh_id"
    key_path.write_text("k", encoding="utf-8")
    ctrl_dir = sandbox_tmp_dir / "ctrl"
    monkeypatch.setenv("WEAVE_SSH_HOST", "gpu-cluster.example.org")
    monkeypatch.setenv("WEAVE_SSH_USER", "mlops")
    monkeypatch.setenv("WEAVE_SSH_PORT", "2202")
    monkeypatch.setenv("WEAVE_SSH_IDENTITY_FILE", str(key_path))
    monkeypatch.setenv("WEAVE_SSH_REMOTE_ROOT", "/scratch/weave")
    monkeypatch.setenv("WEAVE_SSH_CONTROL_DIR", str(ctrl_dir))
    monkeypatch.setenv("WEAVE_SSH_CONNECT_TIMEOUT_S", "25")

    env_target = SshTarget.from_env()
    assert env_target.host == "gpu-cluster.example.org"
    assert env_target.user == "mlops"
    assert env_target.port == 2202
    assert env_target.identity_file == key_path
    assert env_target.remote_root == "/scratch/weave"
    assert env_target.control_dir == ctrl_dir
    assert env_target.connect_timeout_s == 25

    pol_conn = SshConnector.from_policy(policy)
    assert pol_conn.target is not None
    assert pol_conn.target.host == "gpu-cluster.example.org"
    assert pol_conn.target.checkpoint_sync_interval_s == pytest.approx(120.0)
    assert pol_conn.target.checkpoint_mirror_keep_last == 5

    # 3. Verify `ssh --` and `rsync -s --` + pull flags on stage_in / stage_out / terminate.
    recorded_cmds: list[list[str]] = []
    remote_fs = sandbox_tmp_dir / "ssh_h4_remote"
    remote_fs.mkdir()

    def _spy_ssh_popen(
        argv: Sequence[str],
        *,
        env: dict[str, str] | None = None,
        stdin: Any = None,
        stdout: Any = None,
        stderr: Any = None,
        **kwargs: Any,
    ) -> Any:
        import shutil

        argv_list = list(argv)
        recorded_cmds.append(argv_list)
        exe = Path(argv_list[0]).name
        if exe == "ssh":
            if "-O" in argv_list:
                return _FakeCompletedPopen(argv_list, returncode=0, stdout=b"", env=env)

            class _StdinPopen(_FakeCompletedPopen):
                def communicate(
                    self, input: bytes | None = None, timeout: float | None = None
                ) -> tuple[bytes, bytes]:
                    rc, out, err = _real_run([sys.executable, "-"], input_bytes=input)
                    self.returncode = rc
                    return out, err

            return _StdinPopen(argv_list, env=env)
        if exe == "rsync":
            src_arg, dst_arg = argv_list[-2], argv_list[-1]
            src_local = Path(src_arg.split(":", 1)[1] if ":" in src_arg else src_arg)
            dst_local = Path(dst_arg.split(":", 1)[1] if ":" in dst_arg else dst_arg)
            if src_local.is_dir():
                shutil.copytree(src_local, dst_local, dirs_exist_ok=True)
            else:
                dst_local.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src_local, dst_local)
            return _FakeCompletedPopen(argv_list, returncode=0, stdout=b"", env=env)
        raise AssertionError(argv_list)

    monkeypatch.setattr(subprocess, "Popen", _spy_ssh_popen)
    conn = SshConnector(
        SshTarget(
            host="gpu-node.internal",
            user="researcher",
            remote_root=str(remote_fs),
            control_dir=sandbox_tmp_dir / "ssh_h4_ctrl",
            staging_root=sandbox_tmp_dir / "ssh_h4_stage",
        )
    )
    h = conn.provision(ResourceSpec(backend="ssh", gpu="T4"), lease_id="lease-h4")
    src_f = sandbox_tmp_dir / "in.txt"
    src_f.write_text("hello-h4", encoding="utf-8")
    conn.stage_in(h, src_f, f"{h.work_dir}/in.txt")
    out_f = sandbox_tmp_dir / "out.txt"
    conn.stage_out(h, f"{h.work_dir}/in.txt", out_f)
    conn.terminate(h)

    ssh_cmds = [c for c in recorded_cmds if Path(c[0]).name == "ssh"]
    rsync_cmds = [c for c in recorded_cmds if Path(c[0]).name == "rsync"]
    assert len(rsync_cmds) == 2

    for cmd in ssh_cmds:
        sep_idx = cmd.index("--")
        assert cmd[sep_idx + 1] == "researcher@gpu-node.internal"

    push_cmd, pull_cmd = rsync_cmds[0], rsync_cmds[1]
    for rcmd in (push_cmd, pull_cmd):
        assert "-s" in rcmd
        assert rcmd[-3] == "--"
    assert "--no-links" not in push_cmd
    for flag in (
        "--no-links",
        "--no-devices",
        "--no-specials",
        "--no-perms",
        "--no-owner",
        "--no-group",
    ):
        assert flag in pull_cmd


def test_stage_out_anchor_root_rejects_intermediate_symlink_swap(
    sandbox_tmp_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """C3: ColabConnector and SshConnector stage_out reject intermediate symlink swaps."""
    worktree = sandbox_tmp_dir / "worktree"
    worktree.mkdir()
    outside = sandbox_tmp_dir / "outside_secret"
    outside.mkdir()
    (worktree / "sub").symlink_to(outside)

    # 1. ColabConnector (direct_file and chunked dir).
    sif_file = sandbox_tmp_dir / "colab.sif"
    sif_file.write_bytes(b"sif")
    harness = _StatefulColabHarness(sandbox_tmp_dir / "vms_c3")
    monkeypatch.setattr(subprocess, "Popen", harness.popen)

    colab_conn = ColabConnector(
        ColabConfig(
            sif_path=sif_file,
            staging_root=sandbox_tmp_dir / "colab_c3_stage",
            chunk_threshold_bytes=64,
            max_chunk_bytes=128,
            keepalive_interval_s=0.0,
        )
    )
    h_c = colab_conn.provision(ResourceSpec(backend="colab", gpu="T4"), lease_id="lease-c3-c")
    try:
        small_f = sandbox_tmp_dir / "small.txt"
        small_f.write_text("small", encoding="utf-8")
        colab_conn.stage_in(h_c, small_f, "/content/weave/small.txt")
        with pytest.raises(SymlinkViolationError):
            colab_conn.stage_out(
                h_c,
                "/content/weave/small.txt",
                worktree / "sub" / "small.txt",
                anchor_root=worktree,
            )
        assert not (outside / "small.txt").exists()

        big_dir = sandbox_tmp_dir / "big_dir"
        big_dir.mkdir()
        (big_dir / "w.bin").write_bytes(b"Z" * 256)
        colab_conn.stage_in(h_c, big_dir, "/content/weave/big_dir")
        with pytest.raises(SymlinkViolationError):
            colab_conn.stage_out(
                h_c,
                "/content/weave/big_dir",
                worktree / "sub" / "big_dir",
                anchor_root=worktree,
            )
        assert not (outside / "big_dir").exists()

        with pytest.raises(PathContainmentError):
            colab_conn.stage_out(
                h_c,
                "/content/weave/small.txt",
                outside / "escaped.txt",
                anchor_root=worktree,
            )
    finally:
        colab_conn.terminate(h_c)

    # 2. SshConnector (file and dir).
    remote_fs = sandbox_tmp_dir / "ssh_c3_remote"
    remote_fs.mkdir()

    def _fake_ssh_popen(
        argv: Sequence[str],
        *,
        env: dict[str, str] | None = None,
        stdin: Any = None,
        stdout: Any = None,
        stderr: Any = None,
        **kwargs: Any,
    ) -> Any:
        import shutil

        argv_list = list(argv)
        exe = Path(argv_list[0]).name
        if exe == "ssh":
            if "-O" in argv_list:
                return _FakeCompletedPopen(argv_list, returncode=0, stdout=b"", env=env)

            class _StdinPopen(_FakeCompletedPopen):
                def communicate(
                    self, input: bytes | None = None, timeout: float | None = None
                ) -> tuple[bytes, bytes]:
                    rc, out, err = _real_run([sys.executable, "-"], input_bytes=input)
                    self.returncode = rc
                    return out, err

            return _StdinPopen(argv_list, env=env)
        if exe == "rsync":
            src_arg, dst_arg = argv_list[-2], argv_list[-1]
            src_local = Path(src_arg.split(":", 1)[1] if ":" in src_arg else src_arg)
            dst_local = Path(dst_arg.split(":", 1)[1] if ":" in dst_arg else dst_arg)
            if src_local.is_dir():
                shutil.copytree(src_local, dst_local, dirs_exist_ok=True)
            else:
                dst_local.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src_local, dst_local)
            return _FakeCompletedPopen(argv_list, returncode=0, stdout=b"", env=env)
        raise AssertionError(argv_list)

    monkeypatch.setattr(subprocess, "Popen", _fake_ssh_popen)
    ssh_conn = SshConnector(
        SshTarget(
            host="gpu.internal",
            remote_root=str(remote_fs),
            control_dir=sandbox_tmp_dir / "ssh_c3_ctrl",
            staging_root=sandbox_tmp_dir / "ssh_c3_stage",
        )
    )
    h_s = ssh_conn.provision(ResourceSpec(backend="ssh", gpu="T4"), lease_id="lease-c3-s")
    try:
        (Path(h_s.work_dir) / "f.bin").write_bytes(b"ssh-f")
        (Path(h_s.work_dir) / "d").mkdir()
        (Path(h_s.work_dir) / "d" / "m.bin").write_bytes(b"ssh-m")

        with pytest.raises(SymlinkViolationError):
            ssh_conn.stage_out(
                h_s,
                f"{h_s.work_dir}/f.bin",
                worktree / "sub" / "f.bin",
                anchor_root=worktree,
            )
        assert not (outside / "f.bin").exists()

        with pytest.raises(SymlinkViolationError):
            ssh_conn.stage_out(
                h_s,
                f"{h_s.work_dir}/d",
                worktree / "sub" / "d",
                anchor_root=worktree,
            )
        assert not (outside / "d").exists()
    finally:
        ssh_conn.terminate(h_s)


def test_colab_rank1_assign_retries_zero_probe_cache_and_zero_junk_teardown_on_503(
    sandbox_tmp_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Rank 1: ASSIGN_RETRIES=0, probe cache, clean 503 teardown skip, abuse circuit breaker."""
    sif_file = sandbox_tmp_dir / "colab.sif"
    sif_file.write_bytes(b"sif")
    budget_file = sandbox_tmp_dir / "colab_budget.py"
    budget_file.write_text("# mock\n", encoding="utf-8")

    harness = _StatefulColabHarness(sandbox_tmp_dir / "vms_rank1", initial_balance=132.53)
    orig_popen = harness.popen
    new_mode = {"mode": "503"}

    def _custom_popen(argv: Sequence[str], **kwargs: Any) -> Any:
        argv_list = list(argv)
        if "new" in argv_list and "colab_budget.py" not in " ".join(argv_list):
            harness.calls.append({"argv": argv_list, "env": dict(kwargs.get("env") or {})})
            if new_mode["mode"] == "503":
                return _FakeCompletedPopen(
                    argv_list,
                    returncode=1,
                    stderr=b"[colab] Backend returned HTTP 503 while allocating A100.\n",
                    env=kwargs.get("env"),
                )
            if new_mode["mode"] == "abuse":
                return _FakeCompletedPopen(
                    argv_list,
                    returncode=1,
                    stderr=b'{"outcome": 5, "message": "Account denylist"}\n',
                    env=kwargs.get("env"),
                )
        return orig_popen(argv_list, **kwargs)

    monkeypatch.setattr(subprocess, "Popen", _custom_popen)

    conn = ColabConnector(
        ColabConfig(
            sif_path=sif_file,
            budget_script=budget_file,
            keepalive_interval_s=0.0,
            probe_cache_ttl_s=30.0,
        )
    )
    assert conn._sanitized_env()["COLAB_CLI_ASSIGN_RETRIES"] == "0"

    # 1) Probing multiple GPU shapes in the same round hits status --json only ONCE!
    q_a100 = conn.probe(ResourceSpec(backend="colab", gpu="A100"))
    q_l4 = conn.probe(ResourceSpec(backend="colab", gpu="L4"))
    assert q_a100.estimated_burn_rate_per_hr == pytest.approx(5.35)
    assert q_l4.estimated_burn_rate_per_hr == pytest.approx(1.62)
    status_calls = [c for c in harness.calls if any(t == "status" for t in c["argv"])]
    assert len(status_calls) == 1

    # 2) Clean HTTP 503 refusal: ZERO log-start, ZERO colab stop, ZERO log-stop (even on terminate)!
    before_n = len(harness.calls)
    with pytest.raises(CapacityUnavailableError):
        conn.provision(ResourceSpec(backend="colab", gpu="A100"), lease_id="lease-503")
    pending = WorkerHandle(
        lease_id="lease-503",
        backend="colab",
        worker_ref="colab:lease-503",
        gpu_shape="A100",
        burn_rate_per_hr=5.35,
    )
    conn.terminate(pending)
    new_calls = harness.calls[before_n:]
    assert any(
        "new" in c["argv"] and c["env"].get("COLAB_CLI_ASSIGN_RETRIES") == "0"
        for c in new_calls
    )
    assert not any("log-start" in c["argv"] for c in new_calls)
    assert not any("stop" in c["argv"] for c in new_calls)
    assert not any("log-stop" in c["argv"] for c in new_calls)

    # 3) Anti-abuse outcome=5 trips non-retryable fail-fast circuit breaker!
    new_mode["mode"] = "abuse"
    with pytest.raises(ConnectorError) as exc_info:
        conn.provision(ResourceSpec(backend="colab", gpu="A100"), lease_id="lease-abuse")
    assert exc_info.value.retryable is False
    assert "anti-abuse" in str(exc_info.value).lower()


def test_colab_rank3_batch_pool_probe_success_refusal_fallback_and_orphan_reconcile(
    sandbox_tmp_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Rank 3: batch pool probe acquires, flags 412, falls back on 78, and reaps timeout orphans."""
    sif_file = sandbox_tmp_dir / "real_magic.sif"
    sif_file.write_bytes(b"#!/usr/bin/env run-singularity\nSIF_MAGIC\x00" + b"\x00" * 64)
    budget_file = sandbox_tmp_dir / "colab_budget.py"
    budget_file.write_text("# mock\n", encoding="utf-8")

    conn = ColabConnector(
        ColabConfig(
            sif_path=sif_file,
            budget_script=budget_file,
            staging_root=sandbox_tmp_dir / "stage",
            keepalive_interval_s=0.0,
        )
    )
    assert conn.can_batch_pool_probe() is True

    scripted_runs: list[tuple[str, Any]] = []
    reconciled_calls: list[list[str]] = []
    log_starts: list[list[str]] = []

    def _fake_run_cli(
        argv: Sequence[str],
        *,
        allow_during_stop: bool = False,
        timeout_s: float | None = None,
    ) -> tuple[int, str, str]:
        argv_list = list(argv)
        if any("colab_budget.py" in t for t in argv_list):
            if "log-start" in argv_list:
                log_starts.append(argv_list)
                return 0, json.dumps({"event": "pre_flight", "balance_cu": 131.0}) + "\n", ""
            return 0, json.dumps({"ok": True}) + "\n", ""
        mode, payload = scripted_runs.pop(0)
        # Write before_endpoints snapshot (last arg) to test mid-POST orphan recovery.
        snap_path = Path(argv_list[-1])
        if mode == "timeout":
            snap_path.write_text(json.dumps({"before_endpoints": ["gpu-old-1"]}), encoding="utf-8")
            raise ConnectorError("Colab CLI timed out after 300s")
        if mode == "unsupported":
            return 78, "WEAVE_COLAB_POOL_PROBE_UNSUPPORTED: missing symbol\n", ""
        return 0, "WEAVE_JSON:" + json.dumps(payload) + "\n", ""

    def _fake_reconcile(eps: Sequence[str]) -> list[str]:
        reconciled_calls.append(list(eps))
        return ["gpu-leaked-2"]

    monkeypatch.setattr(conn, "_run_cli", _fake_run_cli)
    monkeypatch.setattr(conn, "_reconcile_leaked_endpoints", _fake_reconcile)

    # 1) Single-container acquire wins on 2nd GPU shape (G4) + 1 post-acquire log-start.
    scripted_runs.append(
        (
            "ok",
            {
                "status": "acquired",
                "gpu_shape": "G4",
                "session_name": "weave-lease-p1",
                "endpoint": "gpu-g4-s-abc",
                "balance_cu": 132.5,
                "live_rate": 0.0,
                "assignments_count": 0,
                "attempts": [{"gpu_shape": "A100", "status": "503"}],
            },
        )
    )
    handle = conn.provision_pool_round(["A100", "G4"], lease_id="lease-p1", reserve_budget=50.0)
    assert handle is not None
    assert handle.gpu_shape == "G4"
    assert handle.metadata["endpoint"] == "gpu-g4-s-abc"
    assert len(log_starts) == 1
    assert "--gpu" in log_starts[0] and "G4" in log_starts[0]

    # 2) Clean unavailable with concurrency_412=True sets attribute & writes 0 log-starts
    scripted_runs.append(
        (
            "ok",
            {
                "status": "unavailable",
                "balance_cu": 132.5,
                "assignments_count": 1,
                "concurrency_412": True,
                "detail": "HTTP 412 allocation refused",
                "attempts": [{"gpu_shape": "A100", "status": "412"}],
            },
        )
    )
    with pytest.raises(CapacityUnavailableError) as exc_412:
        conn.provision_pool_round(["A100", "G4"], lease_id="lease-p2", reserve_budget=50.0)
    assert getattr(exc_412.value, "concurrency_412", False) is True
    assert len(log_starts) == 1

    # 3) Mid-POST timeout triggers endpoint-diff orphan cleanup via before_endpoints snapshot.
    scripted_runs.append(("timeout", None))
    with pytest.raises(ConnectorError, match="timed out"):
        conn.provision_pool_round(["A100", "G4"], lease_id="lease-p3", reserve_budget=50.0)
    assert reconciled_calls == [["gpu-old-1"]]

    # 4) Exit 78 returns None for seamless fallback to serial loop
    scripted_runs.append(("unsupported", None))
    res_fb = conn.provision_pool_round(["A100", "G4"], lease_id="lease-p4", reserve_budget=50.0)
    assert res_fb is None

    # 5) Overriding `provision` or `probe` on an instance disables batch bypass cleanly.
    monkeypatch.setattr(conn, "provision", lambda *a, **kw: None)
    assert conn.can_batch_pool_probe() is False


def test_colab_batch_pool_probe_serializes_concurrent_branches_and_protects_active_endpoints(
    sandbox_tmp_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Concurrent portfolio branches must serialize pool probes and never reap live sibling VMs."""
    sif_file = sandbox_tmp_dir / "real_magic_mb.sif"
    sif_file.write_bytes(b"#!/usr/bin/env run-singularity\nSIF_MAGIC\x00" + b"\x00" * 64)

    conn = ColabConnector(
        ColabConfig(
            sif_path=sif_file,
            staging_root=sandbox_tmp_dir / "stage_mb",
            keepalive_interval_s=0.0,
        )
    )

    state_lock = threading.Lock()
    in_flight = 0
    max_in_flight = 0
    branch_a_entered = threading.Event()
    release_branch_a = threading.Event()
    observed_specs: list[dict[str, Any]] = []
    observed_reconcile_keep: list[list[str]] = []
    observed_modes: list[tuple[int, int]] = []

    def _fake_run_cli(
        argv: Sequence[str],
        *,
        allow_during_stop: bool = False,
        timeout_s: float | None = None,
    ) -> tuple[int, str, str]:
        nonlocal in_flight, max_in_flight
        argv_list = list(argv)
        if any("before_eps = set(json.loads(sys.argv[2]))" in tok for tok in argv_list):
            keep_eps = json.loads(argv_list[-2])
            observed_reconcile_keep.append(keep_eps)
            return 0, "WEAVE_JSON:" + json.dumps({"reaped": ["ep-leaked-only"]}) + "\n", ""

        spec_path = Path(argv_list[-2])
        snap_path = Path(argv_list[-1])
        spec_obj = json.loads(spec_path.read_text(encoding="utf-8"))
        observed_modes.append(
            (spec_path.parent.stat().st_mode & 0o777, spec_path.stat().st_mode & 0o777)
        )
        observed_specs.append(spec_obj)
        cand_session = spec_obj["candidates"][0]["session_name"]

        with state_lock:
            in_flight += 1
            max_in_flight = max(max_in_flight, in_flight)
        try:
            if "branch-a" in cand_session:
                branch_a_entered.set()
                assert release_branch_a.wait(timeout=5.0)
                return (
                    0,
                    "WEAVE_JSON:"
                    + json.dumps(
                        {
                            "status": "acquired",
                            "gpu_shape": "A100",
                            "session_name": cand_session,
                            "endpoint": "ep-branch-a-live",
                            "balance_cu": 120.0,
                            "live_rate": 0.0,
                            "assignments_count": 0,
                            "attempts": [],
                        }
                    )
                    + "\n",
                    "",
                )
            # Branch B writes its before_endpoints snapshot (without ep-branch-a-live to prove
            # defense-in-depth) and times out mid-POST!
            snap_path.write_text(
                json.dumps({"before_endpoints": ["ep-preexisting-0"]}),
                encoding="utf-8",
            )
            raise ConnectorError("Colab CLI timed out after 300s")
        finally:
            with state_lock:
                in_flight -= 1

    monkeypatch.setattr(conn, "_run_cli", _fake_run_cli)

    results: dict[str, Any] = {}
    errors: dict[str, BaseException] = {}

    def _run_a() -> None:
        try:
            results["a"] = conn.provision_pool_round(
                ["A100", "G4"], lease_id="branch-a-1", reserve_budget=20.0
            )
        except BaseException as exc:
            errors["a"] = exc

    def _run_b() -> None:
        try:
            results["b"] = conn.provision_pool_round(
                ["A100", "G4"],
                lease_id="branch-b-1",
                reserve_budget=20.0,
                protected_endpoints=["ep-other-lab-live"],
            )
        except BaseException as exc:
            errors["b"] = exc

    t_a = threading.Thread(target=_run_a)
    t_b = threading.Thread(target=_run_b)
    t_a.start()
    assert branch_a_entered.wait(timeout=5.0)
    t_b.start()
    time.sleep(0.15)
    # Branch B must still be serialized behind Branch A until A finishes registering its endpoint.
    assert max_in_flight == 1
    assert len(observed_specs) == 1
    release_branch_a.set()
    t_a.join(timeout=5.0)
    t_b.join(timeout=5.0)

    assert "a" not in errors
    assert results["a"] is not None
    assert results["a"].metadata["endpoint"] == "ep-branch-a-live"
    assert isinstance(errors.get("b"), ConnectorError)
    assert max_in_flight == 1
    # Permissions hardened on pool_probes dir (0o700) and spec file (0o600).
    assert all(dir_m == 0o700 and file_m == 0o600 for dir_m, file_m in observed_modes)
    # Branch B's spec & real orphan reconcile BOTH protect Branch A's live VM & cross-lab VMs!
    assert "ep-branch-a-live" in observed_specs[1]["protected_endpoints"]
    assert "ep-other-lab-live" in observed_specs[1]["protected_endpoints"]
    assert len(observed_reconcile_keep) == 1
    assert set(observed_reconcile_keep[0]) == {
        "ep-preexisting-0",
        "ep-branch-a-live",
        "ep-other-lab-live",
    }

    # Waiting sibling branch aborts promptly on request_stop() instead of deadlocking.
    conn._provision_serial_lock.acquire()
    try:
        cancel_err: list[BaseException] = []

        def _blocked_waiter() -> None:
            try:
                conn.provision_pool_round(["A100"], lease_id="branch-c-cancel")
            except BaseException as exc:
                cancel_err.append(exc)

        t_c = threading.Thread(target=_blocked_waiter)
        t_c.start()
        time.sleep(0.1)
        conn.request_stop()
        t_c.join(timeout=3.0)
        assert not t_c.is_alive()
        assert len(cancel_err) == 1 and isinstance(cancel_err[0], ConnectorCancelledError)
    finally:
        conn._provision_serial_lock.release()


def test_colab_apptainer_binds_external_paths_and_hardens_staging_permissions(
    sandbox_tmp_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Apptainer commands explicitly -B bind external paths and write 0o700/0o600 staging files."""
    sif_file = sandbox_tmp_dir / "real_bind.sif"
    sif_file.write_bytes(b"#!/usr/bin/env run-singularity\nSIF_MAGIC\x00" + b"\x00" * 64)
    ext_stage = sandbox_tmp_dir / "ext_stage"
    ext_cfg_dir = sandbox_tmp_dir / "ext_cfg"
    ext_cfg_dir.mkdir()
    ext_cfg = ext_cfg_dir / "colab.json"
    ext_cfg.write_text("{}", encoding="utf-8")
    ext_budget_dir = sandbox_tmp_dir / "ext_budget"
    ext_budget_dir.mkdir()
    ext_budget = ext_budget_dir / "colab_budget.py"
    ext_budget.write_text("# mock\n", encoding="utf-8")
    ext_data_dir = sandbox_tmp_dir / "ext_data"
    ext_data_dir.mkdir()
    ext_file = ext_data_dir / "weights.bin"
    ext_file.write_bytes(b"abc")

    conn = ColabConnector(
        ColabConfig(
            sif_path=sif_file,
            budget_script=ext_budget,
            config_path=ext_cfg,
            staging_root=ext_stage,
            keepalive_interval_s=0.0,
        )
    )

    # 1. Staging root is 0o700 and budget argv binds config + budget script dirs.
    stage_root = conn._staging_root()
    assert stage_root.stat().st_mode & 0o777 == 0o700
    budget_argv = conn._build_budget_argv(["status", "--json"])
    assert f"{ext_budget_dir.resolve()}:{ext_budget_dir.resolve()}" in budget_argv
    assert f"{ext_cfg_dir.resolve()}:{ext_cfg_dir.resolve()}" in budget_argv

    # 2. Delimiter characters (':' or ',') in bind paths fail closed.
    bad_dir = sandbox_tmp_dir / "bad:dir"
    bad_dir.mkdir()
    with pytest.raises(ConnectorError, match="unsupported character"):
        conn._apptainer_prefix(extra_binds=(bad_dir,))

    # 3. _run_colab_exec_script writes 0o700 dir + 0o600 script and binds exec_scripts dir.
    seen_exec: list[tuple[list[str], int, int]] = []

    def _spy_run_cli(
        argv: Sequence[str],
        *,
        allow_during_stop: bool = False,
        timeout_s: float | None = None,
    ) -> tuple[int, str, str]:
        argv_list = list(argv)
        if "-f" in argv_list:
            sp = Path(argv_list[argv_list.index("-f") + 1])
            seen_exec.append(
                (argv_list, sp.parent.stat().st_mode & 0o777, sp.stat().st_mode & 0o777)
            )
            return 0, 'WEAVE_JSON:{"ok": true}\n', ""
        if "_weave_upload_batch.json" in " ".join(argv_list):
            sp = Path(next(t for t in argv_list if "_weave_upload_batch.json" in t))
            seen_exec.append(
                (argv_list, sp.parent.stat().st_mode & 0o777, sp.stat().st_mode & 0o777)
            )
            return 0, 'WEAVE_JSON:{"transferred": 2, "uploaded": 2, "total": 2}\n', ""
        return 0, "", ""

    monkeypatch.setattr(conn, "_run_cli", _spy_run_cli)
    rc, _, _ = conn._run_colab_exec_script("sess-bind", "print('hi')")
    assert rc == 0
    exec_argv, exec_dir_mode, exec_file_mode = seen_exec[0]
    exec_dir = (ext_stage / "exec_scripts").resolve()
    assert f"{exec_dir}:{exec_dir}" in exec_argv
    assert exec_dir_mode == 0o700
    assert exec_file_mode == 0o600

    # 4. _transfer_files_batch writes 0o600 spec and binds staging + external upload parent dir.
    batch_stage = stage_root / "up_test"
    batch_stage.mkdir(mode=0o700)
    conn._upload_files_batch(
        "sess-bind",
        [(ext_file, "/content/a.bin"), (ext_file, "/content/b.bin")],
        staging_dir=batch_stage,
    )
    batch_argv, _, batch_spec_mode = seen_exec[1]
    assert batch_spec_mode == 0o600
    assert f"{batch_stage.resolve()}:{batch_stage.resolve()}" in batch_argv
    assert f"{ext_data_dir.resolve()}:{ext_data_dir.resolve()}" in batch_argv


def test_ssh_default_remote_root_expands_user_private_dir_and_hardens_staging(
    sandbox_tmp_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """SSH defaults to user-private `~/.weave_remote` (0o700) rather than shared `/tmp/weave`."""
    for var in (
        "WEAVE_SSH_HOST",
        "WEAVE_SSH_USER",
        "WEAVE_SSH_PORT",
        "WEAVE_SSH_IDENTITY_FILE",
        "WEAVE_SSH_REMOTE_ROOT",
        "WEAVE_SSH_CONTROL_DIR",
        "WEAVE_SSH_CONNECT_TIMEOUT_S",
    ):
        monkeypatch.delenv(var, raising=False)

    assert SshTarget(host="gpu.example.org").remote_root == "~/.weave_remote"
    monkeypatch.setenv("WEAVE_SSH_HOST", "gpu.example.org")
    assert SshTarget.from_env().remote_root == "~/.weave_remote"

    fake_home = sandbox_tmp_dir / "remote_home"
    fake_home.mkdir()
    stage_root = sandbox_tmp_dir / "ssh_stage"
    orig_popen = subprocess.Popen

    def _fake_ssh_popen(
        argv: Sequence[str],
        *,
        env: dict[str, str] | None = None,
        stdin: Any = None,
        stdout: Any = None,
        stderr: Any = None,
        **kwargs: Any,
    ) -> Any:
        argv_list = list(argv)
        if Path(argv_list[0]).name == "ssh":
            if "-O" in argv_list:
                return _FakeCompletedPopen(argv_list, returncode=0, stdout=b"", env=env)

            class _HomeStdinPopen(_FakeCompletedPopen):
                def communicate(
                    self, input: bytes | None = None, timeout: float | None = None
                ) -> tuple[bytes, bytes]:
                    run_env = os.environ.copy()
                    run_env["HOME"] = str(fake_home)
                    real_proc = orig_popen(
                        [sys.executable, "-"],
                        stdin=subprocess.PIPE,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.PIPE,
                        env=run_env,
                    )
                    out_b, err_b = real_proc.communicate(input=input, timeout=timeout)
                    self.returncode = int(real_proc.returncode or 0)
                    return out_b, err_b

            return _HomeStdinPopen(argv_list, env=env)
        raise AssertionError(argv_list)

    monkeypatch.setattr(subprocess, "Popen", _fake_ssh_popen)
    conn = SshConnector(
        SshTarget(
            host="gpu.example.org",
            control_dir=sandbox_tmp_dir / "ssh_ctrl",
            staging_root=stage_root,
        )
    )
    assert conn._staging_root().stat().st_mode & 0o777 == 0o700

    handle = conn.provision(ResourceSpec(backend="ssh", gpu="A100"), lease_id="lease-priv")
    expected_root = fake_home / ".weave_remote"
    try:
        assert expected_root.is_dir()
        assert expected_root.stat().st_mode & 0o777 == 0o700
        assert handle.work_dir == str(expected_root / "leases" / "lease-priv" / "workspace")
        eval_dir = conn.prepare_isolated_eval_dir(handle, eval_id=1)
        assert eval_dir.startswith(str(expected_root / "evals"))
    finally:
        conn.terminate(handle)






