"""Integration tests for branch-aware `BlindedGrader` isolation, leases, and replay."""

from __future__ import annotations

import hashlib
import json
import os
import posixpath
import shutil
import subprocess
import sys
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from weave.connectors.base import (
    CapacityQuote,
    HeartbeatStatus,
    JobRef,
    JobSpec,
    JobState,
    JobStatus,
    StageManifest,
    VerifiedManifest,
    WorkerHandle,
)
from weave.lab.db import GlobalLeaseDB, LabDB
from weave.lab.grader import BlindedGrader, EvalRequest
from weave.lab.leases import LeaseManager
from weave.lab.ledger import LedgerStore
from weave.lab.workspace import EvalArchiveManifest, WorkspaceManager
from weave.paths import (
    LabPaths,
    PathContainmentError,
    SymlinkViolationError,
    hash_directory_tree,
)
from weave.sandbox import BwrapSandbox
from weave.tasks.base import DatasetBundle, PreparedSplitFiles
from weave.tasks.seq2function import TASK
from weave.types import (
    CampaignPolicy,
    EvalIsolationMode,
    ExplorationMode,
    FeedbackMode,
    LeaseState,
    ResourceSpec,
)

# ---------------------------------------------------------------------------
# Helpers & fixtures
# ---------------------------------------------------------------------------


def _make_dna_sequences(rng: np.random.Generator, n: int, length: int = 48) -> list[str]:
    bases = np.array(["A", "C", "G", "T"])
    return ["".join(bases[rng.integers(0, 4, size=length)].tolist()) for _ in range(n)]


def _gc_signal(seq: str) -> float:
    s = seq.upper()
    return (s.count("G") + s.count("C")) / max(1, len(s))


def _build_prepared_dataset(
    paths: LabPaths,
    *,
    include_ood: bool = False,
    seed: int = 23,
) -> tuple[PreparedSplitFiles, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    raw_dir = paths.lab_home / "raw_inputs"
    raw_dir.mkdir(parents=True, exist_ok=True)

    n_train = 40
    n_val = 36
    train_seqs = _make_dna_sequences(rng, n_train, 48)
    val_seqs = _make_dna_sequences(rng, n_val, 48)

    train_y = np.array([3.0 * _gc_signal(s) - 1.0 for s in train_seqs], dtype=np.float64)
    val_y = np.array([3.0 * _gc_signal(s) - 1.0 for s in val_seqs], dtype=np.float64)
    val_y += rng.normal(0.0, 0.03, size=n_val)

    train_df = pd.DataFrame(
        {
            "row_id": [f"tr_{i}" for i in range(n_train)],
            "sequence": train_seqs,
            "feat_id": [f"tr_feat_{i // 2}" for i in range(n_train)],
            "chrom": ["chr1"] * n_train,
            "sense": ["+" if i % 2 == 0 else "-" for i in range(n_train)],
            "target": train_y,
        }
    )
    val_df = pd.DataFrame(
        {
            "row_id": [f"va_{i}" for i in range(n_val)],
            "sequence": val_seqs,
            "feat_id": [f"va_feat_{i // 3}" for i in range(n_val)],
            "chrom": ["chr2"] * n_val,
            "sense": ["+" if i % 2 == 0 else "-" for i in range(n_val)],
            "target": val_y,
        }
    )

    train_path = raw_dir / "train.parquet"
    val_path = raw_dir / "val.parquet"
    train_df.to_parquet(train_path, index=False)
    val_df.to_parquet(val_path, index=False)

    ood_paths: dict[str, Path] = {}
    if include_ood:
        ho_seqs = _make_dna_sequences(rng, 24, 48)
        ho_df = pd.DataFrame(
            {
                "row_id": [f"ho_{i}" for i in range(24)],
                "sequence": ho_seqs,
                "feat_id": [f"ho_feat_{i // 2}" for i in range(24)],
                "chrom": ["chr3"] * 24,
                "sense": ["+" if i % 2 == 0 else "-" for i in range(24)],
                "target": [
                    3.0 * _gc_signal(s) - 1.0 + 0.01 * (i % 3) for i, s in enumerate(ho_seqs)
                ],
            }
        )
        ho_path = raw_dir / "heldout_test.parquet"
        ho_df.to_parquet(ho_path, index=False)
        ood_paths["heldout_test"] = ho_path

    public_dir = paths.lab_home / "public"
    prepared = TASK.prepare_dataset(
        DatasetBundle(train_path=train_path, val_path=val_path, ood_paths=ood_paths),
        public_dir=public_dir,
        sealed_dir=paths.sealed_dir,
        seed=seed,
    )
    return prepared, val_df


def _make_branch_predict_script(
    *,
    tag: str,
    sign: float = 1.0,
    import_helper: str | None = None,
) -> str:
    helper_import = f"import {import_helper}\n" if import_helper else ""
    helper_use = f"    _ = {import_helper}.HELPER_TAG\n" if import_helper else ""
    return (
        f"# branch={tag}\n"
        "from __future__ import annotations\n"
        "import argparse\n"
        "import json\n"
        "from pathlib import Path\n"
        "import numpy as np\n"
        "import pandas as pd\n"
        f"{helper_import}"
        "\n"
        "def main() -> None:\n"
        f"{helper_use}"
        "    parser = argparse.ArgumentParser()\n"
        "    parser.add_argument('--input', type=Path, required=True)\n"
        "    parser.add_argument('--checkpoint', type=Path, required=True)\n"
        "    parser.add_argument('--output', type=Path, required=True)\n"
        "    args = parser.parse_args()\n"
        "    df = pd.read_parquet(args.input)\n"
        "    cfg = json.loads((args.checkpoint / 'checkpoint.json').read_text(encoding='utf-8'))\n"
        "    slope = float(cfg.get('slope', 3.0))\n"
        "    bias = float(cfg.get('bias', -1.0))\n"
        "    preds = []\n"
        "    for seq in df['sequence'].tolist():\n"
        "        s = str(seq).upper()\n"
        "        gc = (s.count('G') + s.count('C')) / max(1, len(s))\n"
        f"        preds.append(({sign!r}) * (slope * gc + bias))\n"
        "    out_df = pd.DataFrame({'row_id': df['row_id'].tolist(), "
        "'target': np.asarray(preds, dtype=np.float64)})\n"
        "    args.output.parent.mkdir(parents=True, exist_ok=True)\n"
        "    out_df.to_parquet(args.output, index=False)\n"
        "\n"
        "if __name__ == '__main__':\n"
        "    main()\n"
    )


_BASE_FAIL_PREDICT_SCRIPT = """# branch=base_main
from __future__ import annotations

raise RuntimeError("Base main predict.py must not run when evaluating an isolated branch")
"""


def _write_checkpoint(ckpt_dir: Path, *, slope: float = 3.0, bias: float = -1.0) -> Path:
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    (ckpt_dir / "checkpoint.json").write_text(
        json.dumps({"slope": slope, "bias": bias, "target_columns": ["target"]}),
        encoding="utf-8",
    )
    return ckpt_dir


def _git_commit_all(repo: Path, message: str) -> str:
    subprocess.run(
        ["git", "-C", str(repo), "add", "-A"],
        check=True,
        capture_output=True,
        text=True,
    )
    subprocess.run(
        [
            "git",
            "-C",
            str(repo),
            "-c",
            "user.name=Weave",
            "-c",
            "user.email=weave@local",
            "commit",
            "--allow-empty",
            "-m",
            message,
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    res = subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    )
    return res.stdout.strip()


@dataclass
class _BranchLabFixture:
    paths: LabPaths
    policy: CampaignPolicy
    db: LabDB
    global_db: GlobalLeaseDB
    ledger: LedgerStore
    workspace: WorkspaceManager
    lease_manager: LeaseManager
    sandbox: BwrapSandbox
    prepared: PreparedSplitFiles
    val_df: pd.DataFrame

    def close(self) -> None:
        self.lease_manager.release_lab_leases()
        self.db.close()
        self.global_db.close()


def _create_branch_lab_fixture(
    tmp_lab_paths: LabPaths,
    *,
    policy_overrides: dict[str, Any] | None = None,
    connectors: dict[str, Any] | None = None,
    include_ood: bool = False,
    base_predict_script: str = _BASE_FAIL_PREDICT_SCRIPT,
    max_concurrent_leases: int | None = None,
) -> _BranchLabFixture:
    tmp_lab_paths.ensure_dirs(create_worktree=False)
    policy_kwargs: dict[str, Any] = {
        "lab_id": "portfolio-lab",
        "task_name": "seq2function",
        "primary_metric": "fragment_all.pearson_r",
        "higher_is_better": True,
        "allowed_backends": ["local"],
        "max_val_evals": 10,
        "baseline_max_evals": 3,
        "feedback_mode": FeedbackMode.FULL,
        "eval_isolation_mode": EvalIsolationMode.STRICT_BLIND,
        "rc_consistency_enabled": True,
        "exploration_mode": ExplorationMode.PORTFOLIO,
        "portfolio_branches": 2,
        "max_parallel_branches": 2,
    }
    if policy_overrides:
        policy_kwargs.update(policy_overrides)
    policy = CampaignPolicy(**policy_kwargs)

    tmp_lab_paths.policy_path.write_text(policy.canonical_json() + "\n", encoding="utf-8")
    tmp_lab_paths.policy_sha256_path.write_text(policy.canonical_sha256() + "\n", encoding="utf-8")

    db = LabDB(tmp_lab_paths.db_path)
    global_db = GlobalLeaseDB(tmp_lab_paths.global_leases_db)
    ledger = LedgerStore(tmp_lab_paths, db, policy.feedback_mode)
    workspace = WorkspaceManager(tmp_lab_paths, lab_id=policy.lab_id, db=db)

    workspace.init_greenfield(
        {
            "predict.py": base_predict_script,
            "requirements.txt": "numpy\npandas\npyarrow\n",
        }
    )

    prepared, val_df = _build_prepared_dataset(tmp_lab_paths, include_ood=include_ood)
    db.set_meta("prepared_splits", prepared.model_dump(mode="json"))
    trivial = TASK.compute_trivial_floor(prepared, primary_metric=policy.primary_metric)
    ledger.write_anchors({"trivial": trivial})

    lease_manager = LeaseManager(
        global_db,
        policy.lab_id,
        connectors or {},
        max_budget=max(200.0, policy.max_compute_budget),
        reserve_budget=policy.reserve_budget,
        max_concurrent_leases=max_concurrent_leases,
        auto_start_reaper=False,
    )
    sandbox = BwrapSandbox(use_cgroups=False)
    return _BranchLabFixture(
        paths=tmp_lab_paths,
        policy=policy,
        db=db,
        global_db=global_db,
        ledger=ledger,
        workspace=workspace,
        lease_manager=lease_manager,
        sandbox=sandbox,
        prepared=prepared,
        val_df=val_df,
    )


# ---------------------------------------------------------------------------
# Per-lease isolated mock remote connector (each lease = distinct VM disk)
# ---------------------------------------------------------------------------


@dataclass
class _PerLeaseMockColabConnector:
    """Mock Colab connector giving every `lease_id` its own isolated remote root."""

    remote_root: Path
    available_budget: float = 500.0
    events: list[tuple[Any, ...]] = field(default_factory=list)
    staged_in_files: list[tuple[str, str, str]] = field(default_factory=list)
    terminated_leases: list[str] = field(default_factory=list)
    _handles: dict[str, WorkerHandle] = field(default_factory=dict)
    _jobs: dict[str, JobStatus] = field(default_factory=dict)
    _job_logs: dict[str, bytes] = field(default_factory=dict)

    @property
    def name(self) -> str:
        return "colab"

    def _map_remote(self, lease_id: str, remote_path: str) -> Path:
        rel = remote_path.lstrip("/")
        return self.remote_root / lease_id / rel

    def seed_remote_dir(self, lease_id: str, remote_path: str, local_src: Path) -> None:
        dst = self._map_remote(lease_id, remote_path)
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(local_src, dst)

    def probe(self, spec: ResourceSpec) -> CapacityQuote:
        self.events.append(("probe", spec.backend, spec.gpu))
        burn = 13.08 if (spec.gpu or "").upper().startswith("A100") else 4.82
        return CapacityQuote(
            backend="colab",
            available=True,
            gpu_shape=spec.gpu,
            estimated_burn_rate_per_hr=burn,
            available_budget=self.available_budget,
            budget_unit="ccu",
        )

    def provision(
        self,
        spec: ResourceSpec,
        *,
        lease_id: str,
        hard_ttl_s: int = 43200,
        idle_reap_s: int = 900,
    ) -> WorkerHandle:
        self.events.append(("provision", lease_id, spec.gpu))
        burn = 13.08 if (spec.gpu or "").upper().startswith("A100") else 4.82
        handle = WorkerHandle(
            lease_id=lease_id,
            backend="colab",
            worker_ref=f"colab-sess-{lease_id}",
            gpu_shape=spec.gpu,
            work_dir="/content/weave",
            burn_rate_per_hr=burn,
        )
        self._handles[lease_id] = handle
        self._map_remote(lease_id, handle.work_dir).mkdir(parents=True, exist_ok=True)
        return handle

    def clean_remote_pgids(self, handle: WorkerHandle) -> int:
        self.events.append(("clean_remote_pgids", handle.lease_id))
        return 0

    def prepare_isolated_eval_dir(self, handle: WorkerHandle, eval_id: int | str) -> str:
        remote_dir = f"/content/.weave_evals/eval_{eval_id}_{uuid.uuid4().hex[:6]}"
        self._map_remote(handle.lease_id, remote_dir).mkdir(parents=True, exist_ok=True)
        self.events.append(("prepare_isolated_eval_dir", handle.lease_id, remote_dir))
        return remote_dir

    def remove_remote_dir(self, handle: WorkerHandle, remote_dir: str) -> None:
        self.events.append(("remove_remote_dir", handle.lease_id, remote_dir))
        mapped = self._map_remote(handle.lease_id, remote_dir)
        if mapped.exists():
            shutil.rmtree(mapped)

    def stage_in(
        self,
        handle: WorkerHandle,
        local_src: Path,
        remote_dst: str,
        *,
        cache_sha256: str | None = None,
        exclude_dirs: frozenset[str] = frozenset(),
    ) -> StageManifest:
        self.events.append(("stage_in", handle.lease_id, remote_dst, local_src.name))
        dst = self._map_remote(handle.lease_id, remote_dst)
        if local_src.is_file():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(local_src, dst)
            self.staged_in_files.append((handle.lease_id, remote_dst, local_src.name))
            sha = hashlib.sha256(local_src.read_bytes()).hexdigest()
            return StageManifest(
                remote_path=remote_dst,
                local_path=local_src,
                sha256=sha,
                total_bytes=local_src.stat().st_size,
                file_count=1,
            )
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(local_src, dst)
        for p in sorted(dst.rglob("*")):
            if p.is_file():
                rel = p.relative_to(dst).as_posix()
                self.staged_in_files.append((handle.lease_id, remote_dst, rel))
        sha = hash_directory_tree(dst)
        return StageManifest(
            remote_path=remote_dst,
            local_path=local_src,
            sha256=sha,
            total_bytes=1024,
            file_count=sum(1 for p in dst.rglob("*") if p.is_file()),
        )

    def submit(self, handle: WorkerHandle, job: JobSpec) -> JobRef:
        self.events.append(("submit", handle.lease_id, list(job.cmd)))
        ref = JobRef(
            job_id=job.job_id,
            lease_id=handle.lease_id,
            backend="colab",
            worker_ref=handle.worker_ref,
            work_dir=handle.work_dir,
        )
        mapped_cmd: list[str] = []
        for idx, tok in enumerate(job.cmd):
            if idx == 0 and tok in {"python", "python3"}:
                mapped_cmd.append(sys.executable)
            elif tok.startswith("/content/"):
                mapped_cmd.append(str(self._map_remote(handle.lease_id, tok)))
            else:
                mapped_cmd.append(tok)
        mapped_cwd = (
            self._map_remote(handle.lease_id, job.cwd)
            if job.cwd.startswith("/content/")
            else Path(job.cwd)
        )
        proc = subprocess.run(
            mapped_cmd,
            cwd=str(mapped_cwd),
            capture_output=True,
            check=False,
        )
        self._job_logs[job.job_id] = proc.stdout + proc.stderr
        if proc.returncode == 0:
            self._jobs[job.job_id] = JobStatus(
                job_id=job.job_id, state=JobState.SUCCEEDED, exit_code=0
            )
        else:
            self._jobs[job.job_id] = JobStatus(
                job_id=job.job_id,
                state=JobState.FAILED,
                exit_code=proc.returncode,
                error=proc.stderr.decode("utf-8", errors="replace"),
            )
        return ref

    def poll(self, ref: JobRef) -> JobStatus:
        return self._jobs[ref.job_id]

    def tail_logs(
        self,
        ref: JobRef,
        *,
        offset: int = 0,
        max_bytes: int = 65536,
    ) -> tuple[bytes, int]:
        raw = self._job_logs.get(ref.job_id, b"")
        chunk = raw[offset : offset + max_bytes]
        return chunk, offset + len(chunk)

    def stage_out(
        self,
        handle: WorkerHandle,
        remote_src: str,
        local_dst: Path,
    ) -> VerifiedManifest:
        self.events.append(("stage_out", handle.lease_id, remote_src))
        src = self._map_remote(handle.lease_id, remote_src)
        if not src.exists():
            raise FileNotFoundError(
                f"Mock remote path missing on lease {handle.lease_id}: {remote_src}"
            )
        if src.is_file():
            target = local_dst / posixpath.basename(remote_src) if local_dst.is_dir() else local_dst
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, target)
            sha = hashlib.sha256(target.read_bytes()).hexdigest()
            return VerifiedManifest(
                remote_path=remote_src,
                local_path=target,
                sha256=sha,
                total_bytes=target.stat().st_size,
                file_count=1,
                verified=True,
            )
        if local_dst.exists():
            shutil.rmtree(local_dst)
        shutil.copytree(src, local_dst)
        sha = hash_directory_tree(local_dst)
        total_bytes = sum(p.stat().st_size for p in local_dst.rglob("*") if p.is_file())
        file_count = sum(1 for p in local_dst.rglob("*") if p.is_file())
        return VerifiedManifest(
            remote_path=remote_src,
            local_path=local_dst,
            sha256=sha,
            total_bytes=total_bytes,
            file_count=file_count,
            verified=True,
        )

    def heartbeat(self, handle: WorkerHandle) -> HeartbeatStatus:
        alive = handle.lease_id in self._handles
        return HeartbeatStatus(
            lease_id=handle.lease_id,
            alive=alive,
            gpu_shape=handle.gpu_shape,
            burn_rate_per_hr=handle.burn_rate_per_hr,
        )

    def terminate(self, handle: WorkerHandle) -> None:
        self.events.append(("terminate", handle.lease_id))
        self.terminated_leases.append(handle.lease_id)
        self._handles.pop(handle.lease_id, None)

    def list_leases(self) -> list[WorkerHandle]:
        return list(self._handles.values())


# ---------------------------------------------------------------------------
# 1. EvalRequest validation & backwards compatibility
# ---------------------------------------------------------------------------


def test_eval_request_branch_validation_and_defaults(tmp_lab_paths: LabPaths) -> None:
    default_req = EvalRequest()
    assert default_req.branch_id is None
    assert default_req.round_id is None
    assert default_req.worktree_dir is None
    assert default_req.workspace is None

    valid_req = EvalRequest(branch_id="b1_cnn-01", round_id=1)
    assert valid_req.branch_id == "b1_cnn-01"
    assert valid_req.round_id == 1

    for bad_branch in ("", "../escape", "a/b", "coordinator", "all", "shared", "default", "b 1"):
        with pytest.raises(ValueError):
            EvalRequest(branch_id=bad_branch)

    with pytest.raises(ValueError):
        EvalRequest(branch_id="b1", round_id=-1)
    with pytest.raises(ValueError):
        EvalRequest(branch_id="b1", round_id=True)

    tmp_lab_paths.ensure_dirs(create_worktree=False)
    ws = WorkspaceManager(tmp_lab_paths, lab_id="test")
    ws_b2 = ws.for_branch("b2")
    with pytest.raises(ValueError, match="branch_id"):
        EvalRequest(branch_id="b1", workspace=ws_b2)


# ---------------------------------------------------------------------------
# 2. Multi-branch worktree snapshotting, DB/ledger persistence, & sealed OOD
# ---------------------------------------------------------------------------


def test_two_branches_eval_isolation_persistence_and_sealed_test_replay(
    tmp_lab_paths: LabPaths,
) -> None:
    fx = _create_branch_lab_fixture(tmp_lab_paths, include_ood=True)
    try:
        base_commit = fx.workspace.head_commit()

        b1_wt, _ = fx.workspace.create_branch_worktree("b1")
        b2_wt, _ = fx.workspace.create_branch_worktree("b2")

        # Branch b1: inverted predictor + distinct requirements + distinct checkpoint
        (b1_wt / "predict.py").write_text(
            _make_branch_predict_script(tag="b1", sign=-1.0), encoding="utf-8"
        )
        (b1_wt / "requirements.txt").write_text(
            "numpy\npandas\npyarrow\n# b1-env\n", encoding="utf-8"
        )
        b1_commit = _git_commit_all(b1_wt, "b1: inverted gc predictor")
        _write_checkpoint(b1_wt / "checkpoints" / "m1", slope=3.0, bias=-1.0)

        # Branch b2: accurate predictor importing b2-only helper + distinct requirements/checkpoint
        (b2_wt / "b2_helper.py").write_text("HELPER_TAG = 'b2_only'\n", encoding="utf-8")
        (b2_wt / "predict.py").write_text(
            _make_branch_predict_script(tag="b2", sign=1.0, import_helper="b2_helper"),
            encoding="utf-8",
        )
        (b2_wt / "requirements.txt").write_text(
            "numpy\npandas\npyarrow\n# b2-env\n", encoding="utf-8"
        )
        b2_commit = _git_commit_all(b2_wt, "b2: accurate gc predictor")
        _write_checkpoint(b2_wt / "checkpoints" / "m2", slope=3.0, bias=-1.0)

        assert len({base_commit, b1_commit, b2_commit}) == 3

        grader = BlindedGrader(
            fx.paths,
            fx.policy,
            TASK,
            fx.sandbox,
            fx.workspace,
            fx.ledger,
            fx.lease_manager,
            prepared_splits=fx.prepared,
            n_bootstrap_resamples=200,
        )

        # Evaluate b1
        raw_b1, agent_b1 = grader.run_val_eval(
            EvalRequest(
                phase="research",
                checkpoint="checkpoints/m1",
                backend="local",
                branch_id="b1",
                round_id=1,
            )
        )
        assert raw_b1.eval_id == 1
        assert raw_b1.branch_id == "b1"
        assert raw_b1.round_id == 1
        assert agent_b1.branch_id == "b1"
        assert agent_b1.round_id == 1
        assert raw_b1.git_commit == b1_commit
        assert raw_b1.primary_score is not None and raw_b1.primary_score < -0.90

        arch1 = fx.paths.archive_dir / "eval_0001"
        assert "# branch=b1" in (arch1 / "code_snapshot" / "predict.py").read_text(encoding="utf-8")
        assert not (arch1 / "code_snapshot" / "b2_helper.py").exists()
        assert "# b1-env" in (arch1 / "env" / "requirements.txt").read_text(encoding="utf-8")
        manifest1 = EvalArchiveManifest.model_validate_json(
            (arch1 / "manifest.json").read_text(encoding="utf-8")
        )
        assert manifest1.git_commit == b1_commit

        # Evaluate b2
        raw_b2, agent_b2 = grader.run_val_eval(
            EvalRequest(
                phase="research",
                checkpoint="checkpoints/m2",
                backend="local",
                branch_id="b2",
                round_id=1,
            )
        )
        assert raw_b2.eval_id == 2
        assert raw_b2.branch_id == "b2"
        assert raw_b2.round_id == 1
        assert agent_b2.branch_id == "b2"
        assert agent_b2.round_id == 1
        assert raw_b2.git_commit == b2_commit
        assert raw_b2.primary_score is not None and raw_b2.primary_score > 0.90
        assert raw_b2.primary_score != raw_b1.primary_score

        arch2 = fx.paths.archive_dir / "eval_0002"
        assert "# branch=b2" in (arch2 / "code_snapshot" / "predict.py").read_text(encoding="utf-8")
        assert (arch2 / "code_snapshot" / "b2_helper.py").is_file()
        assert "# b2-env" in (arch2 / "env" / "requirements.txt").read_text(encoding="utf-8")
        manifest2 = EvalArchiveManifest.model_validate_json(
            (arch2 / "manifest.json").read_text(encoding="utf-8")
        )
        assert manifest2.git_commit == b2_commit

        # Verify LabDB & LedgerStore persistence
        assert [r.eval_id for r in fx.db.list_evals(branch_id="b1", round_id=1)] == [1]
        assert [r.eval_id for r in fx.db.list_evals(branch_id="b2", round_id=1)] == [2]
        db_b1 = fx.db.get_eval(1)
        db_b2 = fx.db.get_eval(2)
        assert db_b1 is not None and db_b1.branch_id == "b1" and db_b1.round_id == 1
        assert db_b2 is not None and db_b2.branch_id == "b2" and db_b2.round_id == 1

        eval_entries = [e for e in fx.ledger.read_entries() if e.kind == "eval"]
        assert [(e.payload["branch_id"], e.payload["round_id"]) for e in eval_entries] == [
            ("b1", 1),
            ("b2", 1),
        ]
        ok, count, err = fx.ledger.verify_chain()
        assert ok, f"Ledger chain corrupted (count={count}): {err}"

        # Post-eval sealed OOD test replay on b2's eval_id EVEN AFTER mutating live b2 worktree
        (b2_wt / "predict.py").write_text(
            "raise RuntimeError('corrupted live b2')\n", encoding="utf-8"
        )
        ledger_before = fx.paths.ledger_path.read_text(encoding="utf-8")
        ood_report = grader.run_sealed_test(
            eval_id=raw_b2.eval_id,
            suites=fx.prepared.ood_inputs_paths,
            backend="local",
        )
        assert ood_report["eval_id"] == raw_b2.eval_id
        assert ood_report["code_tree_sha256"] == raw_b2.code_tree_sha256
        assert ood_report["checkpoint_sha256"] == raw_b2.checkpoint_sha256
        assert ood_report["git_commit"] == b2_commit
        assert ood_report["suites"]["heldout_test"]["primary_score"] > 0.95
        assert fx.paths.ledger_path.read_text(encoding="utf-8") == ledger_before
        assert fx.db.count_evals() == 2
    finally:
        fx.close()


# ---------------------------------------------------------------------------
# 3. Remote warm-worker & ephemeral VM branch isolation
# ---------------------------------------------------------------------------


def test_remote_warm_worker_and_ephemeral_vm_branch_isolation(
    tmp_lab_paths: LabPaths,
    tmp_path: Path,
) -> None:
    connector = _PerLeaseMockColabConnector(remote_root=tmp_path / "mock_remote_vms")
    fx = _create_branch_lab_fixture(
        tmp_lab_paths,
        policy_overrides={
            "allowed_backends": ["local", "colab"],
            "allowed_gpus": ["T4", "L4", "A100+HM"],
            "allow_high_burn": True,
            "max_compute_budget": 300.0,
            "rc_consistency_enabled": False,
        },
        connectors={"colab": connector},
        max_concurrent_leases=3,
    )
    try:
        b1_wt, _ = fx.workspace.create_branch_worktree("b1")
        b2_wt, _ = fx.workspace.create_branch_worktree("b2")

        (b1_wt / "predict.py").write_text(
            _make_branch_predict_script(tag="b1", sign=1.0), encoding="utf-8"
        )
        (b1_wt / "requirements.txt").write_text("numpy\n# b1-remote-lock\n", encoding="utf-8")
        _git_commit_all(b1_wt, "b1 remote predict")

        (b2_wt / "predict.py").write_text(
            _make_branch_predict_script(tag="b2", sign=1.0), encoding="utf-8"
        )
        (b2_wt / "requirements.txt").write_text("numpy\n# b2-remote-lock\n", encoding="utf-8")
        _git_commit_all(b2_wt, "b2 remote predict")

        # Acquire concurrent warm VMs on DIFFERENT GPU shapes for b1 (L4) and b2 (A100+HM)
        warm_b1 = fx.lease_manager.acquire_warm_worker(
            "colab",
            ResourceSpec(backend="colab", gpu="L4"),
            branch_id="b1",
        )
        warm_b2 = fx.lease_manager.acquire_warm_worker(
            "colab",
            ResourceSpec(backend="colab", gpu="A100+HM", allow_high_burn=True),
            branch_id="b2",
        )
        assert warm_b1.lease_id != warm_b2.lease_id

        # Seed distinct checkpoints inside each branch's scoped remote workdir
        local_seed_b1 = _write_checkpoint(tmp_path / "seed_b1", slope=-3.0, bias=1.0)
        local_seed_b2 = _write_checkpoint(tmp_path / "seed_b2", slope=3.0, bias=-1.0)
        connector.seed_remote_dir(warm_b1.lease_id, "/content/weave/b1/ckpts/best", local_seed_b1)
        connector.seed_remote_dir(warm_b2.lease_id, "/content/weave/b2/ckpts/best", local_seed_b2)

        grader = BlindedGrader(
            fx.paths,
            fx.policy,
            TASK,
            fx.sandbox,
            fx.workspace,
            fx.ledger,
            fx.lease_manager,
            prepared_splits=fx.prepared,
            n_bootstrap_resamples=200,
            remote_poll_interval_s=0.01,
        )

        # 0) Cross-branch and unscoped remote: checkpoint paths MUST be rejected fail-closed!
        for bad_remote in (
            "remote:/content/weave/b2/ckpts/best",
            "remote:/content/weave/ckpts/best",
            "remote:/content/weave/b1_evil/ckpts/best",
            "remote:/etc/passwd",
        ):
            with pytest.raises(PathContainmentError):
                grader.run_val_eval(
                    EvalRequest(
                        phase="research",
                        checkpoint=bad_remote,
                        backend="colab",
                        gpu=None,
                        branch_id="b1",
                        round_id=1,
                    )
                )

        # 1) b1 evaluates with gpu=None -> must reuse warm_b1 (L4), never touching warm_b2
        raw_b1, _ = grader.run_val_eval(
            EvalRequest(
                phase="research",
                checkpoint="remote:/content/weave/b1/ckpts/best",
                backend="colab",
                gpu=None,
                branch_id="b1",
                round_id=1,
            )
        )
        assert raw_b1.lease_id == warm_b1.lease_id
        assert raw_b1.gpu_shape == "L4"
        assert raw_b1.branch_id == "b1"
        assert raw_b1.round_id == 1
        assert raw_b1.primary_score is not None and raw_b1.primary_score < -0.90
        assert connector.terminated_leases == []

        # 2) b2 evaluates with explicit gpu="A100+HM" -> must reuse warm_b2, leaving warm_b1 alive
        raw_b2, _ = grader.run_val_eval(
            EvalRequest(
                phase="research",
                checkpoint="remote:/content/weave/b2/ckpts/best",
                backend="colab",
                gpu="A100+HM",
                branch_id="b2",
                round_id=1,
            )
        )
        assert raw_b2.lease_id == warm_b2.lease_id
        assert raw_b2.gpu_shape == "A100+HM"
        assert raw_b2.branch_id == "b2"
        assert raw_b2.round_id == 1
        assert raw_b2.primary_score is not None and raw_b2.primary_score > 0.90
        assert connector.terminated_leases == []
        assert fx.lease_manager.get_active_warm_worker("colab", branch_id="b1") == warm_b1
        assert fx.lease_manager.get_active_warm_worker("colab", branch_id="b2") == warm_b2

        # 3) b1 switches GPU (L4 -> T4) with a remote checkpoint -> pulls from warm_b1, rotates
        #    ONLY b1's lease to T4, leaving warm_b2 (A100+HM) untouched!
        raw_b1_t4, _ = grader.run_val_eval(
            EvalRequest(
                phase="research",
                checkpoint="remote:/content/weave/b1/ckpts/best",
                backend="colab",
                gpu="T4",
                branch_id="b1",
                round_id=2,
            )
        )
        assert raw_b1_t4.gpu_shape == "T4"
        assert raw_b1_t4.branch_id == "b1"
        assert raw_b1_t4.round_id == 2
        assert raw_b1_t4.lease_id != warm_b1.lease_id
        assert raw_b1_t4.lease_id != warm_b2.lease_id
        assert raw_b1_t4.primary_score is not None and raw_b1_t4.primary_score < -0.90
        assert connector.terminated_leases == [warm_b1.lease_id]
        assert fx.lease_manager.get_active_warm_worker("colab", branch_id="b2") == warm_b2

        # 4) b2 evaluates with separate_eval_vm=True -> pulls remote ckpt from warm_b2, stages
        #    b2's lockfile, records branch_id="b2" on the ephemeral LeaseRecord, and keeps warm_b2!
        raw_b2_eph, _ = grader.run_val_eval(
            EvalRequest(
                phase="research",
                checkpoint="remote:/content/weave/b2/ckpts/best",
                backend="colab",
                gpu="T4",
                separate_eval_vm=True,
                branch_id="b2",
                round_id=2,
            )
        )
        assert raw_b2_eph.branch_id == "b2"
        assert raw_b2_eph.round_id == 2
        assert raw_b2_eph.primary_score is not None and raw_b2_eph.primary_score > 0.90
        assert raw_b2_eph.lease_id is not None and raw_b2_eph.lease_id.startswith("evalvm-")

        eph_lease = fx.global_db.get_lease(raw_b2_eph.lease_id)
        assert eph_lease is not None
        assert eph_lease.branch_id == "b2"
        assert eph_lease.state == LeaseState.TERMINATED
        assert eph_lease.metadata.get("ephemeral_eval_vm") is True
        assert eph_lease.metadata.get("branch_id") == "b2"

        # Confirm b2's lockfile (not base main's or b1's) was staged onto the ephemeral VM
        assert any(
            lid == raw_b2_eph.lease_id and rel == "requirements.txt"
            for lid, _rdst, rel in connector.staged_in_files
        )
        arch_eph_req = (
            fx.paths.archive_dir / f"eval_{raw_b2_eph.eval_id:04d}" / "env" / "requirements.txt"
        ).read_text(encoding="utf-8")
        assert "# b2-remote-lock" in arch_eph_req

        # warm_b2 remained alive throughout & GlobalLeaseDB isolates branch lease listings
        assert fx.lease_manager.get_active_warm_worker("colab", branch_id="b2") == warm_b2
        b2_lease_ids = {
            rec.lease_id
            for rec in fx.global_db.list_leases(lab_id=fx.policy.lab_id, branch_id="b2")
        }
        b1_lease_ids = {
            rec.lease_id
            for rec in fx.global_db.list_leases(lab_id=fx.policy.lab_id, branch_id="b1")
        }
        assert {warm_b2.lease_id, raw_b2_eph.lease_id}.issubset(b2_lease_ids)
        assert b2_lease_ids.isdisjoint(b1_lease_ids)
        assert fx.lease_manager.branch_lease_cost("b2") >= 0.0
    finally:
        fx.close()


# ---------------------------------------------------------------------------
# 4. Single-branch backwards compatibility & LADDER receipt branch preservation
# ---------------------------------------------------------------------------


def test_single_branch_eval_backwards_compatible_and_ladder_tags_preserved(
    tmp_lab_paths: LabPaths,
) -> None:
    fx = _create_branch_lab_fixture(
        tmp_lab_paths,
        policy_overrides={
            "exploration_mode": ExplorationMode.SINGLE,
            "portfolio_branches": 1,
            "max_parallel_branches": 1,
            "feedback_mode": FeedbackMode.LADDER,
            "ladder_step": 0.05,
        },
        base_predict_script=_make_branch_predict_script(tag="single", sign=1.0),
    )
    try:
        base_commit = fx.workspace.head_commit()
        _write_checkpoint(fx.paths.worktree_dir / "checkpoints" / "m1", slope=3.0, bias=-1.0)

        grader = BlindedGrader(
            fx.paths,
            fx.policy,
            TASK,
            fx.sandbox,
            fx.workspace,
            fx.ledger,
            fx.lease_manager,
            prepared_splits=fx.prepared,
            n_bootstrap_resamples=200,
        )

        # Single-branch EvalRequest (all branch fields omitted)
        raw_single, agent_single = grader.run_val_eval(
            EvalRequest(phase="research", checkpoint="checkpoints/m1", backend="local")
        )
        assert raw_single.eval_id == 1
        assert raw_single.branch_id is None
        assert raw_single.round_id is None
        assert agent_single.branch_id is None
        assert agent_single.round_id is None
        assert raw_single.git_commit == base_commit
        assert raw_single.primary_score is not None and raw_single.primary_score > 0.90
        assert agent_single.redacted is False

        # Branch eval that fails to beat LADDER threshold -> redacted, yet preserves branch/round!
        b1_wt, _ = fx.workspace.create_branch_worktree("b1")
        _write_checkpoint(b1_wt / "checkpoints" / "m1", slope=3.0, bias=-1.0)
        raw_b1, agent_b1 = grader.run_val_eval(
            EvalRequest(
                phase="research",
                checkpoint="checkpoints/m1",
                backend="local",
                branch_id="b1",
                round_id=2,
            )
        )
        assert raw_b1.branch_id == "b1"
        assert raw_b1.round_id == 2
        assert agent_b1.redacted is True
        assert agent_b1.primary_score is None
        assert agent_b1.branch_id == "b1"
        assert agent_b1.round_id == 2
        san_db = fx.db.get_sanitized_eval(raw_b1.eval_id)
        assert san_db is not None
        assert san_db.branch_id == "b1"
        assert san_db.round_id == 2
        assert san_db.redacted is True
    finally:
        fx.close()


# ---------------------------------------------------------------------------
# 5. Security containment, explicit workspace/worktree overrides, & concurrency
# ---------------------------------------------------------------------------


def test_branch_security_containment_overrides_and_concurrent_evals(
    tmp_lab_paths: LabPaths,
    tmp_path: Path,
) -> None:
    fx = _create_branch_lab_fixture(
        tmp_lab_paths,
        policy_overrides={
            "eval_isolation_mode": EvalIsolationMode.PUBLIC_VAL_INPUTS,
            "rc_consistency_enabled": False,
        },
    )
    try:
        b1_wt, _ = fx.workspace.create_branch_worktree("b1")
        b2_wt, _ = fx.workspace.create_branch_worktree("b2")

        (b1_wt / "predict.py").write_text(
            _make_branch_predict_script(tag="b1", sign=-1.0), encoding="utf-8"
        )
        _git_commit_all(b1_wt, "b1 commit")
        _write_checkpoint(b1_wt / "checkpoints" / "m1", slope=3.0, bias=-1.0)

        (b2_wt / "predict.py").write_text(
            _make_branch_predict_script(tag="b2", sign=1.0), encoding="utf-8"
        )
        _git_commit_all(b2_wt, "b2 commit")
        _write_checkpoint(b2_wt / "checkpoints" / "m2", slope=3.0, bias=-1.0)

        # Write a valid public prediction parquet inside b2 only
        val_in = pd.read_parquet(fx.prepared.val_inputs_path)
        preds_df = pd.DataFrame(
            {
                "row_id": val_in["row_id"].tolist(),
                "target": [3.0 * _gc_signal(s) - 1.0 for s in val_in["sequence"].tolist()],
            }
        )
        b2_preds = b2_wt / "b2_preds.parquet"
        preds_df.to_parquet(b2_preds, index=False)

        grader = BlindedGrader(
            fx.paths,
            fx.policy,
            TASK,
            fx.sandbox,
            fx.workspace,
            fx.ledger,
            fx.lease_manager,
            prepared_splits=fx.prepared,
            n_bootstrap_resamples=200,
        )

        # Cross-branch checkpoint traversal MUST be rejected
        with pytest.raises(PathContainmentError):
            grader.run_val_eval(
                EvalRequest(
                    phase="research",
                    checkpoint="../../b2/worktree/checkpoints/m2",
                    backend="local",
                    branch_id="b1",
                )
            )
        with pytest.raises(PathContainmentError):
            grader.run_val_eval(
                EvalRequest(
                    phase="research",
                    checkpoint=str(b2_wt / "checkpoints" / "m2"),
                    backend="local",
                    branch_id="b1",
                )
            )

        # Cross-branch preds traversal MUST be rejected
        with pytest.raises(PathContainmentError):
            grader.run_val_eval(
                EvalRequest(
                    phase="research",
                    preds=str(b2_preds),
                    backend="local",
                    branch_id="b1",
                )
            )

        # Symlinked worktree_dir MUST be rejected
        symlink_wt = tmp_path / "symlink_wt"
        os.symlink(b1_wt, symlink_wt)
        with pytest.raises(SymlinkViolationError):
            grader.run_val_eval(
                EvalRequest(
                    phase="research",
                    checkpoint="checkpoints/m1",
                    backend="local",
                    worktree_dir=symlink_wt,
                )
            )

        # Symlinked .pixi inside b1 rejects b1 without breaking b2
        pixi_target = tmp_path / "outside_pixi"
        pixi_target.mkdir()
        os.symlink(pixi_target, b1_wt / ".pixi")
        try:
            with pytest.raises(SymlinkViolationError):
                grader.run_val_eval(
                    EvalRequest(
                        phase="research",
                        checkpoint="checkpoints/m1",
                        backend="local",
                        branch_id="b1",
                    )
                )
            # b2 still evaluates cleanly via explicit workspace override
            ws_b2 = fx.workspace.for_branch("b2")
            raw_b2_ws, _ = grader.run_val_eval(
                EvalRequest(
                    phase="research",
                    preds="b2_preds.parquet",
                    backend="local",
                    workspace=ws_b2,
                    round_id=1,
                )
            )
            assert raw_b2_ws.eval_id == 1
            assert raw_b2_ws.branch_id == "b2"
            assert raw_b2_ws.round_id == 1
            assert raw_b2_ws.primary_score is not None and raw_b2_ws.primary_score > 0.90
        finally:
            (b1_wt / ".pixi").unlink()

        # Conflicting workspace + worktree_dir MUST be rejected fail-closed
        with pytest.raises(ValueError, match="conflicts with"):
            grader.run_val_eval(
                EvalRequest(
                    phase="research",
                    checkpoint="checkpoints/m1",
                    backend="local",
                    workspace=fx.workspace.for_branch("b1"),
                    worktree_dir=b2_wt,
                )
            )

        # Explicit worktree_dir override (without workspace) snapshots b1 accurately
        raw_wt_override, _ = grader.run_val_eval(
            EvalRequest(
                phase="research",
                checkpoint="checkpoints/m1",
                backend="local",
                worktree_dir=b1_wt,
                branch_id="b1",
                round_id=1,
            )
        )
        assert raw_wt_override.eval_id == 2
        assert raw_wt_override.branch_id == "b1"
        assert raw_wt_override.primary_score is not None and raw_wt_override.primary_score < -0.90

        # Concurrent evaluations from b1 and b2 serialize cleanly under _eval_lock
        req_b1 = EvalRequest(
            phase="research",
            checkpoint="checkpoints/m1",
            backend="local",
            branch_id="b1",
            round_id=2,
        )
        req_b2 = EvalRequest(
            phase="research",
            checkpoint="checkpoints/m2",
            backend="local",
            branch_id="b2",
            round_id=2,
        )
        with ThreadPoolExecutor(max_workers=2) as pool:
            f1 = pool.submit(grader.run_val_eval, req_b1)
            f2 = pool.submit(grader.run_val_eval, req_b2)
            r1, _ = f1.result()
            r2, _ = f2.result()

        assert {r1.eval_id, r2.eval_id} == {3, 4}
        assert r1.branch_id == "b1" and r1.round_id == 2
        assert r2.branch_id == "b2" and r2.round_id == 2
        assert r1.primary_score is not None and r1.primary_score < -0.90
        assert r2.primary_score is not None and r2.primary_score > 0.90

        ok, count, err = fx.ledger.verify_chain()
        assert ok, f"Ledger chain corrupted after concurrent branch evals (count={count}): {err}"
    finally:
        fx.close()


def test_branch_remote_checkpoint_prefix_resolution_for_colab_and_ssh() -> None:
    """Verify `_resolve_branch_remote_checkpoint_path` allows own prefix and blocks siblings."""
    from weave.lab.grader import _resolve_branch_remote_checkpoint_path

    colab_handle = WorkerHandle(
        lease_id="lease-c1",
        backend="colab",
        worker_ref="colab-1",
        work_dir="/content/weave",
    )
    assert (
        _resolve_branch_remote_checkpoint_path(
            "/content/weave/b1/ckpts/best",
            handle=colab_handle,
            branch_id="b1",
        )
        == "/content/weave/b1/ckpts/best"
    )
    assert (
        _resolve_branch_remote_checkpoint_path(
            "ckpts/best",
            handle=colab_handle,
            branch_id="b1",
        )
        == "/content/weave/b1/ckpts/best"
    )
    with pytest.raises(PathContainmentError):
        _resolve_branch_remote_checkpoint_path(
            "/content/weave/b2/ckpts/best",
            handle=colab_handle,
            branch_id="b1",
        )

    ssh_handle = WorkerHandle(
        lease_id="lease-s1",
        backend="ssh",
        worker_ref="ssh-1",
        work_dir="/home/user/shared",
        metadata={"remote_workdir": "/srv/custom_b1"},
    )
    assert (
        _resolve_branch_remote_checkpoint_path(
            "/home/user/shared/branches/b1/ckpt",
            handle=ssh_handle,
            branch_id="b1",
        )
        == "/home/user/shared/branches/b1/ckpt"
    )
    assert (
        _resolve_branch_remote_checkpoint_path(
            "/srv/custom_b1/ckpt",
            handle=ssh_handle,
            branch_id="b1",
        )
        == "/srv/custom_b1/ckpt"
    )
    with pytest.raises(PathContainmentError):
        _resolve_branch_remote_checkpoint_path(
            "/home/user/shared/branches/b2/ckpt",
            handle=ssh_handle,
            branch_id="b1",
        )
    with pytest.raises(PathContainmentError):
        _resolve_branch_remote_checkpoint_path(
            "/srv/custom_b1_sibling/ckpt",
            handle=ssh_handle,
            branch_id="b1",
        )
