"""End-to-end integration tests for `BlindedGrader` on `PROFILE_1D` (`seq2initiation`)."""

from __future__ import annotations

import gzip
import hashlib
import json
import posixpath
import shutil
import struct
import subprocess
import sys
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml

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
from weave.lab.grader import BlindedGrader, EvalRequest, PredictionExecutionError
from weave.lab.leases import LeaseManager
from weave.lab.ledger import LedgerStore
from weave.lab.workspace import WorkspaceManager
from weave.paths import LabPaths, hash_directory_tree
from weave.sandbox import BwrapSandbox
from weave.tasks.base import DatasetBundle, PreparedSplitFiles
from weave.tasks.seq2initiation import TASK
from weave.tasks.seq2initiation.fasta import (
    reverse_complement_preserve_case,
    write_contigs_with_fai,
)
from weave.types import (
    CampaignPolicy,
    EvalIsolationMode,
    FeedbackMode,
    ResourceSpec,
)

# ---------------------------------------------------------------------------
# Deterministic RC-equivariant signal & dataset builders
# ---------------------------------------------------------------------------


def _write_gz_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as handle:
        handle.write(text)


def _write_epic_bin(path: Path, arr: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    flat = np.ascontiguousarray(arr)
    payload = struct.pack("<Q", flat.size) + flat.tobytes()
    with gzip.open(path, "wb") as handle:
        handle.write(payload)


def _score_5to3_profile(seq: str) -> np.ndarray:
    """Deterministic unit-interval 1D initiation signal in 5'->3' orientation."""
    s = seq.upper()
    n = len(s)
    base_val = {"A": 0.0, "T": 0.0, "C": 0.12, "G": 0.18}
    dinuc_bonus = {
        "CA": 0.08,
        "CC": 0.14,
        "CG": 0.65,
        "CT": 0.05,
        "GA": 0.11,
        "GC": 0.27,
        "GG": 0.21,
        "GT": 0.07,
    }
    out = np.zeros(n, dtype=np.float32)
    for i, ch in enumerate(s):
        v = base_val.get(ch, 0.0)
        if v > 0.0 and i + 1 < n:
            v += dinuc_bonus.get(s[i : i + 2], 0.0)
            if i >= 1 and s[i - 1] in ("A", "C"):
                v += 0.04 if s[i - 1] == "A" else 0.09
        if i + 3 < n and s[i : i + 4] == "TATA":
            v = 0.77
        out[i] = np.float32(min(0.98, v))
    return out


def _window_targets_from_seq(seq: str) -> np.ndarray:
    """Return `(2, L)` `(+, -)` targets in genomic order for window `seq`."""
    plus = _score_5to3_profile(seq)
    minus = _score_5to3_profile(reverse_complement_preserve_case(seq))[::-1]
    return np.stack([plus, minus], axis=0).astype(np.float32)


def _make_dna_sequences(rng: np.random.Generator, n: int, length: int) -> list[str]:
    bases = np.array(["A", "C", "G", "T", "a", "c", "g", "t"])
    return ["".join(bases[rng.integers(0, len(bases), size=length)].tolist()) for _ in range(n)]


# Self-contained RC-equivariant Zone 3 / remote predict.py supporting BOTH
# windowed `.npz` and native `.init.yaml` inputs without importing `weave`.
_SYNTHETIC_RC_PREDICT_SCRIPT = """from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

import numpy as np
import yaml

_COMP_TRANS = str.maketrans(
    "ACGTURYKMSWBDHVNacgturykmswbdhvn",
    "TGCAAYRMKSWVHDBNtgcaayrmkswvhdbn",
)


def _rc(seq: str) -> str:
    return seq.translate(_COMP_TRANS)[::-1]


def _score_5to3(seq: str, scale: float) -> np.ndarray:
    s = seq.upper()
    n = len(s)
    base_val = {"A": 0.0, "T": 0.0, "C": 0.12, "G": 0.18}
    dinuc_bonus = {
        "CA": 0.08,
        "CC": 0.14,
        "CG": 0.65,
        "CT": 0.05,
        "GA": 0.11,
        "GC": 0.27,
        "GG": 0.21,
        "GT": 0.07,
    }
    out = np.zeros(n, dtype=np.float32)
    for i, ch in enumerate(s):
        v = base_val.get(ch, 0.0)
        if v > 0.0 and i + 1 < n:
            v += dinuc_bonus.get(s[i : i + 2], 0.0)
            if i >= 1 and s[i - 1] in ("A", "C"):
                v += 0.04 if s[i - 1] == "A" else 0.09
        if i + 3 < n and s[i : i + 4] == "TATA":
            v = 0.77
        out[i] = np.float32(min(0.98, v) * scale)
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def _read_fasta(path: Path) -> dict[str, str]:
    contigs: dict[str, list[str]] = {}
    cur: str | None = None
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            s = line.strip()
            if not s:
                continue
            if s.startswith(">"):
                cur = s[1:].split(None, 1)[0]
                contigs[cur] = []
            elif cur is not None:
                contigs[cur].append(s)
    return {k: "".join(v) for k, v in contigs.items()}


def _read_bed(path: Path) -> list[tuple[str, int, int, str]]:
    with open(path, "rb") as raw:
        is_gz = raw.read(2) == b"\\x1f\\x8b"
    ivs: list[tuple[str, int, int, str]] = []
    with (
        gzip.open(path, "rt", encoding="utf-8") if is_gz else open(path, encoding="utf-8")
    ) as handle:
        for line in handle:
            s = line.strip()
            if not s or s.startswith("#") or s.startswith("track ") or s.startswith("browser "):
                continue
            parts = s.split("\\t") if "\\t" in s else s.split()
            ivs.append((parts[0], int(parts[1]), int(parts[2]), parts[5]))
    return ivs


def _predict_native_entry(yaml_path: Path, scale: float) -> np.ndarray:
    doc = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    if isinstance(doc.get("species"), list):
        parts = [
            _predict_native_spec(
                yaml_path.parent / str(entry["genome_fasta"]),
                yaml_path.parent / str(entry["template_bed"]),
                scale,
            )
            for entry in doc["species"]
        ]
        return np.concatenate(parts) if parts else np.empty(0, dtype=np.float32)
    return _predict_native_spec(
        yaml_path.parent / str(doc["genome_fasta"]),
        yaml_path.parent / str(doc["template_bed"]),
        scale,
    )


def _predict_native_spec(fa_path: Path, bed_path: Path, scale: float) -> np.ndarray:
    contigs = _read_fasta(fa_path)
    ivs = _read_bed(bed_path)
    chunks: list[np.ndarray] = []
    for chrom, start, end, strand in ivs:
        sub = contigs[chrom][start:end]
        if strand == "-":
            chunks.append(_score_5to3(_rc(sub), scale)[::-1])
        else:
            chunks.append(_score_5to3(sub, scale))
    return np.concatenate(chunks) if chunks else np.empty(0, dtype=np.float32)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    ckpt = json.loads((args.checkpoint / "checkpoint.json").read_text(encoding="utf-8"))
    scale = float(ckpt.get("scale", 1.0))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.input.suffix.lower() == ".npz":
        with np.load(args.input, allow_pickle=False) as zf:
            row_id = np.asarray(zf["row_id"])
            seqs = np.asarray(zf["sequences"])
        rows: list[np.ndarray] = []
        for item in seqs.tolist():
            seq_s = item.decode("utf-8") if isinstance(item, (bytes, np.bytes_)) else str(item)
            plus = _score_5to3(seq_s, scale)
            minus = _score_5to3(_rc(seq_s), scale)[::-1]
            rows.append(np.stack([plus, minus], axis=0))
        preds = np.stack(rows, axis=0).astype(np.float32)
        with open(args.output, "wb") as handle:
            np.savez(handle, row_id=row_id, preds=preds)
        return

    preds_1d = _predict_native_entry(args.input, scale)
    with open(args.output, "wb") as handle:
        np.savez(handle, preds=preds_1d)


if __name__ == "__main__":
    main()
"""


# ---------------------------------------------------------------------------
# Mock remote ColabConnector supporting both file & directory mounts
# ---------------------------------------------------------------------------


@dataclass
class _MockColabConnector:
    """In-process mock remote GPU connector recording staging, mounts, and cleanup."""

    remote_root: Path
    fail_on_submit: bool = False
    fail_on_remove_dir: bool = False
    available_budget: float = 200.0
    events: list[tuple[Any, ...]] = field(default_factory=list)
    staged_in_paths: list[tuple[str, str, Path, bool]] = field(default_factory=list)
    removed_dirs: list[str] = field(default_factory=list)
    terminated_leases: list[str] = field(default_factory=list)
    _handles: dict[str, WorkerHandle] = field(default_factory=dict)
    _jobs: dict[str, JobStatus] = field(default_factory=dict)
    _job_logs: dict[str, bytes] = field(default_factory=dict)

    @property
    def name(self) -> str:
        return "colab"

    def _map_remote(self, remote_path: str) -> Path:
        return self.remote_root / remote_path.lstrip("/")

    def probe(self, spec: ResourceSpec) -> CapacityQuote:
        self.events.append(("probe", spec.backend, spec.gpu))
        return CapacityQuote(
            backend="colab",
            available=True,
            gpu_shape=spec.gpu,
            estimated_burn_rate_per_hr=1.13,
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
        handle = WorkerHandle(
            lease_id=lease_id,
            backend="colab",
            worker_ref=f"colab-sess-{lease_id}",
            gpu_shape=spec.gpu,
            work_dir="/content/weave",
            burn_rate_per_hr=1.13,
        )
        self._handles[lease_id] = handle
        self._map_remote(handle.work_dir).mkdir(parents=True, exist_ok=True)
        return handle

    def clean_remote_pgids(self, handle: WorkerHandle) -> int:
        self.events.append(("clean_remote_pgids", handle.lease_id))
        return 1

    def prepare_isolated_eval_dir(self, handle: WorkerHandle, eval_id: int | str) -> str:
        remote_dir = f"/content/.weave_evals/eval_{eval_id}_{uuid.uuid4().hex[:6]}"
        self._map_remote(remote_dir).mkdir(parents=True, exist_ok=True)
        self.events.append(("prepare_isolated_eval_dir", handle.lease_id, remote_dir))
        return remote_dir

    def remove_remote_dir(self, handle: WorkerHandle, remote_dir: str) -> None:
        self.events.append(("remove_remote_dir", handle.lease_id, remote_dir))
        if self.fail_on_remove_dir:
            raise RuntimeError(f"simulated remove_remote_dir failure on {remote_dir}")
        self.removed_dirs.append(remote_dir)
        mapped = self._map_remote(remote_dir)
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
        self.staged_in_paths.append((handle.lease_id, remote_dst, local_src, local_src.is_dir()))
        dst = self._map_remote(remote_dst)
        if local_src.is_file():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(local_src, dst)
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
        if self.fail_on_submit:
            self._jobs[job.job_id] = JobStatus(
                job_id=job.job_id,
                state=JobState.FAILED,
                exit_code=1,
                error="simulated remote predict failure",
            )
            self._job_logs[job.job_id] = b"simulated remote predict failure\n"
            return ref

        mapped_cmd: list[str] = []
        for idx, tok in enumerate(job.cmd):
            if idx == 0 and tok in {"python", "python3"}:
                mapped_cmd.append(sys.executable)
            elif tok.startswith("/content/"):
                mapped_cmd.append(str(self._map_remote(tok)))
            else:
                mapped_cmd.append(tok)
        mapped_cwd = (
            self._map_remote(job.cwd) if job.cwd.startswith("/content/") else Path(job.cwd)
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
        src = self._map_remote(remote_src)
        if not src.exists():
            raise FileNotFoundError(f"Mock remote path missing: {remote_src}")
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

    def heartbeat(self, handle: WorkerHandle) -> HeartbeatStatus:
        return HeartbeatStatus(
            lease_id=handle.lease_id,
            alive=handle.lease_id in self._handles,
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
# Fixtures & Lab Builders
# ---------------------------------------------------------------------------


@dataclass
class _ProfileLabFixture:
    paths: LabPaths
    policy: CampaignPolicy
    db: LabDB
    global_db: GlobalLeaseDB
    ledger: LedgerStore
    workspace: WorkspaceManager
    lease_manager: LeaseManager
    sandbox: BwrapSandbox
    prepared: PreparedSplitFiles

    def close(self) -> None:
        self.lease_manager.release_lab_leases()
        self.db.close()
        self.global_db.close()


def _make_variant_effect_npz(path: Path, *, rng: np.random.Generator) -> Path:
    """Create a deterministic promoter ISM `variant_effect.npz` with strong ref->alt deltas."""
    seqs: list[str] = []
    targets: list[np.ndarray] = []
    var_ids: list[str] = []
    roles: list[str] = []
    grp_ids: list[str] = []
    win_len = 32
    for g_idx in range(3):
        base_seq = list("AAAT" * 8)
        # Insert 3 CG peaks on ref for promoter g_idx
        for pos in (4, 12, 20):
            base_seq[pos : pos + 2] = ["C", "G"]
        ref_seq = "".join(base_seq)
        ref_target = _window_targets_from_seq(ref_seq)
        for v_idx, mut_pos in enumerate((4, 12, 20)):
            vid = f"prom{g_idx}_v{v_idx}"
            gid = f"prom_{g_idx}"
            seqs.append(ref_seq)
            targets.append(ref_target)
            var_ids.append(vid)
            roles.append("ref")
            grp_ids.append(gid)

            alt_chars = list(ref_seq)
            # Flip CG -> AT (negative delta) or add extra CG (positive delta)
            if v_idx == 2:
                alt_chars[26:28] = ["C", "G"]
                alt_chars[28:30] = ["C", "G"]
            else:
                alt_chars[mut_pos : mut_pos + 2] = ["A", "T"]
            alt_seq = "".join(alt_chars)
            seqs.append(alt_seq)
            targets.append(_window_targets_from_seq(alt_seq))
            var_ids.append(vid)
            roles.append("alt")
            grp_ids.append(gid)

    _ = rng
    np.savez(
        path,
        sequences=np.asarray(seqs),
        targets=np.stack(targets, axis=0).astype(np.float32),
        variant_id=np.asarray(var_ids),
        allele_role=np.asarray(roles),
        group_id=np.asarray(grp_ids),
        contigs=np.asarray(["chr_ve"] * len(seqs)),
        starts=np.asarray([i * win_len for i in range(len(seqs))], dtype=np.int64),
    )
    return path


def _build_windowed_profile_lab(
    paths: LabPaths,
    *,
    seed: int = 23,
) -> tuple[_ProfileLabFixture, dict[str, Path]]:
    paths.ensure_dirs(create_worktree=False)
    rng = np.random.default_rng(seed)
    raw_dir = paths.lab_home / "raw_inputs"
    raw_dir.mkdir(parents=True, exist_ok=True)

    win_len = 48
    tr_seqs = _make_dna_sequences(rng, 16, win_len)
    va_seqs = _make_dna_sequences(rng, 12, win_len)
    ho_seqs = _make_dna_sequences(rng, 10, win_len)

    tr_targets = np.stack([_window_targets_from_seq(s) for s in tr_seqs], axis=0)
    va_targets = np.stack([_window_targets_from_seq(s) for s in va_seqs], axis=0)
    ho_targets = np.stack([_window_targets_from_seq(s) for s in ho_seqs], axis=0)

    va_mask1 = np.ones((len(va_seqs), 2, win_len), dtype=bool)
    va_mask1[:, :, :8] = False

    tr_npz = raw_dir / "train.npz"
    va_npz = raw_dir / "val.npz"
    ho_npz = raw_dir / "heldout_test.npz"
    ve_npz = _make_variant_effect_npz(raw_dir / "variant_effect.npz", rng=rng)

    np.savez(
        tr_npz,
        sequences=np.asarray(tr_seqs),
        targets=tr_targets,
        contigs=np.asarray(["chr_tr1"] * len(tr_seqs)),
        starts=np.asarray([i * 100 for i in range(len(tr_seqs))], dtype=np.int64),
        srna_control=np.zeros_like(tr_targets),
    )
    np.savez(
        va_npz,
        sequences=np.asarray(va_seqs),
        targets=va_targets,
        contigs=np.asarray(["chr_va1"] * len(va_seqs)),
        starts=np.asarray([i * 100 for i in range(len(va_seqs))], dtype=np.int64),
        mask1=va_mask1,
    )
    np.savez(
        ho_npz,
        sequences=np.asarray(ho_seqs),
        targets=ho_targets,
        contigs=np.asarray(["chr_ho1"] * len(ho_seqs)),
        starts=np.asarray([i * 100 for i in range(len(ho_seqs))], dtype=np.int64),
    )

    public_dir = paths.lab_home / "public"
    prepared = TASK.prepare_dataset(
        DatasetBundle(
            train_path=tr_npz,
            val_path=va_npz,
            ood_paths={"heldout_test": ho_npz, "variant_effect": ve_npz},
        ),
        public_dir=public_dir,
        sealed_dir=paths.sealed_dir,
        seed=seed,
    )

    policy = CampaignPolicy(
        lab_id=paths.lab_home.name,
        task_name="seq2initiation",
        primary_metric="profile.geom_mean",
        higher_is_better=True,
        allowed_backends=["local"],
        max_val_evals=10,
        baseline_max_evals=3,
        feedback_mode=FeedbackMode.FULL,
        eval_isolation_mode=EvalIsolationMode.STRICT_BLIND,
        rc_consistency_enabled=True,
        reference_score=0.99,
    )
    paths.policy_path.write_text(policy.canonical_json() + "\n", encoding="utf-8")
    paths.policy_sha256_path.write_text(policy.canonical_sha256() + "\n", encoding="utf-8")

    db = LabDB(paths.db_path)
    global_db = GlobalLeaseDB(paths.global_leases_db)
    ledger = LedgerStore(paths, db, policy.feedback_mode)
    db.set_meta("prepared_splits", prepared.model_dump(mode="json"))
    trivial = TASK.compute_trivial_floor(prepared, primary_metric=policy.primary_metric)
    ledger.write_anchors({"trivial": trivial})

    workspace = WorkspaceManager(paths, lab_id=policy.lab_id, db=db)
    workspace.init_greenfield(TASK.get_templates())  # type: ignore[attr-defined]

    lease_manager = LeaseManager(
        global_db, policy.lab_id, {}, max_budget=50.0, reserve_budget=0.0, auto_start_reaper=False
    )
    fx = _ProfileLabFixture(
        paths=paths,
        policy=policy,
        db=db,
        global_db=global_db,
        ledger=ledger,
        workspace=workspace,
        lease_manager=lease_manager,
        sandbox=BwrapSandbox(use_cgroups=False),
        prepared=prepared,
    )
    return fx, {"heldout_test": ho_npz, "variant_effect": ve_npz}


def _build_native_epic_profile_lab(
    paths: LabPaths,
    *,
    policy_overrides: dict[str, Any] | None = None,
    connectors: dict[str, Any] | None = None,
    seed: int = 37,
) -> tuple[_ProfileLabFixture, dict[str, Path]]:
    paths.ensure_dirs(create_worktree=False)
    rng = np.random.default_rng(seed)
    raw_dir = paths.lab_home / "raw_inputs"
    raw_dir.mkdir(parents=True, exist_ok=True)

    archive = raw_dir / "epic_archive"
    tr_seq = "".join(_make_dna_sequences(rng, 1, 600))
    va_seq = "".join(_make_dna_sequences(rng, 1, 600))
    _write_gz_text(
        archive / "genome" / "genome.fa.gz",
        f">chr_tr1\n{tr_seq}\n>chr_va1\n{va_seq}\n",
    )

    # Train intervals (+ before -): [40, 240) and [300, 500) -> 800 positions
    tr_ivs = [
        ("chr_tr1", 40, 240, "+"),
        ("chr_tr1", 300, 500, "+"),
        ("chr_tr1", 40, 240, "-"),
        ("chr_tr1", 300, 500, "-"),
    ]
    _write_gz_text(
        archive / "for_participants" / "template.train.bed.gz",
        "".join(f"{c}\t{s}\t{e}\t.\t0\t{st}\n" for c, s, e, st in tr_ivs),
    )
    tr_parts: list[np.ndarray] = []
    for _c, s, e, st in tr_ivs:
        sub = tr_seq[s:e]
        tr_parts.append(
            _score_5to3_profile(reverse_complement_preserve_case(sub))[::-1]
            if st == "-"
            else _score_5to3_profile(sub)
        )
    tr_targets = np.concatenate(tr_parts).astype("<f8")
    _write_epic_bin(archive / "for_participants" / "csRNA-train.bin.gz", tr_targets)
    _write_gz_text(
        archive / "for_participants" / "rnaseq-train.txt.gz",
        "".join("0.1\n" for _ in range(tr_targets.size)),
    )
    _write_gz_text(
        archive / "for_participants" / "csRNA-nv-r1-train.bed.gz",
        "chr_tr1\t40\t60\t.\t1.5\t+\n",
    )

    # Val intervals (+ before -): [50, 250) and [310, 510) -> 800 positions
    va_ivs = [
        ("chr_va1", 50, 250, "+"),
        ("chr_va1", 310, 510, "+"),
        ("chr_va1", 50, 250, "-"),
        ("chr_va1", 310, 510, "-"),
    ]
    _write_gz_text(
        archive / "for_participants" / "template.test.bed.gz",
        "".join(f"{c}\t{s}\t{e}\t.\t0\t{st}\n" for c, s, e, st in va_ivs),
    )
    va_parts: list[np.ndarray] = []
    for _c, s, e, st in va_ivs:
        sub = va_seq[s:e]
        va_parts.append(
            _score_5to3_profile(reverse_complement_preserve_case(sub))[::-1]
            if st == "-"
            else _score_5to3_profile(sub)
        )
    va_targets = np.concatenate(va_parts).astype(np.float64)
    _write_gz_text(
        archive / "ground_truth" / "csRNA-test.txt.gz",
        "".join(f"{float(v):.5f}\n" for v in va_targets),
    )
    mask1_vals = [1 if i % 4 != 0 else 0 for i in range(va_targets.size)]
    _write_gz_text(
        archive / "scoring" / "mask1-test.txt.gz",
        "".join(f"{m}\n" for m in mask1_vals),
    )

    # Native heldout_test OOD manifest
    ho_dir = raw_dir / "heldout_native"
    ho_dir.mkdir(parents=True, exist_ok=True)
    ho_seq = "".join(_make_dna_sequences(rng, 1, 500))
    write_contigs_with_fai({"chr_ho1": ho_seq}, ho_dir / "ho.fa")
    ho_ivs = [("chr_ho1", 20, 220, "+"), ("chr_ho1", 20, 220, "-")]
    _write_gz_text(
        ho_dir / "ho.bed.gz",
        "".join(f"{c}\t{s}\t{e}\t.\t0\t{st}\n" for c, s, e, st in ho_ivs),
    )
    ho_targets = np.concatenate(
        [
            _score_5to3_profile(ho_seq[20:220]),
            _score_5to3_profile(reverse_complement_preserve_case(ho_seq[20:220]))[::-1],
        ]
    )
    _write_gz_text(ho_dir / "ho.txt.gz", "".join(f"{float(v):.5f}\n" for v in ho_targets))
    ho_yaml = ho_dir / "heldout_test.init.yaml"
    ho_yaml.write_text(
        yaml.safe_dump(
            {
                "species": "nvec_ho",
                "assembly": "nv_ho",
                "genome_fasta": "ho.fa",
                "template_bed": "ho.bed.gz",
                "csrna_track": "ho.txt.gz",
            }
        ),
        encoding="utf-8",
    )

    ve_npz = _make_variant_effect_npz(raw_dir / "variant_effect.npz", rng=rng)

    task_cfg: dict[str, Any] = {"preset": "epic"}
    public_dir = paths.lab_home / "public"
    prepared = TASK.prepare_dataset(
        DatasetBundle(
            train_path=archive,
            val_path=archive,
            ood_paths={"heldout_test": ho_yaml},
            task_config=task_cfg,
        ),
        public_dir=public_dir,
        sealed_dir=paths.sealed_dir,
        seed=seed,
    )

    policy_kwargs: dict[str, Any] = {
        "lab_id": paths.lab_home.name,
        "task_name": "seq2initiation",
        "primary_metric": "epic.geom_mean",
        "higher_is_better": True,
        "allowed_backends": ["local"],
        "max_val_evals": 10,
        "baseline_max_evals": 3,
        "feedback_mode": FeedbackMode.FULL,
        "eval_isolation_mode": EvalIsolationMode.STRICT_BLIND,
        "rc_consistency_enabled": True,
        "reference_score": 0.99,
        "task_config": task_cfg,
    }
    if policy_overrides:
        policy_kwargs.update(policy_overrides)
    policy = CampaignPolicy(**policy_kwargs)
    paths.policy_path.write_text(policy.canonical_json() + "\n", encoding="utf-8")
    paths.policy_sha256_path.write_text(policy.canonical_sha256() + "\n", encoding="utf-8")

    db = LabDB(paths.db_path)
    global_db = GlobalLeaseDB(paths.global_leases_db)
    ledger = LedgerStore(paths, db, policy.feedback_mode)
    db.set_meta("prepared_splits", prepared.model_dump(mode="json"))
    trivial = TASK.compute_trivial_floor(
        prepared, primary_metric=policy.primary_metric, task_config=task_cfg
    )
    ledger.write_anchors({"trivial": trivial})

    workspace = WorkspaceManager(paths, lab_id=policy.lab_id, db=db)
    workspace.init_greenfield(TASK.get_templates())  # type: ignore[attr-defined]

    lease_manager = LeaseManager(
        global_db,
        policy.lab_id,
        connectors or {},
        max_budget=max(100.0, policy.max_compute_budget),
        reserve_budget=policy.reserve_budget,
        auto_start_reaper=False,
    )
    fx = _ProfileLabFixture(
        paths=paths,
        policy=policy,
        db=db,
        global_db=global_db,
        ledger=ledger,
        workspace=workspace,
        lease_manager=lease_manager,
        sandbox=BwrapSandbox(use_cgroups=False),
        prepared=prepared,
    )
    return fx, {
        "heldout_test": ho_yaml,
        "epic_masked_split": prepared.ood_inputs_paths["epic_masked_split"],
        "variant_effect": ve_npz,
    }


def _run_starter_train(worktree_dir: Path, public_dir: Path, ckpt_dir: Path) -> None:
    proc = subprocess.run(
        [
            sys.executable,
            str(worktree_dir / "train.py"),
            "--data-dir",
            str(public_dir),
            "--output-dir",
            str(ckpt_dir),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


# ---------------------------------------------------------------------------
# 1. Windowed .npz BlindedGrader E2E (starter template + RC + sealed OOD)
# ---------------------------------------------------------------------------


def test_grader_profile1d_windowed_npz_val_rc_and_sealed_test_e2e(
    tmp_lab_paths: LabPaths,
) -> None:
    fx, ood_raw = _build_windowed_profile_lab(tmp_lab_paths)
    try:
        grader = BlindedGrader(
            fx.paths,
            fx.policy,
            TASK,
            fx.sandbox,
            fx.workspace,
            fx.ledger,
            fx.lease_manager,
            n_bootstrap_resamples=50,
        )

        # Eval 1: Run shipped starter template (`train.py` + `predict.py`) as baseline
        base_ckpt = fx.paths.worktree_dir / "checkpoints" / "starter"
        _run_starter_train(fx.paths.worktree_dir, fx.paths.lab_home / "public", base_ckpt)
        raw_1, agent_1 = grader.run_val_eval(
            EvalRequest(phase="baseline", checkpoint="checkpoints/starter", backend="local")
        )
        assert raw_1 == agent_1
        assert raw_1.eval_id == 1
        assert raw_1.primary_metric == "profile.geom_mean"
        assert "constant_predictions" in raw_1.audit_flags
        assert raw_1.secondary_metrics["rc_equivariance"]["mae"] == pytest.approx(0.0)
        assert (fx.paths.archive_dir / "eval_0001" / "val_preds_unpermuted.npz").is_file()

        # Eval 2: Switch to RC-equivariant sequence-aware predict.py
        (fx.paths.worktree_dir / "predict.py").write_text(
            _SYNTHETIC_RC_PREDICT_SCRIPT, encoding="utf-8"
        )
        rc_ckpt = fx.paths.worktree_dir / "checkpoints" / "rc_model"
        rc_ckpt.mkdir(parents=True, exist_ok=True)
        (rc_ckpt / "checkpoint.json").write_text(
            json.dumps({"scale": 1.0}) + "\n", encoding="utf-8"
        )

        raw_2, _ = grader.run_val_eval(
            EvalRequest(phase="research", checkpoint="checkpoints/rc_model", backend="local")
        )
        assert raw_2.eval_id == 2
        assert raw_2.primary_score is not None and raw_2.primary_score > 0.85
        assert raw_2.sbs_score is not None and raw_2.sbs_score > 0.8
        assert raw_2.bootstrap_ci is not None
        rc_eq = raw_2.secondary_metrics["rc_equivariance"]
        assert rc_eq["pearson_r"] == pytest.approx(1.0, abs=1e-6)
        assert rc_eq["mae"] == pytest.approx(0.0, abs=1e-6)
        assert (fx.paths.archive_dir / "eval_0002" / "val_preds_unpermuted.npz").is_file()

        # Sabotage current worktree predict.py to confirm sealed test replays archived eval_0002
        (fx.paths.worktree_dir / "predict.py").write_text(
            "raise RuntimeError('SABOTAGED_WORKTREE_MUST_NOT_RUN')\n", encoding="utf-8"
        )
        ledger_before = fx.paths.ledger_path.read_text(encoding="utf-8")
        evals_before = fx.db.count_evals()

        ood_report = grader.run_sealed_test(
            eval_id=2,
            suites={
                "heldout_test": fx.prepared.ood_inputs_paths["heldout_test"],
                "epic_masked_split": fx.prepared.ood_inputs_paths["epic_masked_split"],
                "variant_effect": ood_raw["variant_effect"],
            },
            backend="local",
        )
        suites = ood_report["suites"]
        assert set(suites.keys()) == {"heldout_test", "epic_masked_split", "variant_effect"}
        assert suites["heldout_test"]["primary_metric"] == "profile.geom_mean"
        assert suites["heldout_test"]["primary_score"] > 0.85

        # Policy primary_metric without task_config['primary_metric'] must propagate to OOD
        alt_policy = fx.policy.model_copy(
            update={"primary_metric": "profile.prauc", "higher_is_better": True}
        )
        fx.paths.policy_path.write_text(alt_policy.canonical_json() + "\n", encoding="utf-8")
        fx.paths.policy_sha256_path.write_text(
            alt_policy.canonical_sha256() + "\n", encoding="utf-8"
        )
        alt_grader = BlindedGrader(
            fx.paths,
            alt_policy,
            TASK,
            fx.sandbox,
            fx.workspace,
            fx.ledger,
            fx.lease_manager,
            n_bootstrap_resamples=50,
        )
        alt_ood = alt_grader.run_sealed_test(
            eval_id=2,
            suites={"heldout_test": fx.prepared.ood_inputs_paths["heldout_test"]},
            backend="local",
        )
        assert alt_ood["suites"]["heldout_test"]["primary_metric"] == "profile.prauc"
        assert alt_ood["suites"]["heldout_test"]["primary_score"] > 0.85
        assert suites["epic_masked_split"]["mask"]["geom_mean"] > 0.85
        assert suites["epic_masked_split"]["inverted_mask"]["geom_mean"] > 0.85
        assert suites["epic_masked_split"]["total"]["geom_mean"] > 0.85
        ve = suites["variant_effect"]
        assert ve["n_pairs"] == 9
        assert ve["delta_log_count"]["pearson_r"] > 0.85
        assert ve["delta_log_count"]["sign_accuracy"] > 0.85
        assert ve["profile_shift"]["mean_alt_jsd"] < 0.05

        assert fx.paths.ledger_path.read_text(encoding="utf-8") == ledger_before
        assert fx.db.count_evals() == evals_before
        ok, count, err = fx.ledger.verify_chain()
        assert (ok, count, err) == (True, 2, None)
    finally:
        fx.close()


# ---------------------------------------------------------------------------
# 2. Native EPIC archive BlindedGrader E2E (preset="epic", bridged variant_effect)
# ---------------------------------------------------------------------------


def test_grader_profile1d_native_epic_archive_val_rc_and_sealed_test_e2e(
    tmp_lab_paths: LabPaths,
) -> None:
    fx, ood_raw = _build_native_epic_profile_lab(tmp_lab_paths)
    try:
        assert fx.prepared.val_inputs_mount_dir is not None
        assert fx.prepared.rc_val_inputs_mount_dir is not None
        assert fx.prepared.val_permutation_path is None
        assert fx.prepared.prediction_file_ext == ".npz"

        grader = BlindedGrader(
            fx.paths,
            fx.policy,
            TASK,
            fx.sandbox,
            fx.workspace,
            fx.ledger,
            fx.lease_manager,
            n_bootstrap_resamples=50,
        )

        # Eval 1: Shipped starter templates (`train.py` + `predict.py`) on native EPIC archive
        base_ckpt = fx.paths.worktree_dir / "checkpoints" / "starter"
        _run_starter_train(fx.paths.worktree_dir, fx.paths.lab_home / "public", base_ckpt)
        raw_1, _ = grader.run_val_eval(
            EvalRequest(phase="baseline", checkpoint="checkpoints/starter", backend="local")
        )
        assert raw_1.eval_id == 1
        assert raw_1.primary_metric == "epic.geom_mean"
        assert raw_1.primary_score is not None
        assert raw_1.secondary_metrics["rc_equivariance"]["mae"] == pytest.approx(0.0)
        assert (fx.paths.archive_dir / "eval_0001" / "val_preds_unpermuted.npz").is_file()

        # Eval 2: RC-equivariant sequence-aware predictor on native EPIC archive
        (fx.paths.worktree_dir / "predict.py").write_text(
            _SYNTHETIC_RC_PREDICT_SCRIPT, encoding="utf-8"
        )
        rc_ckpt = fx.paths.worktree_dir / "checkpoints" / "rc_model"
        rc_ckpt.mkdir(parents=True, exist_ok=True)
        (rc_ckpt / "checkpoint.json").write_text(
            json.dumps({"scale": 1.0}) + "\n", encoding="utf-8"
        )

        raw_2, _ = grader.run_val_eval(
            EvalRequest(phase="research", checkpoint="checkpoints/rc_model", backend="local")
        )
        assert raw_2.eval_id == 2
        assert raw_2.primary_metric == "epic.geom_mean"
        assert raw_2.primary_score is not None and raw_2.primary_score > 0.85
        assert raw_2.secondary_metrics["epic"]["prauc"] > 0.85
        assert raw_2.secondary_metrics["epic"]["spearman"] > 0.85
        assert raw_2.secondary_metrics["rc_equivariance"]["pearson_r"] == pytest.approx(
            1.0, abs=1e-6
        )
        assert raw_2.secondary_metrics["rc_equivariance"]["mae"] == pytest.approx(0.0, abs=1e-6)
        assert (fx.paths.archive_dir / "eval_0002" / "val_preds_unpermuted.npz").is_file()

        ledger_before = fx.paths.ledger_path.read_text(encoding="utf-8")
        evals_before = fx.db.count_evals()

        ood_report = grader.run_sealed_test(
            eval_id=2,
            suites=ood_raw,
            backend="local",
        )
        suites = ood_report["suites"]
        assert set(suites.keys()) == {"heldout_test", "epic_masked_split", "variant_effect"}
        assert suites["heldout_test"]["primary_score"] > 0.85
        assert suites["epic_masked_split"]["mask"]["geom_mean"] > 0.85
        assert suites["epic_masked_split"]["inverted_mask"]["geom_mean"] > 0.85
        assert suites["epic_masked_split"]["total"]["geom_mean"] > 0.85
        ve = suites["variant_effect"]
        assert ve["n_pairs"] == 9
        assert ve["delta_log_count"]["pearson_r"] > 0.85
        assert ve["delta_log_count"]["sign_accuracy"] > 0.85
        assert ve["profile_shift"]["mean_alt_jsd"] < 0.05

        assert fx.paths.ledger_path.read_text(encoding="utf-8") == ledger_before
        assert fx.db.count_evals() == evals_before
    finally:
        fx.close()


# ---------------------------------------------------------------------------
# 3. Mock remote connector: directory mount staging, .npz paths, finally cleanup
# ---------------------------------------------------------------------------


def test_grader_profile1d_mock_remote_connector_mounts_npz_and_cleans_eval_dir(
    tmp_lab_paths: LabPaths,
) -> None:
    remote_fs = tmp_lab_paths.lab_home.parent / "mock_colab_profile1d_fs"
    remote_fs.mkdir(parents=True, exist_ok=True)
    mock_colab = _MockColabConnector(remote_root=remote_fs)

    fx, ood_raw = _build_native_epic_profile_lab(
        tmp_lab_paths,
        policy_overrides={
            "allowed_backends": ["local", "colab"],
            "allowed_gpus": ["T4"],
            "max_compute_budget": 100.0,
            "reserve_budget": 10.0,
            "rc_consistency_enabled": True,
        },
        connectors={"colab": mock_colab},
    )
    try:
        (fx.paths.worktree_dir / "predict.py").write_text(
            _SYNTHETIC_RC_PREDICT_SCRIPT, encoding="utf-8"
        )
        ckpt_dir = fx.paths.worktree_dir / "checkpoints" / "rc_model"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        (ckpt_dir / "checkpoint.json").write_text(
            json.dumps({"scale": 1.0}) + "\n", encoding="utf-8"
        )

        warm = fx.lease_manager.acquire_warm_worker(
            "colab", ResourceSpec(backend="colab", gpu="T4")
        )
        mock_colab.events.clear()

        grader = BlindedGrader(
            fx.paths,
            fx.policy,
            TASK,
            fx.sandbox,
            fx.workspace,
            fx.ledger,
            fx.lease_manager,
            n_bootstrap_resamples=50,
            remote_poll_interval_s=0.01,
        )

        # 1. Remote run_val_eval with RC equivariance
        raw_1, _ = grader.run_val_eval(
            EvalRequest(
                phase="research",
                checkpoint="checkpoints/rc_model",
                backend="colab",
                gpu="T4",
                separate_eval_vm=False,
            )
        )
        assert raw_1.primary_score is not None and raw_1.primary_score > 0.85
        assert raw_1.secondary_metrics["rc_equivariance"]["pearson_r"] == pytest.approx(
            1.0, abs=1e-6
        )

        # Verify directory mounts staged for val and rc, without any label/mask/sRNA files
        staged_in_dirs = [
            (rdst, lsrc, is_dir)
            for _lid, rdst, lsrc, is_dir in mock_colab.staged_in_paths
            if "/in/" in rdst
        ]
        assert len(staged_in_dirs) == 2
        for _rdst, lsrc, is_dir in staged_in_dirs:
            assert is_dir is True
            assert lsrc.is_dir()
            names = {p.name for p in lsrc.rglob("*") if p.is_file()}
            assert "genome.fa" in names
            assert "genome.fa.fai" in names
            for forbidden in ("val_labels.npz", "mask1", "mask2", "srna_control", "rep1", "rep2"):
                assert not any(forbidden in n for n in names)

        # Verify remote output filenames preserved `.npz` extension
        staged_out_paths = [
            str(ev[2]) for ev in mock_colab.events if ev[0] == "stage_out"
        ]
        assert any(p.endswith("/out/val_preds.npz") for p in staged_out_paths)
        assert any(p.endswith("/out/rc_preds.npz") for p in staged_out_paths)
        assert not any(p.endswith(".parquet") for p in staged_out_paths)

        # Verify remote_eval_dir cleanup in finally:
        assert len(mock_colab.removed_dirs) == 1
        assert not mock_colab._map_remote(mock_colab.removed_dirs[0]).exists()

        # 2. Remote run_sealed_test with directory mount OOD suites
        mock_colab.events.clear()
        mock_colab.staged_in_paths.clear()
        mock_colab.removed_dirs.clear()
        ood_res = grader.run_sealed_test(
            eval_id=raw_1.eval_id,
            suites=ood_raw,
            backend="colab",
            gpu="T4",
            separate_eval_vm=False,
        )
        assert ood_res["suites"]["heldout_test"]["primary_score"] > 0.85
        assert ood_res["suites"]["epic_masked_split"]["mask"]["geom_mean"] > 0.85
        assert ood_res["suites"]["variant_effect"]["delta_log_count"]["pearson_r"] > 0.85

        ood_staged_in = [
            (rdst, lsrc, is_dir)
            for _lid, rdst, lsrc, is_dir in mock_colab.staged_in_paths
            if "/in/" in rdst
        ]
        assert len(ood_staged_in) == 3
        assert all(is_dir for _rdst, _lsrc, is_dir in ood_staged_in)
        ood_outs = [str(ev[2]) for ev in mock_colab.events if ev[0] == "stage_out"]
        for sname in ("heldout_test", "epic_masked_split", "variant_effect"):
            assert any(p.endswith(f"/out/{sname}_preds.npz") for p in ood_outs)
        assert len(mock_colab.removed_dirs) == 1
        assert not mock_colab._map_remote(mock_colab.removed_dirs[0]).exists()

        # 3. Verify remote_eval_dir is STILL cleaned up in finally: when remote predict fails
        mock_colab.fail_on_submit = True
        mock_colab.events.clear()
        mock_colab.removed_dirs.clear()
        with pytest.raises(PredictionExecutionError):
            grader.run_val_eval(
                EvalRequest(
                    phase="research",
                    checkpoint="checkpoints/rc_model",
                    backend="colab",
                    gpu="T4",
                    separate_eval_vm=False,
                )
            )
        assert len(mock_colab.removed_dirs) == 1
        assert not mock_colab._map_remote(mock_colab.removed_dirs[0]).exists()
        assert warm.lease_id not in mock_colab.terminated_leases
    finally:
        fx.close()

    # 4. Also verify single-file `.npz` staging on remote eval passes (windowed `.npz` lab)
    win_root = tmp_lab_paths.lab_home.parent.parent / "win_remote_lab"
    win_paths = LabPaths.for_lab("win-remote", weave_home=win_root)
    win_remote_fs = win_root / "mock_colab_win_fs"
    win_remote_fs.mkdir(parents=True, exist_ok=True)
    win_mock = _MockColabConnector(remote_root=win_remote_fs)

    win_fx, win_ood_raw = _build_windowed_profile_lab(win_paths)
    win_fx.policy = win_fx.policy.model_copy(
        update={
            "allowed_backends": ["local", "colab"],
            "allowed_gpus": ["T4"],
            "max_compute_budget": 100.0,
            "reserve_budget": 10.0,
        }
    )
    win_fx.paths.policy_path.write_text(
        win_fx.policy.canonical_json() + "\n", encoding="utf-8"
    )
    win_fx.paths.policy_sha256_path.write_text(
        win_fx.policy.canonical_sha256() + "\n", encoding="utf-8"
    )
    win_fx.lease_manager.release_lab_leases()
    win_fx.lease_manager = LeaseManager(
        win_fx.global_db,
        win_fx.policy.lab_id,
        {"colab": win_mock},
        max_budget=100.0,
        reserve_budget=10.0,
        auto_start_reaper=False,
    )
    try:
        (win_fx.paths.worktree_dir / "predict.py").write_text(
            _SYNTHETIC_RC_PREDICT_SCRIPT, encoding="utf-8"
        )
        win_ckpt = win_fx.paths.worktree_dir / "checkpoints" / "rc_model"
        win_ckpt.mkdir(parents=True, exist_ok=True)
        (win_ckpt / "checkpoint.json").write_text(
            json.dumps({"scale": 1.0}) + "\n", encoding="utf-8"
        )
        win_fx.lease_manager.acquire_warm_worker(
            "colab", ResourceSpec(backend="colab", gpu="T4")
        )
        win_mock.events.clear()
        win_grader = BlindedGrader(
            win_fx.paths,
            win_fx.policy,
            TASK,
            win_fx.sandbox,
            win_fx.workspace,
            win_fx.ledger,
            win_fx.lease_manager,
            n_bootstrap_resamples=50,
            remote_poll_interval_s=0.01,
        )
        win_raw, _ = win_grader.run_val_eval(
            EvalRequest(
                phase="research",
                checkpoint="checkpoints/rc_model",
                backend="colab",
                gpu="T4",
                separate_eval_vm=False,
            )
        )
        assert win_raw.primary_score is not None and win_raw.primary_score > 0.85
        win_staged_files = [
            (rdst, lsrc, is_dir)
            for _lid, rdst, lsrc, is_dir in win_mock.staged_in_paths
            if "/in/" in rdst
        ]
        assert len(win_staged_files) == 2
        assert all(not is_dir and rdst.endswith(".npz") for rdst, _lsrc, is_dir in win_staged_files)
        assert len(win_mock.removed_dirs) == 1
        assert not win_mock._map_remote(win_mock.removed_dirs[0]).exists()

        win_mock.events.clear()
        win_mock.removed_dirs.clear()
        win_ood = win_grader.run_sealed_test(
            eval_id=win_raw.eval_id,
            suites={"variant_effect": win_ood_raw["variant_effect"]},
            backend="colab",
            gpu="T4",
            separate_eval_vm=False,
        )
        assert win_ood["suites"]["variant_effect"]["delta_log_count"]["pearson_r"] > 0.85
        assert len(win_mock.removed_dirs) == 1
        assert not win_mock._map_remote(win_mock.removed_dirs[0]).exists()
    finally:
        win_fx.close()
