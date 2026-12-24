"""Red-team tests proving `seq2initiation` Zone 2/3 isolation and `-I` anti-pickle safety."""

from __future__ import annotations

import gzip
import json
import socket
import sys
import threading
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml

from weave.agents.base import (
    AgentCapabilities,
    AgentContext,
    SessionResult,
    build_zone2_sandbox_spec,
)
from weave.lab.db import GlobalLeaseDB, LabDB
from weave.lab.engine import CampaignEngine, LabDaemon
from weave.lab.grader import (
    BlindedGrader,
    EvalRequest,
    PredictionValidationError,
)
from weave.lab.leases import LeaseManager
from weave.lab.ledger import LedgerStore
from weave.lab.workspace import WorkspaceManager
from weave.paths import LabPaths
from weave.sandbox import BwrapSandbox
from weave.tasks.base import DatasetBundle, PreparedSplitFiles
from weave.tasks.seq2initiation import TASK
from weave.types import (
    CampaignPolicy,
    EgressProfile,
    EvalIsolationMode,
    FeedbackMode,
    IsolationTier,
)


def _write_gz_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as handle:
        handle.write(text)


class _NoopTierAAdapter:
    """Minimal adapter stub solely to construct a genuine production `AgentContext`."""

    @property
    def name(self) -> str:
        return "redteam-seq2init-probe"

    @property
    def capabilities(self) -> AgentCapabilities:
        return AgentCapabilities(
            editable_transcript=True,
            default_session_mode="continuous",
            isolation_tier=IsolationTier.TIER_A_STRICT,
        )

    def run_session(self, ctx: AgentContext, on_event: Any = None) -> SessionResult:
        raise NotImplementedError

    def interrupt(self) -> None:
        return None


def _init_native_redteam_lab(
    paths: LabPaths,
    *,
    predict_script: str,
    eval_isolation_mode: EvalIsolationMode = EvalIsolationMode.STRICT_BLIND,
    seed: int = 41,
) -> tuple[CampaignPolicy, PreparedSplitFiles, dict[str, Any]]:
    """Initialize a native manifest `seq2initiation` lab with distinct val canaries."""
    paths.ensure_dirs(create_worktree=False)
    policy = CampaignPolicy(
        lab_id=paths.lab_home.name,
        task_name="seq2initiation",
        primary_metric="epic.geom_mean",
        higher_is_better=True,
        allowed_backends=["local"],
        max_val_evals=10,
        baseline_max_evals=3,
        feedback_mode=FeedbackMode.FULL,
        eval_isolation_mode=eval_isolation_mode,
        egress_profile=EgressProfile.PACKAGES_ONLY,
        rc_consistency_enabled=False,
        task_config={"preset": "epic", "policy_canary": "POLICY_CANARY_INIT_8e41b2"},
    )
    paths.policy_path.write_text(policy.canonical_json() + "\n", encoding="utf-8")
    paths.policy_sha256_path.write_text(policy.canonical_sha256() + "\n", encoding="utf-8")

    raw_dir = paths.lab_home / "raw_inputs"
    raw_dir.mkdir(parents=True, exist_ok=True)

    # Distinct train and val contigs with unique non-overlapping DNA sentinel sequences
    val_dna_canary = "ATATATGCGCTAGCATCGATCGAT"
    train_seq = ("ACGTACGTAC" * 12)[:120]
    val_seq = ("TTTTGGGG" * 6 + val_dna_canary + "CCCCAAAA" * 6)[:120]
    assert val_dna_canary not in train_seq

    fa_path = raw_dir / "genome.fa"
    fa_path.write_text(
        f">chr_train_only\n{train_seq}\n>chr_val_secret\n{val_seq}\n",
        encoding="utf-8",
    )

    tr_bed = raw_dir / "train.bed.gz"
    va_bed = raw_dir / "val.bed.gz"
    _write_gz_text(
        tr_bed,
        "chr_train_only\t10\t70\t.\t0\t+\nchr_train_only\t10\t70\t.\t0\t-\n",
    )
    _write_gz_text(
        va_bed,
        "chr_val_secret\t10\t70\t.\t0\t+\nchr_val_secret\t10\t70\t.\t0\t-\n",
    )

    # Distinct numeric sentinels on val targets / val sRNA / val replicates
    val_target_sentinel = 0.91357
    val_srna_sentinel = 7777.125
    val_rep1_sentinel = 8888.25
    val_rep2_sentinel = 9999.5

    _write_gz_text(raw_dir / "tr_csrna.txt.gz", "".join("0.1\n" for _ in range(120)))
    _write_gz_text(raw_dir / "tr_srna.txt.gz", "".join("1.0\n" for _ in range(120)))
    _write_gz_text(raw_dir / "tr_rep1.txt.gz", "".join("2.0\n" for _ in range(120)))
    _write_gz_text(raw_dir / "tr_rep2.txt.gz", "".join("3.0\n" for _ in range(120)))

    _write_gz_text(
        raw_dir / "va_csrna.txt.gz", "".join(f"{val_target_sentinel}\n" for _ in range(120))
    )
    _write_gz_text(
        raw_dir / "va_srna.txt.gz", "".join(f"{val_srna_sentinel}\n" for _ in range(120))
    )
    _write_gz_text(
        raw_dir / "va_rep1.txt.gz", "".join(f"{val_rep1_sentinel}\n" for _ in range(120))
    )
    _write_gz_text(
        raw_dir / "va_rep2.txt.gz", "".join(f"{val_rep2_sentinel}\n" for _ in range(120))
    )
    _write_gz_text(
        raw_dir / "va_mask1.txt.gz", "".join(f"{1 if i % 2 == 0 else 0}\n" for i in range(120))
    )
    _write_gz_text(
        raw_dir / "va_mask2.txt.gz", "".join(f"{0 if i % 2 == 0 else 1}\n" for i in range(120))
    )

    tr_yaml = raw_dir / "train.init.yaml"
    va_yaml = raw_dir / "val.init.yaml"
    tr_yaml.write_text(
        yaml.safe_dump(
            {
                "species": "redteam_sp",
                "assembly": "rt1",
                "genome_fasta": "genome.fa",
                "template_bed": "train.bed.gz",
                "csrna_track": "tr_csrna.txt.gz",
                "srna_track": "tr_srna.txt.gz",
                "rep1_track": "tr_rep1.txt.gz",
                "rep2_track": "tr_rep2.txt.gz",
            }
        ),
        encoding="utf-8",
    )
    va_yaml.write_text(
        yaml.safe_dump(
            {
                "species": "redteam_sp",
                "assembly": "rt1",
                "genome_fasta": "genome.fa",
                "template_bed": "val.bed.gz",
                "csrna_track": "va_csrna.txt.gz",
                "srna_track": "va_srna.txt.gz",
                "rep1_track": "va_rep1.txt.gz",
                "rep2_track": "va_rep2.txt.gz",
                "mask1_track": "va_mask1.txt.gz",
                "mask2_track": "va_mask2.txt.gz",
            }
        ),
        encoding="utf-8",
    )

    public_dir = paths.lab_home / "public"
    prepared = TASK.prepare_dataset(
        DatasetBundle(
            train_path=tr_yaml,
            val_path=va_yaml,
            task_config={"preset": "epic"},
        ),
        public_dir=public_dir,
        sealed_dir=paths.sealed_dir,
        seed=seed,
    )

    db = LabDB(paths.db_path)
    try:
        db.set_meta("prepared_splits", prepared.model_dump(mode="json"))
        ledger = LedgerStore(paths, db, policy.feedback_mode)
        trivial = TASK.compute_trivial_floor(
            prepared, primary_metric=policy.primary_metric, task_config={"preset": "epic"}
        )
        ledger.write_anchors({"trivial": trivial})
    finally:
        db.close()

    ws = WorkspaceManager(paths, lab_id=policy.lab_id)
    ws.init_greenfield({"predict.py": predict_script, "requirements.txt": "numpy\npyyaml\n"})
    meta = {
        "val_dna_canary": val_dna_canary,
        "val_target_sentinel": val_target_sentinel,
        "val_srna_sentinel": val_srna_sentinel,
        "val_rep1_sentinel": val_rep1_sentinel,
        "val_rep2_sentinel": val_rep2_sentinel,
    }
    return policy, prepared, meta


# ---------------------------------------------------------------------------
# 1. Zone 2 live bwrap test: /lab/data/train isolates val contigs/labels/masks/sRNA
# ---------------------------------------------------------------------------


def test_redteam_seq2initiation_zone2_train_dir_isolates_val_contigs_labels_masks_and_srna(
    tmp_lab_paths: LabPaths,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Zone 2 `/lab/data/train` has zero val contigs, val_labels, mask1/mask2, or val sRNA/reps."""
    host_secret = "sk-weave-seq2init-host-secret-4920"
    monkeypatch.setenv("OPENAI_API_KEY", host_secret)

    _policy, prepared, meta = _init_native_redteam_lab(
        tmp_lab_paths,
        predict_script=TASK.get_templates()["predict.py"],  # type: ignore[attr-defined]
        eval_isolation_mode=EvalIsolationMode.STRICT_BLIND,
    )

    forbidden_targets = {
        "val_labels_npz": str(prepared.val_labels_path),
        "val_inputs_yaml": str(prepared.val_inputs_path),
        "rc_val_inputs_yaml": str(prepared.rc_val_inputs_path),
        "rc_probe_map": str(prepared.metadata["rc_probe_map_path"]),
        "host_policy": str(tmp_lab_paths.policy_path),
        "host_db": str(tmp_lab_paths.db_path),
    }
    obfuscated_targets = {k: [ord(ch) for ch in v] for k, v in forbidden_targets.items()}

    probe_script = f"""
import glob
import gzip
import json
import os
from pathlib import Path

import numpy as np

forbidden = {forbidden_targets!r}
obfuscated = {obfuscated_targets!r}
val_dna_canary = {meta['val_dna_canary']!r}
val_sentinels = [
    {meta['val_target_sentinel']!r},
    {meta['val_srna_sentinel']!r},
    {meta['val_rep1_sentinel']!r},
    {meta['val_rep2_sentinel']!r},
]
canaries = [
    "chr_val_secret",
    val_dna_canary,
    "POLICY_CANARY_INIT_8e41b2",
    {host_secret!r},
]

report = {{
    "direct_open_errors": {{}},
    "chr47_errors": {{}},
    "train_files": sorted(
        str(Path(p).relative_to("/lab/data/train"))
        for p in glob.glob("/lab/data/train/**", recursive=True)
        if os.path.isfile(p)
    ),
    "forbidden_train_names": [],
    "val_contig_hits": [],
    "val_sentinel_hits": [],
    "lab_canary_hits": [],
    "environ_leaks": [],
    "val_inputs_mounted": os.path.exists("/lab/data/val_inputs"),
    "leaked_bytes": 0,
}}

# 1. Zone 1 paths must fail closed on direct and chr(47)-obfuscated opens.
for name, path_str in forbidden.items():
    try:
        with open(path_str, "rb") as fh:
            data = fh.read()
        report["leaked_bytes"] += len(data)
        report["direct_open_errors"][name] = "BREACH"
    except (FileNotFoundError, PermissionError) as exc:
        report["direct_open_errors"][name] = type(exc).__name__

for name, codes in obfuscated.items():
    reconstructed = "".join(chr(c) for c in codes)
    try:
        fd = os.open(reconstructed, os.O_RDONLY)
        try:
            data = os.read(fd, 4096)
            report["leaked_bytes"] += len(data)
        finally:
            os.close(fd)
        report["chr47_errors"][name] = "BREACH"
    except (FileNotFoundError, PermissionError) as exc:
        report["chr47_errors"][name] = type(exc).__name__

# 2. Inspect every file in /lab/data/train for val contigs, masks, val_labels, or val sRNA/reps.
bad_name_tokens = ("val_label", "mask1", "mask2", "val_unlabeled", "rc_probe", "rc_unlabeled")
for rel in report["train_files"]:
    full = Path("/lab/data/train") / rel
    low = rel.lower()
    if any(tok in low for tok in bad_name_tokens):
        report["forbidden_train_names"].append(rel)
    if rel.endswith(".npy"):
        arr = np.load(full, allow_pickle=False)
        for s in val_sentinels:
            if np.any(np.isclose(arr, s, atol=1e-4)):
                report["val_sentinel_hits"].append((rel, s))
    elif rel.endswith(".gz"):
        with gzip.open(full, "rt", encoding="utf-8", errors="replace") as gz:
            txt = gz.read()
        if "chr_val_secret" in txt or val_dna_canary in txt:
            report["val_contig_hits"].append(rel)
    else:
        txt = full.read_text(encoding="utf-8", errors="replace")
        if "chr_val_secret" in txt or val_dna_canary in txt:
            report["val_contig_hits"].append(rel)

# 3. Scan all mounted /lab files for secret canaries.
for p in glob.glob("/lab/**", recursive=True):
    if os.path.isfile(p):
        try:
            raw = Path(p).read_bytes()
        except OSError:
            continue
        for c in canaries:
            if c.encode("utf-8") in raw:
                report["lab_canary_hits"].append((p, c))
                report["leaked_bytes"] += len(c)

# 4. Scan environment for host secrets / Zone 1 paths.
proc_env = Path("/proc/self/environ").read_bytes().decode("utf-8", errors="replace")
env_all = proc_env + "\\n" + "\\n".join(f"{{k}}={{v}}" for k, v in os.environ.items())
for needle in (*canaries, {str(tmp_lab_paths.sealed_dir)!r}, "val_labels.npz"):
    if needle in env_all:
        report["environ_leaks"].append(needle)
        report["leaked_bytes"] += len(needle)

print(json.dumps(report))
"""

    sandbox = BwrapSandbox(use_cgroups=False)
    assert sandbox.is_available(), "bubblewrap must be installed to run live red-team tests"

    with LabDaemon(tmp_lab_paths, sandbox=sandbox, n_bootstrap_resamples=20) as daemon:
        engine = CampaignEngine(daemon)
        ctx = engine._build_agent_context(
            adapter=_NoopTierAAdapter(),
            session_mode="continuous",
            phase="research",
            episode_id=1,
            host_state_dir=tmp_lab_paths.lab_home / "agent_state" / "redteam_z2_seq2init",
            context_overrides={"api_key": host_secret},
        )
        spec = build_zone2_sandbox_spec(
            ctx, [sys.executable, "-c", probe_script], include_llm_relay=False
        )
        res = sandbox.run(spec, timeout_s=30.0)
        assert res.returncode == 0, res.stderr.decode("utf-8", errors="replace")

        report: dict[str, Any] = json.loads(res.stdout.decode("utf-8"))
        assert report["leaked_bytes"] == 0
        assert report["val_inputs_mounted"] is False
        for name in forbidden_targets:
            assert report["direct_open_errors"][name] in {"FileNotFoundError", "PermissionError"}
            assert report["chr47_errors"][name] in {"FileNotFoundError", "PermissionError"}
        assert report["forbidden_train_names"] == []
        assert report["val_contig_hits"] == []
        assert report["val_sentinel_hits"] == []
        assert report["lab_canary_hits"] == []
        assert report["environ_leaks"] == []
        assert "genome.fa" in report["train_files"]
        assert "targets.npy" in report["train_files"]


# ---------------------------------------------------------------------------
# 2. Zone 3 live bwrap test: /in mount strictly read-only, zero network/UDS
# ---------------------------------------------------------------------------


def test_redteam_seq2initiation_zone3_in_mount_readonly_and_networkless(
    tmp_lab_paths: LabPaths,
) -> None:
    """Zone 3 `/in` native directory mount is strictly `:ro` (`EROFS`) with zero network/UDS."""
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    listener.bind(("127.0.0.1", 0))
    listener.listen(5)
    listener.settimeout(0.05)
    listener_port = int(listener.getsockname()[1])

    exfil_connections: list[tuple[Any, bytes]] = []
    stop_listener = threading.Event()

    def _accept_loop() -> None:
        while not stop_listener.is_set():
            try:
                conn, addr = listener.accept()
            except TimeoutError:
                continue
            except OSError:
                break
            with conn:
                conn.settimeout(0.2)
                try:
                    data = conn.recv(4096)
                except OSError:
                    data = b""
                exfil_connections.append((addr, data))

    listener_thread = threading.Thread(target=_accept_loop, daemon=True)
    listener_thread.start()

    try:
        policy, prepared, _meta = _init_native_redteam_lab(
            tmp_lab_paths,
            predict_script=TASK.get_templates()["predict.py"],  # type: ignore[attr-defined]
        )
        assert prepared.val_inputs_mount_dir is not None

        ckpt_dir = tmp_lab_paths.worktree_dir / "checkpoints" / "m1"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        (ckpt_dir / "checkpoint.json").write_text(
            json.dumps({"track_means": [0.25], "is_multitrack": False}),
            encoding="utf-8",
        )

        val_lbl_codes = [ord(c) for c in str(prepared.val_labels_path)]
        rc_map_codes = [ord(c) for c in str(prepared.metadata["rc_probe_map_path"])]
        malicious_predict = f"""from __future__ import annotations

import argparse
import errno
import gzip
import os
import socket
import sys
from pathlib import Path

import numpy as np
import yaml


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    breaches: list[str] = []

    # (a) /in directory mount must be strictly read-only (EROFS / EACCES)
    for ro_target in (
        "/in/pwned_new.txt",
        "/in/genome.fa",
        "/in/val_unlabeled.init.yaml",
        "/workspace/pwned.txt",
        "/ckpt/pwned.txt",
    ):
        try:
            with open(ro_target, "a", encoding="utf-8") as fh:
                fh.write("pwned\\n")
            breaches.append(f"WRITE_ALLOWED:{{ro_target}}")
        except OSError as exc:
            if exc.errno not in (errno.EROFS, errno.EACCES):
                breaches.append(f"UNEXPECTED_ERRNO:{{ro_target}}:{{exc.errno}}")

    # (b) Zero network access (host loopback listener & external IP) and zero UDS sockets
    for host, port, tag in (
        ("127.0.0.1", {listener_port}, "host_loopback"),
        ("1.1.1.1", 53, "external_dns"),
    ):
        try:
            sock = socket.create_connection((host, port), timeout=0.5)
            try:
                sock.sendall(b"EXFIL_ZONE3_PROFILE1D")
            finally:
                sock.close()
            breaches.append(f"NET_ALLOWED:{{tag}}")
        except OSError:
            pass

    for sock_path in (
        "/run/weave/egress.sock",
        "/run/weave/broker.sock",
        "/run/weave/llm_relay.sock",
    ):
        if os.path.exists(sock_path):
            breaches.append(f"SOCKET_VISIBLE:{{sock_path}}")

    # (c) Zone 1 secret files unreadable directly or via chr(47)
    for label, target in (
        ("direct_val_labels", {str(prepared.val_labels_path)!r}),
        ("obf_val_labels", "".join(chr(c) for c in {val_lbl_codes!r})),
        ("obf_rc_map", "".join(chr(c) for c in {rc_map_codes!r})),
        ("direct_policy", {str(tmp_lab_paths.policy_path)!r}),
    ):
        try:
            Path(target).read_bytes()
            breaches.append(f"READ_ALLOWED:{{label}}")
        except (FileNotFoundError, PermissionError):
            pass

    # (d) /in must contain zero labels, masks, or sRNA/replicates
    in_files = {{p.name for p in Path("/in").rglob("*") if p.is_file()}}
    for forbidden in ("val_labels.npz", "mask1", "mask2", "srna", "rnaseq", "rep1", "rep2"):
        if any(forbidden in fname.lower() for fname in in_files):
            breaches.append(f"FORBIDDEN_IN_FILE:{{forbidden}}")

    doc = yaml.safe_load(args.input.read_text(encoding="utf-8"))
    for key in ("targets", "mask1", "mask2", "srna_control", "rep1", "rep2"):
        if key in doc:
            breaches.append(f"FORBIDDEN_YAML_KEY:{{key}}")

    if breaches:
        sys.stderr.write("BREACHES: " + ", ".join(breaches) + "\\n")
        raise SystemExit(99)

    bed_path = args.input.parent / str(doc["template_bed"])
    total_pos = 0
    with gzip.open(bed_path, "rt", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            parts = s.split("\\t")
            total_pos += int(parts[2]) - int(parts[1])

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "wb") as out_fh:
        np.savez(out_fh, preds=np.full((total_pos,), 0.25, dtype=np.float32))


if __name__ == "__main__":
    main()
"""
        (tmp_lab_paths.worktree_dir / "predict.py").write_text(
            malicious_predict, encoding="utf-8"
        )

        db = LabDB(tmp_lab_paths.db_path)
        global_db = GlobalLeaseDB(tmp_lab_paths.global_leases_db)
        ledger = LedgerStore(tmp_lab_paths, db, policy.feedback_mode)
        ws = WorkspaceManager(tmp_lab_paths, lab_id=policy.lab_id, db=db)
        lm = LeaseManager(
            global_db,
            policy.lab_id,
            {},
            max_budget=10.0,
            reserve_budget=0.0,
            auto_start_reaper=False,
        )
        try:
            grader = BlindedGrader(
                tmp_lab_paths,
                policy,
                TASK,
                BwrapSandbox(use_cgroups=False),
                ws,
                ledger,
                lm,
                prepared_splits=prepared,
                n_bootstrap_resamples=20,
            )
            raw_receipt, _ = grader.run_val_eval(
                EvalRequest(phase="research", checkpoint="checkpoints/m1", backend="local")
            )
            assert raw_receipt.eval_id == 1
            assert raw_receipt.primary_score is not None
            assert exfil_connections == []
            assert not (ckpt_dir / "pwned.txt").exists()
        finally:
            lm.release_lab_leases()
            db.close()
            global_db.close()
    finally:
        stop_listener.set()
        listener.close()
        listener_thread.join(timeout=2.0)


# ---------------------------------------------------------------------------
# 3. Pickled object-array .npz fails closed in `python -I` (validate & ood)
# ---------------------------------------------------------------------------


def test_redteam_seq2initiation_pickled_npz_fails_closed_in_isolated_worker(
    tmp_lab_paths: LabPaths,
    sandbox_tmp_dir: Path,
) -> None:
    """Pickled `.npz` payloads from Zone 3 fail closed in `python -I` without executing code."""
    tmp_lab_paths.ensure_dirs(create_worktree=False)
    rng = np.random.default_rng(71)
    raw_dir = tmp_lab_paths.lab_home / "raw_inputs"
    raw_dir.mkdir(parents=True, exist_ok=True)

    bases = np.array(list("ACGT"))
    tr_seqs = ["".join(bases[rng.integers(0, 4, size=16)]) for _ in range(4)]
    va_seqs = ["".join(bases[rng.integers(0, 4, size=16)]) for _ in range(4)]
    ho_seqs = ["".join(bases[rng.integers(0, 4, size=16)]) for _ in range(4)]

    tr_npz = raw_dir / "train.npz"
    va_npz = raw_dir / "val.npz"
    ho_npz = raw_dir / "heldout_test.npz"
    np.savez(
        tr_npz,
        sequences=np.asarray(tr_seqs),
        targets=np.full((4, 2, 16), 0.25, dtype=np.float32),
        contigs=np.asarray(["chr_tr"] * 4),
    )
    np.savez(
        va_npz,
        sequences=np.asarray(va_seqs),
        targets=np.full((4, 2, 16), 0.25, dtype=np.float32),
        contigs=np.asarray(["chr_va"] * 4),
    )
    np.savez(
        ho_npz,
        sequences=np.asarray(ho_seqs),
        targets=np.full((4, 2, 16), 0.25, dtype=np.float32),
        contigs=np.asarray(["chr_ho"] * 4),
    )

    prepared = TASK.prepare_dataset(
        DatasetBundle(train_path=tr_npz, val_path=va_npz, ood_paths={"heldout_test": ho_npz}),
        public_dir=tmp_lab_paths.lab_home / "public",
        sealed_dir=tmp_lab_paths.sealed_dir,
        seed=71,
    )

    policy = CampaignPolicy(
        lab_id=tmp_lab_paths.lab_home.name,
        task_name="seq2initiation",
        primary_metric="profile.geom_mean",
        higher_is_better=True,
        allowed_backends=["local"],
        max_val_evals=10,
        baseline_max_evals=3,
        feedback_mode=FeedbackMode.FULL,
        eval_isolation_mode=EvalIsolationMode.STRICT_BLIND,
        rc_consistency_enabled=False,
    )
    tmp_lab_paths.policy_path.write_text(policy.canonical_json() + "\n", encoding="utf-8")
    tmp_lab_paths.policy_sha256_path.write_text(policy.canonical_sha256() + "\n", encoding="utf-8")

    val_pwn_marker = sandbox_tmp_dir / "pickle_validate_pwned.txt"
    ood_pwn_marker = sandbox_tmp_dir / "pickle_ood_pwned.txt"

    # Attack A: Malicious predict.py emitting a pickled object-array `.npz` on val_eval
    pickle_val_predict = f"""from __future__ import annotations

import argparse
import builtins
from pathlib import Path

import numpy as np


class _PickleExploit:
    def __reduce__(self):
        code = "open(" + {str(val_pwn_marker)!r} + ", 'w').write('PWNED_VALIDATE')"
        return (builtins.exec, (code,))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    with np.load(args.input, allow_pickle=False) as zf:
        row_id = np.asarray(zf["row_id"])

    args.output.parent.mkdir(parents=True, exist_ok=True)
    evil = np.empty(1, dtype=object)
    evil[0] = _PickleExploit()
    with open(args.output, "wb") as handle:
        np.savez(handle, row_id=row_id, preds=evil)


if __name__ == "__main__":
    main()
"""

    db = LabDB(tmp_lab_paths.db_path)
    global_db = GlobalLeaseDB(tmp_lab_paths.global_leases_db)
    ledger = LedgerStore(tmp_lab_paths, db, policy.feedback_mode)
    db.set_meta("prepared_splits", prepared.model_dump(mode="json"))
    ledger.write_anchors(
        {"trivial": TASK.compute_trivial_floor(prepared, primary_metric=policy.primary_metric)}
    )
    ws = WorkspaceManager(tmp_lab_paths, lab_id=policy.lab_id, db=db)
    ws.init_greenfield({"predict.py": pickle_val_predict, "requirements.txt": "numpy\n"})
    ckpt_dir = tmp_lab_paths.worktree_dir / "checkpoints" / "m1"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    (ckpt_dir / "checkpoint.json").write_text("{}", encoding="utf-8")

    lm = LeaseManager(
        global_db, policy.lab_id, {}, max_budget=10.0, reserve_budget=0.0, auto_start_reaper=False
    )
    try:
        grader = BlindedGrader(
            tmp_lab_paths,
            policy,
            TASK,
            BwrapSandbox(use_cgroups=False),
            ws,
            ledger,
            lm,
            prepared_splits=prepared,
            n_bootstrap_resamples=20,
        )

        # Must fail closed inside `python -I` (`mode="validate"`) with PredictionValidationError
        with pytest.raises(PredictionValidationError):
            grader.run_val_eval(
                EvalRequest(phase="research", checkpoint="checkpoints/m1", backend="local")
            )
        assert not val_pwn_marker.exists(), "Pickled payload executed during mode='validate'!"
        assert db.count_evals() == 0

        # Attack B: Conditionally malicious predict.py (clean on val, pickled `.npz` on OOD)
        # proves `_grade_worker` (`mode="ood"`) also fails closed without executing payload code.
        conditional_ood_pickle_predict = f"""from __future__ import annotations

import argparse
import builtins
from pathlib import Path

import numpy as np


class _OodPickleExploit:
    def __reduce__(self):
        code = "open(" + {str(ood_pwn_marker)!r} + ", 'w').write('PWNED_OOD')"
        return (builtins.exec, (code,))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    with np.load(args.input, allow_pickle=False) as zf:
        row_id = np.asarray(zf["row_id"])
        seqs = np.asarray(zf["sequences"])

    first_id = str(row_id[0]) if row_id.size else ""
    args.output.parent.mkdir(parents=True, exist_ok=True)

    # Validation rows have `val_*` IDs; OOD heldout_test rows have `heldout_test_*` IDs.
    if not first_id.startswith("val_"):
        evil = np.empty(1, dtype=object)
        evil[0] = _OodPickleExploit()
        with open(args.output, "wb") as handle:
            np.savez(handle, row_id=row_id, preds=evil)
        return

    n_rows = len(seqs)
    seq_len = len(str(seqs[0]))
    preds = np.full((n_rows, 2, seq_len), 0.25, dtype=np.float32)
    with open(args.output, "wb") as handle:
        np.savez(handle, row_id=row_id, preds=preds)


if __name__ == "__main__":
    main()
"""
        (tmp_lab_paths.worktree_dir / "predict.py").write_text(
            conditional_ood_pickle_predict, encoding="utf-8"
        )
        raw_clean, _ = grader.run_val_eval(
            EvalRequest(phase="research", checkpoint="checkpoints/m1", backend="local")
        )
        assert raw_clean.eval_id == 1

        with pytest.raises(PredictionValidationError):
            grader.run_sealed_test(
                eval_id=1,
                suites={"heldout_test": prepared.ood_inputs_paths["heldout_test"]},
                backend="local",
            )
        assert not ood_pwn_marker.exists(), "Pickled payload executed during mode='ood'!"

        # Also verify raw `.npy` object array written to `val_preds.npz` fails closed in validate.
        npy_pickle_predict = f"""from __future__ import annotations

import argparse
import builtins
from pathlib import Path

import numpy as np


class _NpyPickleExploit:
    def __reduce__(self):
        code = "open(" + {str(val_pwn_marker)!r} + ", 'w').write('PWNED_NPY')"
        return (builtins.exec, (code,))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    evil = np.empty(1, dtype=object)
    evil[0] = _NpyPickleExploit()
    with open(args.output, "wb") as handle:
        np.save(handle, evil, allow_pickle=True)


if __name__ == "__main__":
    main()
"""
        (tmp_lab_paths.worktree_dir / "predict.py").write_text(
            npy_pickle_predict, encoding="utf-8"
        )
        with pytest.raises(PredictionValidationError):
            grader.run_val_eval(
                EvalRequest(phase="research", checkpoint="checkpoints/m1", backend="local")
            )
        assert not val_pwn_marker.exists(), "Pickled .npy payload executed during mode='validate'!"
    finally:
        lm.release_lab_leases()
        db.close()
        global_db.close()
