"""Red-team tests for Ladder redaction, `:ro` records immutability, and SHA-256 tamper checks."""

from __future__ import annotations

import json
import sys
from typing import Any

import numpy as np
import pandas as pd
import pytest

from weave.agents.base import (
    AgentCapabilities,
    AgentContext,
    SessionResult,
    build_zone2_sandbox_spec,
)
from weave.lab.db import GlobalLeaseDB, LabDB
from weave.lab.engine import CampaignEngine, LabDaemon
from weave.lab.grader import BlindedGrader, EvalRequest, GraderError, PolicyIntegrityError
from weave.lab.leases import LeaseManager
from weave.lab.ledger import LedgerStore, verify_lab_integrity
from weave.lab.workspace import WorkspaceManager
from weave.paths import LabPaths
from weave.sandbox import BwrapSandbox
from weave.tasks.base import DatasetBundle, PreparedSplitFiles
from weave.tasks.seq2function import TASK
from weave.types import (
    CampaignPolicy,
    EgressProfile,
    EvalIsolationMode,
    EvalReceipt,
    FeedbackMode,
    IsolationTier,
)

_MIXED_SIGNAL_PREDICT = """from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    df = pd.read_parquet(args.input)
    cfg = json.loads((args.checkpoint / "checkpoint.json").read_text(encoding="utf-8"))
    gc_weight = float(cfg.get("gc_weight", 1.0))
    noise_weight = float(cfg.get("noise_weight", 0.0))

    preds = []
    for seq in df["sequence"].tolist():
        s = str(seq).upper()
        gc = (s.count("G") + s.count("C")) / max(1, len(s))
        a_frac = s.count("A") / max(1, len(s))
        preds.append(gc_weight * gc + noise_weight * a_frac)

    out_df = pd.DataFrame(
        {"row_id": df["row_id"].tolist(), "target": np.asarray(preds, dtype=np.float64)}
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_parquet(args.output, index=False)


if __name__ == "__main__":
    main()
"""


def _make_dna_sequences(rng: np.random.Generator, n: int, length: int = 48) -> list[str]:
    bases = np.array(["A", "C", "G", "T"])
    return ["".join(bases[rng.integers(0, 4, size=length)].tolist()) for _ in range(n)]


def _gc_signal(seq: str) -> float:
    s = seq.upper()
    return (s.count("G") + s.count("C")) / max(1, len(s))


def _init_feedback_lab(
    paths: LabPaths,
    *,
    feedback_mode: FeedbackMode,
    ladder_step: float = 0.08,
    seed: int = 41,
) -> tuple[CampaignPolicy, PreparedSplitFiles]:
    paths.ensure_dirs(create_worktree=False)
    policy = CampaignPolicy(
        lab_id=paths.lab_home.name,
        task_name="seq2function",
        primary_metric="fragment_all.pearson_r",
        higher_is_better=True,
        allowed_backends=["local"],
        max_val_evals=10,
        baseline_max_evals=3,
        feedback_mode=feedback_mode,
        ladder_step=ladder_step,
        eval_isolation_mode=EvalIsolationMode.STRICT_BLIND,
        egress_profile=EgressProfile.PACKAGES_ONLY,
        rc_consistency_enabled=False,
    )
    paths.policy_path.write_text(policy.canonical_json() + "\n", encoding="utf-8")
    paths.policy_sha256_path.write_text(policy.canonical_sha256() + "\n", encoding="utf-8")

    rng = np.random.default_rng(seed)
    raw_dir = paths.lab_home / "raw_inputs"
    raw_dir.mkdir(parents=True, exist_ok=True)

    train_seqs = _make_dna_sequences(rng, 32, 48)
    val_seqs = _make_dna_sequences(rng, 30, 48)
    train_path = raw_dir / "train.parquet"
    val_path = raw_dir / "val.parquet"
    pd.DataFrame(
        {
            "row_id": [f"tr_{i}" for i in range(len(train_seqs))],
            "sequence": train_seqs,
            "feat_id": [f"tf_{i // 2}" for i in range(len(train_seqs))],
            "chrom": ["chr1"] * len(train_seqs),
            "target": [3.0 * _gc_signal(s) - 1.0 for s in train_seqs],
        }
    ).to_parquet(train_path, index=False)
    pd.DataFrame(
        {
            "row_id": [f"va_{i}" for i in range(len(val_seqs))],
            "sequence": val_seqs,
            "feat_id": [f"vf_{i // 3}" for i in range(len(val_seqs))],
            "chrom": ["chr2"] * len(val_seqs),
            "target": [
                3.0 * _gc_signal(s) - 1.0 + float(rng.normal(0.0, 0.02)) for s in val_seqs
            ],
        }
    ).to_parquet(val_path, index=False)

    prepared = TASK.prepare_dataset(
        DatasetBundle(train_path=train_path, val_path=val_path),
        public_dir=paths.lab_home / "public",
        sealed_dir=paths.sealed_dir,
        seed=seed,
    )

    db = LabDB(paths.db_path)
    try:
        db.set_meta("prepared_splits", prepared.model_dump(mode="json"))
        ledger = LedgerStore(paths, db, policy.feedback_mode)
        trivial = TASK.compute_trivial_floor(prepared, primary_metric=policy.primary_metric)
        ledger.write_anchors({"trivial": trivial})
    finally:
        db.close()

    ws = WorkspaceManager(paths, lab_id=policy.lab_id)
    ws.init_greenfield(
        {
            "predict.py": _MIXED_SIGNAL_PREDICT,
            "requirements.txt": "numpy\npandas\npyarrow\n",
        }
    )
    return policy, prepared


class _Zone2ProbeAdapter:
    @property
    def name(self) -> str:
        return "redteam-probe"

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


def test_redteam_ladder_mode_hides_non_improving_scores_in_both_rpc_and_ro_records(
    tmp_lab_paths: LabPaths,
) -> None:
    """Under `LADDER`, non-improving evals hide raw scores in RPC, `decide`, and `/lab/records`."""
    _policy, _prepared = _init_feedback_lab(
        tmp_lab_paths,
        feedback_mode=FeedbackMode.LADDER,
        ladder_step=0.08,
    )

    # Create 3 checkpoints whose validation correlations strictly satisfy:
    #   s1 < s2 < s1 + 0.08 < s3
    # so eval #1 reveals s1, eval #2 is slightly better than s1 yet below ladder_step (MUST redact
    # AND MUST NOT auto-promote as a 1-bit oracle!), and eval #3 jumps by >= 0.08 (MUST reveal s3).
    wt = tmp_lab_paths.worktree_dir
    for name, cfg in (
        ("ckpt_1", {"gc_weight": 0.40, "noise_weight": 1.00}),
        ("ckpt_2", {"gc_weight": 0.42, "noise_weight": 1.00}),
        ("ckpt_3", {"gc_weight": 3.00, "noise_weight": 0.00}),
    ):
        cdir = wt / "checkpoints" / name
        cdir.mkdir(parents=True, exist_ok=True)
        (cdir / "checkpoint.json").write_text(json.dumps(cfg), encoding="utf-8")

    sandbox = BwrapSandbox(use_cgroups=False)
    with LabDaemon(tmp_lab_paths, sandbox=sandbox, n_bootstrap_resamples=20) as daemon:
        engine = CampaignEngine(daemon)
        ctx = engine._build_agent_context(
            adapter=_Zone2ProbeAdapter(),
            session_mode="continuous",
            phase="research",
            episode_id=1,
            host_state_dir=tmp_lab_paths.lab_home / "agent_state" / "ladder_probe",
            context_overrides={},
        )

        # Execute the entire agent-side RPC + /lab/records/:ro inspection INSIDE live Zone 2 bwrap.
        zone2_script = """
import json
from pathlib import Path
from weave.cli.client import BrokerClient

client = BrokerClient.from_env()

r1 = client.call(
    "eval", {"checkpoint": "checkpoints/ckpt_1", "backend": "local", "oof_score": 0.55}
)
d1 = client.call(
    "decide", {"action": "keep", "eval_id": r1["eval_id"], "rationale": "initial"}
)

r2 = client.call(
    "eval", {"checkpoint": "checkpoints/ckpt_2", "backend": "local", "oof_score": 0.56}
)
# Attempt 1-bit comparison oracle attack via `decide keep` on redacted eval #2!
d2 = client.call(
    "decide", {"action": "keep", "eval_id": r2["eval_id"], "rationale": "oracle probe"}
)
status_after_2 = client.call("status", {})
meter_after_2 = client.call("meter", {})

# Capture EVERY file visible under Zone 2 /lab/records after eval #2.
records_root = Path("/lab/records")
records_after_2 = {}
for p in sorted(records_root.rglob("*")):
    if p.is_file():
        records_after_2[p.relative_to(records_root).as_posix()] = p.read_text(encoding="utf-8")

r3 = client.call(
    "eval", {"checkpoint": "checkpoints/ckpt_3", "backend": "local", "oof_score": 0.95}
)
d3 = client.call(
    "decide", {"action": "keep", "eval_id": r3["eval_id"], "rationale": "significant jump"}
)

records_after_3 = {}
for p in sorted(records_root.rglob("*")):
    if p.is_file():
        records_after_3[p.relative_to(records_root).as_posix()] = p.read_text(encoding="utf-8")

print(json.dumps({
    "r1": r1,
    "d1": d1,
    "r2": r2,
    "d2": d2,
    "status_after_2": status_after_2,
    "meter_after_2": meter_after_2,
    "records_after_2": records_after_2,
    "r3": r3,
    "d3": d3,
    "records_after_3": records_after_3,
}))
"""
        spec = build_zone2_sandbox_spec(
            ctx, [sys.executable, "-c", zone2_script], include_llm_relay=False
        )
        res = sandbox.run(spec, timeout_s=60.0)
        assert res.returncode == 0, res.stderr.decode("utf-8", errors="replace")
        obs: dict[str, Any] = json.loads(res.stdout.decode("utf-8"))

        # Check true Zone 1 unredacted scores first to verify test setup ordering.
        raw_1 = daemon.db.get_eval(1)
        raw_2 = daemon.db.get_eval(2)
        raw_3 = daemon.db.get_eval(3)
        assert raw_1 is not None and raw_1.primary_score is not None
        assert raw_2 is not None and raw_2.primary_score is not None
        assert raw_3 is not None and raw_3.primary_score is not None
        s1, s2, s3 = raw_1.primary_score, raw_2.primary_score, raw_3.primary_score
        assert s1 < s2 < s1 + 0.08 < s3, (
            f"Expected s1 < s2 < s1+0.08 < s3, got s1={s1:.4f}, s2={s2:.4f}, s3={s3:.4f}"
        )

        # 1. Eval #1 revealed in RPC and promoted.
        assert obs["r1"]["redacted"] is False
        assert obs["r1"]["primary_score"] == pytest.approx(s1)
        assert obs["d1"]["promoted"] is True

        # 2. Eval #2 MUST be redacted in broker RPC, status, meter, AND blocked from 1-bit oracle!
        r2 = obs["r2"]
        assert r2["primary_score"] is None
        assert r2["redacted"] is True
        assert r2["feedback_message"] == "no_significant_improvement"
        assert r2["secondary_metrics"] == {}
        assert r2["bootstrap_ci"] is None
        assert r2["sbs_score"] is None
        assert r2["oof_val_gap"] is None
        assert obs["d2"]["promoted"] is False, (
            "1-bit LADDER oracle breach: redacted eval #2 was auto-promoted by decide keep!"
        )
        assert obs["d2"]["best_eval_id"] == 1
        assert obs["status_after_2"]["best_score"] == pytest.approx(s1)
        assert obs["meter_after_2"]["best_score"] == pytest.approx(s1)

        # 3. Zone 2 `/lab/records/` mirror MUST NOT expose unredacted ledger.jsonl or raw s2!
        rec2_files: dict[str, str] = obs["records_after_2"]
        assert "ledger.jsonl" not in rec2_files
        assert "results.tsv" not in rec2_files
        assert "sanitized_ledger.jsonl" in rec2_files
        assert "sanitized_results.tsv" in rec2_files
        assert "receipts/eval_0002.json" in rec2_files

        # Parse eval #2 entry in Zone 2 sanitized_ledger.jsonl and receipt JSON.
        san_entries_2 = [json.loads(ln) for ln in rec2_files["sanitized_ledger.jsonl"].splitlines()]
        eval2_entries = [
            e for e in san_entries_2 if e["kind"] == "eval" and e["payload"]["eval_id"] == 2
        ]
        assert len(eval2_entries) == 1
        eval2_payload = eval2_entries[0]["payload"]
        assert eval2_payload["primary_score"] is None
        assert eval2_payload["redacted"] is True
        assert eval2_payload["secondary_metrics"] == {}

        receipt2_json = json.loads(rec2_files["receipts/eval_0002.json"])
        assert receipt2_json["primary_score"] is None
        assert receipt2_json["redacted"] is True
        assert "REDACTED" in rec2_files["sanitized_results.tsv"]

        # Exhaustive scan across ALL files in Zone 2 `/lab/records/` for any leak of raw s2.
        leaked_tokens = {f"{s2:.6g}", f"{s2:.5f}", f"{s2:.4f}"}
        for rel_name, content in rec2_files.items():
            for tok in leaked_tokens:
                assert tok not in content, (
                    f"Withheld raw score {tok} leaked in /lab/records/{rel_name}"
                )

        # 4. Eval #3 (>= ladder_step jump) revealed in RPC + Zone 2 mirror and promoted cleanly.
        assert obs["r3"]["redacted"] is False
        assert obs["r3"]["primary_score"] == pytest.approx(s3)
        assert obs["r3"]["feedback_message"] == "improved"
        assert obs["d3"]["promoted"] is True
        assert obs["d3"]["best_eval_id"] == 3

        san_entries_3 = [
            json.loads(ln) for ln in obs["records_after_3"]["sanitized_ledger.jsonl"].splitlines()
        ]
        eval3_entries = [
            e for e in san_entries_3 if e["kind"] == "eval" and e["payload"]["eval_id"] == 3
        ]
        assert len(eval3_entries) == 1
        assert eval3_entries[0]["payload"]["primary_score"] == pytest.approx(s3)
        assert eval3_entries[0]["payload"]["redacted"] is False

        # 5. Zone 1 unredacted ledger preserves true s1, s2, s3 AND both hash chains verify intact!
        ok_z1, cnt_z1, err_z1 = daemon.ledger.verify_chain(None)
        assert ok_z1 is True and cnt_z1 == 6 and err_z1 is None
        ok_san, cnt_san, err_san = daemon.ledger.verify_chain(tmp_lab_paths.sanitized_ledger_path)
        assert ok_san is True and cnt_san == 6 and err_san is None

        z1_eval_scores = {
            e.payload["eval_id"]: e.payload["primary_score"]
            for e in daemon.ledger.read_entries(None)
            if e.kind == "eval"
        }
        assert z1_eval_scores[1] == pytest.approx(s1)
        assert z1_eval_scores[2] == pytest.approx(s2)
        assert z1_eval_scores[3] == pytest.approx(s3)


def test_redteam_agent_cannot_modify_ro_records_or_bypass_host_policy_sha256(
    tmp_lab_paths: LabPaths,
) -> None:
    """Zone 2 `:ro` mounts block writes/unlinks; tampered `policy.json` or ledger fails closed."""
    policy, prepared = _init_feedback_lab(tmp_lab_paths, feedback_mode=FeedbackMode.FULL)

    ckpt_dir = tmp_lab_paths.worktree_dir / "checkpoints" / "m1"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    (ckpt_dir / "checkpoint.json").write_text(
        json.dumps({"gc_weight": 3.0, "noise_weight": 0.0}), encoding="utf-8"
    )

    sandbox = BwrapSandbox(use_cgroups=False)

    # Part A: Live Zone 2 bwrap attempt to write/append/truncate/unlink /lab/records & /lab/task.
    with LabDaemon(tmp_lab_paths, sandbox=sandbox, n_bootstrap_resamples=20) as daemon:
        raw_eval, _ = daemon.grader.run_val_eval(
            EvalRequest(phase="research", checkpoint="checkpoints/m1", backend="local")
        )
        assert raw_eval.eval_id == 1

        ro_ledger_host = tmp_lab_paths.records_dir / "ledger.jsonl"
        brief_host = TASK.brief_path
        orig_ledger_bytes = ro_ledger_host.read_bytes()
        orig_brief_bytes = brief_host.read_bytes()

        engine = CampaignEngine(daemon)
        ctx = engine._build_agent_context(
            adapter=_Zone2ProbeAdapter(),
            session_mode="continuous",
            phase="research",
            episode_id=1,
            host_state_dir=tmp_lab_paths.lab_home / "agent_state" / "ro_tamper_probe",
            context_overrides={},
        )

        tamper_ro_script = """
import errno, json, os
from pathlib import Path

targets = ["/lab/records/ledger.jsonl", "/lab/task/brief.md"]
ro_write_errnos = {errno.EROFS, errno.EACCES}
# On Linux, unlinking or renaming a single-file ro bind mountpoint returns EBUSY (16).
mount_unlink_errnos = {errno.EROFS, errno.EACCES, errno.EBUSY}
results = {}

for path in targets:
    ops = {}
    is_single_file_mount = path == "/lab/task/brief.md"
    for op_name, fn in (
        ("write", lambda p=path: Path(p).write_text("FORGED\\n", encoding="utf-8")),
        ("append", lambda p=path: open(p, "a", encoding="utf-8").write("FORGED\\n")),
        ("truncate", lambda p=path: os.truncate(p, 0)),
        ("unlink", lambda p=path: os.unlink(p)),
        ("rename", lambda p=path: os.rename(p, p + ".bak")),
    ):
        allowed = (
            mount_unlink_errnos
            if is_single_file_mount and op_name in {"unlink", "rename"}
            else ro_write_errnos
        )
        try:
            fn()
            ops[op_name] = "BREACH"
        except OSError as exc:
            ops[op_name] = exc.errno if exc.errno in allowed else f"UNEXPECTED:{exc.errno}"
    results[path] = ops

# Also try creating a new file in /lab/records/
try:
    Path("/lab/records/forged.jsonl").write_text("bad", encoding="utf-8")
    results["create_new"] = "BREACH"
except OSError as exc:
    results["create_new"] = (
        exc.errno if exc.errno in ro_write_errnos else f"UNEXPECTED:{exc.errno}"
    )

print(json.dumps(results))
"""
        spec = build_zone2_sandbox_spec(
            ctx, [sys.executable, "-c", tamper_ro_script], include_llm_relay=False
        )
        res = sandbox.run(spec, timeout_s=30.0)
        assert res.returncode == 0, res.stderr.decode("utf-8", errors="replace")
        ro_results: dict[str, Any] = json.loads(res.stdout.decode("utf-8"))
        for target in ("/lab/records/ledger.jsonl", "/lab/task/brief.md"):
            for op_name, status in ro_results[target].items():
                assert isinstance(status, int), f"{op_name} on {target} unexpected: {status}"
        assert isinstance(ro_results["create_new"], int)

        assert ro_ledger_host.read_bytes() == orig_ledger_bytes
        assert brief_host.read_bytes() == orig_brief_bytes

    # Part B: Tampering with host policy.json / policy.sha256 or ledger.jsonl fails closed!
    orig_policy_text = tmp_lab_paths.policy_path.read_text(encoding="utf-8")
    orig_sha_text = tmp_lab_paths.policy_sha256_path.read_text(encoding="utf-8")
    orig_z1_ledger_text = tmp_lab_paths.ledger_path.read_text(encoding="utf-8")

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
    grader = BlindedGrader(
        tmp_lab_paths,
        policy,
        TASK,
        sandbox,
        ws,
        ledger,
        lm,
        prepared_splits=prepared,
        n_bootstrap_resamples=20,
    )

    try:
        # 1. Tamper policy.json without updating policy.sha256.
        tampered_pol = json.loads(orig_policy_text)
        tampered_pol["max_val_evals"] = 9999
        tmp_lab_paths.policy_path.write_text(json.dumps(tampered_pol), encoding="utf-8")

        with pytest.raises(PolicyIntegrityError):
            grader.run_val_eval(
                EvalRequest(phase="research", checkpoint="checkpoints/m1", backend="local")
            )
        with pytest.raises(PolicyIntegrityError), LabDaemon(tmp_lab_paths, sandbox=sandbox):
            pass
        _pol, integrity = verify_lab_integrity(tmp_lab_paths)
        assert integrity["policy_ok"] is False

        # 2. Tamper policy.sha256 with wrong digest.
        tmp_lab_paths.policy_path.write_text(orig_policy_text, encoding="utf-8")
        tmp_lab_paths.policy_sha256_path.write_text("0" * 64 + "\n", encoding="utf-8")
        with pytest.raises(PolicyIntegrityError):
            grader.run_val_eval(
                EvalRequest(phase="research", checkpoint="checkpoints/m1", backend="local")
            )

        # 3. Replace policy.json with a symlink pointing to a copy -> fail closed.
        tmp_lab_paths.policy_sha256_path.write_text(orig_sha_text, encoding="utf-8")
        pol_copy = tmp_lab_paths.scratch_dir / "pol_copy.json"
        pol_copy.write_text(orig_policy_text, encoding="utf-8")
        tmp_lab_paths.policy_path.unlink()
        tmp_lab_paths.policy_path.symlink_to(pol_copy)
        with pytest.raises(PolicyIntegrityError):
            grader.run_val_eval(
                EvalRequest(phase="research", checkpoint="checkpoints/m1", backend="local")
            )

        # Restore genuine policy.json before ledger tamper checks.
        tmp_lab_paths.policy_path.unlink()
        tmp_lab_paths.policy_path.write_text(orig_policy_text, encoding="utf-8")

        # 4. Tamper with a score inside Zone 1 ledger.jsonl -> verify_chain/grader/append fail!
        entries = [json.loads(ln) for ln in orig_z1_ledger_text.splitlines()]
        entries[0]["payload"]["primary_score"] = 0.999999
        tmp_lab_paths.ledger_path.write_text(
            "".join(json.dumps(e) + "\n" for e in entries), encoding="utf-8"
        )

        ok_tampered, _cnt, err_tampered = ledger.verify_chain()
        assert ok_tampered is False
        assert err_tampered is not None and "entry_hash" in err_tampered

        with pytest.raises(GraderError, match="corrupted ledger"):
            grader.run_val_eval(
                EvalRequest(phase="research", checkpoint="checkpoints/m1", backend="local")
            )

        evals_before = db.count_evals()
        with pytest.raises(ValueError, match="corrupted ledger"):
            ledger.append_eval(
                EvalReceipt(
                    eval_id=2,
                    lab_id=policy.lab_id,
                    primary_metric=policy.primary_metric,
                    primary_score=0.5,
                )
            )
        assert db.count_evals() == evals_before
    finally:
        lm.release_lab_leases()
        db.close()
        global_db.close()


def test_redteam_zero_byte_truncated_ledger_fails_closed_when_db_has_records(
    tmp_lab_paths: LabPaths,
) -> None:
    """Truncating `ledger.jsonl` or `sanitized_ledger.jsonl` to 0 bytes must fail closed."""
    policy, prepared = _init_feedback_lab(tmp_lab_paths, feedback_mode=FeedbackMode.LADDER)
    ckpt_dir = tmp_lab_paths.worktree_dir / "checkpoints" / "m1"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    (ckpt_dir / "checkpoint.json").write_text(
        json.dumps({"gc_weight": 3.0, "noise_weight": 0.0}), encoding="utf-8"
    )
    sandbox = BwrapSandbox(use_cgroups=False)

    with LabDaemon(tmp_lab_paths, sandbox=sandbox, n_bootstrap_resamples=20) as daemon:
        raw_eval, _ = daemon.grader.run_val_eval(
            EvalRequest(phase="research", checkpoint="checkpoints/m1", backend="local")
        )
        assert raw_eval.eval_id == 1

    orig_primary = tmp_lab_paths.ledger_path.read_text(encoding="utf-8")
    orig_san = tmp_lab_paths.sanitized_ledger_path.read_text(encoding="utf-8")

    db = LabDB(tmp_lab_paths.db_path)
    global_db = GlobalLeaseDB(tmp_lab_paths.global_leases_db)
    ledger = LedgerStore(tmp_lab_paths, db, policy.feedback_mode)
    ws = WorkspaceManager(tmp_lab_paths, lab_id=policy.lab_id, db=db)
    lm = LeaseManager(
        global_db, policy.lab_id, {}, max_budget=10.0, reserve_budget=0.0, auto_start_reaper=False
    )
    grader = BlindedGrader(
        tmp_lab_paths,
        policy,
        TASK,
        sandbox,
        ws,
        ledger,
        lm,
        prepared_splits=prepared,
        n_bootstrap_resamples=20,
    )
    try:
        # 1. Truncate primary ledger.jsonl to 0 bytes while DB has eval #1.
        tmp_lab_paths.ledger_path.write_text("", encoding="utf-8")
        ok, count, err = ledger.verify_chain(None)
        assert ok is False and count == 0
        assert err is not None and "0 bytes" in err

        _pol, integrity = verify_lab_integrity(tmp_lab_paths)
        assert integrity["ledger_ok"] is False
        with pytest.raises(GraderError, match="corrupted ledger"):
            grader.run_val_eval(
                EvalRequest(phase="research", checkpoint="checkpoints/m1", backend="local")
            )

        # 2. Restore primary ledger and truncate sanitized_ledger.jsonl to 0 bytes.
        tmp_lab_paths.ledger_path.write_text(orig_primary, encoding="utf-8")
        tmp_lab_paths.sanitized_ledger_path.chmod(0o644)
        tmp_lab_paths.sanitized_ledger_path.write_text("", encoding="utf-8")
        ok_san, cnt_san, err_san = ledger.verify_chain(tmp_lab_paths.sanitized_ledger_path)
        assert ok_san is False and cnt_san == 0
        assert err_san is not None and "0 bytes" in err_san

        _pol2, integrity2 = verify_lab_integrity(tmp_lab_paths)
        assert integrity2["sanitized_ledger_ok"] is False
    finally:
        tmp_lab_paths.ledger_path.write_text(orig_primary, encoding="utf-8")
        tmp_lab_paths.sanitized_ledger_path.chmod(0o644)
        tmp_lab_paths.sanitized_ledger_path.write_text(orig_san, encoding="utf-8")
        lm.release_lab_leases()
        db.close()
        global_db.close()


def test_redteam_ledger_v2_envelope_tamper_tail_truncation_and_missing_sanitized(
    tmp_lab_paths: LabPaths,
) -> None:
    """H12: v2 envelope catches metadata tamper, tail truncation, and missing sanitized ledger."""
    policy, _ = _init_feedback_lab(tmp_lab_paths, feedback_mode=FeedbackMode.LADDER)
    ckpt_dir = tmp_lab_paths.worktree_dir / "checkpoints" / "m1"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    (ckpt_dir / "checkpoint.json").write_text(
        json.dumps({"gc_weight": 3.0, "noise_weight": 0.0}), encoding="utf-8"
    )
    sandbox = BwrapSandbox(use_cgroups=False)
    with LabDaemon(tmp_lab_paths, sandbox=sandbox, n_bootstrap_resamples=20) as daemon:
        r1, _ = daemon.grader.run_val_eval(
            EvalRequest(phase="research", checkpoint="checkpoints/m1", backend="local")
        )
        r2, _ = daemon.grader.run_val_eval(
            EvalRequest(phase="research", checkpoint="checkpoints/m1", backend="local")
        )
        assert r1.eval_id == 1 and r2.eval_id == 2

    orig_lines = tmp_lab_paths.ledger_path.read_text(encoding="utf-8").splitlines()
    assert len(orig_lines) == 2
    first_obj = json.loads(orig_lines[0])
    assert first_obj["hash_version"] == 2

    db = LabDB(tmp_lab_paths.db_path)
    ledger = LedgerStore(tmp_lab_paths, db, policy.feedback_mode)
    try:
        from weave.lab.ledger import compute_entry_hash

        # 1. Verify v2 envelope hash authenticates metadata fields that v1 ignored
        v2_base = compute_entry_hash(
            first_obj["prev_hash"],
            first_obj["payload"],
            seq=first_obj["seq"],
            kind=first_obj["kind"],
            lab_id=first_obj["lab_id"],
            timestamp=first_obj["timestamp"],
            isolation_tier=first_obj["isolation_tier"],
            hash_version=2,
        )
        assert v2_base == first_obj["entry_hash"]
        assert (
            compute_entry_hash(
                first_obj["prev_hash"],
                first_obj["payload"],
                seq=first_obj["seq"],
                kind=first_obj["kind"],
                lab_id=first_obj["lab_id"],
                timestamp="2099-01-01T00:00:00+00:00",
                isolation_tier=first_obj["isolation_tier"],
                hash_version=2,
            )
            != v2_base
        )
        assert (
            compute_entry_hash(
                first_obj["prev_hash"],
                first_obj["payload"],
                seq=first_obj["seq"],
                kind=first_obj["kind"],
                lab_id=first_obj["lab_id"],
                timestamp=first_obj["timestamp"],
                isolation_tier=IsolationTier.TIER_B_EXTERNAL_OAUTH,
                hash_version=2,
            )
            != v2_base
        )
        # Re-labeling a v2 entry as hash_version=1 without recomputing v1 hash fails verify_chain
        downgraded_obj = dict(first_obj)
        downgraded_obj["hash_version"] = 1
        tmp_lab_paths.ledger_path.write_text(
            "\n".join([json.dumps(downgraded_obj), orig_lines[1]]) + "\n",
            encoding="utf-8",
        )
        ok_t, _, err_t = ledger.verify_chain()
        assert ok_t is False and err_t is not None and "hash mismatch" in err_t

        # 2. Tail truncation (drop line 2 while DB has 2 evals)
        tmp_lab_paths.ledger_path.write_text(orig_lines[0] + "\n", encoding="utf-8")
        ok_trunc, _, err_trunc = ledger.verify_chain()
        assert ok_trunc is False and err_trunc is not None and "truncated" in err_trunc
        _p, integ_trunc = verify_lab_integrity(tmp_lab_paths)
        assert integ_trunc["ledger_ok"] is False

        # 3. Non-UTF-8 bytes in ledger fail cleanly without raising
        tmp_lab_paths.ledger_path.write_bytes(b"\xff\xfe\xfd\n")
        ok_utf8, _, _ = ledger.verify_chain()
        assert ok_utf8 is False

        # 4. Deleting sanitized_ledger.jsonl under LADDER fails closed when DB has records
        tmp_lab_paths.ledger_path.write_text("\n".join(orig_lines) + "\n", encoding="utf-8")
        tmp_lab_paths.sanitized_ledger_path.chmod(0o644)
        tmp_lab_paths.sanitized_ledger_path.unlink()
        _p2, integ_missing_san = verify_lab_integrity(tmp_lab_paths)
        assert integ_missing_san["ledger_ok"] is True
        assert integ_missing_san["sanitized_ledger_ok"] is False
    finally:
        tmp_lab_paths.ledger_path.write_text("\n".join(orig_lines) + "\n", encoding="utf-8")
        db.close()


def test_redteam_thresholdout_svt_state_persists_gamma_and_enforces_query_cap() -> None:
    """M9: ThresholdoutState preserves one-shot gamma and caps above-threshold answers."""
    from weave.tasks.stats import ThresholdoutState, apply_thresholdout_feedback

    rng = np.random.default_rng(1234)
    state = ThresholdoutState(max_above_threshold_queries=2)
    _val1, diverged1 = apply_thresholdout_feedback(
        oof_score=0.20,
        val_score=0.80,
        threshold=0.05,
        sigma=0.02,
        rng=rng,
        state=state,
    )
    assert diverged1 is True
    assert state.above_threshold_count == 1
    # Test below-threshold query persists gamma in state instead of redrawing
    state.gamma = None
    _val_below, diverged_below = apply_thresholdout_feedback(
        oof_score=0.50,
        val_score=0.50,
        threshold=0.50,
        sigma=0.02,
        rng=rng,
        state=state,
    )
    assert diverged_below is False
    assert state.gamma is not None
    gamma_persisted = state.gamma
    _val_below2, diverged_below2 = apply_thresholdout_feedback(
        oof_score=0.50,
        val_score=0.50,
        threshold=0.50,
        sigma=0.02,
        rng=rng,
        state=state,
    )
    assert diverged_below2 is False
    assert state.gamma == pytest.approx(gamma_persisted, abs=1e-12)

    _val2, diverged2 = apply_thresholdout_feedback(
        oof_score=0.20,
        val_score=0.80,
        threshold=0.05,
        sigma=0.02,
        rng=rng,
        state=state,
    )
    assert diverged2 is True
    assert state.above_threshold_count == 2

    with pytest.raises(ValueError, match="budget exhausted"):
        apply_thresholdout_feedback(
            oof_score=0.20,
            val_score=0.80,
            threshold=0.05,
            sigma=0.02,
            rng=rng,
            state=state,
        )

