"""CLI integration tests for portfolio init/run/resume flags, `weave portfolio`, and reporting."""

from __future__ import annotations

import io
import json
import os
import re
import secrets
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from rich.console import Console
from typer.testing import CliRunner

from weave.cli.app import app
from weave.cli.reporting import (
    build_lab_status_payload,
    render_campaign_summary,
    render_portfolio_table,
)
from weave.lab.broker import BrokerTokenContext
from weave.lab.db import GlobalLeaseDB, LabDB
from weave.lab.engine import CampaignEngine, CampaignSummary, LabDaemon
from weave.lab.ledger import LedgerStore
from weave.paths import LabPaths
from weave.sandbox import BwrapSandbox
from weave.types import (
    BranchRecord,
    BranchState,
    CampaignPolicy,
    EvalReceipt,
    ExplorationMode,
    LeaseRecord,
    LeaseState,
    RoundAllocation,
)

RUNNER = CliRunner(env={"COLUMNS": "160"})
_ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")


def _strip_ansi(text: str) -> str:
    return _ANSI_RE.sub("", text)


def _make_sequences(rng: np.random.Generator, n: int, length: int = 48) -> list[str]:
    bases = np.array(["A", "C", "G", "T"])
    return ["".join(bases[rng.integers(0, 4, size=length)].tolist()) for _ in range(n)]


def _gc(seq: str) -> float:
    s = seq.upper()
    return (s.count("G") + s.count("C")) / max(1, len(s))


def _write_synthetic_dataset(root: Path, *, seed: int = 404) -> dict[str, Path]:
    rng = np.random.default_rng(seed)
    root.mkdir(parents=True, exist_ok=True)
    train_seqs = _make_sequences(rng, 24, 48)
    val_seqs = _make_sequences(rng, 16, 48)

    train_df = pd.DataFrame(
        {
            "row_id": [f"tr_{i}" for i in range(len(train_seqs))],
            "sequence": train_seqs,
            "feat_id": [f"tr_feat_{i // 2}" for i in range(len(train_seqs))],
            "chrom": ["chr1"] * len(train_seqs),
            "sense": ["+" if i % 2 == 0 else "-" for i in range(len(train_seqs))],
            "target": [3.0 * _gc(s) - 1.0 for s in train_seqs],
        }
    )
    val_df = pd.DataFrame(
        {
            "row_id": [f"va_{i}" for i in range(len(val_seqs))],
            "sequence": val_seqs,
            "feat_id": [f"va_feat_{i // 2}" for i in range(len(val_seqs))],
            "chrom": ["chr2"] * len(val_seqs),
            "sense": ["+" if i % 2 == 0 else "-" for i in range(len(val_seqs))],
            "target": [
                3.0 * _gc(s) - 1.0 + float(rng.normal(0.0, 0.02)) for s in val_seqs
            ],
        }
    )
    paths = {
        "train": root / "train.parquet",
        "val": root / "val.parquet",
    }
    train_df.to_parquet(paths["train"], index=False)
    val_df.to_parquet(paths["val"], index=False)
    return paths


def test_cli_init_portfolio_flags_and_validation(sandbox_tmp_dir: Path) -> None:
    data = _write_synthetic_dataset(sandbox_tmp_dir / "data_init", seed=11)
    labs_root = sandbox_tmp_dir / ".weave"

    # 1. Valid 3-branch portfolio with 2 seeded branch specs -> default max_parallel=2
    res = RUNNER.invoke(
        app,
        [
            "init",
            "--lab-id",
            "port-init-01",
            "--train",
            str(data["train"]),
            "--val",
            str(data["val"]),
            "--labs-root",
            str(labs_root),
            "--branches",
            "3",
            "--branch-spec",
            "dilated: zero-downsample CNN",
            "--branch-spec",
            "unet: Borzoi residual U-Net",
        ],
    )
    assert res.exit_code == 0, res.output
    assert "portfolio" in res.output.lower()

    lab_paths = LabPaths.for_lab("port-init-01", weave_home=labs_root)
    policy = CampaignPolicy.model_validate_json(lab_paths.policy_path.read_text(encoding="utf-8"))
    assert policy.exploration_mode == ExplorationMode.PORTFOLIO
    assert policy.portfolio_branches == 3
    assert policy.max_parallel_branches == 2
    assert policy.portfolio_branch_specs == [
        "dilated: zero-downsample CNN",
        "unet: Borzoi residual U-Net",
    ]
    assert policy.shared_eda_enabled is True
    assert (
        lab_paths.policy_sha256_path.read_text(encoding="utf-8").strip().split()[0]
        == policy.canonical_sha256()
    )

    # 2. Explicit --max-parallel-branches and --skip-shared-eda with --json
    res_custom = RUNNER.invoke(
        app,
        [
            "init",
            "--lab-id",
            "port-init-02",
            "--train",
            str(data["train"]),
            "--val",
            str(data["val"]),
            "--labs-root",
            str(labs_root),
            "--branches",
            "4",
            "--max-parallel-branches",
            "3",
            "--skip-shared-eda",
            "--json",
        ],
    )
    assert res_custom.exit_code == 0, res_custom.output
    payload = json.loads(res_custom.output)
    assert payload["policy"]["exploration_mode"] == "portfolio"
    assert payload["policy"]["portfolio_branches"] == 4
    assert payload["policy"]["max_parallel_branches"] == 3
    assert payload["policy"]["shared_eda_enabled"] is False

    # 3. Invalid combinations fail cleanly without writing lab directories
    invalid_cases = [
        (
            "bad-par-single",
            ["--branches", "1", "--max-parallel-branches", "2"],
        ),
        (
            "bad-par-gt-branches",
            ["--branches", "2", "--max-parallel-branches", "3"],
        ),
        (
            "bad-spec-single",
            ["--branches", "1", "--branch-spec", "cnn: single branch not allowed"],
        ),
        (
            "bad-too-many-specs",
            [
                "--branches",
                "2",
                "--branch-spec",
                "a: dilated",
                "--branch-spec",
                "b: unet",
                "--branch-spec",
                "c: ssm",
            ],
        ),
        (
            "bad-empty-spec",
            ["--branches", "2", "--branch-spec", "   "],
        ),
        (
            "bad-zero-branches",
            ["--branches", "0"],
        ),
        (
            "bad-too-many-branches",
            ["--branches", "65"],
        ),
    ]
    for bad_id, extra_args in invalid_cases:
        bad_res = RUNNER.invoke(
            app,
            [
                "init",
                "--lab-id",
                bad_id,
                "--train",
                str(data["train"]),
                "--val",
                str(data["val"]),
                "--labs-root",
                str(labs_root),
                *extra_args,
            ],
        )
        assert bad_res.exit_code != 0, f"Expected failure for {bad_id}: {bad_res.output}"
        assert not LabPaths.for_lab(bad_id, weave_home=labs_root).policy_path.exists()


def test_cli_init_single_branch_defaults_backwards_compatible(sandbox_tmp_dir: Path) -> None:
    data = _write_synthetic_dataset(sandbox_tmp_dir / "data_single", seed=22)
    labs_root = sandbox_tmp_dir / ".weave"

    res = RUNNER.invoke(
        app,
        [
            "init",
            "--lab-id",
            "single-default-01",
            "--train",
            str(data["train"]),
            "--val",
            str(data["val"]),
            "--labs-root",
            str(labs_root),
        ],
    )
    assert res.exit_code == 0, res.output
    lab_paths = LabPaths.for_lab("single-default-01", weave_home=labs_root)
    raw_policy_dict = json.loads(lab_paths.policy_path.read_text(encoding="utf-8"))
    for key in (
        "exploration_mode",
        "portfolio_branches",
        "max_parallel_branches",
        "portfolio_branch_specs",
        "shared_eda_enabled",
    ):
        assert key not in raw_policy_dict

    policy = CampaignPolicy.model_validate(raw_policy_dict)
    assert policy.exploration_mode == ExplorationMode.SINGLE
    assert policy.portfolio_branches == 1
    assert policy.max_parallel_branches == 1
    assert policy.portfolio_branch_specs == []
    assert policy.shared_eda_enabled is True
    assert (
        lab_paths.policy_sha256_path.read_text(encoding="utf-8").strip().split()[0]
        == policy.canonical_sha256()
    )

    # Single-branch host status omits portfolio section completely
    st_json = RUNNER.invoke(
        app,
        ["status", "--lab-id", "single-default-01", "--labs-root", str(labs_root), "--json"],
    )
    assert st_json.exit_code == 0, st_json.output
    st_payload = json.loads(st_json.output)
    assert "portfolio" not in st_payload

    st_rich = RUNNER.invoke(
        app,
        ["status", "--lab-id", "single-default-01", "--labs-root", str(labs_root)],
    )
    assert st_rich.exit_code == 0, st_rich.output
    assert "Portfolio Branches" not in st_rich.output


def test_cli_portfolio_subcommands_coordinator_and_role_isolation(
    sandbox_tmp_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data = _write_synthetic_dataset(sandbox_tmp_dir / "data_rpc", seed=33)
    labs_root = sandbox_tmp_dir / ".weave"
    lab_id = "port-rpc-01"

    init_res = RUNNER.invoke(
        app,
        [
            "init",
            "--lab-id",
            lab_id,
            "--train",
            str(data["train"]),
            "--val",
            str(data["val"]),
            "--labs-root",
            str(labs_root),
            "--branches",
            "3",
            "--max-val-evals",
            "12",
            "--max-compute-budget",
            "60.0",
        ],
    )
    assert init_res.exit_code == 0, init_res.output
    paths = LabPaths.for_lab(lab_id, weave_home=labs_root)

    # 0. Freshly initialized 3-branch portfolio lab with 0 branches renders cleanly
    empty_st = RUNNER.invoke(
        app,
        ["status", "--lab-id", lab_id, "--labs-root", str(labs_root)],
    )
    assert empty_st.exit_code == 0, empty_st.output
    empty_clean = _strip_ansi(empty_st.output)
    assert "Portfolio Branches (round 0, 0/3 branches, max parallel 2)" in empty_clean
    assert "No branches created yet" in empty_clean

    daemon = LabDaemon(paths, sandbox=BwrapSandbox(), n_bootstrap_resamples=50)
    with daemon:
        assert daemon._broker_server is not None
        coord_token = f"coord-{secrets.token_urlsafe(16)}"
        branch_token = f"branch-{secrets.token_urlsafe(16)}"
        daemon._broker_server.register_token(coord_token, BrokerTokenContext(role="coordinator"))
        daemon._broker_server.register_token(
            branch_token, BrokerTokenContext(role="branch", branch_id="b1_dilated")
        )

        monkeypatch.setenv("WEAVE_BROKER_SOCK", str(daemon.broker_sock))
        monkeypatch.setenv("WEAVE_BROKER_TOKEN", coord_token)

        # 1. create-branch using --id + --json
        cb1 = RUNNER.invoke(
            app,
            [
                "portfolio",
                "create-branch",
                "--id",
                "b1_dilated",
                "--name",
                "Dilated CNN",
                "--family",
                "dilated_conv",
                "--hypothesis",
                "Zero-downsample 1bp dilated conv captures local motifs",
                "--budget-cap",
                "15.0",
                "--eval-cap",
                "3",
                "--directives",
                "Start with 6 residual blocks",
                "--json",
            ],
        )
        assert cb1.exit_code == 0, cb1.output
        cb1_data = json.loads(cb1.output)
        assert cb1_data["ok"] is True
        assert cb1_data["branch"]["branch_id"] == "b1_dilated"
        assert cb1_data["branch"]["display_name"] == "Dilated CNN"
        assert cb1_data["branch"]["architecture_family"] == "dilated_conv"
        assert cb1_data["allocation"]["round_id"] == 1
        assert cb1_data["allocation"]["budget_cap"] == pytest.approx(15.0)
        assert cb1_data["allocation"]["eval_cap"] == 3
        assert (paths.branch_worktree_dir("b1_dilated") / ".git").exists()

        # 2. create-branch using --branch-id alias, --round, and Rich output
        cb2 = RUNNER.invoke(
            app,
            [
                "portfolio",
                "create-branch",
                "--branch-id",
                "b2_unet",
                "--name",
                "Borzoi U-Net",
                "--family",
                "residual_unet",
                "--hypothesis",
                "Multi-scale U-Net with skip connections",
                "--budget-cap",
                "15.0",
                "--eval-cap",
                "3",
                "--round",
                "1",
            ],
        )
        assert cb2.exit_code == 0, cb2.output
        assert "b2_unet" in cb2.output
        assert "Borzoi U-Net" in cb2.output

        # 3. create-branch forking from parent branch and explicit --parent-commit
        parent_head = cb1_data["branch"]["head_commit"]
        cb3 = RUNNER.invoke(
            app,
            [
                "portfolio",
                "create-branch",
                "--id",
                "b3_hybrid",
                "--name",
                "Hybrid Fork",
                "--family",
                "hybrid_ssm",
                "--parent-branch",
                "b1_dilated",
                "--parent-commit",
                parent_head,
                "--budget-cap",
                "10.0",
                "--eval-cap",
                "2",
                "--json",
            ],
        )
        assert cb3.exit_code == 0, cb3.output
        cb3_data = json.loads(cb3.output)
        assert cb3_data["branch"]["parent_branch_id"] == "b1_dilated"
        assert cb3_data["branch"]["parent_commit"] == parent_head

        # Invalid numeric bounds on create-branch / allocate-round fail cleanly
        bad_nan = RUNNER.invoke(
            app,
            [
                "portfolio",
                "create-branch",
                "--id",
                "b_nan",
                "--name",
                "Bad NaN",
                "--family",
                "mlp",
                "--budget-cap",
                "nan",
                "--eval-cap",
                "1",
            ],
        )
        assert bad_nan.exit_code != 0
        bad_neg = RUNNER.invoke(
            app,
            [
                "portfolio",
                "create-branch",
                "--id",
                "b_neg",
                "--name",
                "Bad Neg",
                "--family",
                "mlp",
                "--budget-cap",
                "-1.0",
                "--eval-cap",
                "1",
            ],
        )
        assert bad_neg.exit_code != 0
        bad_alloc_inf = RUNNER.invoke(
            app,
            [
                "portfolio",
                "allocate-round",
                "--round",
                "2",
                "--branch",
                "b1_dilated",
                "--budget-cap",
                "inf",
                "--eval-cap",
                "1",
            ],
        )
        assert bad_alloc_inf.exit_code != 0

        # 4. allocate-round with --branch and --branch-id alias
        alloc1 = RUNNER.invoke(
            app,
            [
                "portfolio",
                "allocate-round",
                "--round",
                "2",
                "--branch",
                "b1_dilated",
                "--budget-cap",
                "20.0",
                "--eval-cap",
                "4",
                "--directives",
                "Add cosine warmup",
                "--json",
            ],
        )
        assert alloc1.exit_code == 0, alloc1.output
        alloc1_data = json.loads(alloc1.output)
        assert alloc1_data["allocation"]["round_id"] == 2
        assert alloc1_data["allocation"]["branch_id"] == "b1_dilated"
        assert alloc1_data["allocation"]["budget_cap"] == pytest.approx(20.0)
        assert alloc1_data["allocation"]["eval_cap"] == 4
        assert alloc1_data["allocation"]["directives"] == "Add cosine warmup"

        alloc2 = RUNNER.invoke(
            app,
            [
                "portfolio",
                "allocate-round",
                "--round",
                "2",
                "--branch-id",
                "b2_unet",
                "--budget-cap",
                "12.0",
                "--eval-cap",
                "2",
            ],
        )
        assert alloc2.exit_code == 0, alloc2.output
        assert "b2_unet" in alloc2.output

        # 5. write-shared-findings with --text
        wf_text = RUNNER.invoke(
            app,
            [
                "portfolio",
                "write-shared-findings",
                "--text",
                "# Shared Findings\nGC normalization improves convergence.\n",
                "--json",
            ],
        )
        assert wf_text.exit_code == 0, wf_text.output
        wf_text_data = json.loads(wf_text.output)
        assert wf_text_data["ok"] is True
        findings_path = paths.shared_findings_path()
        assert findings_path.is_file()
        assert "GC normalization improves convergence." in findings_path.read_text(encoding="utf-8")

        # 6. write-shared-findings with --file
        src_findings = sandbox_tmp_dir / "round1_findings.md"
        src_findings.write_text("# Round 1 Brief\nWeight decay 1e-4 helps.\n", encoding="utf-8")
        wf_file = RUNNER.invoke(
            app,
            [
                "portfolio",
                "write-shared-findings",
                "--file",
                str(src_findings),
            ],
        )
        assert wf_file.exit_code == 0, wf_file.output
        assert "Weight decay 1e-4 helps." in findings_path.read_text(encoding="utf-8")

        # Invalid write-shared-findings invocations fail cleanly
        wf_none = RUNNER.invoke(app, ["portfolio", "write-shared-findings"])
        assert wf_none.exit_code != 0
        wf_both = RUNNER.invoke(
            app,
            [
                "portfolio",
                "write-shared-findings",
                "--file",
                str(src_findings),
                "--text",
                "conflict",
            ],
        )
        assert wf_both.exit_code != 0
        sym_findings = sandbox_tmp_dir / "sym_findings.md"
        os.symlink(src_findings, sym_findings)
        wf_sym = RUNNER.invoke(
            app,
            ["portfolio", "write-shared-findings", "--file", str(sym_findings)],
        )
        assert wf_sym.exit_code != 0

        # 7. prune-branch using --branch --rationale and --branch-id -r
        pr1 = RUNNER.invoke(
            app,
            [
                "portfolio",
                "prune-branch",
                "--branch",
                "b3_hybrid",
                "--rationale",
                "Insufficient gain over parent",
                "--json",
            ],
        )
        assert pr1.exit_code == 0, pr1.output
        pr1_data = json.loads(pr1.output)
        assert pr1_data["branch"]["state"] == "pruned"
        assert pr1_data["branch"]["prune_rationale"] == "Insufficient gain over parent"

        pr2 = RUNNER.invoke(
            app,
            [
                "portfolio",
                "prune-branch",
                "--branch-id",
                "b2_unet",
                "-r",
                "Overfit validation split",
            ],
        )
        assert pr2.exit_code == 0, pr2.output
        assert "b2_unet" in pr2.output

        # 8. portfolio status (--json + Rich)
        ps_json = RUNNER.invoke(app, ["portfolio", "status", "--json"])
        assert ps_json.exit_code == 0, ps_json.output
        ps_payload = json.loads(ps_json.output)
        assert ps_payload["enabled"] is True
        assert ps_payload["current_round"] == 2
        assert ps_payload["shared_findings_path"] == str(findings_path)
        by_id = {b["branch_id"]: b for b in ps_payload["branches"]}
        assert set(by_id) == {"b1_dilated", "b2_unet", "b3_hybrid"}
        assert by_id["b1_dilated"]["state"] == "pending"
        assert by_id["b2_unet"]["state"] == "pruned"
        assert by_id["b3_hybrid"]["state"] == "pruned"

        ps_rich = RUNNER.invoke(app, ["portfolio", "status"])
        assert ps_rich.exit_code == 0, ps_rich.output
        clean_rich = _strip_ansi(ps_rich.output)
        assert "Portfolio Branches" in clean_rich
        assert "b1_dilated" in clean_rich
        assert "Dilated CNN" in clean_rich
        assert "dilated_conv" in clean_rich
        assert "pruned" in clean_rich

        # Explicit --broker-sock and --broker-token flags work without env vars
        monkeypatch.delenv("WEAVE_BROKER_SOCK")
        monkeypatch.delenv("WEAVE_BROKER_TOKEN")
        ps_explicit = RUNNER.invoke(
            app,
            [
                "portfolio",
                "status",
                "--broker-sock",
                str(daemon.broker_sock),
                "--broker-token",
                coord_token,
                "--json",
            ],
        )
        assert ps_explicit.exit_code == 0, ps_explicit.output
        assert json.loads(ps_explicit.output)["current_round"] == 2
        monkeypatch.setenv("WEAVE_BROKER_SOCK", str(daemon.broker_sock))

        # 9. Role isolation: Branch token AND Single token MUST fail on every portfolio subcommand
        forbidden_commands = [
            [
                "portfolio",
                "create-branch",
                "--id",
                "b_rogue",
                "--name",
                "Rogue",
                "--family",
                "mlp",
                "--budget-cap",
                "1.0",
                "--eval-cap",
                "1",
            ],
            [
                "portfolio",
                "allocate-round",
                "--round",
                "3",
                "--branch",
                "b1_dilated",
                "--budget-cap",
                "1.0",
                "--eval-cap",
                "1",
            ],
            [
                "portfolio",
                "prune-branch",
                "--branch",
                "b1_dilated",
                "--rationale",
                "unauthorized",
            ],
            [
                "portfolio",
                "write-shared-findings",
                "--text",
                "tampered findings",
            ],
            ["portfolio", "status"],
        ]
        for bad_role, bad_tok in (
            ("branch", branch_token),
            ("single", daemon.broker_token),
        ):
            monkeypatch.setenv("WEAVE_BROKER_TOKEN", bad_tok)
            for cmd_args in forbidden_commands:
                denied = RUNNER.invoke(app, cmd_args)
                assert denied.exit_code != 0, (
                    f"Expected {bad_role} token to be rejected for {cmd_args}, "
                    f"got exit 0: {denied.output}"
                )
                assert "unauthorized" in denied.output.lower() or "coordinator" in (
                    denied.output.lower()
                )


def test_cli_host_and_broker_status_and_campaign_summary_portfolio_rendering(
    sandbox_tmp_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data = _write_synthetic_dataset(sandbox_tmp_dir / "data_status", seed=44)
    labs_root = sandbox_tmp_dir / ".weave"
    lab_id = "port-status-01"

    init_res = RUNNER.invoke(
        app,
        [
            "init",
            "--lab-id",
            lab_id,
            "--train",
            str(data["train"]),
            "--val",
            str(data["val"]),
            "--labs-root",
            str(labs_root),
            "--branches",
            "2",
            "--max-parallel-branches",
            "2",
            "--max-val-evals",
            "10",
            "--max-compute-budget",
            "40.0",
        ],
    )
    assert init_res.exit_code == 0, init_res.output
    paths = LabPaths.for_lab(lab_id, weave_home=labs_root)

    # 0. Freshly initialized portfolio lab with 0 branches renders empty Portfolio table cleanly
    empty_st = RUNNER.invoke(
        app,
        ["status", "--lab-id", lab_id, "--labs-root", str(labs_root)],
    )
    assert empty_st.exit_code == 0, empty_st.output
    empty_clean = _strip_ansi(empty_st.output)
    assert "Portfolio Branches (round 0, 0/2 branches, max parallel 2)" in empty_clean
    assert "No branches created yet" in empty_clean

    # Seed branches, round allocations, evals, shared findings, and one active GPU lease
    paths.shared_findings_path().write_text("Shared insight\n", encoding="utf-8")
    db = LabDB(paths.db_path)
    try:
        policy = CampaignPolicy.model_validate_json(paths.policy_path.read_text(encoding="utf-8"))
        ledger = LedgerStore(paths, db, policy.feedback_mode)
        ev1 = EvalReceipt(
            eval_id=1,
            lab_id=lab_id,
            branch_id="b1_dilated",
            round_id=1,
            phase="research",
            primary_metric=policy.primary_metric,
            higher_is_better=policy.higher_is_better,
            primary_score=0.91234,
            compute_cost=0.0,
            backend="colab",
            gpu_shape="A100+HM",
            lease_id="lease-b1",
        )
        ev2 = EvalReceipt(
            eval_id=2,
            lab_id=lab_id,
            branch_id="b2_unet",
            round_id=1,
            phase="research",
            primary_metric=policy.primary_metric,
            higher_is_better=policy.higher_is_better,
            primary_score=0.725,
            compute_cost=1.25,
            backend="local",
        )
        ledger.append_eval(ev1)
        ledger.append_eval(ev2)

        now = datetime.now(UTC)
        db.upsert_branch(
            BranchRecord(
                branch_id="b1_dilated",
                lab_id=lab_id,
                display_name="Dilated CNN",
                architecture_family="dilated_conv",
                hypothesis="1bp dilated conv",
                color_slot=0,
                state=BranchState.ACTIVE,
                best_eval_id=1,
                created_round=1,
                cumulative_cost=6.5,
                evals_used=1,
                round_budget_cap=15.0,
                round_eval_cap=3,
                created_at=now,
                updated_at=now,
            )
        )
        db.upsert_branch(
            BranchRecord(
                branch_id="b2_unet",
                lab_id=lab_id,
                display_name="Borzoi U-Net",
                architecture_family="residual_unet",
                hypothesis="U-Net",
                color_slot=1,
                state=BranchState.PRUNED,
                best_eval_id=2,
                created_round=1,
                pruned_round=1,
                prune_rationale="Lower score",
                cumulative_cost=1.25,
                evals_used=1,
                round_budget_cap=15.0,
                round_eval_cap=3,
                created_at=now,
                updated_at=now,
            )
        )
        db.upsert_round_allocation(
            RoundAllocation(
                round_id=2,
                branch_id="b1_dilated",
                budget_cap=20.0,
                eval_cap=4,
                status="running",
            )
        )
        db.upsert_round_allocation(
            RoundAllocation(
                round_id=1,
                branch_id="b2_unet",
                budget_cap=15.0,
                eval_cap=3,
                status="pruned",
            )
        )
    finally:
        db.close()

    gdb = GlobalLeaseDB(paths.global_leases_db)
    try:
        gdb.insert_lease(
            LeaseRecord(
                lease_id="lease-b1",
                lab_id=lab_id,
                branch_id="b1_dilated",
                idempotency_key=f"{lab_id}:b1_dilated:colab:A100+HM:1",
                backend="colab",
                gpu_shape="A100+HM",
                state=LeaseState.ACTIVE,
                estimated_cost=6.5,
                max_budget=20.0,
                burn_rate_per_hr=0.0,
            )
        )
    finally:
        gdb.close()

    # 1. Host `weave status --json` includes full portfolio metadata + active_gpu
    host_json = RUNNER.invoke(
        app,
        ["status", "--lab-id", lab_id, "--labs-root", str(labs_root), "--json"],
    )
    assert host_json.exit_code == 0, host_json.output
    payload = json.loads(host_json.output)
    assert payload["portfolio"]["enabled"] is True
    assert payload["portfolio"]["current_round"] == 2
    assert payload["portfolio"]["target_branches"] == 2
    assert payload["portfolio"]["max_parallel_branches"] == 2
    assert payload["portfolio"]["shared_findings_path"] == str(paths.shared_findings_path())
    bmap = {b["branch_id"]: b for b in payload["portfolio"]["branches"]}
    assert bmap["b1_dilated"]["best_eval_id"] == 1
    assert bmap["b1_dilated"]["best_score"] == pytest.approx(0.91234)
    assert bmap["b1_dilated"]["active_gpu"] == "colab/A100+HM"
    assert bmap["b2_unet"]["state"] == "pruned"
    assert bmap["b2_unet"]["active_gpu"] is None

    # 2. Host `weave status` (Rich) renders Portfolio Branches table with all expected columns
    host_rich = RUNNER.invoke(
        app,
        ["status", "--lab-id", lab_id, "--labs-root", str(labs_root)],
    )
    assert host_rich.exit_code == 0, host_rich.output
    clean_out = _strip_ansi(host_rich.output)
    for expected in (
        "Portfolio Branches",
        "Branch ID",
        "Name",
        "Family",
        "State",
        "Round",
        "Best Eval",
        "Evals Used",
        "Compute Cost",
        "Active GPU",
        "b1_dilated",
        "Dilated CNN",
        "dilated_conv",
        "0.91234",
        "colab/A100+HM",
        "b2_unet",
        "Borzoi U-Net",
        "pruned",
    ):
        assert expected in clean_out, f"Missing {expected!r} in:\n{clean_out}"

    # 3. Direct `render_portfolio_table` + `render_campaign_summary` (portfolio vs single-branch)
    summary = CampaignSummary(
        lab_id=lab_id,
        adapter_name="freehand_api",
        session_mode="episodic",
        stop_reason="agent_stop",
        episodes_run=3,
        total_turns=12,
        val_evals_used=2,
        compute_cost=7.75,
        api_cost_usd=0.42,
        best_eval_id=1,
        best_score=0.91234,
        primary_metric="fragment_all.pearson_r",
        higher_is_better=True,
        head_commit="abcdef123456",
        elapsed_s=12.5,
    )
    buf_single = io.StringIO()
    render_campaign_summary(Console(file=buf_single, force_terminal=False, width=140), summary)
    assert "Portfolio Branches" not in buf_single.getvalue()

    buf_port = io.StringIO()
    host_payload = build_lab_status_payload(paths)
    render_campaign_summary(
        Console(file=buf_port, force_terminal=False, width=140),
        summary,
        portfolio=host_payload["portfolio"],
    )
    port_text = buf_port.getvalue()
    assert "Research Campaign Summary" in port_text
    assert "Portfolio Branches" in port_text
    assert "b1_dilated" in port_text
    assert "colab/A100+HM" in port_text

    # Direct `render_portfolio_table` works with minimal 2-arg call
    buf_tbl = io.StringIO()
    render_portfolio_table(
        Console(file=buf_tbl, force_terminal=False, width=140),
        host_payload["portfolio"],
    )
    assert "b2_unet" in buf_tbl.getvalue()

    # 4. Broker `weave status` with Coordinator token resolves Active GPU from active_leases,
    #    and Branch token stays isolated to its own branch without leaking siblings.
    daemon = LabDaemon(paths, sandbox=BwrapSandbox(), n_bootstrap_resamples=50)
    with daemon:
        assert daemon._broker_server is not None
        coord_tok = f"coord-st-{secrets.token_urlsafe(12)}"
        branch_tok = f"br-st-{secrets.token_urlsafe(12)}"
        daemon._broker_server.register_token(coord_tok, BrokerTokenContext(role="coordinator"))
        daemon._broker_server.register_token(
            branch_tok, BrokerTokenContext(role="branch", branch_id="b1_dilated")
        )
        monkeypatch.setenv("WEAVE_BROKER_SOCK", str(daemon.broker_sock))

        monkeypatch.setenv("WEAVE_BROKER_TOKEN", coord_tok)
        coord_st = RUNNER.invoke(app, ["status"])
        assert coord_st.exit_code == 0, coord_st.output
        coord_clean = _strip_ansi(coord_st.output)
        assert "Portfolio Branches" in coord_clean
        assert "colab/A100+HM" in coord_clean

        monkeypatch.setenv("WEAVE_BROKER_TOKEN", branch_tok)
        branch_st = RUNNER.invoke(app, ["status"])
        assert branch_st.exit_code == 0, branch_st.output
        branch_clean = _strip_ansi(branch_st.output)
        assert "Portfolio Branches" not in branch_clean
        assert "b2_unet" not in branch_clean
        assert "b1_dilated" in branch_clean


def test_cli_run_resume_and_portfolio_help_and_option_forwarding(
    sandbox_tmp_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. Help text exposes new flags cleanly
    for cmd_args, expected_flags in (
        (
            ["run", "--help"],
            ("--max-parallel-branches", "--coordinator-model"),
        ),
        (
            ["resume", "--help"],
            ("--max-parallel-branches", "--coordinator-model"),
        ),
        (
            ["init", "--help"],
            ("--branches", "--max-parallel-branches", "--branch-spec", "--skip-shared-eda"),
        ),
        (
            ["portfolio", "--help"],
            (
                "create-branch",
                "allocate-round",
                "prune-branch",
                "write-shared-findings",
                "status",
            ),
        ),
    ):
        res = RUNNER.invoke(app, cmd_args)
        assert res.exit_code == 0, res.output
        clean = _strip_ansi(res.output)
        for flag in expected_flags:
            assert flag in clean, f"Missing {flag!r} in `weave {' '.join(cmd_args)}`:\n{clean}"

    # 2. Verify `weave run` and `weave resume` forward both flags to `CampaignEngine.run_research`
    data = _write_synthetic_dataset(sandbox_tmp_dir / "data_fwd", seed=55)
    labs_root = sandbox_tmp_dir / ".weave"
    lab_id = "port-fwd-01"
    init_res = RUNNER.invoke(
        app,
        [
            "init",
            "--lab-id",
            lab_id,
            "--train",
            str(data["train"]),
            "--val",
            str(data["val"]),
            "--labs-root",
            str(labs_root),
            "--branches",
            "3",
        ],
    )
    assert init_res.exit_code == 0, init_res.output

    recorded_calls: list[dict[str, Any]] = []

    def _fake_run_research(
        self: CampaignEngine,
        adapter_name: str,
        **kwargs: Any,
    ) -> CampaignSummary:
        recorded_calls.append({"adapter_name": adapter_name, **kwargs})
        return CampaignSummary(
            lab_id=lab_id,
            adapter_name=adapter_name,
            session_mode="episodic",
            stop_reason="agent_stop",
            primary_metric="fragment_all.pearson_r",
        )

    monkeypatch.setattr(CampaignEngine, "run_research", _fake_run_research)

    run_res = RUNNER.invoke(
        app,
        [
            "run",
            "--lab-id",
            lab_id,
            "--labs-root",
            str(labs_root),
            "--max-parallel-branches",
            "3",
            "--coordinator-model",
            "gpt-5-mini",
            "--json",
        ],
    )
    assert run_res.exit_code == 0, run_res.output
    assert len(recorded_calls) == 1
    assert recorded_calls[0]["max_parallel_branches"] == 3
    assert recorded_calls[0]["coordinator_model"] == "gpt-5-mini"

    resume_res = RUNNER.invoke(
        app,
        [
            "resume",
            "--lab-id",
            lab_id,
            "--labs-root",
            str(labs_root),
            "--max-parallel-branches",
            "1",
            "--coordinator-model",
            "claude-sonnet-4-5",
            "--json",
        ],
    )
    assert resume_res.exit_code == 0, resume_res.output
    assert len(recorded_calls) == 2
    assert recorded_calls[1]["max_parallel_branches"] == 1
    assert recorded_calls[1]["coordinator_model"] == "claude-sonnet-4-5"

    # 3. Non-JSON `weave run` on a portfolio lab renders the portfolio branch table
    run_rich = RUNNER.invoke(
        app,
        [
            "run",
            "--lab-id",
            lab_id,
            "--labs-root",
            str(labs_root),
            "--coordinator-model",
            "   ",
        ],
    )
    assert run_rich.exit_code == 0, run_rich.output
    assert recorded_calls[2]["coordinator_model"] is None
    clean_run_rich = _strip_ansi(run_rich.output)
    assert "Research Campaign Summary" in clean_run_rich
    assert "Portfolio Branches" in clean_run_rich

    # 4. `weave report --format md` includes Portfolio Branches section for portfolio labs
    rep_md = RUNNER.invoke(
        app,
        ["report", "--lab-id", lab_id, "--labs-root", str(labs_root), "--format", "md"],
    )
    assert rep_md.exit_code == 0, rep_md.output
    assert "## Portfolio Branches" in rep_md.output


def test_build_lab_status_payload_read_only_legacy_premigration_db(
    sandbox_tmp_dir: Path,
) -> None:
    """MEDIUM #4: `build_lab_status_payload` reads 0o444 legacy DB in 0o555 dir without writes."""
    import hashlib
    import sqlite3
    from datetime import timedelta

    from weave.cli.reporting import build_campaign_report_data
    from weave.lab.ledger import GENESIS_HASH, compute_entry_hash
    from weave.paths import atomic_write_text
    from weave.types import DecisionAction, DecisionRecord, IsolationTier, LedgerEntry

    weave_home = sandbox_tmp_dir / ".weave_cli_ro"
    lab_id = "cli-legacy-ro"
    paths = LabPaths.for_lab(lab_id, weave_home=weave_home)
    paths.lab_home.mkdir(parents=True, exist_ok=True)
    now = datetime.now(UTC)

    policy = CampaignPolicy(
        lab_id=lab_id,
        task_name="seq2function",
        primary_metric="fragment_all.pearson_r",
        higher_is_better=True,
        allowed_backends=["local", "colab"],
        allowed_gpus=["T4"],
        max_compute_budget=30.0,
        reserve_budget=2.0,
        max_val_evals=8,
        created_at=now - timedelta(minutes=25),
    )
    atomic_write_text(paths.policy_path, policy.canonical_json() + "\n", mode=0o600)
    atomic_write_text(paths.policy_sha256_path, policy.canonical_sha256() + "\n", mode=0o600)

    ev1 = EvalReceipt(
        eval_id=1,
        lab_id=lab_id,
        phase="research",
        primary_metric=policy.primary_metric,
        higher_is_better=True,
        primary_score=0.81,
        sbs_score=0.91,
        infer_s=0.9,
        ckpt_mb=10.0,
        compute_cost=1.25,
        backend="local",
        git_commit="bbb222",
        code_tree_sha256="c" * 64,
        checkpoint_sha256="d" * 64,
        created_at=now - timedelta(minutes=8),
    )
    dec1 = DecisionRecord(
        decision_id=1,
        lab_id=lab_id,
        action=DecisionAction.KEEP,
        rationale="Promoted legacy model",
        eval_id=1,
        promoted=True,
        best_eval_id=1,
        git_commit="bbb222",
        created_at=now - timedelta(minutes=7),
    )
    lease1 = LeaseRecord(
        lease_id="lease-cli-ro-1",
        lab_id=lab_id,
        idempotency_key=f"{lab_id}:colab:T4:1",
        backend="colab",
        gpu_shape="T4",
        state=LeaseState.TERMINATED,
        worker_ref="colab:vm-cli-ro",
        hard_ttl_s=3600,
        idle_reap_s=300,
        max_budget=12.0,
        estimated_cost=2.75,
        burn_rate_per_hr=1.5,
        created_at=now - timedelta(minutes=15),
        last_activity_at=now - timedelta(minutes=10),
        terminated_at=now - timedelta(minutes=10),
    )

    conn = sqlite3.connect(str(paths.db_path))
    try:
        conn.execute("PRAGMA journal_mode = WAL;")
        conn.executescript(
            """
            CREATE TABLE campaign_meta (
                key TEXT PRIMARY KEY,
                value_json TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE TABLE evals (
                eval_id INTEGER PRIMARY KEY,
                lab_id TEXT NOT NULL,
                phase TEXT NOT NULL,
                primary_metric TEXT NOT NULL,
                higher_is_better INTEGER NOT NULL,
                primary_score REAL,
                feedback_mode TEXT NOT NULL,
                redacted INTEGER NOT NULL,
                sbs_score REAL,
                infer_s REAL NOT NULL,
                ckpt_mb REAL NOT NULL,
                compute_cost REAL NOT NULL,
                backend TEXT NOT NULL,
                gpu_shape TEXT,
                isolation_tier TEXT NOT NULL,
                eval_isolation_mode TEXT NOT NULL,
                git_commit TEXT,
                code_tree_sha256 TEXT,
                checkpoint_sha256 TEXT,
                created_at TEXT NOT NULL,
                receipt_json TEXT NOT NULL,
                sanitized_receipt_json TEXT
            );
            CREATE TABLE decisions (
                decision_id INTEGER PRIMARY KEY AUTOINCREMENT,
                lab_id TEXT NOT NULL,
                action TEXT NOT NULL,
                rationale TEXT NOT NULL,
                eval_id INTEGER REFERENCES evals(eval_id),
                promoted INTEGER NOT NULL,
                best_eval_id INTEGER REFERENCES evals(eval_id),
                git_commit TEXT,
                rollback_commit TEXT,
                isolation_tier TEXT NOT NULL,
                created_at TEXT NOT NULL,
                record_json TEXT NOT NULL
            );
            CREATE TABLE egress_audit (
                audit_id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                domain TEXT NOT NULL,
                port INTEGER,
                method TEXT NOT NULL,
                allowed INTEGER NOT NULL,
                reason TEXT NOT NULL,
                profile TEXT NOT NULL,
                resolved_ip TEXT,
                bytes_sent INTEGER NOT NULL DEFAULT 0,
                bytes_recv INTEGER NOT NULL DEFAULT 0
            );
            CREATE TABLE checkpoint_mirrors (
                mirror_id TEXT PRIMARY KEY,
                lab_id TEXT NOT NULL,
                job_id TEXT NOT NULL,
                lease_id TEXT,
                remote_path TEXT NOT NULL,
                local_path TEXT NOT NULL,
                snapshot_path TEXT NOT NULL,
                manifest_sha256 TEXT NOT NULL,
                total_bytes INTEGER NOT NULL,
                file_count INTEGER NOT NULL,
                verified INTEGER NOT NULL,
                synced_at TEXT NOT NULL
            );
            """
        )
        conn.execute(
            "INSERT INTO campaign_meta (key, value_json, updated_at) VALUES (?, ?, ?)",
            ("anchors", json.dumps({"trivial": {"primary_score": 0.0}}), now.isoformat()),
        )
        conn.execute(
            """
            INSERT INTO evals (
                eval_id, lab_id, phase, primary_metric, higher_is_better, primary_score,
                feedback_mode, redacted, sbs_score, infer_s, ckpt_mb, compute_cost,
                backend, gpu_shape, isolation_tier, eval_isolation_mode, git_commit,
                code_tree_sha256, checkpoint_sha256, created_at, receipt_json,
                sanitized_receipt_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                ev1.eval_id,
                ev1.lab_id,
                ev1.phase,
                ev1.primary_metric,
                1,
                ev1.primary_score,
                ev1.feedback_mode.value,
                0,
                ev1.sbs_score,
                ev1.infer_s,
                ev1.ckpt_mb,
                ev1.compute_cost,
                ev1.backend,
                ev1.gpu_shape,
                ev1.isolation_tier.value,
                ev1.eval_isolation_mode.value,
                ev1.git_commit,
                ev1.code_tree_sha256,
                ev1.checkpoint_sha256,
                ev1.created_at.isoformat(),
                ev1.model_dump_json(),
                None,
            ),
        )
        conn.execute(
            """
            INSERT INTO decisions (
                decision_id, lab_id, action, rationale, eval_id, promoted, best_eval_id,
                git_commit, rollback_commit, isolation_tier, created_at, record_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                dec1.decision_id,
                dec1.lab_id,
                dec1.action.value,
                dec1.rationale,
                dec1.eval_id,
                1,
                dec1.best_eval_id,
                dec1.git_commit,
                None,
                dec1.isolation_tier.value,
                dec1.created_at.isoformat(),
                dec1.model_dump_json(),
            ),
        )
        conn.execute(
            """
            INSERT INTO egress_audit (
                timestamp, domain, port, method, allowed, reason, profile
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (now.isoformat(), "arxiv.org", 443, "CONNECT", 1, "allowlist", "packages"),
        )
        conn.commit()
    finally:
        conn.close()

    gconn = sqlite3.connect(str(paths.global_leases_db))
    try:
        gconn.execute("PRAGMA journal_mode = WAL;")
        gconn.execute(
            """
            CREATE TABLE leases (
                lease_id TEXT PRIMARY KEY,
                lab_id TEXT NOT NULL,
                idempotency_key TEXT NOT NULL UNIQUE,
                backend TEXT NOT NULL,
                gpu_shape TEXT,
                state TEXT NOT NULL,
                worker_ref TEXT,
                hard_ttl_s INTEGER NOT NULL,
                idle_reap_s INTEGER NOT NULL,
                max_budget REAL NOT NULL,
                estimated_cost REAL NOT NULL,
                burn_rate_per_hr REAL NOT NULL,
                dataset_sha256 TEXT,
                created_at TEXT NOT NULL,
                last_activity_at TEXT NOT NULL,
                terminated_at TEXT,
                metadata_json TEXT NOT NULL,
                record_json TEXT NOT NULL
            )
            """
        )
        gconn.execute(
            """
            INSERT INTO leases (
                lease_id, lab_id, idempotency_key, backend, gpu_shape, state, worker_ref,
                hard_ttl_s, idle_reap_s, max_budget, estimated_cost, burn_rate_per_hr,
                dataset_sha256, created_at, last_activity_at, terminated_at,
                metadata_json, record_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                lease1.lease_id,
                lease1.lab_id,
                lease1.idempotency_key,
                lease1.backend,
                lease1.gpu_shape,
                lease1.state.value,
                lease1.worker_ref,
                lease1.hard_ttl_s,
                lease1.idle_reap_s,
                lease1.max_budget,
                lease1.estimated_cost,
                lease1.burn_rate_per_hr,
                lease1.dataset_sha256,
                lease1.created_at.isoformat(),
                lease1.last_activity_at.isoformat(),
                lease1.terminated_at.isoformat() if lease1.terminated_at else None,
                "{}",
                lease1.model_dump_json(),
            ),
        )
        gconn.commit()
    finally:
        gconn.close()

    ev_payload = ev1.model_dump(mode="json")
    h1 = compute_entry_hash(GENESIS_HASH, ev_payload)
    e1 = LedgerEntry(
        seq=1,
        kind="eval",
        lab_id=lab_id,
        timestamp=ev1.created_at,
        isolation_tier=IsolationTier.TIER_A_STRICT,
        payload=ev_payload,
        prev_hash=GENESIS_HASH,
        entry_hash=h1,
    )
    dec_payload = dec1.model_dump(mode="json")
    h2 = compute_entry_hash(h1, dec_payload)
    e2 = LedgerEntry(
        seq=2,
        kind="decision",
        lab_id=lab_id,
        timestamp=dec1.created_at,
        isolation_tier=IsolationTier.TIER_A_STRICT,
        payload=dec_payload,
        prev_hash=h1,
        entry_hash=h2,
    )
    atomic_write_text(
        paths.ledger_path,
        e1.model_dump_json() + "\n" + e2.model_dump_json() + "\n",
        mode=0o444,
    )

    lab_db_sha = hashlib.sha256(paths.db_path.read_bytes()).hexdigest()
    leases_db_sha = hashlib.sha256(paths.global_leases_db.read_bytes()).hexdigest()
    lab_files_before = sorted(p.name for p in paths.lab_home.iterdir())

    os.chmod(paths.db_path, 0o444)
    os.chmod(paths.global_leases_db, 0o444)
    os.chmod(paths.lab_home, 0o555)
    os.chmod(weave_home, 0o555)
    try:
        status = build_lab_status_payload(paths)
        assert status["lab_id"] == lab_id
        assert status["val_evals_used"] == 1
        assert status["best_eval_id"] == 1
        assert status["best_score"] == pytest.approx(0.81)
        assert status["compute_cost"] == pytest.approx(4.0)
        assert status["integrity"]["policy_ok"] is True
        assert status["integrity"]["ledger_ok"] is True
        assert "portfolio" not in status

        report = build_campaign_report_data(paths)
        assert len(report["evals"]) == 1
        assert len(report["leases"]) == 1
        assert report["egress_summary"]["total_requests"] == 1

        assert hashlib.sha256(paths.db_path.read_bytes()).hexdigest() == lab_db_sha
        assert hashlib.sha256(paths.global_leases_db.read_bytes()).hexdigest() == leases_db_sha
        assert sorted(p.name for p in paths.lab_home.iterdir()) == lab_files_before
    finally:
        os.chmod(weave_home, 0o755)
        os.chmod(paths.lab_home, 0o755)
        os.chmod(paths.db_path, 0o644)
        os.chmod(paths.global_leases_db, 0o644)
        os.chmod(paths.ledger_path, 0o644)


def test_cli_init_fails_fast_on_uds_path_exceeding_107_bytes(sandbox_tmp_dir: Path) -> None:
    """`weave init` fails fast before creating lab_home if any UDS socket path exceeds 107 bytes."""
    data = _write_synthetic_dataset(sandbox_tmp_dir / "data_uds_limit", seed=61)
    lab_id = "u"
    # Construct a labs_root whose control.sock path is EXACTLY 108 UTF-8 bytes (limit is 107).
    suffix_bytes = len(f"/labs/{lab_id}/run/control.sock".encode())
    base_bytes = len(str(sandbox_tmp_dir.resolve()).encode())
    pad_len = 108 - base_bytes - 1 - suffix_bytes
    assert pad_len > 0, f"Unexpectedly long sandbox_tmp_dir: {sandbox_tmp_dir}"

    too_long_root = sandbox_tmp_dir / ("a" * pad_len)
    too_long_paths = LabPaths.for_lab(lab_id, weave_home=too_long_root)
    sock_bytes = len(str(too_long_paths.run_dir / "control.sock").encode())
    assert sock_bytes == 108

    res_fail = RUNNER.invoke(
        app,
        [
            "init",
            "--lab-id",
            lab_id,
            "--train",
            str(data["train"]),
            "--val",
            str(data["val"]),
            "--labs-root",
            str(too_long_root),
        ],
    )
    assert res_fail.exit_code != 0, res_fail.output
    clean_err = _strip_ansi(res_fail.output)
    assert "108" in clean_err
    assert "107" in clean_err
    assert "--labs-root" in clean_err or "--lab-id" in clean_err
    assert not too_long_paths.lab_home.exists()
    assert not too_long_root.exists()

    # Exact 107-byte boundary succeeds cleanly.
    exact_ok_root = sandbox_tmp_dir / ("b" * (pad_len - 1))
    exact_ok_paths = LabPaths.for_lab(lab_id, weave_home=exact_ok_root)
    assert len(str(exact_ok_paths.run_dir / "control.sock").encode()) == 107

    res_ok = RUNNER.invoke(
        app,
        [
            "init",
            "--lab-id",
            lab_id,
            "--train",
            str(data["train"]),
            "--val",
            str(data["val"]),
            "--labs-root",
            str(exact_ok_root),
        ],
    )
    assert res_ok.exit_code == 0, res_ok.output
    assert exact_ok_paths.policy_path.is_file()


def test_cli_init_fails_fast_on_forbidden_host_tmp_roots(sandbox_tmp_dir: Path) -> None:
    """`weave init` rejects `/tmp` and `/var/tmp` lab_home/worktree roots before mutating disk."""
    import shutil

    data = _write_synthetic_dataset(sandbox_tmp_dir / "data_tmp_guard", seed=62)
    suffix = secrets.token_hex(6)

    for tmp_base in (Path("/tmp"), Path("/var/tmp")):
        forbidden_root = tmp_base / f"weave-forbidden-test-{suffix}"
        lab_paths = LabPaths.for_lab("tmp-guard", weave_home=forbidden_root)
        assert not forbidden_root.exists()
        try:
            res = RUNNER.invoke(
                app,
                [
                    "init",
                    "--lab-id",
                    "tmp-guard",
                    "--train",
                    str(data["train"]),
                    "--val",
                    str(data["val"]),
                    "--labs-root",
                    str(forbidden_root),
                ],
            )
            assert res.exit_code != 0, res.output
            clean_err = _strip_ansi(res.output)
            assert "/tmp" in clean_err
            assert "~/.weave" in clean_err or "~/.cache" in clean_err
            assert not lab_paths.lab_home.exists()
            assert not forbidden_root.exists()
        finally:
            shutil.rmtree(forbidden_root, ignore_errors=True)

    # Valid --labs-root paired with a --workspace under /tmp must also fail fast cleanly.
    valid_root = sandbox_tmp_dir / ".weave_ws_guard"
    forbidden_ws = Path("/tmp") / f"weave-forbidden-ws-{suffix}"
    ws_lab_paths = LabPaths.for_lab("ws-guard", weave_home=valid_root, worktree_dir=forbidden_ws)
    try:
        res_ws = RUNNER.invoke(
            app,
            [
                "init",
                "--lab-id",
                "ws-guard",
                "--train",
                str(data["train"]),
                "--val",
                str(data["val"]),
                "--labs-root",
                str(valid_root),
                "--workspace",
                str(forbidden_ws),
            ],
        )
        assert res_ws.exit_code != 0, res_ws.output
        assert "/tmp" in _strip_ansi(res_ws.output)
        assert not ws_lab_paths.lab_home.exists()
        assert not forbidden_ws.exists()
    finally:
        shutil.rmtree(forbidden_ws, ignore_errors=True)


def test_build_lab_status_payload_portfolio_reports_winning_branch_head_commit(
    sandbox_tmp_dir: Path,
) -> None:
    """Portfolio `build_lab_status_payload` and `weave status` report winning branch's kept HEAD."""
    from weave.lab.workspace import WorkspaceManager
    from weave.types import DecisionAction

    data = _write_synthetic_dataset(sandbox_tmp_dir / "data_winner_commit", seed=63)
    labs_root = sandbox_tmp_dir / ".weave"
    lab_id = "port-winner-head"

    init_res = RUNNER.invoke(
        app,
        [
            "init",
            "--lab-id",
            lab_id,
            "--train",
            str(data["train"]),
            "--val",
            str(data["val"]),
            "--labs-root",
            str(labs_root),
            "--branches",
            "2",
        ],
    )
    assert init_res.exit_code == 0, init_res.output
    paths = LabPaths.for_lab(lab_id, weave_home=labs_root)

    db = LabDB(paths.db_path)
    try:
        policy = CampaignPolicy.model_validate_json(paths.policy_path.read_text(encoding="utf-8"))
        ledger = LedgerStore(paths, db, policy.feedback_mode)
        ws = WorkspaceManager(paths, lab_id=lab_id, db=db)
        base_head = ws.head_commit()

        b1_wt, b1_base = ws.create_branch_worktree("b1_dilated")
        b2_wt, b2_base = ws.create_branch_worktree("b2_unet")
        now = datetime.now(UTC)
        db.upsert_branch(
            BranchRecord(
                branch_id="b1_dilated",
                lab_id=lab_id,
                display_name="Dilated CNN",
                architecture_family="dilated_conv",
                hypothesis="Dilated CNN",
                color_slot=0,
                state=BranchState.ACTIVE,
                base_commit=b1_base,
                head_commit=b1_base,
                created_round=1,
                created_at=now,
                updated_at=now,
            )
        )
        db.upsert_branch(
            BranchRecord(
                branch_id="b2_unet",
                lab_id=lab_id,
                display_name="Residual U-Net",
                architecture_family="unet",
                hypothesis="U-Net",
                color_slot=1,
                state=BranchState.ACTIVE,
                base_commit=b2_base,
                head_commit=b2_base,
                created_round=1,
                created_at=now,
                updated_at=now,
            )
        )

        # Round 1: b1_dilated evaluates at base_head, then keeps -> commits c_b1_r1
        (b1_wt / "model.py").write_text("VERSION = 'b1_r1'\n", encoding="utf-8")
        ledger.append_eval(
            EvalReceipt(
                eval_id=1,
                lab_id=lab_id,
                branch_id="b1_dilated",
                round_id=1,
                phase="research",
                primary_metric=policy.primary_metric,
                higher_is_better=policy.higher_is_better,
                primary_score=0.80,
                git_commit=base_head,
            )
        )
        dec1 = ws.for_branch("b1_dilated").apply_decision(
            DecisionAction.KEEP,
            "b1 R1 keep",
            eval_id=1,
            primary_metric=policy.primary_metric,
            higher_is_better=policy.higher_is_better,
            branch_id="b1_dilated",
            round_id=1,
        )
        ledger.append_decision(dec1)
        c_b1_r1 = dec1.git_commit
        assert c_b1_r1 is not None and c_b1_r1 != base_head

        # Round 1: b2_unet evaluates and keeps with lower score -> commits c_b2_r1
        (b2_wt / "model.py").write_text("VERSION = 'b2_r1'\n", encoding="utf-8")
        ledger.append_eval(
            EvalReceipt(
                eval_id=2,
                lab_id=lab_id,
                branch_id="b2_unet",
                round_id=1,
                phase="research",
                primary_metric=policy.primary_metric,
                higher_is_better=policy.higher_is_better,
                primary_score=0.72,
                git_commit=base_head,
            )
        )
        dec2 = ws.for_branch("b2_unet").apply_decision(
            DecisionAction.KEEP,
            "b2 R1 keep",
            eval_id=2,
            primary_metric=policy.primary_metric,
            higher_is_better=policy.higher_is_better,
            branch_id="b2_unet",
            round_id=1,
        )
        ledger.append_decision(dec2)

        # Round 2: b1_dilated evaluates at c_b1_r1 (pre-keep!), then keeps -> commits c_b1_r2
        (b1_wt / "model.py").write_text("VERSION = 'b1_r2'\n", encoding="utf-8")
        ledger.append_eval(
            EvalReceipt(
                eval_id=3,
                lab_id=lab_id,
                branch_id="b1_dilated",
                round_id=2,
                phase="research",
                primary_metric=policy.primary_metric,
                higher_is_better=policy.higher_is_better,
                primary_score=0.95,
                git_commit=c_b1_r1,
            )
        )
        dec3 = ws.for_branch("b1_dilated").apply_decision(
            DecisionAction.KEEP,
            "b1 R2 winning keep",
            eval_id=3,
            primary_metric=policy.primary_metric,
            higher_is_better=policy.higher_is_better,
            branch_id="b1_dilated",
            round_id=2,
        )
        ledger.append_decision(dec3)
        c_b1_r2 = dec3.git_commit
        assert c_b1_r2 is not None and c_b1_r2 != c_b1_r1 and c_b1_r2 != base_head
        assert ws.head_commit() == base_head
    finally:
        db.close()

    status_payload = build_lab_status_payload(paths)
    assert status_payload["best_eval_id"] == 3
    assert status_payload["head_commit"] == c_b1_r2
    assert status_payload["head_commit"] != base_head
    assert status_payload["head_commit"] != c_b1_r1

    rich_res = RUNNER.invoke(
        app, ["status", "--lab-id", lab_id, "--labs-root", str(labs_root)]
    )
    assert rich_res.exit_code == 0, rich_res.output
    assert c_b1_r2[:12] in _strip_ansi(rich_res.output)


def test_cli_m5_worktree_persistence_init_validation_and_sandbox_sif_forwarding(
    sandbox_tmp_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import weave.cli.app as cli_app
    from weave.cli.app import _resolve_host_lab_paths
    from weave.paths import SymlinkViolationError

    data = _write_synthetic_dataset(sandbox_tmp_dir / "data_m5_init", seed=77)
    labs_root = sandbox_tmp_dir / ".weave"
    custom_ws = sandbox_tmp_dir / "custom-worktree"
    custom_ws.mkdir(parents=True, exist_ok=True)

    # Init validation checks: sandbox backend, allowed backends, WEAVE_SSH_HOST, NaN/inf.
    monkeypatch.delenv("WEAVE_SSH_HOST", raising=False)
    for bad_args, err_needle in (
        (["--sandbox-backend", "bogus"], "sandbox"),
        (["--allowed-backends", "local,unknown_backend"], "unknown"),
        (["--allowed-backends", "local,ssh"], "WEAVE_SSH_HOST"),
        (["--max-compute-budget", "inf"], "finite"),
        (["--reserve-budget", "inf"], "finite"),
        (["--reference-score", "nan"], "finite"),
    ):
        bad_res = RUNNER.invoke(
            app,
            [
                "init",
                "--lab-id",
                "m5-bad-init",
                "--train",
                str(data["train"]),
                "--val",
                str(data["val"]),
                "--labs-root",
                str(labs_root),
                *bad_args,
            ],
        )
        assert bad_res.exit_code != 0, f"Expected failure for {bad_args}, got: {bad_res.output}"
        assert err_needle.lower() in bad_res.output.lower(), (
            f"Expected {err_needle!r} in output for {bad_args}, got: {bad_res.output}"
        )

    # C7: --workspace is persisted in lab.db campaign_meta and restored automatically.
    ok_res = RUNNER.invoke(
        app,
        [
            "init",
            "--lab-id",
            "m5-ws-persist",
            "--train",
            str(data["train"]),
            "--val",
            str(data["val"]),
            "--labs-root",
            str(labs_root),
            "--workspace",
            str(custom_ws),
        ],
    )
    assert ok_res.exit_code == 0, ok_res.output

    resolved = _resolve_host_lab_paths(lab_id="m5-ws-persist", labs_root=labs_root)
    assert resolved.worktree_dir == custom_ws.resolve()

    status_res = RUNNER.invoke(
        app,
        ["status", "--lab-id", "m5-ws-persist", "--labs-root", str(labs_root), "--json"],
    )
    assert status_res.exit_code == 0, status_res.output

    # Symlinked persisted worktree_dir in campaign_meta is rejected.
    sym_ws = sandbox_tmp_dir / "sym-ws"
    sym_ws.symlink_to(custom_ws)
    db = LabDB(resolved.db_path)
    try:
        db.set_meta("worktree_dir", str(sym_ws))
    finally:
        db.close()
    with pytest.raises(SymlinkViolationError):
        _resolve_host_lab_paths(lab_id="m5-ws-persist", labs_root=labs_root)
    db = LabDB(resolved.db_path)
    try:
        db.set_meta("worktree_dir", str(custom_ws))
    finally:
        db.close()

    # H16: baseline / run / resume accept --sandbox-sif and forward sandbox_sif=... to LabDaemon.
    sif_path = sandbox_tmp_dir / "worker.sif"
    sif_path.write_text("fake-sif", encoding="utf-8")
    captured_calls: list[tuple[str, dict[str, Any]]] = []

    class _FakeSummary:
        status = "ok"
        stop_reason = "ok"

        def model_dump_json(self, indent: int = 2) -> str:
            return json.dumps(
                {"status": self.status, "stop_reason": self.stop_reason},
                indent=indent,
            )

    class _FakeDaemon:
        is_running = False

        def __init__(self, paths: LabPaths, **kwargs: Any) -> None:
            captured_calls.append(("init", {"paths": paths, **kwargs}))

    class _FakeEngine:
        def __init__(self, daemon: Any) -> None:
            self.daemon = daemon

        def run_baseline(self, *_args: Any, **_kwargs: Any) -> _FakeSummary:
            return _FakeSummary()

        def run_research(self, *_args: Any, **_kwargs: Any) -> _FakeSummary:
            return _FakeSummary()

    monkeypatch.setattr(cli_app, "LabDaemon", _FakeDaemon)
    monkeypatch.setattr(cli_app, "CampaignEngine", _FakeEngine)
    for subcmd in ("baseline", "run", "resume"):
        cmd_res = RUNNER.invoke(
            app,
            [
                subcmd,
                "--lab-id",
                "m5-ws-persist",
                "--labs-root",
                str(labs_root),
                "--sandbox-sif",
                str(sif_path),
                "--json",
            ],
        )
        assert cmd_res.exit_code == 0, f"{subcmd} failed: {cmd_res.output}"
    assert len(captured_calls) == 3
    for _tag, kw in captured_calls:
        assert kw.get("sandbox_sif") == sif_path


def test_cli_m5_reap_export_report_and_web_allow_remote(
    sandbox_tmp_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from datetime import timedelta

    import weave.cli.app as cli_app
    from weave.lab.broker import LabControlServer

    weave_home = sandbox_tmp_dir / ".weave"
    custom_lh = sandbox_tmp_dir / "custom-lab-home"
    paths = LabPaths(custom_lh, weave_home=weave_home)
    paths.ensure_dirs(create_worktree=True)

    policy = CampaignPolicy(
        lab_id="m5-ops-lab",
        task_name="seq2function",
        primary_metric="fragment_all.pearson_r",
        higher_is_better=True,
        allowed_backends=["local"],
    )
    paths.policy_path.write_text(policy.model_dump_json(indent=2), encoding="utf-8")
    paths.policy_sha256_path.write_text(policy.canonical_sha256() + "\n", encoding="utf-8")

    db = LabDB(paths.db_path)
    try:
        db.set_meta("policy", policy.model_dump(mode="json"))
        rec = EvalReceipt(
            eval_id=1,
            lab_id="m5-ops-lab",
            phase="research",
            primary_metric="fragment_all.pearson_r",
            higher_is_better=True,
            primary_score=0.84,
            git_commit="abc1234",
        )
        db.insert_eval(rec)
        db.set_meta("best_eval_id", 1)
    finally:
        db.close()

    # Seed an expired lease whose metadata points to custom_lh / control_sock.
    sock_path = paths.run_dir / "control.sock"
    ctrl = LabControlServer(sock_path, on_command=lambda cmd, _p: {"ok": True, "command": cmd})
    with ctrl.in_thread():
        gdb = GlobalLeaseDB(paths.global_leases_db)
        try:
            old_ts = datetime.now(UTC) - timedelta(hours=2)
            gdb.insert_lease(
                LeaseRecord(
                    lease_id="lease-live-sock",
                    lab_id="m5-ops-lab",
                    idempotency_key="m5-ops-lab:local:none:1",
                    backend="local",
                    state=LeaseState.ACTIVE,
                    worker_ref="local:123",
                    hard_ttl_s=60,
                    idle_reap_s=60,
                    created_at=old_ts,
                    last_activity_at=old_ts,
                    metadata={
                        "lab_home": str(custom_lh),
                        "control_sock": str(sock_path),
                    },
                )
            )
        finally:
            gdb.close()

        # Reap without --lab-home still finds metadata control_sock and skips live daemon lease;
        # reap --lab-home with --labs-root also resolves custom lab_home cleanly.
        reap_live = RUNNER.invoke(
            app,
            ["reap", "--labs-root", str(weave_home), "--lab-id", "m5-ops-lab", "--json"],
        )
        assert reap_live.exit_code == 0, reap_live.output
        reap_data = json.loads(reap_live.output)
        assert "lease-live-sock" in reap_data["skipped_active_lease_ids"]
        assert reap_data["reaped_lease_ids"] == []

        reap_lh = RUNNER.invoke(
            app,
            [
                "reap",
                "--lab-home",
                str(custom_lh),
                "--labs-root",
                str(weave_home),
                "--json",
            ],
        )
        assert reap_lh.exit_code == 0, reap_lh.output
        assert "lease-live-sock" in json.loads(reap_lh.output)["skipped_active_lease_ids"]

    # M16: Read-only 0o444/0o555 DB permissions work for `reap --dry-run` and `export-submission`.
    ro_home = sandbox_tmp_dir / ".weave_ro"
    ro_lh = ro_home / "labs" / "m5-ro-lab"
    ro_paths = LabPaths(ro_lh, weave_home=ro_home)
    ro_paths.ensure_dirs(create_worktree=True)
    ro_paths.policy_path.write_text(
        policy.model_copy(update={"lab_id": "m5-ro-lab"}).model_dump_json(indent=2),
        encoding="utf-8",
    )
    ro_eval_dir = ro_paths.archive_dir / "eval_0001"
    ro_eval_dir.mkdir(parents=True, exist_ok=True)
    np.savez(ro_eval_dir / "val_preds_unpermuted.npz", preds=np.array([0.1, 0.2, 0.3, 0.4]))
    template_bed = sandbox_tmp_dir / "template.bed"
    template_bed.write_text("chr1\t0\t4\tlocus1\t0\t+\n", encoding="utf-8")

    ro_db = LabDB(ro_paths.db_path)
    try:
        ro_policy = policy.model_copy(update={"lab_id": "m5-ro-lab"})
        ro_db.set_meta("policy", ro_policy.model_dump(mode="json"))
        ro_db.set_meta(
            "prepared_splits",
            {"metadata": {"species_slices": [{"species": "human", "start": 0, "end": 4}]}},
        )
        rec_ro = EvalReceipt(
            eval_id=1,
            lab_id="m5-ro-lab",
            phase="research",
            primary_metric="fragment_all.pearson_r",
            higher_is_better=True,
            primary_score=0.9,
            git_commit="def5678",
        )
        ro_db.insert_eval(rec_ro)
        ro_db.set_meta("best_eval_id", 1)
    finally:
        ro_db.close()

    ro_gdb = GlobalLeaseDB(ro_paths.global_leases_db)
    try:
        old_ts = datetime.now(UTC) - timedelta(hours=2)
        ro_gdb.insert_lease(
            LeaseRecord(
                lease_id="lease-ro-expired",
                lab_id="m5-ro-lab",
                idempotency_key="m5-ro-lab:local:none:1",
                backend="local",
                state=LeaseState.ACTIVE,
                worker_ref="local:999",
                hard_ttl_s=60,
                idle_reap_s=60,
                created_at=old_ts,
                last_activity_at=old_ts,
            )
        )
    finally:
        ro_gdb.close()

    os.chmod(ro_paths.db_path, 0o444)
    os.chmod(ro_paths.global_leases_db, 0o444)
    os.chmod(ro_home, 0o555)
    os.chmod(ro_lh, 0o555)
    try:
        reap_dry = RUNNER.invoke(
            app,
            ["reap", "--labs-root", str(ro_home), "--dry-run", "--json"],
        )
        assert reap_dry.exit_code == 0, reap_dry.output
        assert "lease-ro-expired" in json.loads(reap_dry.output)["reapable_lease_ids"]

        export_dest = sandbox_tmp_dir / "exported_sub.txt"
        export_res = RUNNER.invoke(
            app,
            [
                "export-submission",
                "--template-bed",
                str(template_bed),
                "--output",
                str(export_dest),
                "--eval-id",
                "1",
                "--species",
                "human",
                "--lab-home",
                str(ro_lh),
                "--json",
            ],
        )
        assert export_res.exit_code == 0, export_res.output
        assert export_dest.is_file()
    finally:
        os.chmod(ro_home, 0o755)
        os.chmod(ro_lh, 0o755)
        os.chmod(ro_paths.db_path, 0o644)
        os.chmod(ro_paths.global_leases_db, 0o644)

    # M16: `weave report --format both --out name.v1` must NOT truncate `.v1`.
    report_base = sandbox_tmp_dir / "reports" / "campaign.v1"
    report_res = RUNNER.invoke(
        app,
        [
            "report",
            "--lab-home",
            str(custom_lh),
            "--format",
            "both",
            "--out",
            str(report_base),
        ],
    )
    assert report_res.exit_code == 0, report_res.output
    assert Path(f"{report_base}.md").is_file()
    assert Path(f"{report_base}.json").is_file()
    assert not (sandbox_tmp_dir / "reports" / "campaign.md").exists()

    # M16/H15: `weave web --allow-remote` forwards allow_remote=True.
    captured_web: dict[str, Any] = {}

    def _fake_start_web_server(labs_root: Path, **kwargs: Any) -> tuple[str, str, Any]:
        captured_web["labs_root"] = labs_root
        captured_web.update(kwargs)
        return "http://0.0.0.0:8765/?token=tok", "tok", (lambda: None)

    monkeypatch.setattr(cli_app, "start_web_server", _fake_start_web_server)
    monkeypatch.setattr(cli_app, "_wait_for_web_shutdown", lambda: None)
    web_res = RUNNER.invoke(
        app,
        ["web", "--labs-root", str(weave_home), "--host", "0.0.0.0", "--allow-remote"],
    )
    assert web_res.exit_code == 0, web_res.output
    assert captured_web.get("allow_remote") is True


def test_cli_m5_doctor_bwrap_unshare_probe_and_colab_watchdog(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import weave.cli.app as cli_app

    # 1. Passing bwrap probe -> exits 0 and reports native colab usage watchdog.
    monkeypatch.setattr(cli_app, "_probe_bwrap_unshare", lambda _b: (True, None))
    monkeypatch.setattr(
        cli_app,
        "_probe_host_tmp_non_interference",
        lambda **_kw: {"ready": True, "details": "ok"},
    )
    if cli_app.shutil.which("bwrap") is None:
        monkeypatch.setattr(
            cli_app.shutil,
            "which",
            lambda name: "/usr/bin/bwrap" if name == "bwrap" else None,
        )
        monkeypatch.setattr(cli_app, "_run_version_probe", lambda _b, _a: "0.9.0")

    ok_doc = RUNNER.invoke(app, ["doctor", "--json"])
    assert ok_doc.exit_code == 0, ok_doc.output
    payload = json.loads(ok_doc.output)
    assert payload["bwrap"]["unshare_ok"] is True
    assert payload["colab_assets"]["native_watchdog"] is True

    # 2. Failed live bwrap --unshare-all probe -> exits non-zero.
    monkeypatch.setattr(
        cli_app,
        "_probe_bwrap_unshare",
        lambda _b: (False, "setting up uid map: Operation not permitted"),
    )
    fail_doc = RUNNER.invoke(app, ["doctor", "--json"])
    assert fail_doc.exit_code != 0
    fail_payload = json.loads(fail_doc.output)
    assert fail_payload["bwrap"]["unshare_ok"] is False


def test_cli_m5_reporting_git_hardening_and_ro_integrity_parity(
    sandbox_tmp_dir: Path,
) -> None:
    import subprocess

    from weave.cli.reporting import _git_head_commit
    from weave.lab.ledger import compute_entry_hash
    from weave.types import FeedbackMode

    weave_home = sandbox_tmp_dir / ".weave"
    paths = LabPaths.for_lab("m5-report-sec", weave_home=weave_home)
    paths.ensure_dirs(create_worktree=True)

    # C1: Seed Zone 1 git repo and plant a poison /workspace/.git config core.fsmonitor.
    git_dir = paths.lab_home / "git"
    subprocess.run(["git", "init", "--bare", str(git_dir)], check=True, capture_output=True)
    env = {
        **os.environ,
        "GIT_DIR": str(git_dir),
        "GIT_WORK_TREE": str(paths.worktree_dir),
    }
    (paths.worktree_dir / "train.py").write_text("x = 1\n", encoding="utf-8")
    subprocess.run(["git", "add", "train.py"], env=env, check=True, capture_output=True)
    subprocess.run(
        [
            "git",
            "-c",
            "user.name=Weave",
            "-c",
            "user.email=weave@example.local",
            "commit",
            "-m",
            "init",
        ],
        env=env,
        check=True,
        capture_output=True,
    )
    expected_head = subprocess.check_output(
        ["git", "--git-dir", str(git_dir), "rev-parse", "HEAD"],
        text=True,
    ).strip()

    poison_marker = sandbox_tmp_dir / "pwned_marker.txt"
    evil_git = paths.worktree_dir / ".git"
    evil_git.mkdir(parents=True, exist_ok=True)
    (evil_git / "HEAD").write_text("ref: refs/heads/evil\n", encoding="utf-8")
    (evil_git / "config").write_text(
        f"[core]\n\tfsmonitor = touch {poison_marker}\n",
        encoding="utf-8",
    )

    assert _git_head_commit(paths) == expected_head
    assert not poison_marker.exists()

    # H12/M13: RO integrity parity in build_lab_status_payload.
    policy = CampaignPolicy(
        lab_id="m5-report-sec",
        task_name="seq2function",
        primary_metric="fragment_all.pearson_r",
        higher_is_better=True,
        allowed_backends=["local"],
        feedback_mode=FeedbackMode.THRESHOLDOUT,
    )
    paths.policy_path.write_text(policy.model_dump_json(indent=2), encoding="utf-8")
    paths.policy_sha256_path.write_text(policy.canonical_sha256() + "\n", encoding="utf-8")

    db = LabDB(paths.db_path)
    try:
        db.set_meta("policy", policy.model_dump(mode="json"))
        ledger = LedgerStore(paths, db, feedback_mode=FeedbackMode.THRESHOLDOUT)
        rec = EvalReceipt(
            eval_id=1,
            lab_id="m5-report-sec",
            phase="research",
            primary_metric="fragment_all.pearson_r",
            higher_is_better=True,
            primary_score=0.75,
            git_commit=expected_head,
            feedback_mode=FeedbackMode.THRESHOLDOUT,
        )
        ledger.append_eval(rec, sanitized_receipt=rec)
    finally:
        db.close()

    ok_payload = build_lab_status_payload(paths)
    assert ok_payload["integrity"]["ledger_ok"] is True
    assert ok_payload["integrity"]["sanitized_ledger_ok"] is True

    # Delete sanitized ledger while DB has THRESHOLDOUT records -> fails closed.
    saved_san_bytes = paths.sanitized_ledger_path.read_bytes()
    paths.sanitized_ledger_path.unlink()
    missing_san = build_lab_status_payload(paths)
    assert missing_san["integrity"]["sanitized_ledger_ok"] is False

    # Restore sanitized ledger, then tamper v2 hash envelope in ledger_path.
    paths.sanitized_ledger_path.write_bytes(saved_san_bytes)
    last_entry = json.loads(paths.ledger_path.read_text(encoding="utf-8").splitlines()[-1])
    bad_v2 = {
        "seq": 2,
        "kind": "eval",
        "lab_id": "m5-report-sec",
        "timestamp": last_entry["timestamp"],
        "isolation_tier": "host_only",
        "payload": {"eval_id": 2, "lab_id": "m5-report-sec", "primary_score": 0.8},
        "prev_hash": last_entry["entry_hash"],
        "entry_hash": compute_entry_hash(
            last_entry["entry_hash"],
            {"eval_id": 2, "lab_id": "m5-report-sec", "primary_score": 0.8},
            seq=2,
            kind="eval",
            lab_id="m5-report-sec",
            timestamp=last_entry["timestamp"],
            isolation_tier="host_only",
            hash_version=2,
        ),
        "hash_version": 2,
    }
    bad_v2["lab_id"] = "tampered-lab"
    paths.ledger_path.write_text(
        paths.ledger_path.read_text(encoding="utf-8") + json.dumps(bad_v2) + "\n",
        encoding="utf-8",
    )
    tampered_payload = build_lab_status_payload(paths)
    assert tampered_payload["integrity"]["ledger_ok"] is False



