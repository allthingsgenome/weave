"""Integration tests for `weave web` authentication, REST discovery/audit APIs, CSRF, and SSE."""

from __future__ import annotations

import asyncio
import json
import math
import sqlite3
import threading
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx
import pytest
from starlette.testclient import TestClient

from weave.lab.broker import LabControlServer
from weave.lab.db import GlobalLeaseDB, LabDB
from weave.lab.ledger import LedgerStore
from weave.paths import LabPaths, atomic_write_text
from weave.types import (
    PORTFOLIO_PALETTE,
    BranchRecord,
    BranchState,
    CampaignPolicy,
    CheckpointMirrorRecord,
    DecisionAction,
    DecisionRecord,
    EgressProfile,
    EvalIsolationMode,
    EvalReceipt,
    ExplorationMode,
    FeedbackMode,
    IsolationTier,
    LeaseRecord,
    LeaseState,
    RoundAllocation,
    TurnEvent,
    branch_color_hex,
)


def _seed_lab(
    weave_home: Path,
    lab_id: str,
    *,
    feedback_mode: FeedbackMode = FeedbackMode.FULL,
    higher_is_better: bool = True,
    max_compute_budget: float = 20.0,
) -> tuple[LabPaths, CampaignPolicy]:
    paths = LabPaths.for_lab(lab_id, weave_home=weave_home)
    paths.ensure_dirs(create_worktree=False)

    policy = CampaignPolicy(
        lab_id=lab_id,
        task_name="seq2function",
        primary_metric="fragment_all.pearson_r" if higher_is_better else "fragment_all.rmse",
        higher_is_better=higher_is_better,
        allowed_backends=["local", "colab"],
        allowed_gpus=["T4"],
        max_compute_budget=max_compute_budget,
        reserve_budget=2.0,
        budget_unit="ccu",
        max_val_evals=12,
        feedback_mode=feedback_mode,
        egress_profile=EgressProfile.PACKAGES_LITERATURE,
        eval_isolation_mode=EvalIsolationMode.STRICT_BLIND,
        isolation_tier=IsolationTier.TIER_A_STRICT,
        reference_score=0.85 if higher_is_better else 0.15,
        created_at=datetime.now(UTC) - timedelta(minutes=30),
    )
    atomic_write_text(paths.policy_path, policy.canonical_json() + "\n", mode=0o600)
    atomic_write_text(paths.policy_sha256_path, policy.canonical_sha256() + "\n", mode=0o600)

    db = LabDB(paths.db_path)
    try:
        ledger = LedgerStore(paths, db, policy.feedback_mode)
        anchors: dict[str, Any] = {
            "trivial": {
                "primary_metric": policy.primary_metric,
                "higher_is_better": policy.higher_is_better,
                "primary_score": 0.0 if higher_is_better else 1.0,
            },
            "auto_baseline": {
                "eval_id": 1,
                "primary_metric": policy.primary_metric,
                "higher_is_better": policy.higher_is_better,
                "primary_score": 0.55 if higher_is_better else 0.45,
            },
            "reference": {
                "primary_metric": policy.primary_metric,
                "higher_is_better": policy.higher_is_better,
                "primary_score": policy.reference_score,
            },
        }
        ledger.write_anchors(anchors)
        ledger.append_event("anchor", lab_id, {"anchor": "trivial", **anchors["trivial"]})

        cal_bins = [
            {
                "bin": idx,
                "count": 25,
                "pred_min": -1.0 + 0.2 * idx,
                "pred_max": -0.8 + 0.2 * idx,
                "pred_mean": -0.9 + 0.2 * idx,
                "true_mean": -0.88 + 0.2 * idx,
                "bias": -0.02,
            }
            for idx in range(10)
        ]

        # Eval 1 (baseline): slow, moderate score
        ev1 = EvalReceipt(
            eval_id=1,
            lab_id=lab_id,
            phase="baseline",
            primary_metric=policy.primary_metric,
            higher_is_better=policy.higher_is_better,
            primary_score=0.55 if higher_is_better else 0.45,
            sbs_score=0.647,
            oof_score=0.56,
            oof_val_gap=0.01,
            oof_val_gap_band="aligned",
            secondary_metrics={
                "fragment_all": {"pearson_r": 0.55, "spearman_r": 0.53, "rmse": 0.45},
                "feature_all": {"pearson_r": 0.61},
                "calibration": {"n_samples": 250, "n_bins": 10, "slope": 0.96, "bins": cal_bins},
            },
            bootstrap_ci={
                "point_new": 0.55,
                "point_base": 0.55,
                "delta": 0.0,
                "ci_low": -0.02,
                "ci_high": 0.02,
                "p_two_sided": 1.0,
                "n_clusters": 12,
                "n_rows": 250,
                "n_resamples": 100,
                "n_valid_resamples": 100,
            },
            infer_s=2.0,
            ckpt_mb=12.5,
            compute_cost=0.0,
            backend="local",
            git_commit="1111111aaaaaaa",
            code_tree_sha256="c" * 64,
            checkpoint_sha256="d" * 64,
            audit_flags=[],
            created_at=datetime.now(UTC) - timedelta(minutes=20),
        )
        ledger.append_eval(ev1)
        ledger.append_decision(
            DecisionRecord(
                lab_id=lab_id,
                action=DecisionAction.KEEP,
                rationale="Baseline ridge regression anchor",
                eval_id=1,
                promoted=True,
                best_eval_id=1,
                git_commit="1111111aaaaaaa",
                created_at=datetime.now(UTC) - timedelta(minutes=19),
            )
        )

        # Eval 2 (research): fast AND higher score -> dominates Eval 1 (Pareto!)
        ev2 = EvalReceipt(
            eval_id=2,
            lab_id=lab_id,
            phase="research",
            primary_metric=policy.primary_metric,
            higher_is_better=policy.higher_is_better,
            primary_score=0.81 if higher_is_better else 0.19,
            sbs_score=0.953,
            oof_score=0.825,
            oof_val_gap=0.015,
            oof_val_gap_band="small",
            secondary_metrics={
                "fragment_all": {"pearson_r": 0.81, "spearman_r": 0.79, "rmse": 0.19},
                "fragment_sense": {"pearson_r": 0.82},
                "fragment_antisense": {"pearson_r": 0.80},
                "feature_all": {"pearson_r": 0.84},
                "allelic_delta": {"pearson_r": 0.67, "sign_accuracy": 0.78},
                "rc_consistency": {"pearson_r": 0.99},
                "calibration": {"n_samples": 250, "n_bins": 10, "slope": 1.01, "bins": cal_bins},
            },
            bootstrap_ci={
                "point_new": 0.81,
                "point_base": 0.55,
                "delta": 0.26,
                "ci_low": 0.18,
                "ci_high": 0.34,
                "p_two_sided": 0.002,
                "n_clusters": 12,
                "n_rows": 250,
                "n_resamples": 100,
                "n_valid_resamples": 100,
            },
            infer_s=0.8,
            ckpt_mb=24.0,
            compute_cost=1.25,
            backend="colab",
            gpu_shape="T4",
            git_commit="2222222bbbbbbb",
            code_tree_sha256="e" * 64,
            checkpoint_sha256="f" * 64,
            audit_flags=["minor_skew"],
            created_at=datetime.now(UTC) - timedelta(minutes=10),
        )
        ledger.append_eval(ev2)
        ledger.append_decision(
            DecisionRecord(
                lab_id=lab_id,
                action=DecisionAction.KEEP,
                rationale="Dilated CNN with RC-equivariant pooling beats baseline",
                eval_id=2,
                promoted=True,
                best_eval_id=2,
                git_commit="2222222bbbbbbb",
                created_at=datetime.now(UTC) - timedelta(minutes=9),
            )
        )

        # Eval 3 (research): slower AND worse than Eval 2 -> dominated (non-Pareto!)
        ev3 = EvalReceipt(
            eval_id=3,
            lab_id=lab_id,
            phase="research",
            primary_metric=policy.primary_metric,
            higher_is_better=policy.higher_is_better,
            primary_score=0.72 if higher_is_better else 0.28,
            sbs_score=0.847,
            oof_score=0.79,
            oof_val_gap=0.07,
            oof_val_gap_band="moderate",
            secondary_metrics={
                "fragment_all": {"pearson_r": 0.72, "spearman_r": 0.70, "rmse": 0.28},
                "calibration": {"n_samples": 250, "n_bins": 10, "slope": 0.89, "bins": cal_bins},
            },
            bootstrap_ci={
                "point_new": 0.72,
                "point_base": 0.81,
                "delta": -0.09,
                "ci_low": -0.15,
                "ci_high": -0.03,
                "p_two_sided": 0.01,
                "n_clusters": 12,
                "n_rows": 250,
                "n_resamples": 100,
                "n_valid_resamples": 100,
            },
            infer_s=1.4,
            ckpt_mb=64.0,
            compute_cost=1.5,
            backend="colab",
            gpu_shape="T4",
            git_commit="3333333ccccccc",
            code_tree_sha256="1" * 64,
            checkpoint_sha256="2" * 64,
            audit_flags=[],
            created_at=datetime.now(UTC) - timedelta(minutes=5),
        )
        ledger.append_eval(ev3)
        ledger.append_decision(
            DecisionRecord(
                lab_id=lab_id,
                action=DecisionAction.DISCARD,
                rationale="Overparameterized MLP overfit OOF and regressed val",
                eval_id=3,
                promoted=False,
                best_eval_id=2,
                git_commit="2222222bbbbbbb",
                rollback_commit="2222222bbbbbbb",
                created_at=datetime.now(UTC) - timedelta(minutes=4),
            )
        )

        db.insert_checkpoint_mirror(
            CheckpointMirrorRecord(
                mirror_id="mir-001",
                lab_id=lab_id,
                job_id="job-colab-1",
                lease_id=f"lease-{lab_id}-1",
                remote_path="/content/ckpt",
                local_path=str(paths.worktree_dir / "ckpt"),
                snapshot_path=str(paths.mirrors_dir / "job-colab-1" / "snap_1"),
                manifest_sha256="a1b2c3d4" * 8,
                total_bytes=4 * 1024 * 1024,
                file_count=3,
                verified=True,
                synced_at=datetime.now(UTC) - timedelta(minutes=6),
            )
        )

        db.insert_egress_audit(
            domain="pypi.org",
            port=443,
            method="CONNECT",
            allowed=True,
            reason="allowlist_match",
            profile=policy.egress_profile.value,
            bytes_sent=512,
            bytes_recv=4096,
        )
        db.insert_egress_audit(
            domain="arxiv.org",
            port=443,
            method="CONNECT",
            allowed=True,
            reason="allowlist_match",
            profile=policy.egress_profile.value,
            bytes_sent=256,
            bytes_recv=2048,
        )
        db.insert_egress_audit(
            domain="kaggle.com",
            port=443,
            method="CONNECT",
            allowed=False,
            reason="domain_not_allowlisted",
            profile=policy.egress_profile.value,
        )

        db.insert_turn(
            TurnEvent(
                event_type="assistant_turn",
                lab_id=lab_id,
                episode_id=1,
                turn_index=0,
                message="Ran eval 2",
                data={"tokens_in": 1200, "tokens_cached": 400, "tokens_out": 250},
            )
        )
    finally:
        db.close()

    gdb = GlobalLeaseDB(paths.global_leases_db)
    try:
        old_ts = datetime.now(UTC) - timedelta(hours=2)
        gdb.insert_lease(
            LeaseRecord(
                lease_id=f"lease-{lab_id}-1",
                lab_id=lab_id,
                idempotency_key=f"{lab_id}:colab:T4:1",
                backend="colab",
                gpu_shape="T4",
                state=LeaseState.IDLE,
                worker_ref="colab:vm-1",
                hard_ttl_s=3600,
                idle_reap_s=300,
                max_budget=5.0,
                estimated_cost=0.75,
                burn_rate_per_hr=1.5,
                created_at=old_ts,
                last_activity_at=old_ts,
            )
        )
        gdb.insert_lease(
            LeaseRecord(
                lease_id=f"lease-{lab_id}-2",
                lab_id=lab_id,
                idempotency_key=f"{lab_id}:local:cpu:2",
                backend="local",
                gpu_shape=None,
                state=LeaseState.TERMINATED,
                worker_ref="local:proc-2",
                hard_ttl_s=3600,
                idle_reap_s=300,
                max_budget=0.0,
                estimated_cost=0.0,
                burn_rate_per_hr=0.0,
                created_at=old_ts - timedelta(hours=1),
                last_activity_at=old_ts - timedelta(hours=1),
                terminated_at=old_ts,
            )
        )
    finally:
        gdb.close()

    return paths, policy


def test_web_requires_bearer_token_and_sets_httponly_samesite_cookie(
    sandbox_tmp_dir: Path,
) -> None:
    from weave.web.server import create_web_app, start_web_server

    weave_home = sandbox_tmp_dir / ".weave"
    _seed_lab(weave_home, "lab-auth")
    token = "test-secret-auth-token-256bit"

    # Non-loopback binding must fail closed unless explicitly opted in.
    with pytest.raises(ValueError, match="loopback"):
        start_web_server(weave_home, host="0.0.0.0", port=0)

    app = create_web_app(weave_home, token)
    with TestClient(app) as client:
        # Unauthenticated requests fail closed with 401.
        assert client.get("/").status_code == 401
        assert client.get("/api/labs").status_code == 401
        assert client.get("/api/session").status_code == 401
        assert client.get("/static/index.html").status_code == 401

        # Wrong query token and wrong Bearer token fail with 401.
        assert client.get("/?token=wrong-token").status_code == 401
        assert (
            client.get("/api/labs", headers={"Authorization": "Bearer wrong-token"}).status_code
            == 401
        )

        # Valid ?token=... exchanges for HttpOnly; SameSite=Strict cookie via 303 redirect.
        root_resp = client.get(f"/?token={token}")
        assert root_resp.status_code == 200
        assert "text/html" in root_resp.headers.get("content-type", "")
        assert len(root_resp.history) == 1
        redir = root_resp.history[0]
        assert redir.status_code == 303
        assert redir.headers.get("location") == "/"
        assert "no-store" in redir.headers.get("cache-control", "").lower()
        set_cookies = redir.headers.get_list("set-cookie")
        session_cookie_headers = [c for c in set_cookies if "weave_session=" in c]
        assert len(session_cookie_headers) == 1
        cookie_hdr = session_cookie_headers[0].lower()
        assert "httponly" in cookie_hdr
        assert "samesite=strict" in cookie_hdr
        assert "max-age=" in cookie_hdr
        assert token not in session_cookie_headers[0]
        assert str(root_resp.url).endswith("/")
        assert "token=" not in str(root_resp.url)

        # Subsequent requests with cookie succeed without ?token or Bearer header.
        sess_resp = client.get("/api/session")
        assert sess_resp.status_code == 200
        sess_data = sess_resp.json()
        assert sess_data["authenticated"] is True
        assert isinstance(sess_data["csrf_token"], str) and len(sess_data["csrf_token"]) >= 20
        assert sess_data["csrf_token"] != token

        labs_resp = client.get("/api/labs")
        assert labs_resp.status_code == 200
        assert labs_resp.json()["labs"][0]["lab_id"] == "lab-auth"

        # Path traversal on /static is rejected.
        trav = client.get("/static/..%2fserver.py")
        assert trav.status_code in {400, 403, 404}


def test_web_api_discovers_labs_returns_ledger_receipts_leases_and_egress_audit(
    sandbox_tmp_dir: Path,
) -> None:
    from weave.web.server import create_web_app

    weave_home = sandbox_tmp_dir / ".weave"
    alpha_paths, _ = _seed_lab(weave_home, "lab-alpha", feedback_mode=FeedbackMode.LADDER)
    _beta_paths, _ = _seed_lab(weave_home, "lab-beta", feedback_mode=FeedbackMode.FULL)

    # Start a live LabControlServer on lab-alpha so `active=True` is detected dynamically.
    ctrl = LabControlServer(
        alpha_paths.run_dir / "control.sock",
        on_command=lambda cmd, _p: {"ok": True, "command": cmd, "phase": "research"},
    )
    token = "api-discovery-token"
    headers = {"Authorization": f"Bearer {token}"}

    with ctrl.in_thread():
        # Verify discovery works for BOTH ~/.weave and ~/.weave/labs directly.
        for root_candidate in (weave_home, weave_home / "labs"):
            app = create_web_app(root_candidate, token)
            with TestClient(app) as client:
                labs_resp = client.get("/api/labs", headers=headers)
                assert labs_resp.status_code == 200
                labs = {item["lab_id"]: item for item in labs_resp.json()["labs"]}
                assert set(labs) == {"lab-alpha", "lab-beta"}

                alpha = labs["lab-alpha"]
                assert alpha["task"] == "seq2function"
                assert alpha["primary_metric"] == "fragment_all.pearson_r"
                assert alpha["higher_is_better"] is True
                assert alpha["active"] is True
                assert alpha["best_eval_id"] == 2
                assert alpha["best_score"] == pytest.approx(0.81)
                assert alpha["sbs"] == pytest.approx(0.953)
                assert alpha["val_evals_used"] == 2
                assert alpha["max_val_evals"] == 12
                assert alpha["isolation_tier"] == "tier_a_strict"
                assert alpha["chain_ok"] is True
                assert alpha["compute_used"] == pytest.approx(3.5)  # 2.75 eval + 0.75 lease
                assert alpha["max_compute_budget"] == pytest.approx(20.0)
                assert isinstance(alpha["updated_at"], str) and alpha["updated_at"]

                assert labs["lab-beta"]["active"] is False

                # Summary & Pareto frontier
                summary_resp = client.get("/api/labs/lab-alpha/summary", headers=headers)
                assert summary_resp.status_code == 200
                summary = summary_resp.json()
                assert summary["policy"]["lab_id"] == "lab-alpha"
                assert {"trivial", "auto_baseline", "reference"} <= set(summary["anchors"])
                assert summary["integrity"]["policy_ok"] is True
                assert summary["integrity"]["chain_ok"] is True
                assert summary["integrity"]["chain_entries"] == 7
                assert summary["integrity"]["isolation_tier"] == "tier_a_strict"
                assert summary["resources"]["tokens_in"] == 1200

                pareto = {pt["eval_id"]: pt for pt in summary["pareto_points"]}
                assert set(pareto) == {1, 2, 3}
                assert pareto[2]["is_best"] is True
                assert pareto[2]["is_pareto"] is True
                assert pareto[1]["is_pareto"] is False  # dominated by eval 2
                assert pareto[3]["is_pareto"] is False  # dominated by eval 2
                assert pareto[2]["decision_action"] == "keep"
                assert pareto[3]["decision_action"] == "discard"
                assert pareto[2]["oof_score"] == pytest.approx(0.825)
                assert pareto[2]["oof_val_gap"] == pytest.approx(0.015)
                assert pareto[2]["bootstrap_delta"] == pytest.approx(0.26)
                assert pareto[2]["bootstrap_ci"] == pytest.approx([0.18, 0.34])
                assert pareto[2]["bootstrap_p"] == pytest.approx(0.002)

                # Ledger must return FULL unredacted Zone 1 entries even under LADDER feedback mode.
                ledger_resp = client.get("/api/labs/lab-alpha/ledger", headers=headers)
                assert ledger_resp.status_code == 200
                ledger_data = ledger_resp.json()
                assert ledger_data["chain_ok"] is True
                assert len(ledger_data["entries"]) == 7
                assert len(ledger_data["evals"]) == 3
                assert len(ledger_data["decisions"]) == 3
                ev3_zone1 = next(e for e in ledger_data["evals"] if e["eval_id"] == 3)
                assert ev3_zone1["primary_score"] == pytest.approx(0.72)

                # Multi-axis receipt with 10-decile calibration, bootstrap, rationale, provenance
                rec_resp = client.get("/api/labs/lab-alpha/receipts/2", headers=headers)
                assert rec_resp.status_code == 200
                rec = rec_resp.json()
                assert rec["eval_id"] == 2
                assert rec["primary_score"] == pytest.approx(0.81)
                assert rec["secondary_metrics"]["allelic_delta"]["sign_accuracy"] == pytest.approx(
                    0.78
                )
                assert len(rec["diagnostics"]["calibration"]["bins"]) == 10
                assert rec["bootstrap"]["delta"] == pytest.approx(0.26)
                assert rec["oof_score"] == pytest.approx(0.825)
                assert rec["oof_val_gap"] == pytest.approx(0.015)
                assert rec["audit_flags"] == ["minor_skew"]
                assert "Dilated CNN" in rec["decision_rationale"]
                assert rec["commit_sha"] == "2222222bbbbbbb"
                assert rec["code_tree_sha256"] == "e" * 64
                assert rec["checkpoint_sha256"] == "f" * 64
                assert rec["infer_s"] == pytest.approx(0.8)
                assert rec["ckpt_mb"] == pytest.approx(24.0)

                not_found_rec = client.get(
                    "/api/labs/lab-alpha/receipts/999", headers=headers
                )
                assert not_found_rec.status_code == 404

                # Leases + checkpoint mirrors filtered to lab-alpha
                leases_resp = client.get("/api/labs/lab-alpha/leases", headers=headers)
                assert leases_resp.status_code == 200
                leases_data = leases_resp.json()
                lease_ids = {item["lease_id"] for item in leases_data["leases"]}
                assert lease_ids == {"lease-lab-alpha-1", "lease-lab-alpha-2"}
                assert len(leases_data["checkpoint_mirrors"]) == 1
                mir = leases_data["checkpoint_mirrors"][0]
                assert mir["mirror_id"] == "mir-001"
                assert mir["job_id"] == "job-colab-1"
                assert mir["sha256"] == "a1b2c3d4" * 8
                assert mir["size_mb"] == pytest.approx(4.0)
                assert mir["verified"] is True
                assert mir["remote_path"] == "/content/ckpt"
                assert mir["local_path"].endswith("ckpt")

                # Egress audit rows & domain aggregate counts
                egress_resp = client.get("/api/labs/lab-alpha/egress", headers=headers)
                assert egress_resp.status_code == 200
                egress_data = egress_resp.json()
                assert egress_data["allowed_count"] == 2
                assert egress_data["blocked_count"] == 1
                assert egress_data["allowed_domains"]["pypi.org"] == 1
                assert egress_data["blocked_domains"]["kaggle.com"] == 1
                assert len(egress_data["rows"]) == 3

                # Reject invalid lab_id patterns and unknown labs
                bad_id_resp = client.get("/api/labs/bad$id/summary", headers=headers)
                assert bad_id_resp.status_code == 400
                missing_lab_resp = client.get(
                    "/api/labs/nonexistent/summary", headers=headers
                )
                assert missing_lab_resp.status_code == 404


def test_web_post_stop_and_reap_require_csrf_token(sandbox_tmp_dir: Path) -> None:
    from weave.web.server import create_web_app

    weave_home = sandbox_tmp_dir / ".weave"
    live_paths, _ = _seed_lab(weave_home, "lab-live")
    off_paths, _ = _seed_lab(weave_home, "lab-offline")

    commands_received: list[tuple[str, dict[str, Any]]] = []

    def _on_command(command: str, params: dict[str, Any]) -> dict[str, Any]:
        commands_received.append((command, params))
        if command == "ping":
            return {"ok": True, "command": "ping", "lab_id": "lab-live", "phase": "research"}
        if command == "reap":
            return {"ok": True, "command": "reap", "reaped": ["lease-lab-live-1"]}
        if command == "stop":
            return {"ok": True, "command": "stop", "lab_id": "lab-live"}
        return {"ok": False, "command": command}

    token = "csrf-test-bearer-token"
    ctrl = LabControlServer(live_paths.run_dir / "control.sock", on_command=_on_command)
    app = create_web_app(weave_home, token)

    with ctrl.in_thread(), TestClient(app) as client:
        # 1. Unauthenticated POSTs fail with 401.
        assert client.post("/api/labs/lab-live/stop").status_code == 401
        assert client.post("/api/labs/lab-live/reap").status_code == 401

        # 2. Authenticate via cookie exchange.
        assert client.get(f"/?token={token}").status_code == 200
        csrf_token = client.get("/api/session").json()["csrf_token"]

        # 3. Missing or wrong X-Weave-CSRF (including auth_token!) fails with 403.
        assert client.post("/api/labs/lab-live/stop").status_code == 403
        assert client.post("/api/labs/lab-live/reap").status_code == 403
        assert (
            client.post(
                "/api/labs/lab-live/stop",
                headers={"X-Weave-CSRF": "wrong-csrf"},
            ).status_code
            == 403
        )
        assert (
            client.post(
                "/api/labs/lab-live/reap",
                headers={"X-Weave-CSRF": token},
            ).status_code
            == 403
        )
        assert commands_received == []

        # 4. Valid X-Weave-CSRF triggers control.sock stop and reap commands.
        reap_ok = client.post(
            "/api/labs/lab-live/reap",
            headers={"X-Weave-CSRF": csrf_token},
        )
        assert reap_ok.status_code == 200
        assert reap_ok.json()["ok"] is True
        assert reap_ok.json()["reaped"] == ["lease-lab-live-1"]

        stop_ok = client.post(
            "/api/labs/lab-live/stop",
            headers={"X-Weave-CSRF": csrf_token},
        )
        assert stop_ok.status_code == 200
        assert stop_ok.json()["ok"] is True
        assert [c for c, _ in commands_received] == ["reap", "stop"]

        # 5. Offline lab reap falls back to GlobalLeaseDB orphan reap for that lab only.
        off_reap = client.post(
            "/api/labs/lab-offline/reap",
            headers={"X-Weave-CSRF": csrf_token},
        )
        assert off_reap.status_code == 200
        off_payload = off_reap.json()
        assert off_payload["ok"] is True
        assert off_payload["mode"] == "global_leases_fallback"
        assert off_payload["reaped"] == ["lease-lab-offline-1"]
        assert off_payload["remaining_live_leases"] == 0

        # 6. Bearer auth + Bearer CSRF also works on POSTs and rejects missing CSRF.
        bearer_headers = {"Authorization": f"Bearer {token}"}
        assert (
            client.post("/api/labs/lab-live/stop", headers=bearer_headers).status_code == 403
        )
        bearer_csrf = client.get("/api/session", headers=bearer_headers).json()["csrf_token"]
        assert bearer_csrf != csrf_token
        assert (
            client.post(
                "/api/labs/lab-live/stop",
                headers={**bearer_headers, "X-Weave-CSRF": bearer_csrf},
            ).status_code
            == 200
        )

    # 7. Tampering ledger.jsonl flips `chain_ok=False` in summary and ledger endpoints.
    tamper_paths, _ = _seed_lab(weave_home, "lab-tamper")
    orig_lines = tamper_paths.ledger_path.read_text(encoding="utf-8").splitlines()
    tampered_row = json.loads(orig_lines[1])
    tampered_row["payload"]["primary_score"] = 0.9999
    orig_lines[1] = json.dumps(tampered_row)
    tamper_paths.ledger_path.write_text("\n".join(orig_lines) + "\n", encoding="utf-8")
    with TestClient(app) as client:
        hdrs = {"Authorization": f"Bearer {token}"}
        tamper_sum = client.get("/api/labs/lab-tamper/summary", headers=hdrs).json()
        assert tamper_sum["integrity"]["chain_ok"] is False
        tamper_led = client.get("/api/labs/lab-tamper/ledger", headers=hdrs).json()
        assert tamper_led["chain_ok"] is False
        assert tamper_led["chain_error"] is not None

    gdb = GlobalLeaseDB(off_paths.global_leases_db)
    try:
        off_lease = gdb.get_lease("lease-lab-offline-1")
        live_lease = gdb.get_lease("lease-lab-live-1")
        assert off_lease is not None and off_lease.state == LeaseState.TERMINATED
        # Live lab lease was untouched by lab-offline reap.
        assert live_lease is not None and live_lease.state == LeaseState.IDLE
    finally:
        gdb.close()


async def test_web_sse_streams_live_events_from_lab_control_socket(
    sandbox_tmp_dir: Path,
) -> None:
    from weave.web.server import start_web_server

    weave_home = sandbox_tmp_dir / ".weave"
    live_paths, _ = _seed_lab(weave_home, "lab-sse")
    idle_paths, _ = _seed_lab(weave_home, "lab-poll")

    ctrl = LabControlServer(
        live_paths.run_dir / "control.sock",
        on_command=lambda cmd, _p: {"ok": True, "command": cmd},
    )
    await ctrl.start()
    url_with_token, token, stop_web = start_web_server(weave_home, host="127.0.0.1", port=0)
    base_url = url_with_token.split("/?", 1)[0]

    try:
        assert base_url.startswith("http://127.0.0.1:")

        async with httpx.AsyncClient(
            trust_env=False,
            timeout=10.0,
            follow_redirects=True,
        ) as client:
            # Exchange token for cookie over real HTTP uvicorn server
            auth_resp = await client.get(url_with_token)
            assert auth_resp.status_code == 200
            assert len(auth_resp.history) == 1
            assert auth_resp.history[0].status_code == 303
            assert auth_resp.history[0].headers.get("location") == "/"
            assert "weave_session" in client.cookies

            # 1. Live control.sock SSE stream
            received: list[tuple[str, dict[str, Any]]] = []
            async with client.stream(
                "GET",
                f"{base_url}/api/labs/lab-sse/events",
            ) as stream_resp:
                assert stream_resp.status_code == 200
                assert "text/event-stream" in stream_resp.headers.get("content-type", "")

                lines_iter = stream_resp.aiter_lines()
                # Wait for initial comment/line confirming subscription to control.sock is active.
                first_line = await asyncio.wait_for(anext(lines_iter), timeout=5.0)
                assert first_line.startswith(":") or first_line.startswith("event:")

                ctrl.publish(
                    TurnEvent(
                        event_type="eval",
                        lab_id="lab-sse",
                        episode_id=1,
                        turn_index=3,
                        message="Eval #4 finished",
                        data={"eval_id": 4, "primary_score": 0.91},
                    )
                )
                ctrl.publish(
                    TurnEvent(
                        event_type="decision",
                        lab_id="lab-sse",
                        episode_id=1,
                        turn_index=4,
                        message="Decision keep (eval #4)",
                        data={"action": "keep", "eval_id": 4, "promoted": True},
                    )
                )

                cur_event: str | None = None
                cur_data: str | None = None
                async with asyncio.timeout(5.0):
                    async for line in lines_iter:
                        if line.startswith(":"):
                            continue
                        if line == "":
                            if cur_data is not None:
                                received.append((cur_event or "message", json.loads(cur_data)))
                                cur_event = None
                                cur_data = None
                                if len(received) >= 2:
                                    break
                        elif line.startswith("event:"):
                            cur_event = line.split(":", 1)[1].strip()
                        elif line.startswith("data:"):
                            cur_data = line.split(":", 1)[1].strip()

            assert len(received) == 2
            assert received[0][0] == "eval"
            assert received[0][1]["data"]["primary_score"] == pytest.approx(0.91)
            assert received[1][0] == "decision"
            assert received[1][1]["data"]["action"] == "keep"

            # 2. Fallback SQLite polling SSE stream when control.sock is offline
            poll_received: list[tuple[str, dict[str, Any]]] = []
            async with client.stream(
                "GET",
                f"{base_url}/api/labs/lab-poll/events",
                headers={"Authorization": f"Bearer {token}"},
            ) as poll_resp:
                assert poll_resp.status_code == 200
                poll_iter = poll_resp.aiter_lines()
                first_poll_line = await asyncio.wait_for(anext(poll_iter), timeout=5.0)
                assert first_poll_line.startswith(":") or first_poll_line.startswith("event:")

                db = LabDB(idle_paths.db_path)
                try:
                    db.insert_turn(
                        TurnEvent(
                            event_type="turn_update",
                            lab_id="lab-poll",
                            episode_id=2,
                            turn_index=0,
                            message="Offline sqlite insert",
                            data={"note": "polled"},
                        )
                    )
                finally:
                    db.close()

                cur_event = None
                cur_data = None
                async with asyncio.timeout(5.0):
                    async for line in poll_iter:
                        if line.startswith(":"):
                            continue
                        if line == "":
                            if cur_data is not None:
                                poll_received.append((cur_event or "message", json.loads(cur_data)))
                                cur_event = None
                                cur_data = None
                                if len(poll_received) >= 1:
                                    break
                        elif line.startswith("event:"):
                            cur_event = line.split(":", 1)[1].strip()
                        elif line.startswith("data:"):
                            cur_data = line.split(":", 1)[1].strip()

            assert len(poll_received) == 1
            assert poll_received[0][0] == "turn_update"
            assert poll_received[0][1]["data"]["note"] == "polled"
    finally:
        stop_web()
        await asyncio.wait_for(ctrl.stop(), timeout=5.0)


async def test_web_sse_large_payload_disconnect_fallback_and_startup_failure(
    sandbox_tmp_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from weave.web import api as web_api_mod
    from weave.web import server as web_server_mod
    from weave.web.server import start_web_server

    weave_home = sandbox_tmp_dir / ".weave"
    live_paths, _ = _seed_lab(weave_home, "lab-res")

    # 1. Startup error in uvicorn must raise in start_web_server rather than returning dead URL.
    async def _raise_on_serve(self: Any, sockets: Any = None) -> None:
        raise RuntimeError("simulated uvicorn startup failure")

    monkeypatch.setattr(web_server_mod._NoSignalUvicornServer, "serve", _raise_on_serve)
    with pytest.raises(RuntimeError, match="simulated uvicorn startup failure"):
        start_web_server(weave_home, host="127.0.0.1", port=0)

    async def _exit_before_started(self: Any, sockets: Any = None) -> None:
        return None

    monkeypatch.setattr(web_server_mod._NoSignalUvicornServer, "serve", _exit_before_started)
    with pytest.raises(RuntimeError, match="exited before startup"):
        start_web_server(weave_home, host="127.0.0.1", port=0)

    monkeypatch.undo()

    # 2. >64 KiB control.sock event streams intact, and daemon stop transitions cleanly to polling.
    ctrl = LabControlServer(
        live_paths.run_dir / "control.sock",
        on_command=lambda cmd, _p: {"ok": True, "command": cmd},
    )
    await ctrl.start()
    url_with_token, token, stop_web = start_web_server(weave_home, host="127.0.0.1", port=0)
    base_url = url_with_token.split("/?", 1)[0]

    try:
        async with (
            httpx.AsyncClient(trust_env=False, timeout=10.0) as client,
            client.stream(
                "GET",
                f"{base_url}/api/labs/lab-res/events",
                headers={"Authorization": f"Bearer {token}"},
            ) as stream_resp,
        ):
            assert stream_resp.status_code == 200
            lines_iter = stream_resp.aiter_lines()
            first_line = await asyncio.wait_for(anext(lines_iter), timeout=5.0)
            assert first_line.startswith(":")

            big_blob = "x" * 80_000
            ctrl.publish(
                TurnEvent(
                    event_type="assistant_turn",
                    lab_id="lab-res",
                    episode_id=1,
                    turn_index=1,
                    message="Large turn payload",
                    data={"blob": big_blob},
                )
            )

            # Receive >64 KiB event, stop control server, then verify SQLite polling resumes.
            async def _read_next_event() -> tuple[str, dict[str, Any]]:
                ev_name: str | None = None
                ev_data: str | None = None
                async for line in lines_iter:
                    if line.startswith(":"):
                        continue
                    if line == "":
                        if ev_data is not None:
                            return ev_name or "message", json.loads(ev_data)
                    elif line.startswith("event:"):
                        ev_name = line.split(":", 1)[1].strip()
                    elif line.startswith("data:"):
                        ev_data = line.split(":", 1)[1].strip()
                raise AssertionError("SSE stream closed unexpectedly")

            ev_type, ev_payload = await asyncio.wait_for(_read_next_event(), timeout=5.0)
            assert ev_type == "assistant_turn"
            assert len(ev_payload["data"]["blob"]) == 80_000

            await asyncio.wait_for(ctrl.stop(), timeout=5.0)
            disc_type, disc_payload = await asyncio.wait_for(_read_next_event(), timeout=5.0)
            assert disc_type == "status"
            assert disc_payload["active"] is False
            assert disc_payload["reason"] == "daemon_disconnected"

            db = LabDB(live_paths.db_path)
            try:
                db.insert_turn(
                    TurnEvent(
                        event_type="turn_update",
                        lab_id="lab-res",
                        episode_id=2,
                        turn_index=0,
                        message="Post-disconnect sqlite event",
                        data={"recovered": True},
                    )
                )
            finally:
                db.close()

            rec_type, rec_payload = await asyncio.wait_for(_read_next_event(), timeout=5.0)
            assert rec_type == "turn_update"
            assert rec_payload["data"]["recovered"] is True
    finally:
        stop_web()
        if ctrl.is_running:
            await asyncio.wait_for(ctrl.stop(), timeout=5.0)

    # 3. Direct resilience check: ConnectionResetError / ValueError in readline falls back cleanly.
    for exc in (ConnectionResetError("reset by peer"), ValueError("Separator chunk > limit")):
        closed_writers: list[bool] = []

        class _FailingReader:
            def __init__(self, err: BaseException) -> None:
                self._err = err

            async def readline(self) -> bytes:
                raise self._err

        class _RecordingWriter:
            def __init__(self, log: list[bool]) -> None:
                self._log = log

            def close(self) -> None:
                self._log.append(True)

            async def wait_closed(self) -> None:
                return None

        async def _fake_open(
            _sock: Path,
            *,
            _err: BaseException = exc,
            _log: list[bool] = closed_writers,
        ) -> Any:
            return _FailingReader(_err), _RecordingWriter(_log)

        monkeypatch.setattr(web_api_mod, "_open_control_subscription", _fake_open)
        stop_sig = threading.Event()

        async def _always_connected() -> bool:
            return False

        gen = web_api_mod.stream_lab_events(
            live_paths,
            is_disconnected=_always_connected,
            stop_signal=stop_sig,
            poll_interval_s=0.05,
        )
        try:
            hello = await asyncio.wait_for(anext(gen), timeout=2.0)
            assert hello.startswith(": connected")
            fallback_ev = await asyncio.wait_for(anext(gen), timeout=2.0)
            assert "daemon_disconnected" in fallback_ev
            assert closed_writers == [True]
        finally:
            stop_sig.set()
            await gen.aclose()


def test_final_review_web_static_symlink_eval_id_overflow_and_app_js_guards(
    sandbox_tmp_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from weave.web import server as web_server_mod
    from weave.web.server import create_web_app

    weave_home = sandbox_tmp_dir / ".weave_final_web"
    _seed_lab(weave_home, "lab-safe")
    token = "final-web-token"
    app = create_web_app(weave_home, token)
    headers = {"Authorization": f"Bearer {token}"}

    # 1. Web safety: Huge eval_id > int64 max returns 400 (never 500 SQLite OverflowError).
    with TestClient(app) as client:
        resp_big = client.get(
            "/api/labs/lab-safe/receipts/999999999999999999999999999999",
            headers=headers,
        )
        assert resp_big.status_code == 400
        resp_zero = client.get("/api/labs/lab-safe/receipts/0", headers=headers)
        assert resp_zero.status_code == 400

    # 2. I12: Static asset symlink pointing INSIDE static_dir is rejected BEFORE .resolve().
    fake_static = sandbox_tmp_dir / "static_sym_test"
    fake_static.mkdir()
    real_js = fake_static / "real.js"
    real_js.write_text("console.log('ok');\n", encoding="utf-8")
    internal_link = fake_static / "link.js"
    internal_link.symlink_to(real_js)
    sub_real = fake_static / "sub"
    sub_real.mkdir()
    (sub_real / "nested.js").write_text("// nested\n", encoding="utf-8")
    sub_link = fake_static / "sub_link"
    sub_link.symlink_to(sub_real)

    monkeypatch.setattr(web_server_mod, "_STATIC_DIR", fake_static)
    assert web_server_mod._resolve_static_file("real.js") == real_js.resolve()
    assert web_server_mod._resolve_static_file("link.js") is None
    assert web_server_mod._resolve_static_file("sub_link/nested.js") is None

    with TestClient(app) as client:
        assert client.get("/static/real.js", headers=headers).status_code == 200
        assert client.get("/static/link.js", headers=headers).status_code == 404
        assert client.get("/static/sub_link/nested.js", headers=headers).status_code == 404

    # 3. Web polish: rebuilt app.js strips ?token= from URL and targets live telemetry APIs.
    app_js = (
        Path(__file__).resolve().parents[2] / "src" / "weave" / "web" / "static" / "app.js"
    ).read_text(encoding="utf-8")
    assert "stripTokenFromUrl" in app_js
    assert "/api/labs" in app_js


def _assert_all_floats_finite(value: Any) -> None:
    if isinstance(value, float):
        assert math.isfinite(value), f"Non-finite float found: {value!r}"
    elif isinstance(value, dict):
        for v in value.values():
            _assert_all_floats_finite(v)
    elif isinstance(value, list):
        for item in value:
            _assert_all_floats_finite(item)


def _insert_agy_step_update(
    db: LabDB,
    *,
    lab_id: str,
    episode_id: int,
    turn_index: int,
    step_type: str,
    step_index: int,
    state: str,
    timestamp: datetime,
    tool_name: str | None = None,
    parameters: dict[str, Any] | None = None,
    output: str | None = None,
    text_delta: str | None = None,
) -> None:
    step_update: dict[str, Any] = {
        "step_type": step_type,
        "step_index": step_index,
        "state": state,
    }
    if tool_name is not None:
        step_update["tool_info"] = {
            "name": tool_name,
            "parameters": parameters or {},
            "output": output or "",
        }
    if text_delta is not None:
        step_update["text_delta"] = text_delta
    db.insert_turn(
        TurnEvent(
            event_type="step_update",
            lab_id=lab_id,
            episode_id=episode_id,
            turn_index=turn_index,
            message=text_delta or (output or "")[:120],
            data={"step_update": step_update},
            timestamp=timestamp,
        )
    )


def test_web_live_ccu_accrual_and_hard_ttl_capping(sandbox_tmp_dir: Path) -> None:
    from weave.web.api import _compute_live_lease_accrual
    from weave.web.server import create_web_app

    now = datetime.now(UTC)
    two_hours_ago = now - timedelta(hours=2)
    ten_hours_ago = now - timedelta(hours=10)

    # Direct unit verification of _compute_live_lease_accrual, including hard_ttl_s cap.
    capped_lease = LeaseRecord(
        lease_id="lease-ttl-cap",
        lab_id="lab-ccu",
        idempotency_key="k1",
        backend="colab",
        gpu_shape="L4",
        state=LeaseState.ACTIVE,
        hard_ttl_s=1800,  # 0.5h cap
        idle_reap_s=300,
        max_budget=50.0,
        estimated_cost=0.0,
        burn_rate_per_hr=4.0,
        created_at=ten_hours_ago,
        last_activity_at=ten_hours_ago,
    )
    idle_lease = LeaseRecord(
        lease_id="lease-idle-warm",
        lab_id="lab-ccu",
        idempotency_key="k2",
        backend="colab",
        gpu_shape="T4",
        state=LeaseState.IDLE,
        hard_ttl_s=43200,
        idle_reap_s=300,
        max_budget=10.0,
        estimated_cost=1.25,
        burn_rate_per_hr=1.5,
        created_at=two_hours_ago,
        last_activity_at=two_hours_ago,
    )
    terminating_lease = LeaseRecord(
        lease_id="lease-terminating-warm",
        lab_id="lab-ccu",
        idempotency_key="k3",
        backend="colab",
        gpu_shape="T4",
        state=LeaseState.TERMINATING,
        hard_ttl_s=43200,
        idle_reap_s=300,
        max_budget=10.0,
        estimated_cost=0.5,
        burn_rate_per_hr=1.0,
        created_at=two_hours_ago,
        last_activity_at=two_hours_ago,
    )
    provisioning_lease = LeaseRecord(
        lease_id="lease-provisioning-skip",
        lab_id="lab-ccu",
        idempotency_key="k4",
        backend="colab",
        gpu_shape="L4",
        state=LeaseState.PROVISIONING,
        hard_ttl_s=43200,
        idle_reap_s=300,
        max_budget=10.0,
        estimated_cost=0.0,
        burn_rate_per_hr=3.0,
        created_at=two_hours_ago,
        last_activity_at=two_hours_ago,
    )
    terminated_lease = LeaseRecord(
        lease_id="lease-terminated-skip",
        lab_id="lab-ccu",
        idempotency_key="k5",
        backend="colab",
        gpu_shape="L4",
        state=LeaseState.TERMINATED,
        hard_ttl_s=43200,
        idle_reap_s=300,
        max_budget=10.0,
        estimated_cost=1.0,
        burn_rate_per_hr=3.0,
        created_at=two_hours_ago,
        last_activity_at=two_hours_ago,
    )
    # ACTIVE capped (2.0 delta, 4.0/hr) + IDLE warm (3.0 - 1.25 = 1.75 delta, 1.5/hr)
    # + TERMINATING warm (2.0 - 0.5 = 1.5 delta, 1.0/hr); PROVISIONING & TERMINATED skipped.
    accrued_delta, burn_rate = _compute_live_lease_accrual(
        [capped_lease, idle_lease, terminating_lease, provisioning_lease, terminated_lease],
        now,
    )
    assert accrued_delta == pytest.approx(2.0 + 1.75 + 1.5, abs=1e-6)
    assert burn_rate == pytest.approx(4.0 + 1.5 + 1.0, abs=1e-6)

    # End-to-end verification across /summary, /leases, and /live.
    weave_home = sandbox_tmp_dir / ".weave_ccu"
    paths, _ = _seed_lab(weave_home, "lab-ccu", max_compute_budget=100.0)
    gdb = GlobalLeaseDB(paths.global_leases_db)
    try:
        gdb.insert_lease(
            LeaseRecord(
                lease_id="lease-ccu-active",
                lab_id="lab-ccu",
                idempotency_key="lab-ccu:colab:L4:active",
                backend="colab",
                gpu_shape="L4",
                state=LeaseState.ACTIVE,
                worker_ref="colab:vm-l4",
                hard_ttl_s=43200,
                idle_reap_s=300,
                max_budget=50.0,
                estimated_cost=0.0,
                burn_rate_per_hr=2.73,
                created_at=two_hours_ago,
                last_activity_at=now - timedelta(minutes=1),
            )
        )
    finally:
        gdb.close()

    # _seed_lab also inserts warm IDLE `lease-lab-ccu-1` (2h old, hard_ttl_s=3600s -> capped 1h
    # at 1.5/hr = 1.50 vs 0.75 recorded -> +0.75 delta, +1.5/hr burn).
    expected_delta = 5.46 + 0.75
    expected_burn = 2.73 + 1.5

    token = "ccu-accrual-token"
    headers = {"Authorization": f"Bearer {token}"}
    app = create_web_app(weave_home, token)
    with TestClient(app) as client:
        summary = client.get("/api/labs/lab-ccu/summary", headers=headers).json()
        assert summary["compute_used"] == pytest.approx(3.5)
        assert summary["live_compute_used"] > summary["compute_used"]
        assert summary["active_lease_accrued_cost"] == pytest.approx(expected_delta, abs=0.05)
        assert summary["live_compute_used"] == pytest.approx(3.5 + expected_delta, abs=0.05)
        assert summary["active_burn_rate_per_hr"] == pytest.approx(expected_burn)
        assert summary["resources"]["live_compute_used"] == pytest.approx(
            summary["live_compute_used"]
        )
        assert summary["resources"]["active_lease_accrued_cost"] == pytest.approx(
            summary["active_lease_accrued_cost"]
        )
        assert summary["resources"]["active_burn_rate_per_hr"] == pytest.approx(expected_burn)

        leases_data = client.get("/api/labs/lab-ccu/leases", headers=headers).json()
        assert leases_data["active_burn_rate_per_hr"] == pytest.approx(expected_burn)
        assert leases_data["active_lease_accrued_cost"] == pytest.approx(expected_delta, abs=0.05)
        assert leases_data["live_total_estimated_cost"] == pytest.approx(1.5 + 5.46, abs=0.05)
        by_id = {row["lease_id"]: row for row in leases_data["leases"]}
        assert by_id["lease-ccu-active"]["live_estimated_cost"] == pytest.approx(5.46, abs=0.05)
        assert by_id["lease-lab-ccu-1"]["live_estimated_cost"] == pytest.approx(1.5, abs=0.05)

        live_resp = client.get("/api/labs/lab-ccu/live", headers=headers)
        assert live_resp.status_code == 200
        live = live_resp.json()
        assert live["compute"]["recorded_used"] == pytest.approx(3.5)
        assert live["compute"]["live_used"] == pytest.approx(3.5 + expected_delta, abs=0.05)
        assert live["compute"]["active_burn_rate_per_hr"] == pytest.approx(expected_burn)
        assert live["compute"]["active_leases"] >= 1


def test_web_live_endpoint_agy_logs_schedule_mirror_and_auth(sandbox_tmp_dir: Path) -> None:
    from weave.web.server import create_web_app

    weave_home = sandbox_tmp_dir / ".weave_live_agy"
    paths, _ = _seed_lab(weave_home, "lab-agy", max_compute_budget=100.0)
    now = datetime.now(UTC)

    status_json = json.dumps(
        {
            "job_id": "job-b2a0000907de",
            "lease_id": "lease-agy-l4",
            "backend": "colab",
            "state": "RUNNING",
            "started_at": (now - timedelta(hours=2)).isoformat(),
            "heartbeat_at": (now - timedelta(seconds=12)).isoformat(),
            "preempted": False,
            "gpu_stats": {
                "gpu_name": "NVIDIA L4",
                "gpu_util_pct": 97.0,
                "vram_used_mb": 15536.0,
                "vram_total_mb": 23034.0,
            },
        }
    )
    status_logs = "\n".join(
        [
            status_json,
            "--- LOGS ---",
            "[split] tag=v1_hybrid_rope train=45000 val=5000",
            '[model] hybrid_rope params=10,028,249 (10.03M) cfg={"d":256}',
            "[ep 01 1000/4510] loss=1.2100 lr=0.00100 rate=1,180/s el=400.0s",
            "ep 01/10 | loss=1.1800 | ema r=0.78819 | tr=1900.0s | val=170.0s",
            "ep 02/10 | loss=1.0800 | ema r=0.81010 | tr=1910.0s | val=171.0s",
            "ep 03/10 | loss=1.0186 | ema r=0.82977 | tr=1920.0s | val=171.0s",
            "ep 04/10 | loss=0.9012 | ema r=0.83393 | tr=1937.0s | val=172.0s",
        ]
    )
    standalone_logs = "\n".join(
        [
            "Command exited with code 0",
            "",
            "Command output:",
            "ma r=0.82977 tr=1937s",
            "1937s",
            "[ep 05 3381/4510] loss=0.8088 lr=0.00116 rate=1,191/s el=1400.0s",
        ]
    )

    db = LabDB(paths.db_path)
    try:
        db.insert_turn(
            TurnEvent(
                event_type="session_started",
                lab_id="lab-agy",
                episode_id=1,
                turn_index=0,
                message="Session started",
                timestamp=now - timedelta(hours=2),
            )
        )
        _insert_agy_step_update(
            db,
            lab_id="lab-agy",
            episode_id=1,
            turn_index=1,
            step_type="tool_call",
            step_index=1,
            state="DONE",
            tool_name="run_command",
            parameters={"CommandLine": "weave exec start --backend colab -- python train.py"},
            output="Detached job started: job_id=job-b2a0000907de backend=colab state=RUNNING",
            timestamp=now - timedelta(hours=2),
        )
        _insert_agy_step_update(
            db,
            lab_id="lab-agy",
            episode_id=1,
            turn_index=2,
            step_type="tool_call",
            step_index=2,
            state="DONE",
            tool_name="run_command",
            parameters={"CommandLine": "weave exec status job-b2a0000907de"},
            output=status_logs,
            timestamp=now - timedelta(minutes=10),
        )
        _insert_agy_step_update(
            db,
            lab_id="lab-agy",
            episode_id=1,
            turn_index=3,
            step_type="tool_call",
            step_index=3,
            state="DONE",
            tool_name="run_command",
            parameters={"CommandLine": "weave exec logs job-b2a0000907de --offset 1200"},
            output=standalone_logs,
            timestamp=now - timedelta(minutes=2),
        )
        _insert_agy_step_update(
            db,
            lab_id="lab-agy",
            episode_id=1,
            turn_index=4,
            step_type="tool_call",
            step_index=4,
            state="DONE",
            tool_name="edit_file",
            parameters={"TargetFile": "/work/src/model.py"},
            output="Updated model.py",
            timestamp=now - timedelta(minutes=1, seconds=30),
        )
        _insert_agy_step_update(
            db,
            lab_id="lab-agy",
            episode_id=1,
            turn_index=5,
            step_type="agent_response",
            step_index=5,
            state="DONE",
            text_delta="Epoch 4 reached 0.8339 ema r; monitoring Epoch 5.",
            timestamp=now - timedelta(minutes=1, seconds=10),
        )
        _insert_agy_step_update(
            db,
            lab_id="lab-agy",
            episode_id=1,
            turn_index=6,
            step_type="tool_call",
            step_index=6,
            state="ACTIVE",
            tool_name="schedule",
            parameters={
                "DurationSeconds": 600,
                "Prompt": "Read Epoch 5 validation metrics...",
            },
            timestamp=now - timedelta(seconds=60),
        )
        db.insert_checkpoint_mirror(
            CheckpointMirrorRecord(
                mirror_id="mir-job-b2a0000907de-000004-26c9e756",
                lab_id="lab-agy",
                job_id="job-b2a0000907de",
                lease_id="lease-agy-l4",
                remote_path="/content/ckpt",
                local_path=str(paths.worktree_dir / "ckpt"),
                snapshot_path=str(paths.mirrors_dir / "job-b2a0000907de" / "snap_4"),
                manifest_sha256="f0e1d2c3" * 8,
                total_bytes=10 * 1024 * 1024,
                file_count=3,
                verified=True,
                synced_at=now - timedelta(minutes=5),
            )
        )
    finally:
        db.close()

    gdb = GlobalLeaseDB(paths.global_leases_db)
    try:
        gdb.insert_lease(
            LeaseRecord(
                lease_id="lease-agy-l4",
                lab_id="lab-agy",
                idempotency_key="lab-agy:colab:L4:1",
                backend="colab",
                gpu_shape="L4",
                state=LeaseState.ACTIVE,
                worker_ref="colab:vm-l4",
                hard_ttl_s=43200,
                idle_reap_s=900,
                max_budget=50.0,
                estimated_cost=0.0,
                burn_rate_per_hr=2.73,
                created_at=now - timedelta(hours=2),
                last_activity_at=now - timedelta(seconds=12),
            )
        )
    finally:
        gdb.close()

    ctrl = LabControlServer(
        paths.run_dir / "control.sock",
        on_command=lambda cmd, _p: {"ok": True, "command": cmd, "phase": "research"},
    )
    token = "agy-live-token"
    headers = {"Authorization": f"Bearer {token}"}
    app = create_web_app(weave_home, token)

    with ctrl.in_thread(), TestClient(app) as client:
        assert client.get("/api/labs/lab-agy/live").status_code == 401
        assert client.get("/api/labs/bad$id/live", headers=headers).status_code == 400
        assert client.get("/api/labs/nonexistent/live", headers=headers).status_code == 404

        resp = client.get("/api/labs/lab-agy/live", headers=headers)
        assert resp.status_code == 200
        payload = resp.json()
        _assert_all_floats_finite(payload)

        assert payload["lab_id"] == "lab-agy"
        assert payload["active"] is True
        assert payload["phase"] == "research"

        agent = payload["agent"]
        assert agent["state"] == "training"
        assert agent["episode_id"] == 1
        assert agent["next_check_at"] is not None
        assert agent["next_check_label"] is not None
        assert "Epoch 5" in agent["next_check_label"]

        job = payload["active_job"]
        assert job is not None
        assert job["job_id"] == "job-b2a0000907de"
        assert job["lease_id"] == "lease-agy-l4"
        assert job["state"] == "RUNNING"
        assert job["gpu_name"] == "NVIDIA L4"
        assert job["gpu_util_pct"] == pytest.approx(97.0)
        assert job["vram_used_mb"] == pytest.approx(15536.0)
        assert job["vram_total_mb"] == pytest.approx(23034.0)
        assert job["preempted"] is False

        tr = payload["training"]
        assert tr["is_active"] is True
        assert tr["current_epoch"] == 5
        assert tr["total_epochs"] == 10
        assert tr["current_step"] == 3381
        assert tr["total_steps"] == 4510
        assert tr["epoch_progress_pct"] == pytest.approx(75.0, abs=0.2)
        assert tr["overall_progress_pct"] == pytest.approx(47.5, abs=0.2)
        assert tr["throughput"] == "1,191/s"
        assert tr["eta_s"] is not None and tr["eta_s"] >= 0
        assert tr["latest_loss"] == pytest.approx(0.8088)
        assert tr["latest_val_score"] == pytest.approx(0.83393)
        assert tr["latest_val_label"] == "ema r"
        assert tr["best_local_val_score"] == pytest.approx(0.83393)
        assert len(tr["epoch_points"]) == 4
        assert len(tr["step_points"]) >= 2

        briefing = payload["briefing"]
        assert briefing["model_name"] == "v1_hybrid_rope"
        assert briefing["model_params"] == "10.03M"
        assert briefing["architecture_hint"] == "hybrid_rope"
        assert briefing["headline"]
        assert briefing["summary"]
        assert "\u2014" not in briefing["headline"]
        assert " \u2013 " not in briefing["headline"]
        assert "\u2014" not in briefing["summary"]
        assert " \u2013 " not in briefing["summary"]

        mirror = payload["last_mirror"]
        assert mirror is not None
        assert mirror["mirror_id"] == "mir-job-b2a0000907de-000004-26c9e756"
        assert mirror["verified"] is True
        assert mirror["file_count"] == 3

        feed = payload["feed"]
        assert isinstance(feed, list) and 0 < len(feed) <= 30
        for item in feed:
            assert set(item) >= {"id", "timestamp", "kind", "title", "detail", "raw_excerpt"}
            if item["raw_excerpt"] is not None:
                assert len(item["raw_excerpt"]) <= 1500
        kinds = {item["kind"] for item in feed}
        assert "epoch" in kinds
        assert "note" in kinds


def test_web_live_episode_wrap_around_job_isolation_and_preempted_lease_crosscheck(
    sandbox_tmp_dir: Path,
) -> None:
    from weave.web.server import create_web_app

    weave_home = sandbox_tmp_dir / ".weave_wrap"
    paths, _ = _seed_lab(weave_home, "lab-wrap")
    now = datetime.now(UTC)

    db = LabDB(paths.db_path)
    try:
        # Segment A: episode 1 initial run (stale)
        db.insert_turn(
            TurnEvent(
                event_type="session_started",
                lab_id="lab-wrap",
                episode_id=1,
                turn_index=0,
                timestamp=now - timedelta(hours=5),
            )
        )
        _insert_agy_step_update(
            db,
            lab_id="lab-wrap",
            episode_id=1,
            turn_index=1,
            step_type="tool_call",
            step_index=1,
            state="DONE",
            tool_name="run_command",
            parameters={"CommandLine": "weave exec logs job-ep1-old"},
            output=(
                "[split] tag=stale_ep1_old train=100 val=20\n"
                "[ep 01 10/100] loss=9.1000\n"
            ),
            timestamp=now - timedelta(hours=4, minutes=50),
        )
        db.insert_turn(
            TurnEvent(
                event_type="session_completed",
                lab_id="lab-wrap",
                episode_id=1,
                turn_index=2,
                timestamp=now - timedelta(hours=4, minutes=40),
            )
        )

        # Segment B: episode 2 intermediate run (higher episode_id, but stale!)
        db.insert_turn(
            TurnEvent(
                event_type="session_started",
                lab_id="lab-wrap",
                episode_id=2,
                turn_index=0,
                timestamp=now - timedelta(hours=4),
            )
        )
        _insert_agy_step_update(
            db,
            lab_id="lab-wrap",
            episode_id=2,
            turn_index=1,
            step_type="tool_call",
            step_index=1,
            state="DONE",
            tool_name="run_command",
            parameters={"CommandLine": "weave exec logs job-ep2-stale"},
            output=(
                "[split] tag=stale_ep2 train=100 val=20\n"
                "[ep 01 20/100] loss=8.2000\n"
            ),
            timestamp=now - timedelta(hours=3, minutes=50),
        )
        db.insert_turn(
            TurnEvent(
                event_type="session_completed",
                lab_id="lab-wrap",
                episode_id=2,
                turn_index=2,
                timestamp=now - timedelta(hours=3, minutes=40),
            )
        )

        # Segment C: resumed episode 1 session that completed (same-episode restart check)
        db.insert_turn(
            TurnEvent(
                event_type="session_started",
                lab_id="lab-wrap",
                episode_id=1,
                turn_index=0,
                timestamp=now - timedelta(hours=3),
            )
        )
        _insert_agy_step_update(
            db,
            lab_id="lab-wrap",
            episode_id=1,
            turn_index=1,
            step_type="tool_call",
            step_index=1,
            state="DONE",
            tool_name="run_command",
            parameters={"CommandLine": "weave exec logs job-ep1-prior"},
            output=(
                "[split] tag=prior_session_ep1 train=100 val=20\n"
                "[ep 01 30/100] loss=7.3000\n"
            ),
            timestamp=now - timedelta(hours=2, minutes=50),
        )
        db.insert_turn(
            TurnEvent(
                event_type="session_completed",
                lab_id="lab-wrap",
                episode_id=1,
                turn_index=2,
                timestamp=now - timedelta(hours=2, minutes=40),
            )
        )

        # Segment D: current resumed episode 1 session after session_completed
        db.insert_turn(
            TurnEvent(
                event_type="session_started",
                lab_id="lab-wrap",
                episode_id=1,
                turn_index=0,
                timestamp=now - timedelta(hours=1),
            )
        )
        # Earlier preempted job in same session (must NOT leak into active job logs)
        _insert_agy_step_update(
            db,
            lab_id="lab-wrap",
            episode_id=1,
            turn_index=1,
            step_type="tool_call",
            step_index=1,
            state="DONE",
            tool_name="run_command",
            parameters={"CommandLine": "weave exec status job-preempted-1"},
            output=(
                json.dumps(
                    {
                        "job_id": "job-preempted-1",
                        "lease_id": "lease-preempted-1",
                        "backend": "colab",
                        "state": "PREEMPTED",
                        "preempted": True,
                    }
                )
                + "\n--- LOGS ---\n"
                "[split] tag=wrong_preempted_job train=100 val=20\n"
                "[ep 01 50/200] loss=6.6000\n"
            ),
            timestamp=now - timedelta(minutes=45),
        )
        # Current active job in resumed session
        _insert_agy_step_update(
            db,
            lab_id="lab-wrap",
            episode_id=1,
            turn_index=2,
            step_type="tool_call",
            step_index=2,
            state="DONE",
            tool_name="run_command",
            parameters={"CommandLine": "weave exec status job-active-2"},
            output=(
                json.dumps(
                    {
                        "job_id": "job-active-2",
                        "lease_id": "lease-cross-check",
                        "backend": "colab",
                        "state": "RUNNING",
                        "started_at": (now - timedelta(minutes=20)).isoformat(),
                        "heartbeat_at": (now - timedelta(seconds=10)).isoformat(),
                        "preempted": False,
                        "gpu_stats": {
                            "gpu_name": "NVIDIA T4",
                            "gpu_util_pct": 88.0,
                            "vram_used_mb": 10240.0,
                            "vram_total_mb": 15360.0,
                        },
                    }
                )
                + "\n--- LOGS ---\n"
                "[split] tag=current_active_model train=2000 val=400\n"
                "[model] cnn_v2 params=1,200,000 (1.20M)\n"
                "[ep 02 150/200] loss=0.4500 lr=0.0005 rate=900/s el=120.0s\n"
            ),
            timestamp=now - timedelta(minutes=5),
        )
    finally:
        db.close()

    gdb = GlobalLeaseDB(paths.global_leases_db)
    try:
        gdb.insert_lease(
            LeaseRecord(
                lease_id="lease-cross-check",
                lab_id="lab-wrap",
                idempotency_key="lab-wrap:colab:T4:active",
                backend="colab",
                gpu_shape="T4",
                state=LeaseState.ACTIVE,
                worker_ref="colab:vm-t4",
                hard_ttl_s=43200,
                idle_reap_s=300,
                max_budget=15.0,
                estimated_cost=0.5,
                burn_rate_per_hr=1.5,
                created_at=now - timedelta(minutes=20),
                last_activity_at=now - timedelta(seconds=10),
            )
        )
    finally:
        gdb.close()

    ctrl = LabControlServer(
        paths.run_dir / "control.sock",
        on_command=lambda cmd, _p: {"ok": True, "command": cmd, "phase": "research"},
    )
    token = "wrap-around-token"
    headers = {"Authorization": f"Bearer {token}"}
    app = create_web_app(weave_home, token)

    with ctrl.in_thread(), TestClient(app) as client:
        live_active = client.get("/api/labs/lab-wrap/live", headers=headers).json()
        assert live_active["agent"]["episode_id"] == 1
        assert live_active["briefing"]["model_name"] == "current_active_model"
        assert live_active["briefing"]["model_params"] == "1.20M"
        assert live_active["active_job"]["job_id"] == "job-active-2"
        assert live_active["active_job"]["state"] == "RUNNING"
        assert live_active["active_job"]["gpu_util_pct"] == pytest.approx(88.0)
        assert live_active["training"]["latest_loss"] == pytest.approx(0.45)
        assert len(live_active["training"]["step_points"]) == 1

        # Now mark lease-cross-check PREEMPTED in GlobalLeaseDB.
        gdb_upd = GlobalLeaseDB(paths.global_leases_db)
        try:
            gdb_upd.transition_lease(
                "lease-cross-check",
                LeaseState.PREEMPTED,
                terminated_at=now,
            )
        finally:
            gdb_upd.close()

        live_preempted = client.get("/api/labs/lab-wrap/live", headers=headers).json()
        job = live_preempted["active_job"]
        assert job["job_id"] == "job-active-2"
        assert job["state"] == "PREEMPTED"
        assert job["preempted"] is True
        assert job["gpu_util_pct"] is None
        assert job["vram_used_mb"] is None
        assert live_preempted["agent"]["state"] != "training"


def test_web_live_generic_pytorch_logs_nan_safety_and_freehand_api(
    sandbox_tmp_dir: Path,
) -> None:
    from weave.web.server import create_web_app

    weave_home = sandbox_tmp_dir / ".weave_generic"

    # 1. Generic PyTorch log format + NaN/Infinity resilience
    gen_paths, _ = _seed_lab(weave_home, "lab-generic")
    now = datetime.now(UTC)
    db = LabDB(gen_paths.db_path)
    try:
        db.insert_turn(
            TurnEvent(
                event_type="session_started",
                lab_id="lab-generic",
                episode_id=1,
                turn_index=0,
                timestamp=now - timedelta(minutes=10),
            )
        )
        _insert_agy_step_update(
            db,
            lab_id="lab-generic",
            episode_id=1,
            turn_index=1,
            step_type="tool_call",
            step_index=1,
            state="DONE",
            tool_name="run_command",
            parameters={"CommandLine": "weave exec status job-generic-1"},
            output=(
                '{"job_id":"job-generic-1","backend":"colab","state":"RUNNING",'
                '"gpu_stats":{"gpu_name":"NVIDIA T4","gpu_util_pct":NaN,'
                '"vram_used_mb":Infinity,"vram_total_mb":15360.0}}\n'
                "--- LOGS ---\n"
                "model=resnet_1d params=2,500,000\n"
                "Epoch 1/5 step 50/200 loss=nan lr=inf\n"
                "Epoch 2/5 step 100/200 loss=0.512\n"
                "ep 2/5 | loss=0.490 val_r=0.71 tr=45.0s val=5.0s\n"
            ),
            timestamp=now - timedelta(minutes=2),
        )
    finally:
        db.close()

    # 2. freehand_api graceful degradation (assistant_turn + 400-char truncated tool_result)
    fh_paths, _ = _seed_lab(weave_home, "lab-freehand-api")
    fh_db = LabDB(fh_paths.db_path)
    try:
        fh_db.insert_turn(
            TurnEvent(
                event_type="session_started",
                lab_id="lab-freehand-api",
                episode_id=1,
                turn_index=0,
                timestamp=now - timedelta(minutes=5),
            )
        )
        fh_db.insert_turn(
            TurnEvent(
                event_type="assistant_turn",
                lab_id="lab-freehand-api",
                episode_id=1,
                turn_index=1,
                message="Launching training script on Colab worker.",
                data={"tokens_in": 400, "tokens_out": 80},
                timestamp=now - timedelta(minutes=4),
            )
        )
        fh_db.insert_turn(
            TurnEvent(
                event_type="tool_result",
                lab_id="lab-freehand-api",
                episode_id=1,
                turn_index=2,
                message=("x" * 400),
                data={"tool_name": "bash", "tool_call_id": "call_fh_1"},
                timestamp=now - timedelta(minutes=3),
            )
        )
    finally:
        fh_db.close()

    gdb = GlobalLeaseDB(fh_paths.global_leases_db)
    try:
        gdb.insert_lease(
            LeaseRecord(
                lease_id="lease-fh-active",
                lab_id="lab-freehand-api",
                idempotency_key="lab-fh:colab:T4:1",
                backend="colab",
                gpu_shape="T4",
                state=LeaseState.ACTIVE,
                worker_ref="colab:vm-fh",
                hard_ttl_s=43200,
                idle_reap_s=300,
                max_budget=15.0,
                estimated_cost=0.0,
                burn_rate_per_hr=1.5,
                created_at=now - timedelta(minutes=15),
                last_activity_at=now - timedelta(minutes=1),
            )
        )
    finally:
        gdb.close()

    token = "generic-fh-token"
    headers = {"Authorization": f"Bearer {token}"}
    app = create_web_app(weave_home, token)

    with TestClient(app) as client:
        gen_resp = client.get("/api/labs/lab-generic/live", headers=headers)
        assert gen_resp.status_code == 200
        # Ensure strict JSON without NaN/Infinity
        json.dumps(gen_resp.json(), allow_nan=False)
        gen = gen_resp.json()
        _assert_all_floats_finite(gen)

        assert gen["active_job"]["gpu_util_pct"] is None
        assert gen["active_job"]["vram_used_mb"] is None
        assert gen["active_job"]["vram_total_mb"] == pytest.approx(15360.0)
        assert gen["training"]["current_epoch"] == 2
        assert gen["training"]["total_epochs"] == 5
        assert gen["training"]["current_step"] == 100
        assert gen["training"]["total_steps"] == 200
        assert gen["training"]["epoch_progress_pct"] == pytest.approx(100.0)
        assert gen["training"]["latest_loss"] == pytest.approx(0.490)
        assert gen["training"]["latest_val_score"] == pytest.approx(0.71)

        fh_resp = client.get("/api/labs/lab-freehand-api/live", headers=headers)
        assert fh_resp.status_code == 200
        fh = fh_resp.json()
        _assert_all_floats_finite(fh)
        assert fh["active_job"] is None
        assert fh["compute"]["active_leases"] >= 1
        assert fh["agent"]["episode_id"] == 1
        assert isinstance(fh["feed"], list) and len(fh["feed"]) >= 1


def test_web_live_mode_ro_does_not_block_on_begin_immediate_write_lock(
    sandbox_tmp_dir: Path,
) -> None:
    from weave.web.server import create_web_app

    weave_home = sandbox_tmp_dir / ".weave_ro_lock"
    paths, _ = _seed_lab(weave_home, "lab-ro")
    token = "ro-lock-token"
    headers = {"Authorization": f"Bearer {token}"}
    app = create_web_app(weave_home, token)

    lab_lock_conn = sqlite3.connect(str(paths.db_path), isolation_level=None, timeout=10.0)
    lease_lock_conn = sqlite3.connect(
        str(paths.global_leases_db),
        isolation_level=None,
        timeout=10.0,
    )
    try:
        lab_lock_conn.execute("BEGIN IMMEDIATE")
        lease_lock_conn.execute("BEGIN IMMEDIATE")

        with TestClient(app) as client:
            resp = client.get("/api/labs/lab-ro/live", headers=headers)
            assert resp.status_code == 200
            payload = resp.json()
            assert payload["lab_id"] == "lab-ro"
            assert payload["compute"]["recorded_used"] == pytest.approx(3.5)
    finally:
        if lab_lock_conn.in_transaction:
            lab_lock_conn.execute("ROLLBACK")
        lab_lock_conn.close()
        if lease_lock_conn.in_transaction:
            lease_lock_conn.execute("ROLLBACK")
        lease_lock_conn.close()


@pytest.mark.parametrize("duration_seconds", [1e12, 1e20])
def test_web_live_schedule_duration_overflow_does_not_crash(
    sandbox_tmp_dir: Path,
    duration_seconds: float,
) -> None:
    from weave.web.server import create_web_app

    weave_home = sandbox_tmp_dir / f".w_so_{int(duration_seconds > 1e15)}"
    paths, _ = _seed_lab(weave_home, "lab-so")
    now = datetime.now(UTC)

    db = LabDB(paths.db_path)
    try:
        db.insert_turn(
            TurnEvent(
                event_type="session_started",
                lab_id="lab-so",
                episode_id=1,
                turn_index=0,
                timestamp=now - timedelta(minutes=2),
            )
        )
        _insert_agy_step_update(
            db,
            lab_id="lab-so",
            episode_id=1,
            turn_index=1,
            step_type="tool_call",
            step_index=1,
            state="ACTIVE",
            tool_name="schedule",
            parameters={
                "DurationSeconds": duration_seconds,
                "Prompt": "Check remote job later",
            },
            timestamp=now - timedelta(seconds=10),
        )
    finally:
        db.close()

    ctrl = LabControlServer(
        paths.run_dir / "control.sock",
        on_command=lambda cmd, _p: {"ok": True, "command": cmd, "phase": "research"},
    )
    token = "sched-overflow-token"
    headers = {"Authorization": f"Bearer {token}"}
    app = create_web_app(weave_home, token)

    with ctrl.in_thread(), TestClient(app) as client:
        resp = client.get("/api/labs/lab-so/live", headers=headers)
        assert resp.status_code == 200
        payload = resp.json()
        _assert_all_floats_finite(payload)
        assert payload["agent"]["next_check_at"] is None
        assert payload["agent"]["next_check_label"] is None


def test_web_live_task_agnostic_parsers_and_mirror_telemetry_security(
    sandbox_tmp_dir: Path,
) -> None:
    from weave.web.api import _parse_training_telemetry

    now = datetime.now(UTC)

    # 1. Step-only LLM pretraining (lower-is-better val_bpb, no epochs)
    llm_policy = CampaignPolicy(
        lab_id="lab-llm",
        task_name="lm_pretrain",
        primary_metric="val_bpb",
        higher_is_better=False,
        reference_score=0.80,
    )
    llm_outputs = [
        {
            "row_id": 1,
            "timestamp": now,
            "tool_name": "run_command",
            "parameters": {"CommandLine": "weave exec logs job-llm"},
            "output": (
                "step 500/10000 | loss=2.4510 | val_bpb=0.9412 | lr=3.0e-4\n"
                "step 1000/10000 | loss=2.1040 | val_bpb=0.8825 | lr=2.8e-4\n"
            ),
        }
    ]
    llm_training, _ = _parse_training_telemetry(
        llm_outputs,
        {"job_id": "job-llm", "state": "RUNNING"},
        llm_policy,
        {},
    )
    assert llm_training["x_axis_unit"] == "step"
    assert llm_training["x_axis_label"] == "Step"
    assert llm_training["higher_is_better"] is False
    assert llm_training["current_epoch"] is None
    assert llm_training["current_step"] == 1000
    assert llm_training["total_steps"] == 10000
    assert llm_training["overall_progress_pct"] == pytest.approx(10.0)
    assert llm_training["latest_val_score"] == pytest.approx(0.8825)
    assert llm_training["best_local_val_score"] == pytest.approx(0.8825)
    assert len(llm_training["val_points"]) == 2
    assert len(llm_training["step_points"]) == 2

    # 2. GBDT LightGBM/XGBoost bracketed rounds (AUROC, higher-is-better)
    gbdt_policy = CampaignPolicy(
        lab_id="lab-gbdt",
        task_name="tabular_cls",
        primary_metric="roc_auc",
        higher_is_better=True,
    )
    gbdt_outputs = [
        {
            "row_id": 2,
            "timestamp": now,
            "tool_name": "run_command",
            "parameters": {"CommandLine": "weave exec logs job-gbdt"},
            "output": (
                "[50]\ttraining's binary_logloss: 0.4210\tvalid_0's auc: 0.8615\n"
                "[100]\ttraining's binary_logloss: 0.3120\tvalid_0's auc: 0.9042\n"
            ),
        }
    ]
    gbdt_training, _ = _parse_training_telemetry(
        gbdt_outputs,
        {"job_id": "job-gbdt", "state": "RUNNING"},
        gbdt_policy,
        {},
    )
    assert gbdt_training["x_axis_unit"] == "round"
    assert gbdt_training["x_axis_label"] == "Round"
    assert gbdt_training["current_step"] == 100
    assert gbdt_training["latest_loss"] == pytest.approx(0.3120)
    assert gbdt_training["latest_val_score"] == pytest.approx(0.9042)
    assert gbdt_training["best_local_val_score"] == pytest.approx(0.9042)
    assert len(gbdt_training["val_points"]) == 2

    # 3. Validation-only epoch summaries with custom policy metric (no loss on summary line)
    custom_policy = CampaignPolicy(
        lab_id="lab-custom",
        task_name="segmentation",
        primary_metric="organ.custom_dice_score",
        higher_is_better=True,
    )
    custom_outputs = [
        {
            "row_id": 3,
            "timestamp": now,
            "tool_name": "run_command",
            "parameters": {"CommandLine": "weave exec logs job-seg"},
            "output": (
                "Epoch 1/5 | val_custom_dice_score=0.7125\n"
                "Epoch 2/5 | val_custom_dice_score=0.7850\n"
            ),
        }
    ]
    custom_training, _ = _parse_training_telemetry(
        custom_outputs,
        {"job_id": "job-seg", "state": "RUNNING"},
        custom_policy,
        {},
    )
    assert custom_training["x_axis_unit"] == "epoch"
    assert custom_training["current_epoch"] == 2
    assert custom_training["total_epochs"] == 5
    assert custom_training["latest_loss"] is None
    assert custom_training["latest_val_score"] == pytest.approx(0.7850)
    assert custom_training["latest_val_label"] == "val custom dice score"
    assert len(custom_training["val_points"]) == 2

    # 4. Verified mirror checkpoint.json merges newer epoch past stdout logs, and blocks symlinks
    weave_home = sandbox_tmp_dir / ".w_mirror_merge"
    paths, _ = _seed_lab(weave_home, "lab-merge")
    snap_dir = paths.lab_home / "mirrors" / "job-m1" / "snap_000003"
    snap_dir.mkdir(parents=True, exist_ok=True)
    (snap_dir / "checkpoint.json").write_text(
        json.dumps(
            {
                "tag": "v4_rc_equiv_hybrid",
                "n_params": 12414817,
                "model_config": {"arch": "hybrid_rope"},
                "train_args": {"epochs": 9},
                "history": [
                    {
                        "epoch": 1,
                        "train_loss": 1.5838,
                        "chosen_source": "ema",
                        "val_metrics": {"pearson_r": 0.84102},
                        "train_s": 2917.4,
                    },
                    {
                        "epoch": 2,
                        "train_loss": 1.1388,
                        "chosen_source": "ema",
                        "val_metrics": {"pearson_r": 0.84976},
                        "train_s": 2904.0,
                    },
                    {
                        "epoch": 3,
                        "train_loss": 1.0207,
                        "chosen_source": "ema",
                        "val_metrics": {"pearson_r": 0.85471},
                        "train_s": 2890.0,
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    mirror_rec = CheckpointMirrorRecord(
        mirror_id="mir-job-m1-000003",
        lab_id="lab-merge",
        job_id="job-m1",
        lease_id="lease-1",
        remote_path="/content/ckpts",
        local_path=str(paths.lab_home / "worktree" / "ckpts"),
        snapshot_path=str(snap_dir),
        manifest_sha256="abc123",
        total_bytes=1024,
        file_count=1,
        verified=True,
        synced_at=now,
    )
    log_outputs = [
        {
            "row_id": 4,
            "timestamp": now,
            "tool_name": "run_command",
            "parameters": {"CommandLine": "weave exec logs job-m1"},
            "output": (
                "[ep 01 4508/4510] loss=1.2785 lr=1.98e-03 rate=791/s el=2917s\n"
                "ep 01/09 | loss=1.5838 | ema r=0.84102 | tr=2917s val=280s\n"
                "ep 02/09 | loss=1.1388 | ema r=0.84976 | tr=2904s val=265s\n"
            ),
        }
    ]
    genomics_policy = CampaignPolicy(
        lab_id="lab-merge",
        task_name="seq2function",
        primary_metric="fragment_all.pearson_r",
        higher_is_better=True,
        reference_score=0.85994,
    )
    merged_training, merged_meta = _parse_training_telemetry(
        log_outputs,
        {"job_id": "job-m1", "state": "RUNNING"},
        genomics_policy,
        {},
        paths=paths,
        mirrors=[mirror_rec],
    )
    assert merged_training["source"] == "logs+mirror"
    assert merged_training["current_epoch"] == 3
    assert merged_training["total_epochs"] == 9
    assert merged_training["current_step"] is None
    assert merged_training["total_steps"] is None
    assert merged_training["latest_loss"] == pytest.approx(1.0207)
    assert merged_training["latest_val_score"] == pytest.approx(0.85471)
    assert merged_training["latest_val_label"] == "ema r"
    assert len(merged_training["val_points"]) == 3
    assert merged_meta["model_name"] == "v4_rc_equiv_hybrid"
    assert merged_meta["model_params"] == "12.41M"

    # 5. Security: symlink outside mirrors_dir, sealed_dir target, unverified mirror,
    # and stale mirror without active_job must ALL be strictly rejected.
    outside = sandbox_tmp_dir / "outside_secret.json"
    outside.write_text(
        json.dumps({"history": [{"epoch": 99, "train_loss": 0.01, "val_score": 0.99}]}),
        encoding="utf-8",
    )
    evil_snap = paths.mirrors_dir / "job-evil" / "snap_1"
    evil_snap.mkdir(parents=True, exist_ok=True)
    (evil_snap / "checkpoint.json").symlink_to(outside)
    evil_mirror = CheckpointMirrorRecord(
        mirror_id="mir-evil-1",
        lab_id="lab-merge",
        job_id="job-evil",
        lease_id="lease-2",
        remote_path="/content/evil",
        local_path=str(evil_snap),
        snapshot_path=str(evil_snap),
        manifest_sha256="deadbeef",
        total_bytes=128,
        file_count=1,
        verified=True,
        synced_at=now,
    )
    evil_training, _ = _parse_training_telemetry(
        [],
        {"job_id": "job-evil", "state": "RUNNING"},
        genomics_policy,
        {},
        paths=paths,
        mirrors=[evil_mirror],
    )
    assert evil_training["source"] == "none"
    assert evil_training["epoch_points"] == []
    assert evil_training["val_points"] == []

    # Sealed dir path must never be readable as a mirror snapshot
    sealed_fake = paths.sealed_dir / "fake_snap"
    sealed_fake.mkdir(parents=True, exist_ok=True)
    (sealed_fake / "checkpoint.json").write_text(
        json.dumps({"history": [{"epoch": 5, "train_loss": 0.1, "val_score": 0.98}]}),
        encoding="utf-8",
    )
    sealed_mirror = CheckpointMirrorRecord(
        mirror_id="mir-sealed",
        lab_id="lab-merge",
        job_id="job-sealed",
        lease_id="lease-3",
        remote_path="/content/s",
        local_path=str(sealed_fake),
        snapshot_path=str(sealed_fake),
        manifest_sha256="sealed",
        total_bytes=128,
        file_count=1,
        verified=True,
        synced_at=now,
    )
    sealed_training, _ = _parse_training_telemetry(
        [],
        {"job_id": "job-sealed", "state": "RUNNING"},
        genomics_policy,
        {},
        paths=paths,
        mirrors=[sealed_mirror],
    )
    assert sealed_training["source"] == "none"

    # Unverified mirror must be ignored
    unverified_mirror = mirror_rec.model_copy(update={"verified": False, "mirror_id": "mir-unv"})
    unv_training, _ = _parse_training_telemetry(
        [],
        {"job_id": "job-m1", "state": "RUNNING"},
        genomics_policy,
        {},
        paths=paths,
        mirrors=[unverified_mirror],
    )
    assert unv_training["source"] == "none"

    # Resumed job inherits verified mirror history when its command/logs match remote_path,
    # while an unrelated new model with a different remote_path does NOT inherit it.
    resumed_mirror = mirror_rec.model_copy(
        update={"remote_path": "/content/weave_ckpts/v4_rc_equiv_hybrid"}
    )
    resumed_training, _ = _parse_training_telemetry(
        [
            {
                "row_id": 10,
                "timestamp": now,
                "tool_name": "run_command",
                "parameters": {
                    "CommandLine": (
                        "weave exec --detach -- python3 train.py "
                        "--output-dir /content/weave_ckpts/v4_rc_equiv_hybrid"
                    )
                },
                "output": (
                    "Detached job started: job_id=job-resumed-2 backend=colab state=RUNNING\n"
                    "[resume] Loading state from "
                    "/content/weave_ckpts/v4_rc_equiv_hybrid/resume_state.pt\n"
                ),
            }
        ],
        {"job_id": "job-resumed-2", "state": "RUNNING"},
        genomics_policy,
        {},
        paths=paths,
        mirrors=[resumed_mirror],
    )
    assert resumed_training["source"] == "mirror"
    assert resumed_training["current_epoch"] == 3
    assert resumed_training["latest_val_score"] == pytest.approx(0.85471)

    unrelated_training, _ = _parse_training_telemetry(
        [
            {
                "row_id": 11,
                "timestamp": now,
                "tool_name": "run_command",
                "parameters": {
                    "CommandLine": (
                        "weave exec --detach -- python3 train.py "
                        "--output-dir /content/weave_ckpts/v5_brand_new"
                    )
                },
                "output": "Detached job started: job_id=job-v5-new backend=colab state=RUNNING\n",
            }
        ],
        {"job_id": "job-v5-new", "state": "RUNNING"},
        genomics_policy,
        {},
        paths=paths,
        mirrors=[resumed_mirror],
    )
    assert unrelated_training["source"] == "none"

    # Stale mirror from an earlier episode must be ignored when active_job is None
    stale_mirror = mirror_rec.model_copy(
        update={"synced_at": now - timedelta(hours=3), "mirror_id": "mir-stale"}
    )
    stale_training, _ = _parse_training_telemetry(
        [],
        None,
        genomics_policy,
        {},
        paths=paths,
        mirrors=[stale_mirror],
        episode_start_ts=now - timedelta(minutes=5),
    )
    assert stale_training["source"] == "none"


def test_web_live_task_agnostic_end_to_end_and_redos_hardening(
    sandbox_tmp_dir: Path,
) -> None:
    import time

    from weave.web.api import _parse_training_telemetry
    from weave.web.server import create_web_app

    now = datetime.now(UTC)

    # 1. ReDoS timing guard + false-positive guards (val_loss vs train_loss, LoRA r=16, job-1/10)
    adversarial_line = "Epoch 1/5 step 1/100 " * 250 + "no_loss_here"
    t0 = time.monotonic()
    adv_training, _ = _parse_training_telemetry(
        [
            {
                "row_id": 1,
                "timestamp": now,
                "tool_name": "run_command",
                "parameters": {"CommandLine": "weave exec logs job-1"},
                "output": (
                    adversarial_line
                    + "\n"
                    + "Epoch 1/5 step 10/100 loss=0.80 r=16\rEpoch 1/5 step 20/100 loss=0.65 r=16\n"
                    + "Epoch 1/5 | val loss: 0.42 | train_acc=0.95 | val_acc=0.82\n"
                ),
            },
            {
                "row_id": 2,
                "timestamp": now,
                "tool_name": "run_command",
                "parameters": {"CommandLine": "weave exec logs job-10"},
                "output": "Epoch 9/9 | loss=0.01 | val_acc=0.99\n",
            },
        ],
        {"job_id": "job-1", "state": "RUNNING"},
        CampaignPolicy(lab_id="lab-adv", task_name="cls", primary_metric="accuracy"),
        {},
    )
    elapsed_s = time.monotonic() - t0
    assert elapsed_s < 0.25, f"Parser took {elapsed_s:.3f}s on adversarial line (ReDoS risk)"
    assert adv_training["current_epoch"] == 1  # Did NOT pull in job-10's Epoch 9
    assert len(adv_training["step_points"]) == 2  # Split \r tqdm line into 2 steps
    # Must NOT misread val loss: 0.42 as train loss, or train_acc / LoRA r=16 as val metric
    assert adv_training["latest_loss"] == pytest.approx(0.65)
    assert adv_training["latest_val_score"] == pytest.approx(0.82)
    assert adv_training["latest_val_label"] == "val acc"

    # 2. XGBoost multi-metric line prefers policy.primary_metric alias (roc_auc -> auc) over logloss
    xgb_training, _ = _parse_training_telemetry(
        [
            {
                "row_id": 3,
                "timestamp": now,
                "tool_name": "run_command",
                "parameters": {"CommandLine": "weave exec logs job-xgb"},
                "output": (
                    "[0]\ttrain-logloss:0.610\tvalidation_0-logloss:0.625\tvalidation_0-auc:0.842\n"
                    "[50]\ttrain-logloss:0.315\tvalidation_0-logloss:0.390\tvalidation_0-auc:0.918\n"
                ),
            }
        ],
        {"job_id": "job-xgb", "state": "RUNNING"},
        CampaignPolicy(lab_id="lab-xgb", task_name="tab", primary_metric="roc_auc"),
        {},
    )
    assert xgb_training["x_axis_unit"] == "round"
    assert xgb_training["latest_loss"] == pytest.approx(0.315)
    assert xgb_training["latest_val_score"] == pytest.approx(0.918)
    assert xgb_training["latest_val_label"] == "val auc"

    # 3. 0-indexed epochs compute non-colliding progress_x and overall_progress_pct
    zero_ep_training, _ = _parse_training_telemetry(
        [
            {
                "row_id": 4,
                "timestamp": now,
                "tool_name": "run_command",
                "parameters": {"CommandLine": "weave exec logs job-z0"},
                "output": (
                    "Epoch 0/4 step 50/100 loss=1.50\n"
                    "Epoch 0/4 | loss=1.20 | val_acc=0.72\n"
                    "Epoch 1/4 step 50/100 loss=0.90\n"
                ),
            }
        ],
        {"job_id": "job-z0", "state": "RUNNING"},
        CampaignPolicy(lab_id="lab-z0", task_name="cls", primary_metric="accuracy"),
        {},
    )
    assert zero_ep_training["step_points"][0]["progress_x"] == pytest.approx(0.5)
    assert zero_ep_training["step_points"][1]["progress_x"] == pytest.approx(1.5)
    assert zero_ep_training["overall_progress_pct"] == pytest.approx(37.5)
    assert zero_ep_training["latest_loss"] == pytest.approx(0.90)

    # 4. HF Trainer metrics.jsonl with fractional epochs + eval lines stays unified on step axis
    weave_home = sandbox_tmp_dir / ".w_e2e_agnostic"
    hf_paths, _ = _seed_lab(weave_home, "lab-hf-jsonl")
    hf_snap = hf_paths.mirrors_dir / "job-hf" / "snap_1"
    hf_snap.mkdir(parents=True, exist_ok=True)
    (hf_snap / "metrics.jsonl").write_text(
        "\n".join(
            [
                json.dumps({"epoch": 0.25, "step": 100, "loss": 1.85, "lr": 5e-5}),
                json.dumps({"epoch": 0.5, "step": 200, "loss": 1.42, "lr": 4e-5}),
                json.dumps({"epoch": 1.0, "step": 400, "eval_accuracy": 0.865, "eval_loss": 0.91}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    hf_mirror = CheckpointMirrorRecord(
        mirror_id="mir-hf-1",
        lab_id="lab-hf-jsonl",
        job_id="job-hf",
        lease_id="lease-hf",
        remote_path="/content/hf",
        local_path=str(hf_paths.worktree_dir / "hf"),
        snapshot_path=str(hf_snap),
        manifest_sha256="hf123",
        total_bytes=256,
        file_count=1,
        verified=True,
        synced_at=now,
    )
    hf_training, _ = _parse_training_telemetry(
        [],
        {"job_id": "job-hf", "state": "RUNNING"},
        CampaignPolicy(lab_id="lab-hf-jsonl", task_name="nlp", primary_metric="accuracy"),
        {},
        paths=hf_paths,
        mirrors=[hf_mirror],
    )
    assert hf_training["source"] == "mirror"
    assert hf_training["x_axis_unit"] == "step"
    assert len(hf_training["step_points"]) == 2
    assert len(hf_training["val_points"]) == 1
    assert hf_training["val_points"][0]["x"] == pytest.approx(400.0)
    assert hf_training["latest_val_score"] == pytest.approx(0.865)

    # 5. Non-training bash output in fallback scan (active_job is None) must not false-match
    noise_training, _ = _parse_training_telemetry(
        [
            {
                "row_id": 5,
                "timestamp": now,
                "tool_name": "run_command",
                "parameters": {"CommandLine": "pip list"},
                "output": "[1] 48291\nStep 1: installing dependencies\n",
            }
        ],
        None,
        CampaignPolicy(lab_id="lab-noise", task_name="cls", primary_metric="accuracy"),
        {},
    )
    assert noise_training["source"] == "none"
    assert noise_training["step_points"] == []
    assert noise_training["val_points"] == []

    # 6. Full HTTP GET /api/labs/{id}/live e2e tests exercising _build_curated_feed & briefing
    #    on step-only LLM runs (epoch=None) and val-only epoch runs (loss=None) with zero 500s.
    llm_paths, _ = _seed_lab(weave_home, "lab-e2e-llm")
    val_only_paths, _ = _seed_lab(weave_home, "lab-e2e-valonly")

    llm_db = LabDB(llm_paths.db_path)
    try:
        llm_db.insert_turn(
            TurnEvent(
                event_type="session_started",
                lab_id="lab-e2e-llm",
                episode_id=1,
                turn_index=0,
                timestamp=now - timedelta(minutes=5),
            )
        )
        _insert_agy_step_update(
            llm_db,
            lab_id="lab-e2e-llm",
            episode_id=1,
            turn_index=1,
            step_type="tool_call",
            step_index=1,
            state="DONE",
            tool_name="run_command",
            parameters={"CommandLine": "weave exec status job-llm-e2e"},
            output=(
                '{"job_id":"job-llm-e2e","backend":"colab","state":"RUNNING"}\n'
                "--- LOGS ---\n"
                "step 500/10000 | loss=2.45 | val_bpb=0.94 | lr=3.0e-4\n"
                "step 1000/10000 | loss=2.10 | val_bpb=0.88 | lr=2.8e-4\n"
            ),
            timestamp=now - timedelta(minutes=1),
        )
    finally:
        llm_db.close()

    vo_db = LabDB(val_only_paths.db_path)
    try:
        vo_db.insert_turn(
            TurnEvent(
                event_type="session_started",
                lab_id="lab-e2e-valonly",
                episode_id=1,
                turn_index=0,
                timestamp=now - timedelta(minutes=5),
            )
        )
        _insert_agy_step_update(
            vo_db,
            lab_id="lab-e2e-valonly",
            episode_id=1,
            turn_index=1,
            step_type="tool_call",
            step_index=1,
            state="DONE",
            tool_name="run_command",
            parameters={"CommandLine": "weave exec status job-vo-e2e"},
            output=(
                '{"job_id":"job-vo-e2e","backend":"colab","state":"RUNNING"}\n'
                "--- LOGS ---\n"
                "Epoch 1/5 | val_dice=0.712\n"
                "Epoch 2/5 | val_dice=0.785\n"
            ),
            timestamp=now - timedelta(minutes=1),
        )
    finally:
        vo_db.close()

    token = "e2e-agnostic-token"
    headers = {"Authorization": f"Bearer {token}"}
    app = create_web_app(weave_home, token)
    with TestClient(app) as client:
        r_llm = client.get("/api/labs/lab-e2e-llm/live", headers=headers)
        assert r_llm.status_code == 200
        d_llm = r_llm.json()
        _assert_all_floats_finite(d_llm)
        assert d_llm["training"]["x_axis_unit"] == "step"
        assert any(item["kind"] == "step" and "1,000" in item["title"] for item in d_llm["feed"])
        assert "val bpb" in d_llm["briefing"]["summary"].lower()

        r_vo = client.get("/api/labs/lab-e2e-valonly/live", headers=headers)
        assert r_vo.status_code == 200
        d_vo = r_vo.json()
        _assert_all_floats_finite(d_vo)
        assert d_vo["training"]["latest_loss"] is None
        assert d_vo["training"]["latest_val_score"] == pytest.approx(0.785)
        assert any(
            item["kind"] == "epoch" and "val dice" in item["detail"]
            for item in d_vo["feed"]
        )


def test_web_live_phase_named_logs_and_stale_unpolled_job_suppression(
    sandbox_tmp_dir: Path,
) -> None:
    """Phase-named continuation logs parse smoothly and stale unpolled jobs don't shadow them."""
    from weave.web.server import create_web_app

    weave_home = sandbox_tmp_dir / ".weave"
    now = datetime.now(UTC)

    paths, _ = _seed_lab(weave_home, "lab-phases")
    # Record a terminated Colab lease so stale unpolled colab jobs know no live VM remains
    gdb = GlobalLeaseDB(paths.global_leases_db)
    try:
        gdb.insert_lease(
            LeaseRecord(
                lease_id="lease-l4-done",
                lab_id="lab-phases",
                idempotency_key="lab-phases:colab:L4:lease-l4-done",
                backend="colab",
                gpu_shape="L4",
                state=LeaseState.TERMINATED,
                hard_ttl_s=3600,
                idle_reap_s=900,
                max_budget=20.0,
                estimated_cost=5.0,
                burn_rate_per_hr=2.73,
                created_at=now - timedelta(hours=2),
                last_activity_at=now - timedelta(minutes=5),
                terminated_at=now - timedelta(minutes=2),
            )
        )
    finally:
        gdb.close()

    db = LabDB(paths.db_path)
    try:
        db.insert_turn(
            TurnEvent(
                event_type="session_started",
                lab_id="lab-phases",
                episode_id=1,
                turn_index=0,
                timestamp=now - timedelta(hours=2),
            )
        )
        # Earlier detached job that was never polled for status (stale RUNNING with lease_id=None)
        _insert_agy_step_update(
            db,
            lab_id="lab-phases",
            episode_id=1,
            turn_index=1,
            step_type="tool_call",
            step_index=1,
            state="DONE",
            tool_name="run_command",
            parameters={"CommandLine": "weave exec --backend colab --detach -- python3 noop.py"},
            output="Detached job started: job_id=job-stale-001 backend=colab state=RUNNING\n",
            timestamp=now - timedelta(hours=1, minutes=50),
        )
        # Newer multi-phase full-data continuation job with phase-named logs
        _insert_agy_step_update(
            db,
            lab_id="lab-phases",
            episode_id=1,
            turn_index=2,
            step_type="tool_call",
            step_index=2,
            state="DONE",
            tool_name="run_command",
            parameters={"CommandLine": "weave exec status job-phase-002"},
            output=(
                '{"job_id":"job-phase-002","lease_id":"lease-l4-done","backend":"colab",'
                '"state":"SUCCEEDED","heartbeat_at":"2026-12-13T16:10:04Z"}\n'
                "--- LOGS ---\n"
                "  [phase1_catchup  662/2651] loss=1.0511 lr=1.26e-03 rate=904/s el=375s\n"
                "  [phase1_catchup 2648/2651] loss=0.9585 lr=1.17e-03 rate=914/s el=1483s\n"
                "[done phase1_catchup] loss=0.9919 lr=1.17e-03 tr=1485s (0.91k/s)\n"
                "  [phase2_uniform_1 1509/6036] loss=0.9361 lr=1.04e-03 rate=919/s el=841s\n"
                "[done phase2_uniform_1] loss=0.9068 lr=4.83e-04 tr=3372s (0.92k/s)\n"
                "  [phase2_uniform_2 4527/6036] loss=0.8365 lr=7.16e-05 rate=917/s el=2528s\n"
                "[done phase2_uniform_2] loss=0.8423 lr=4.00e-05 tr=3373s (0.92k/s)\n"
            ),
            timestamp=now - timedelta(minutes=5),
        )
    finally:
        db.close()

    token = "phase-test-tok"
    app = create_web_app(weave_home, token)
    with TestClient(app) as client:
        resp = client.get("/api/labs/lab-phases/live", headers={"Authorization": f"Bearer {token}"})
        assert resp.status_code == 200
        payload = resp.json()
        _assert_all_floats_finite(payload)
        assert payload["active_job"]["job_id"] == "job-phase-002"
        tr = payload["training"]
        assert tr["source"] == "logs"
        assert tr["x_axis_unit"] == "phase"
        assert tr["x_axis_label"] == "Phase"
        assert len(tr["step_points"]) == 4
        assert len(tr["epoch_points"]) == 3
        assert tr["step_points"][0]["progress_x"] < tr["step_points"][-1]["progress_x"]
        assert tr["epoch_points"][0]["phase_label"] == "phase1_catchup"
        assert tr["epoch_points"][2]["phase_label"] == "phase2_uniform_2"
        assert tr["latest_loss"] == pytest.approx(0.8423)
        # Completed multi-phase job sets total_epochs = len(phase_order) and uses "Phase" in copy
        assert tr["total_epochs"] == 3
        assert "Phase" in payload["briefing"]["summary"]
        assert "Epoch" not in payload["briefing"]["summary"]


def test_web_live_active_lease_superseding_and_live_multiphase_total_unknown(
    sandbox_tmp_dir: Path,
) -> None:
    """ACTIVE leases suppress stale/reused remote jobs and omit live multi-phase total_epochs."""
    from weave.web.api import _decision_map_by_eval
    from weave.web.server import create_web_app

    weave_home = sandbox_tmp_dir / ".weave"
    now = datetime.now(UTC)

    paths, _ = _seed_lab(weave_home, "lab-active-phases")
    gdb = GlobalLeaseDB(paths.global_leases_db)
    try:
        gdb.insert_lease(
            LeaseRecord(
                lease_id="lease-l4-active",
                lab_id="lab-active-phases",
                idempotency_key="lab-active-phases:colab:L4:lease-l4-active",
                backend="colab",
                gpu_shape="L4",
                state=LeaseState.ACTIVE,
                hard_ttl_s=3600,
                idle_reap_s=900,
                max_budget=20.0,
                estimated_cost=1.0,
                burn_rate_per_hr=2.73,
                created_at=now - timedelta(minutes=30),
                last_activity_at=now - timedelta(seconds=10),
            )
        )
    finally:
        gdb.close()

    db = LabDB(paths.db_path)
    try:
        db.insert_turn(
            TurnEvent(
                event_type="session_started",
                lab_id="lab-active-phases",
                episode_id=1,
                turn_index=0,
                timestamp=now - timedelta(minutes=30),
            )
        )
        # 1. Stale unpolled remote job (lease_id=None, RUNNING) while lease is ACTIVE
        _insert_agy_step_update(
            db,
            lab_id="lab-active-phases",
            episode_id=1,
            turn_index=1,
            step_type="tool_call",
            step_index=1,
            state="DONE",
            tool_name="run_command",
            parameters={"CommandLine": "weave exec --backend colab --detach -- python3 old1.py"},
            output="Detached job started: job_id=job-unpolled-1 backend=colab state=RUNNING\n",
            timestamp=now - timedelta(minutes=25),
        )
        # 2. Earlier job on the SAME reused lease that was never polled to completion
        _insert_agy_step_update(
            db,
            lab_id="lab-active-phases",
            episode_id=1,
            turn_index=2,
            step_type="tool_call",
            step_index=2,
            state="DONE",
            tool_name="run_command",
            parameters={"CommandLine": "weave exec status job-reused-old"},
            output=(
                '{"job_id":"job-reused-old","lease_id":"lease-l4-active","backend":"colab",'
                '"state":"RUNNING","heartbeat_at":"2026-12-13T16:00:00Z"}\n'
            ),
            timestamp=now - timedelta(minutes=20),
        )
        # 3. Newer STILL-RUNNING multi-phase job on the same ACTIVE lease
        _insert_agy_step_update(
            db,
            lab_id="lab-active-phases",
            episode_id=1,
            turn_index=3,
            step_type="tool_call",
            step_index=3,
            state="DONE",
            tool_name="run_command",
            parameters={"CommandLine": "weave exec status job-phase-live"},
            output=(
                '{"job_id":"job-phase-live","lease_id":"lease-l4-active","backend":"colab",'
                '"state":"RUNNING","heartbeat_at":"2026-12-13T16:15:00Z"}\n'
                "--- LOGS ---\n"
                "  [stage_warmup 250/1000] loss=1.1200 lr=1.0e-03 rate=800/s el=120s\n"
                "  [stage_warmup 500/1000] loss=0.9800 val_pearson_r=0.7420 lr=1.0e-03 el=240s\n"
            ),
            timestamp=now - timedelta(seconds=10),
        )
    finally:
        db.close()

    token = "active-phase-tok"
    app = create_web_app(weave_home, token)
    with TestClient(app) as client:
        resp = client.get(
            "/api/labs/lab-active-phases/live",
            headers={"Authorization": f"Bearer {token}"},
        )
        assert resp.status_code == 200
        payload = resp.json()
        _assert_all_floats_finite(payload)
        assert payload["active_job"]["job_id"] == "job-phase-live"
        assert payload["active_job"]["state"] == "RUNNING"
        tr = payload["training"]
        assert tr["x_axis_unit"] == "phase"
        # While multi-phase job is still RUNNING, total_epochs must remain None (no backwards jump)
        assert tr["total_epochs"] is None
        assert len(tr["step_points"]) == 2
        assert len(tr["val_points"]) == 1
        assert tr["val_points"][0]["phase_label"] == "stage_warmup"
        assert "Phase 1 (stage_warmup)" in payload["briefing"]["summary"]
        assert any(
            item["kind"] == "step" and "stage_warmup" in item["title"]
            for item in payload["feed"]
        )

        # Now mark job-phase-live SUCCEEDED while lease-l4-active is STILL ACTIVE:
        # neither stale job-unpolled-1 nor superseded job-reused-old may shadow job-phase-live!
        db2 = LabDB(paths.db_path)
        try:
            _insert_agy_step_update(
                db2,
                lab_id="lab-active-phases",
                episode_id=1,
                turn_index=4,
                step_type="tool_call",
                step_index=4,
                state="DONE",
                tool_name="run_command",
                parameters={"CommandLine": "weave exec status job-phase-live"},
                output=(
                    '{"job_id":"job-phase-live","lease_id":"lease-l4-active","backend":"colab",'
                    '"state":"SUCCEEDED","heartbeat_at":"2026-12-13T16:20:00Z"}\n'
                    "--- LOGS ---\n"
                    "[done stage_warmup] loss=0.9100 val_pearson_r=0.7850 tr=420s\n"
                ),
                timestamp=now - timedelta(seconds=2),
            )
        finally:
            db2.close()

        resp2 = client.get(
            "/api/labs/lab-active-phases/live",
            headers={"Authorization": f"Bearer {token}"},
        )
        assert resp2.status_code == 200
        payload2 = resp2.json()
        assert payload2["active_job"]["job_id"] == "job-phase-live"
        assert payload2["active_job"]["state"] == "SUCCEEDED"
        assert payload2["training"]["total_epochs"] == 1

    # Trailing `stop` must NOT overwrite a promoted `keep` in _decision_map_by_eval
    rec_keep = DecisionRecord(
        decision_id=1,
        lab_id="lab-active-phases",
        action=DecisionAction.KEEP,
        eval_id=4,
        promoted=True,
        best_eval_id=4,
        rationale="best",
    )
    rec_stop = DecisionRecord(
        decision_id=2,
        lab_id="lab-active-phases",
        action=DecisionAction.STOP,
        eval_id=4,
        promoted=False,
        best_eval_id=4,
        rationale="done",
    )
    mapped = _decision_map_by_eval([rec_keep, rec_stop])
    assert mapped[4].action == DecisionAction.KEEP
    assert mapped[4].promoted is True


def test_web_live_cli_total_epochs_and_max_steps_fallback(
    sandbox_tmp_dir: Path,
) -> None:
    """CLI/header --epochs and --max-steps populate totals from step 1 without false positives."""
    from weave.web.server import create_web_app

    weave_home = sandbox_tmp_dir / ".weave"
    now = datetime.now(UTC)

    # 1. Epoch+Step run where logs omit `/10` on mid-epoch step lines
    paths_ep, _ = _seed_lab(weave_home, "lab-cli-epochs")
    db_ep = LabDB(paths_ep.db_path)
    try:
        db_ep.insert_turn(
            TurnEvent(
                event_type="session_started",
                lab_id="lab-cli-epochs",
                episode_id=1,
                turn_index=0,
                timestamp=now - timedelta(minutes=10),
            )
        )
        _insert_agy_step_update(
            db_ep,
            lab_id="lab-cli-epochs",
            episode_id=1,
            turn_index=1,
            step_type="tool_call",
            step_index=1,
            state="DONE",
            tool_name="run_command",
            parameters={
                "CommandLine": (
                    "weave exec --backend colab --detach -- python3 train_torch.py "
                    "--warmup-epochs 2 --stop-epoch 4 --epochs 10 --bs 768"
                )
            },
            output="Detached job started: job_id=job-cli-ep1 backend=colab state=RUNNING\n",
            timestamp=now - timedelta(minutes=8),
        )
        _insert_agy_step_update(
            db_ep,
            lab_id="lab-cli-epochs",
            episode_id=1,
            turn_index=2,
            step_type="tool_call",
            step_index=2,
            state="DONE",
            tool_name="run_command",
            parameters={"CommandLine": "weave exec status job-cli-ep1"},
            output=(
                '{"job_id":"job-cli-ep1","backend":"colab","state":"RUNNING"}\n'
                "--- LOGS ---\n"
                "  [ep 01 1161/4647] loss=2.2101 lr=1.5e-03 rate=1412/s el=220s\n"
            ),
            timestamp=now - timedelta(seconds=5),
        )
    finally:
        db_ep.close()

    # 2. Standalone step-only run where logs omit `/50000`
    paths_st, _ = _seed_lab(weave_home, "lab-cli-steps")
    db_st = LabDB(paths_st.db_path)
    try:
        db_st.insert_turn(
            TurnEvent(
                event_type="session_started",
                lab_id="lab-cli-steps",
                episode_id=1,
                turn_index=0,
                timestamp=now - timedelta(minutes=10),
            )
        )
        _insert_agy_step_update(
            db_st,
            lab_id="lab-cli-steps",
            episode_id=1,
            turn_index=1,
            step_type="tool_call",
            step_index=1,
            state="DONE",
            tool_name="run_command",
            parameters={
                "CommandLine": (
                    "weave exec --backend colab --detach -- python3 train_llm.py "
                    "--warmup-steps 500 --eval-steps 250 --max-steps 50000"
                )
            },
            output="Detached job started: job_id=job-cli-st1 backend=colab state=RUNNING\n",
            timestamp=now - timedelta(minutes=8),
        )
        _insert_agy_step_update(
            db_st,
            lab_id="lab-cli-steps",
            episode_id=1,
            turn_index=2,
            step_type="tool_call",
            step_index=2,
            state="DONE",
            tool_name="run_command",
            parameters={"CommandLine": "weave exec status job-cli-st1"},
            output=(
                '{"job_id":"job-cli-st1","backend":"colab","state":"RUNNING"}\n'
                "--- LOGS ---\n"
                "step 1000 | loss=1.9500 lr=3.0e-04\n"
            ),
            timestamp=now - timedelta(seconds=5),
        )
    finally:
        db_st.close()

    token = "cli-fallback-tok"
    app = create_web_app(weave_home, token)
    with TestClient(app) as client:
        resp_ep = client.get(
            "/api/labs/lab-cli-epochs/live",
            headers={"Authorization": f"Bearer {token}"},
        )
        assert resp_ep.status_code == 200
        tr_ep = resp_ep.json()["training"]
        assert tr_ep["x_axis_unit"] == "epoch"
        assert tr_ep["current_epoch"] == 1
        assert tr_ep["total_epochs"] == 10
        assert tr_ep["current_step"] == 1161
        assert tr_ep["total_steps"] == 4647
        assert tr_ep["overall_progress_pct"] == 2.5

        resp_st = client.get(
            "/api/labs/lab-cli-steps/live",
            headers={"Authorization": f"Bearer {token}"},
        )
        assert resp_st.status_code == 200
        tr_st = resp_st.json()["training"]
        assert tr_st["x_axis_unit"] == "step"
        assert tr_st["current_epoch"] is None
        assert tr_st["total_epochs"] is None
        assert tr_st["current_step"] == 1000
        assert tr_st["total_steps"] == 50000


def test_web_api_tracks_seq2initiation_epic_lab_live_summary_and_receipt(
    sandbox_tmp_dir: Path,
) -> None:
    """seq2initiation EPIC lab exposes dataset, live telemetry, diagnostics, and failed evals."""
    from weave.types import TargetKind
    from weave.web.api import _extract_metric_from_mapping, _extract_val_metric
    from weave.web.server import create_web_app

    # 1. Verify initiation/1D-profile metric tokens and aliases in log & structured extractors
    for line, primary, exp_val, exp_tok in (
        ("epoch 2 | loss=0.142 | val_geom_mean=0.3120", "epic.geom_mean", 0.312, "geom mean"),
        ("epoch 2 | loss=0.142 | val_gmean=0.3010", "epic.geom_mean", 0.301, "gmean"),
        ("epoch 2 | val_macro_geom_mean=0.2950", "epic.macro_geom_mean", 0.295, "macro geom mean"),
        ("epoch 2 | val_epic_geom_mean=0.3100", "epic.geom_mean", 0.310, "epic geom mean"),
        ("epoch 2 | val_prauc=0.2210", "epic.prauc", 0.221, "prauc"),
        ("epoch 2 | val_rocauc=0.8120", "epic.rocauc", 0.812, "rocauc"),
        ("epoch 2 | val_mean_score=0.3305", "epic.mean_score", 0.3305, "mean score"),
        ("epoch 2 | val_active_jsd=0.1900", "active.jsd", 0.19, "active jsd"),
        ("epoch 2 | val_profile_jsd=0.2100", "active.jsd", 0.21, "profile jsd"),
        ("epoch 2 | val_poisson_nll=0.4150", "active.poisson_nll", 0.415, "poisson nll"),
        (
            "epoch 2 | val_log_count_pearson=0.7100",
            "active.log_count_pearson",
            0.71,
            "log count pearson",
        ),
        (
            "epoch 2 | val_log_count_spearman=0.6900",
            "active.log_count_spearman",
            0.69,
            "log count spearman",
        ),
        ("epoch 2 | val_profile_pearson=0.5800", "active.profile_pearson", 0.58, "profile pearson"),
        ("epoch 2 | val_spearman_dense=0.4400", "profile.spearman_dense", 0.44, "spearman dense"),
        ("epoch 2 | val_spearman_avg=0.4350", "profile.spearman_avg", 0.435, "spearman avg"),
        ("epoch 2 | val_spearman_pos=0.4300", "epic.spearman", 0.43, "spearman pos"),
        ("epoch 2 | val_strand_dir_r=0.7700", "strand.dir_r", 0.77, "strand dir r"),
        ("epoch 2 | val_cosine=0.8400", "active.cosine", 0.84, "cosine"),
    ):
        got_val, got_lbl = _extract_val_metric(line, primary)
        assert got_val == pytest.approx(exp_val), f"Failed on {line}"
        assert got_lbl is not None and exp_tok in got_lbl, (
            f"Unexpected label {got_lbl!r} for {line}"
        )

    for key in (
        "prauc",
        "rocauc",
        "geom_mean",
        "macro_geom_mean",
        "epic_geom_mean",
        "gmean",
        "mean_score",
        "jsd",
        "active_jsd",
        "profile_jsd",
        "poisson_nll",
        "log_count_pearson",
        "log_count_spearman",
        "profile_pearson",
        "spearman_dense",
        "spearman_avg",
        "spearman_pos",
        "strand_dir_r",
        "cosine",
    ):
        val, lbl = _extract_metric_from_mapping({key: 0.42}, "epic.geom_mean")
        assert val == pytest.approx(0.42), f"Fallback extraction failed for {key}"
        assert lbl is not None

    # Symmetric "pearson" alias resolves pearson_r ahead of unrelated fallback keys
    p_val, p_lbl = _extract_metric_from_mapping(
        {"pearson_r": 0.65, "prauc": 0.22},
        "profile.pearson",
    )
    assert p_val == pytest.approx(0.65)
    assert p_lbl == "pearson r"

    weave_home = sandbox_tmp_dir / ".weave_seq2init"
    now = datetime.now(UTC)

    # Seed a legacy scalar lab without prepared_splits to verify graceful None fallback.
    _seed_lab(weave_home, "lab-legacy-scalar")

    # Seed a seq2initiation EPIC lab with prepared_splits, live logs, metrics.jsonl, and receipts.
    lab_id = "lab-epic-init"
    paths = LabPaths.for_lab(lab_id, weave_home=weave_home)
    paths.ensure_dirs(create_worktree=False)

    policy = CampaignPolicy(
        lab_id=lab_id,
        task_name="seq2initiation",
        primary_metric="epic.geom_mean",
        higher_is_better=True,
        allowed_backends=["local", "colab"],
        allowed_gpus=["L4"],
        max_compute_budget=25.0,
        reserve_budget=2.0,
        budget_unit="ccu",
        max_val_evals=10,
        feedback_mode=FeedbackMode.FULL,
        egress_profile=EgressProfile.PACKAGES_LITERATURE,
        eval_isolation_mode=EvalIsolationMode.STRICT_BLIND,
        isolation_tier=IsolationTier.TIER_A_STRICT,
        task_config={"preset": "epic", "val_mask": "auto"},
        reference_score=0.50,
        created_at=now - timedelta(minutes=30),
    )
    atomic_write_text(paths.policy_path, policy.canonical_json() + "\n", mode=0o600)
    atomic_write_text(paths.policy_sha256_path, policy.canonical_sha256() + "\n", mode=0o600)

    db = LabDB(paths.db_path)
    try:
        ledger = LedgerStore(paths, db, policy.feedback_mode)
        ledger.write_anchors(
            {
                "trivial": {
                    "primary_metric": "epic.geom_mean",
                    "higher_is_better": True,
                    "primary_score": 0.0,
                }
            }
        )
        db.set_meta(
            "prepared_splits",
            {
                "task_name": "seq2initiation",
                "target_kind": TargetKind.PROFILE_1D.value,
                "id_column": "row_id",
                "target_columns": ["csRNA"],
                "feature_columns": [],
                "train_path": str(paths.worktree_dir / "data" / "train" / "train.init.yaml"),
                "val_inputs_path": str(paths.sealed_dir / "val_inputs" / "val_unlabeled.init.yaml"),
                "val_labels_path": str(paths.sealed_dir / "val_labels.npz"),
                "val_permutation_path": None,
                "example_submission_path": str(
                    paths.worktree_dir / "data" / "train" / "example_submission.npz"
                ),
                "rc_val_inputs_path": str(
                    paths.sealed_dir / "rc_val_inputs" / "val_unlabeled.init.yaml"
                ),
                "ood_inputs_paths": {"epic_masked_split": str(paths.sealed_dir / "val_inputs")},
                "ood_labels_paths": {"epic_masked_split": str(paths.sealed_dir / "val_labels.npz")},
                "n_train": 10000,
                "n_val": 2000,
                "sha256_manifest": {"val_labels.npz": "deadbeef" * 8},
                "dataset_sha256": "a" * 64,
                "metadata": {
                    "geometry": "multi_species",
                    "species": ["plodia", "octopus"],
                    "track_names": ["csRNA"],
                    "total_positions": 2000,
                    "has_val_mask": True,
                    "rc_probe_map_path": str(paths.sealed_dir / "rc_probe_map.json"),
                    "config": {"preset": "epic", "val_mask": "auto"},
                },
            },
        )

        # Eval 1: successful EPIC receipt with active, rc_equivariance, and diagnostics.q_gap
        ev1 = EvalReceipt(
            eval_id=1,
            lab_id=lab_id,
            phase="research",
            primary_metric="epic.geom_mean",
            higher_is_better=True,
            primary_score=0.312,
            sbs_score=0.624,
            oof_score=0.320,
            oof_val_gap=0.008,
            oof_val_gap_band="aligned",
            secondary_metrics={
                "epic": {"geom_mean": 0.312, "prauc": 0.221, "spearman": 0.440, "rocauc": 0.815},
                "active": {"jsd": 0.19, "log_count_pearson": 0.71},
                "rc_equivariance": {"pearson_r": 0.996, "spearman_r": 0.991, "mae": 0.003},
                "diagnostics": {
                    "q_gap": {
                        "unquantized_prauc": 0.223,
                        "unquantized_spearman_dense": 0.445,
                        "quantization_prauc_loss": 0.002,
                        "quantization_spearman_loss": 0.005,
                        "unique_quantized_levels": 240,
                        "positive_unique_levels": 115,
                    },
                    "n_base_fraction": 0.012,
                },
            },
            infer_s=1.2,
            ckpt_mb=18.0,
            compute_cost=0.5,
            backend="colab",
            gpu_shape="L4",
            git_commit="aaaa1111bbbb",
            audit_flags=[],
            created_at=now - timedelta(minutes=10),
        )
        ledger.append_eval(ev1)
        ledger.append_decision(
            DecisionRecord(
                lab_id=lab_id,
                action=DecisionAction.KEEP,
                rationale="Initial dilated CNN on EPIC archive",
                eval_id=1,
                promoted=True,
                best_eval_id=1,
                git_commit="aaaa1111bbbb",
                created_at=now - timedelta(minutes=9),
            )
        )

        # Eval 2: failed EPIC eval (out_of_unit_interval -> primary_score=None)
        ev2 = EvalReceipt(
            eval_id=2,
            lab_id=lab_id,
            phase="research",
            primary_metric="epic.geom_mean",
            higher_is_better=True,
            primary_score=None,
            sbs_score=None,
            secondary_metrics={
                "diagnostics": {
                    "q_gap": {"positive_unique_levels": 0},
                }
            },
            infer_s=0.9,
            ckpt_mb=18.0,
            compute_cost=0.4,
            backend="colab",
            gpu_shape="L4",
            git_commit="cccc2222dddd",
            audit_flags=["out_of_unit_interval"],
            created_at=now - timedelta(minutes=5),
        )
        ledger.append_eval(ev2)
        ledger.append_decision(
            DecisionRecord(
                lab_id=lab_id,
                action=DecisionAction.DISCARD,
                rationale="Predictions outside [0, 1] unit interval",
                eval_id=2,
                promoted=False,
                best_eval_id=1,
                git_commit="aaaa1111bbbb",
                rollback_commit="aaaa1111bbbb",
                created_at=now - timedelta(minutes=4),
            )
        )

        # Live log lines with val_geom_mean / val_prauc / val_spearman
        db.insert_turn(
            TurnEvent(
                event_type="session_started",
                lab_id=lab_id,
                episode_id=1,
                turn_index=0,
                timestamp=now - timedelta(minutes=15),
            )
        )
        _insert_agy_step_update(
            db,
            lab_id=lab_id,
            episode_id=1,
            turn_index=1,
            step_type="tool_call",
            step_index=1,
            state="DONE",
            tool_name="run_command",
            parameters={"CommandLine": "weave exec status job-epic-1"},
            output=(
                '{"job_id":"job-epic-1","backend":"colab","state":"RUNNING"}\n'
                "--- LOGS ---\n"
                "epoch 1 | loss=0.210 | val_geom_mean=0.2510 "
                "| val_prauc=0.180 | val_spearman=0.350\n"
                "epoch 2 | loss=0.142 | val_geom_mean=0.3120 "
                "| val_prauc=0.221 | val_spearman=0.440\n"
            ),
            timestamp=now - timedelta(minutes=2),
        )
    finally:
        db.close()

    # Also seed a metrics.jsonl-only seq2initiation lab to verify step metrics.jsonl extraction.
    jsonl_lab_id = "lab-epic-jsonl"
    jsonl_paths = LabPaths.for_lab(jsonl_lab_id, weave_home=weave_home)
    jsonl_paths.ensure_dirs(create_worktree=False)
    jsonl_policy = policy.model_copy(update={"lab_id": jsonl_lab_id})
    atomic_write_text(jsonl_paths.policy_path, jsonl_policy.canonical_json() + "\n", mode=0o600)
    atomic_write_text(
        jsonl_paths.policy_sha256_path, jsonl_policy.canonical_sha256() + "\n", mode=0o600
    )
    snap_dir = jsonl_paths.mirrors_dir / "job-epic-jsonl" / "snap_000100"
    snap_dir.mkdir(parents=True, exist_ok=True)
    (snap_dir / "metrics.jsonl").write_text(
        json.dumps({"step": 100, "loss": 0.21, "active_jsd": 0.19}) + "\n",
        encoding="utf-8",
    )
    jdb = LabDB(jsonl_paths.db_path)
    try:
        jdb.insert_turn(
            TurnEvent(
                event_type="session_started",
                lab_id=jsonl_lab_id,
                episode_id=1,
                turn_index=0,
                timestamp=now - timedelta(minutes=5),
            )
        )
        jdb.insert_checkpoint_mirror(
            CheckpointMirrorRecord(
                mirror_id="mir-epic-jsonl-100",
                lab_id=jsonl_lab_id,
                job_id="job-epic-jsonl",
                lease_id="lease-epic-jsonl",
                remote_path="/content/epic",
                local_path=str(jsonl_paths.worktree_dir / "epic"),
                snapshot_path=str(snap_dir),
                manifest_sha256="b" * 64,
                total_bytes=128,
                file_count=1,
                verified=True,
                synced_at=now - timedelta(minutes=1),
            )
        )
        _insert_agy_step_update(
            jdb,
            lab_id=jsonl_lab_id,
            episode_id=1,
            turn_index=1,
            step_type="tool_call",
            step_index=1,
            state="DONE",
            tool_name="run_command",
            parameters={"CommandLine": "weave exec status job-epic-jsonl"},
            output='{"job_id":"job-epic-jsonl","backend":"colab","state":"RUNNING"}\n',
            timestamp=now - timedelta(minutes=1),
        )
    finally:
        jdb.close()

    token = "seq2init-web-tok"
    headers = {"Authorization": f"Bearer {token}"}
    app = create_web_app(weave_home, token)
    with TestClient(app) as client:
        # /api/labs includes target_kind (and None when prepared_splits absent)
        labs_resp = client.get("/api/labs", headers=headers)
        assert labs_resp.status_code == 200
        labs = {item["lab_id"]: item for item in labs_resp.json()["labs"]}
        assert labs[lab_id]["target_kind"] == "profile_1d"
        assert labs["lab-legacy-scalar"]["target_kind"] is None

        # /api/labs/{id}/summary exposes non-secret dataset metadata and omits all secret paths
        sum_resp = client.get(f"/api/labs/{lab_id}/summary", headers=headers)
        assert sum_resp.status_code == 200
        summary = sum_resp.json()
        _assert_all_floats_finite(summary)
        ds = summary["dataset"]
        assert ds == {
            "target_kind": "profile_1d",
            "target_columns": ["csRNA"],
            "n_train": 10000,
            "n_val": 2000,
            "geometry": "multi_species",
            "species": ["plodia", "octopus"],
            "val_mask": "mask1",
        }
        for forbidden_key in (
            "train_path",
            "val_inputs_path",
            "val_labels_path",
            "val_permutation_path",
            "example_submission_path",
            "rc_val_inputs_path",
            "ood_inputs_paths",
            "ood_labels_paths",
            "sha256_manifest",
            "rc_probe_map_path",
        ):
            assert forbidden_key not in ds

        # Legacy lab summary gracefully returns dataset=None
        legacy_sum = client.get("/api/labs/lab-legacy-scalar/summary", headers=headers).json()
        assert legacy_sum["dataset"] is None

        # /api/labs/{id}/live tracks val_geom_mean in val_points
        live_resp = client.get(f"/api/labs/{lab_id}/live", headers=headers)
        assert live_resp.status_code == 200
        live = live_resp.json()
        _assert_all_floats_finite(live)
        assert len(live["training"]["val_points"]) == 2
        assert live["training"]["latest_val_score"] == pytest.approx(0.312)
        assert "geom mean" in (live["training"]["latest_val_label"] or "").lower()

        # /api/labs/{jsonl_lab_id}/live extracts active_jsd from metrics.jsonl
        jsonl_live = client.get(f"/api/labs/{jsonl_lab_id}/live", headers=headers)
        assert jsonl_live.status_code == 200
        jsonl_tr = jsonl_live.json()["training"]
        assert len(jsonl_tr["val_points"]) == 1
        assert jsonl_tr["val_points"][0]["val_score"] == pytest.approx(0.19)
        assert jsonl_tr["latest_loss"] == pytest.approx(0.21)

        # /api/labs/{id}/receipts/1 exposes rc_equivariance, rc_symmetry, q_gap;
        # excludes diagnostics from axes
        rec1_resp = client.get(f"/api/labs/{lab_id}/receipts/1", headers=headers)
        assert rec1_resp.status_code == 200
        rec1 = rec1_resp.json()
        _assert_all_floats_finite(rec1)
        assert "diagnostics" not in rec1["metrics"]["axes"]
        assert "calibration" not in rec1["metrics"]["axes"]
        assert rec1["metrics"]["axes"]["epic"]["prauc"] == pytest.approx(0.221)
        assert rec1["diagnostics"]["rc_equivariance"]["pearson_r"] == pytest.approx(0.996)
        assert rec1["diagnostics"]["rc_symmetry"]["pearson_r"] == pytest.approx(0.996)
        assert rec1["diagnostics"]["q_gap"]["positive_unique_levels"] == 115
        assert rec1["diagnostics"]["n_base_fraction"] == pytest.approx(0.012)

        # /api/labs/{id}/receipts/2 handles failed eval with primary_score=None cleanly
        rec2_resp = client.get(f"/api/labs/{lab_id}/receipts/2", headers=headers)
        assert rec2_resp.status_code == 200
        rec2 = rec2_resp.json()
        assert rec2["primary_score"] is None
        assert rec2["audit_flags"] == ["out_of_unit_interval"]
        assert rec2["diagnostics"]["q_gap"]["positive_unique_levels"] == 0


def test_web_extract_train_loss_supports_total_loss_and_guarded_composite_tot() -> None:
    """Explicit total_loss/tot_loss and guarded composite tot=<float> extract without false hits."""
    from weave.web.api import _extract_train_loss

    # Unambiguous modified loss keys
    assert _extract_train_loss("[ep 1/10 step 100/899] total_loss=2.345") == pytest.approx(2.345)
    assert _extract_train_loss("[ep 1/10 step 100/899] tot_loss=1.987") == pytest.approx(1.987)
    assert _extract_train_loss("[ep 1/10 step 100/899] train_total_loss=1.234") == pytest.approx(
        1.234
    )
    assert _extract_train_loss("[ep 1/10 step 100/899] avg_loss=0.876") == pytest.approx(0.876)

    # Validation / eval prefixed modified loss keys must remain rejected
    assert _extract_train_loss("[ep 1/10] val_total_loss=0.912") is None
    assert _extract_train_loss("[ep 1/10] eval_tot_loss=0.912") is None
    assert _extract_train_loss("[ep 1/10] val_tot=1.234 bce=0.500") is None

    # Explicit loss= must always win over composite tot=
    assert _extract_train_loss(
        "[ep 1/10 step 100/899] loss=0.450 tot=9.999 bce=0.200"
    ) == pytest.approx(0.450)

    # Guarded composite tot=<float> paired with companion loss sub-terms
    assert _extract_train_loss(
        "[ep 1/10 step 100/899] lr=3.33e-04 tot=2.6749 bce=0.01782 rep=0.01160 "
        "pois=0.06481 mn=5.569 rank=0.713 aux=0.0215 (71.2s)"
    ) == pytest.approx(2.6749)
    assert _extract_train_loss(
        "[ep 2/10 step 200/899] total=1.842 mse=0.410 kl=0.120"
    ) == pytest.approx(1.842)

    # Ambiguous non-loss tot=/total= counts and timings must NOT be mistaken for loss
    assert _extract_train_loss("[ep 1/10 step 100/899] tot=21560 samples") is None
    assert _extract_train_loss("[ep 1/10 step 100/899] tot=21560 bce=0.01782") is None
    assert _extract_train_loss("[ep 1/10 step 100/899] tot=12.4s lr=1e-3") is None
    assert _extract_train_loss("[ep 1/10 step 100/899] tot=12.400 lr=1e-3") is None


def test_web_live_parses_composite_tot_steps_and_cv_epoch_summaries() -> None:
    """Multi-task EPIC step logs with tot= and [CV ep N] summaries populate training curves."""
    from weave.web.api import _line_has_training_signal, _parse_training_telemetry

    now = datetime.now(UTC)
    sample_log = "\n".join(
        [
            "[train] EpicUNetTransformer params=36.22M | dims=(128, 160, 192, 256)",
            (
                "[ep 1/10 step 100/899] lr=3.33e-04 tot=2.6749 bce=0.01782 "
                "pois=0.06481 mn=5.569 (71.2s)"
            ),
            (
                "[ep 1/10 step 200/899] lr=6.67e-04 tot=2.4011 bce=0.01635 "
                "pois=0.05729 mn=4.992 (134.3s)"
            ),
            "[train] finished epoch 1/10 in 575.2s",
            (
                "[ep 2/10 step 100/899] lr=9.50e-04 tot=2.1200 bce=0.01410 "
                "pois=0.05010 mn=4.610 (63.1s)"
            ),
            "[CV ep 2] macro_geom_mean=0.351234 (prauc=0.22000, spearman=0.56000) (120.5s)",
            "[VAL ep 4/10] macro_geom_mean=0.382100 (prauc=0.25100, spearman=0.58100)",
        ]
    )

    assert _line_has_training_signal(
        "[ep 1/10 step 100/899] lr=3.33e-04 tot=2.6749 bce=0.01782 pois=0.06481",
        "epic.macro_geom_mean",
    )
    assert _line_has_training_signal(
        "[CV ep 2] macro_geom_mean=0.351234 (prauc=0.22000, spearman=0.56000)",
        "epic.macro_geom_mean",
    )

    policy = CampaignPolicy(
        lab_id="lab-epic-composite",
        task_name="seq2initiation",
        primary_metric="epic.macro_geom_mean",
        higher_is_better=True,
    )
    training, model_meta = _parse_training_telemetry(
        [
            {
                "row_id": 1,
                "timestamp": now,
                "tool_name": "run_command",
                "parameters": {"CommandLine": "weave exec logs job-1"},
                "output": sample_log,
            }
        ],
        {"job_id": "job-1", "state": "RUNNING", "cmd": ["python3", "train.py", "--epochs", "10"]},
        policy,
        {},
    )

    assert training["source"] == "logs"
    assert len(training["step_points"]) == 3
    assert training["step_points"][0]["loss"] == pytest.approx(2.6749)
    assert training["step_points"][-1]["loss"] == pytest.approx(2.1200)
    assert training["latest_loss"] == pytest.approx(2.1200)
    assert training["total_epochs"] == 10
    assert model_meta["model_params"] == "36.22M"
    assert len(training["val_points"]) == 2
    assert training["val_points"][0]["x"] == pytest.approx(2.0)
    assert training["val_points"][0]["val_score"] == pytest.approx(0.351234)
    assert training["val_points"][1]["x"] == pytest.approx(4.0)
    assert training["val_points"][1]["val_score"] == pytest.approx(0.382100)
    assert training["latest_val_score"] == pytest.approx(0.382100)


def test_web_api_legacy_single_branch_lab_portfolio_disabled_and_backwards_compatible(
    sandbox_tmp_dir: Path,
) -> None:
    """Single-branch and pre-migration legacy DBs return portfolio.enabled=False cleanly."""
    from weave.web.server import create_web_app

    weave_home = sandbox_tmp_dir / ".weave"
    paths, _ = _seed_lab(weave_home, "lab-single-legacy")

    # Simulate a pre-portfolio DB lacking branches/portfolio_rounds tables for /live RO queries.
    conn = sqlite3.connect(paths.db_path)
    try:
        conn.execute("DROP TABLE IF EXISTS portfolio_rounds")
        conn.execute("DROP TABLE IF EXISTS branches")
        conn.commit()
    finally:
        conn.close()

    token = "single-legacy-token"
    headers = {"Authorization": f"Bearer {token}"}
    app = create_web_app(weave_home, token)

    with TestClient(app) as client:
        live_resp = client.get("/api/labs/lab-single-legacy/live", headers=headers)
        assert live_resp.status_code == 200
        live = live_resp.json()
        _assert_all_floats_finite(live)
        pf_live = live["portfolio"]
        assert pf_live["enabled"] is False
        assert pf_live["current_round"] == 0
        assert pf_live["max_parallel_branches"] == 1
        assert pf_live["target_branches"] == 1
        assert pf_live["coordinator_active"] is False
        assert pf_live["palette"] == list(PORTFOLIO_PALETTE)
        assert pf_live["branches"] == []
        assert "training" in live and "active_job" in live and "briefing" in live

        sum_resp = client.get("/api/labs/lab-single-legacy/summary", headers=headers)
        assert sum_resp.status_code == 200
        summary = sum_resp.json()
        _assert_all_floats_finite(summary)
        pf_sum = summary["portfolio"]
        assert pf_sum == {
            "enabled": False,
            "current_round": 0,
            "max_parallel_branches": 1,
            "target_branches": 1,
            "portfolio_schedule": "sync",
            "branch_count": 0,
            "active_branch_count": 0,
            "pruned_branch_count": 0,
            "branches": [],
        }

        led_resp = client.get("/api/labs/lab-single-legacy/ledger", headers=headers)
        assert led_resp.status_code == 200
        ledger = led_resp.json()
        assert ledger["branches"] == []
        for ev in ledger["evals"]:
            assert ev["branch_id"] is None
            assert ev["round_id"] is None
            assert ev["branch_name"] is None
            assert ev["branch_color_hex"] is None
            assert ev["branch_state"] is None
            assert ev["architecture_family"] is None
        for dec in ledger["decisions"]:
            assert dec["branch_id"] is None
            assert dec["round_id"] is None
            assert dec["branch_name"] is None
            assert dec["branch_color_hex"] is None

        leases_resp = client.get("/api/labs/lab-single-legacy/leases", headers=headers)
        assert leases_resp.status_code == 200
        leases = leases_resp.json()
        assert len(leases["leases"]) == 2
        for ls in leases["leases"]:
            assert ls["branch_id"] is None
            assert ls["branch_name"] is None
            assert ls["branch_color_hex"] is None


def test_web_api_multi_branch_portfolio_live_ledger_leases_and_summary(
    sandbox_tmp_dir: Path,
) -> None:
    """Multi-branch portfolio labs emit per-branch telemetry, leases, evals, and summary counts."""
    from weave.web.server import create_web_app

    weave_home = sandbox_tmp_dir / ".weave"
    lab_id = "lab-portfolio-3b"
    paths = LabPaths.for_lab(lab_id, weave_home=weave_home)
    paths.ensure_dirs(create_worktree=False)

    now = datetime.now(UTC)
    policy = CampaignPolicy(
        lab_id=lab_id,
        task_name="seq2initiation",
        primary_metric="epic.macro_geom_mean",
        higher_is_better=True,
        allowed_backends=["local", "colab"],
        allowed_gpus=["A100+HM", "L4"],
        max_compute_budget=300.0,
        reserve_budget=20.0,
        budget_unit="ccu",
        max_val_evals=15,
        feedback_mode=FeedbackMode.FULL,
        egress_profile=EgressProfile.PACKAGES_LITERATURE,
        eval_isolation_mode=EvalIsolationMode.STRICT_BLIND,
        isolation_tier=IsolationTier.TIER_A_STRICT,
        exploration_mode=ExplorationMode.PORTFOLIO,
        portfolio_branches=3,
        max_parallel_branches=2,
        portfolio_branch_specs=["Dilated CNN", "Borzoi U-Net", "MLP Baseline"],
        created_at=now - timedelta(minutes=45),
    )
    atomic_write_text(paths.policy_path, policy.canonical_json() + "\n", mode=0o600)
    atomic_write_text(paths.policy_sha256_path, policy.canonical_sha256() + "\n", mode=0o600)

    db = LabDB(paths.db_path)
    try:
        ledger = LedgerStore(paths, db, policy.feedback_mode)
        ev1 = EvalReceipt(
            eval_id=1,
            lab_id=lab_id,
            branch_id="b3_mlp_baseline",
            round_id=1,
            phase="research",
            primary_metric=policy.primary_metric,
            higher_is_better=True,
            primary_score=0.210,
            infer_s=1.2,
            ckpt_mb=8.0,
            compute_cost=4.5,
            backend="colab",
            gpu_shape="L4",
            git_commit="aaaa111",
            created_at=now - timedelta(minutes=30),
        )
        ev2 = EvalReceipt(
            eval_id=2,
            lab_id=lab_id,
            branch_id="b1_dilated_cnn",
            round_id=1,
            phase="research",
            primary_metric=policy.primary_metric,
            higher_is_better=True,
            primary_score=0.382,
            infer_s=1.8,
            ckpt_mb=32.0,
            compute_cost=12.0,
            backend="colab",
            gpu_shape="A100+HM",
            git_commit="bbbb222",
            created_at=now - timedelta(minutes=20),
        )
        ev3 = EvalReceipt(
            eval_id=3,
            lab_id=lab_id,
            branch_id="b2_borzoi_unet",
            round_id=2,
            phase="research",
            primary_metric=policy.primary_metric,
            higher_is_better=True,
            primary_score=0.415,
            infer_s=2.1,
            ckpt_mb=48.0,
            compute_cost=15.0,
            backend="colab",
            gpu_shape="L4",
            git_commit="cccc333",
            created_at=now - timedelta(minutes=10),
        )
        for ev in (ev1, ev2, ev3):
            ledger.append_eval(ev)

        ledger.append_decision(
            DecisionRecord(
                lab_id=lab_id,
                branch_id="b3_mlp_baseline",
                round_id=1,
                action=DecisionAction.DISCARD,
                rationale="Flat MLP underperformed on profile geometry",
                eval_id=1,
                promoted=False,
                best_eval_id=None,
                git_commit="aaaa111",
                created_at=now - timedelta(minutes=29),
            )
        )
        ledger.append_decision(
            DecisionRecord(
                lab_id=lab_id,
                branch_id="b1_dilated_cnn",
                round_id=1,
                action=DecisionAction.KEEP,
                rationale="Dilated CNN strong baseline",
                eval_id=2,
                promoted=True,
                best_eval_id=2,
                git_commit="bbbb222",
                created_at=now - timedelta(minutes=19),
            )
        )
        ledger.append_decision(
            DecisionRecord(
                lab_id=lab_id,
                branch_id="b2_borzoi_unet",
                round_id=2,
                action=DecisionAction.KEEP,
                rationale="Multi-scale U-Net beats Dilated CNN",
                eval_id=3,
                promoted=True,
                best_eval_id=3,
                git_commit="cccc333",
                created_at=now - timedelta(minutes=9),
            )
        )

        # Insert branches out of slot order to verify sorting by (color_slot, branch_id).
        db.upsert_branch(
            BranchRecord(
                branch_id="b3_mlp_baseline",
                lab_id=lab_id,
                display_name="MLP Baseline",
                architecture_family="mlp",
                hypothesis="Simple position-wise MLP baseline",
                color_slot=2,
                state=BranchState.PRUNED,
                best_eval_id=1,
                created_round=1,
                pruned_round=1,
                prune_rationale="Underperformed in Round 1",
                cumulative_cost=6.0,
                evals_used=1,
                round_budget_cap=40.0,
                round_eval_cap=2,
                created_at=now - timedelta(minutes=40),
                updated_at=now - timedelta(minutes=15),
            )
        )
        db.upsert_branch(
            BranchRecord(
                branch_id="b1_dilated_cnn",
                lab_id=lab_id,
                display_name="Dilated CNN",
                architecture_family="dilated_conv",
                hypothesis="Exponentially dilated residual convs",
                color_slot=0,
                state=BranchState.ACTIVE,
                best_eval_id=2,
                created_round=1,
                cumulative_cost=24.5,
                evals_used=1,
                round_budget_cap=80.0,
                round_eval_cap=2,
                created_at=now - timedelta(minutes=42),
                updated_at=now - timedelta(minutes=2),
            )
        )
        db.upsert_branch(
            BranchRecord(
                branch_id="b2_borzoi_unet",
                lab_id=lab_id,
                display_name="Borzoi U-Net",
                architecture_family="residual_unet",
                hypothesis="Multi-resolution U-Net with transformer bottleneck",
                color_slot=1,
                state=BranchState.ACTIVE,
                best_eval_id=3,
                created_round=1,
                cumulative_cost=31.0,
                evals_used=1,
                round_budget_cap=80.0,
                round_eval_cap=2,
                created_at=now - timedelta(minutes=41),
                updated_at=now - timedelta(minutes=1),
            )
        )

        db.upsert_round_allocation(
            RoundAllocation(
                round_id=1,
                branch_id="b3_mlp_baseline",
                budget_cap=40.0,
                eval_cap=2,
                status="pruned",
                cost_spent=6.0,
                evals_used=1,
            )
        )
        db.upsert_round_allocation(
            RoundAllocation(
                round_id=2,
                branch_id="b1_dilated_cnn",
                budget_cap=80.0,
                eval_cap=2,
                directives="Scale receptive field",
                status="running",
                cost_spent=18.5,
                evals_used=1,
            )
        )
        db.upsert_round_allocation(
            RoundAllocation(
                round_id=2,
                branch_id="b2_borzoi_unet",
                budget_cap=80.0,
                eval_cap=2,
                directives="Tune bottleneck attention",
                status="running",
                cost_spent=19.0,
                evals_used=1,
            )
        )
    finally:
        db.close()

    # Seed per-branch leases (2 ACTIVE + 1 TERMINATED)
    gdb = GlobalLeaseDB(paths.global_leases_db)
    try:
        gdb.insert_lease(
            LeaseRecord(
                lease_id="lease-b1",
                lab_id=lab_id,
                branch_id="b1_dilated_cnn",
                idempotency_key=f"{lab_id}:b1:colab:A100+HM",
                backend="colab",
                gpu_shape="A100+HM",
                state=LeaseState.ACTIVE,
                worker_ref="colab:vm-b1",
                hard_ttl_s=7200,
                idle_reap_s=600,
                max_budget=80.0,
                estimated_cost=4.0,
                burn_rate_per_hr=11.0,
                created_at=now - timedelta(minutes=10),
                last_activity_at=now - timedelta(seconds=20),
            )
        )
        gdb.insert_lease(
            LeaseRecord(
                lease_id="lease-b2",
                lab_id=lab_id,
                branch_id="b2_borzoi_unet",
                idempotency_key=f"{lab_id}:b2:colab:L4",
                backend="colab",
                gpu_shape="L4",
                state=LeaseState.ACTIVE,
                worker_ref="colab:vm-b2",
                hard_ttl_s=7200,
                idle_reap_s=600,
                max_budget=80.0,
                estimated_cost=2.0,
                burn_rate_per_hr=3.5,
                created_at=now - timedelta(minutes=8),
                last_activity_at=now - timedelta(seconds=10),
            )
        )
        gdb.insert_lease(
            LeaseRecord(
                lease_id="lease-b3",
                lab_id=lab_id,
                branch_id="b3_mlp_baseline",
                idempotency_key=f"{lab_id}:b3:colab:L4",
                backend="colab",
                gpu_shape="L4",
                state=LeaseState.TERMINATED,
                worker_ref="colab:vm-b3",
                hard_ttl_s=3600,
                idle_reap_s=300,
                max_budget=40.0,
                estimated_cost=1.5,
                burn_rate_per_hr=3.5,
                created_at=now - timedelta(minutes=35),
                last_activity_at=now - timedelta(minutes=25),
                terminated_at=now - timedelta(minutes=25),
            )
        )
    finally:
        gdb.close()

    # Seed per-branch live_jobs JSON + logs (2 running + 1 pruned/completed)
    paths.live_jobs_dir.mkdir(parents=True, exist_ok=True)
    jobs_seed = [
        (
            "job-b1",
            {
                "job_id": "job-b1",
                "lease_id": "lease-b1",
                "branch_id": "b1_dilated_cnn",
                "round_id": 2,
                "color_slot": 0,
                "backend": "colab",
                "gpu_shape": "A100+HM",
                "command_line": "python3 train.py --epochs 10",
                "state": "RUNNING",
                "started_at": (now - timedelta(minutes=9)).isoformat(),
                "updated_at": (now - timedelta(seconds=15)).isoformat(),
                "gpu_stats": {"gpu_name": "NVIDIA A100-SXM4-40GB", "gpu_util_pct": 94.0},
            },
            "\n".join(
                [
                    "[model] EpicDilatedV2 params=14,200,000 (14.2M)",
                    "[ep 1/10 step 100/500] lr=3.0e-04 tot=2.4500 bce=0.0150 pois=0.0600 (30.0s)",
                    "[ep 1/10 step 250/500] lr=5.0e-04 tot=2.1200 bce=0.0130 pois=0.0520 (60.0s)",
                    "[CV ep 1] macro_geom_mean=0.3150 (prauc=0.200, spearman=0.495)",
                    "[ep 2/10 step 250/500] lr=4.5e-04 tot=1.8900 bce=0.0110 pois=0.0440 (55.0s)",
                    "[CV ep 2] macro_geom_mean=0.3620 (prauc=0.235, spearman=0.558)",
                ]
            ),
        ),
        (
            "job-b2",
            {
                "job_id": "job-b2",
                "lease_id": "lease-b2",
                "branch_id": "b2_borzoi_unet",
                "round_id": 2,
                "color_slot": 1,
                "backend": "colab",
                "gpu_shape": "L4",
                "command_line": "python3 train.py --epochs 8",
                "state": "RUNNING",
                "started_at": (now - timedelta(minutes=7)).isoformat(),
                "updated_at": (now - timedelta(seconds=5)).isoformat(),
                "gpu_stats": {"gpu_name": "NVIDIA L4", "gpu_util_pct": 89.0},
            },
            "\n".join(
                [
                    "[model] BorzoiUNetV1 params=28,500,000 (28.5M)",
                    "[ep 1/8 step 200/400] loss=1.9500 lr=2.0e-04",
                    "[VAL ep 1/8] macro_geom_mean=0.3410",
                    "[ep 2/8 step 200/400] loss=1.6200 lr=1.8e-04",
                    "[VAL ep 2/8] macro_geom_mean=0.4020",
                ]
            ),
        ),
        (
            "job-b3",
            {
                "job_id": "job-b3",
                "lease_id": "lease-b3",
                "branch_id": "b3_mlp_baseline",
                "round_id": 1,
                "color_slot": 2,
                "backend": "colab",
                "gpu_shape": "L4",
                "command_line": "python3 train.py --epochs 4",
                "state": "SUCCEEDED",
                "started_at": (now - timedelta(minutes=34)).isoformat(),
                "updated_at": (now - timedelta(minutes=26)).isoformat(),
                "finished_at": (now - timedelta(minutes=26)).isoformat(),
            },
            "\n".join(
                [
                    "[model] FlatMLP params=2,100,000 (2.1M)",
                    "[ep 1/4 step 200/400] loss=3.1000",
                    "[VAL ep 1/4] macro_geom_mean=0.1950",
                ]
            ),
        ),
    ]
    for jid, meta, log_text in jobs_seed:
        atomic_write_text(paths.live_jobs_dir / f"{jid}.json", json.dumps(meta), mode=0o600)
        atomic_write_text(paths.live_jobs_dir / f"{jid}.log", log_text + "\n", mode=0o600)

    phase_box = {"phase": "research"}
    ctrl = LabControlServer(
        paths.run_dir / "control.sock",
        on_command=lambda cmd, _p: {"ok": True, "command": cmd, "phase": phase_box["phase"]},
    )
    token = "portfolio-web-token"
    headers = {"Authorization": f"Bearer {token}"}
    app = create_web_app(weave_home, token)

    with ctrl.in_thread(), TestClient(app) as client:
        # 1. /live multi-branch payload
        live_resp = client.get(f"/api/labs/{lab_id}/live", headers=headers)
        assert live_resp.status_code == 200
        live = live_resp.json()
        _assert_all_floats_finite(live)
        assert live["active"] is True
        assert live["active_job"] is not None
        assert live["active_job"]["job_id"] in {"job-b1", "job-b2"}

        pf = live["portfolio"]
        assert pf["enabled"] is True
        assert pf["current_round"] == 2
        assert pf["max_parallel_branches"] == 2
        assert pf["target_branches"] == 3
        assert pf["coordinator_active"] is False
        assert pf["palette"] == list(PORTFOLIO_PALETTE)
        assert [b["branch_id"] for b in pf["branches"]] == [
            "b1_dilated_cnn",
            "b2_borzoi_unet",
            "b3_mlp_baseline",
        ]

        b1, b2, b3 = pf["branches"]
        assert b1["color_slot"] == 0
        assert b1["color_hex"] == branch_color_hex(0)
        assert b2["color_slot"] == 1
        assert b2["color_hex"] == branch_color_hex(1)
        assert b3["color_slot"] == 2
        assert b3["color_hex"] == branch_color_hex(2)
        assert len({b1["color_hex"], b2["color_hex"], b3["color_hex"]}) == 3

        assert b1["state"] == "active"
        assert b1["best_eval_id"] == 2
        assert b1["best_score"] == pytest.approx(0.382)
        assert b1["evals_used"] == 1
        assert b1["round_eval_cap"] == 2
        assert b1["round_budget_cap"] == pytest.approx(80.0)
        assert b1["lease"] is not None
        assert b1["lease"]["lease_id"] == "lease-b1"
        assert b1["lease"]["gpu_shape"] == "A100+HM"
        assert b1["training"]["is_active"] is True
        assert b1["training"]["model_name"] == "EpicDilatedV2"
        assert len(b1["training"]["step_points"]) == 3
        assert b1["training"]["step_points"][0]["loss"] == pytest.approx(2.45)
        assert len(b1["training"]["val_points"]) == 2
        assert b1["training"]["val_points"][-1]["val_score"] == pytest.approx(0.362)

        assert b2["state"] == "active"
        assert b2["best_eval_id"] == 3
        assert b2["best_score"] == pytest.approx(0.415)
        assert b2["lease"] is not None
        assert b2["lease"]["lease_id"] == "lease-b2"
        assert b2["lease"]["gpu_shape"] == "L4"
        assert b2["training"]["is_active"] is True
        assert b2["training"]["model_name"] == "BorzoiUNetV1"
        assert len(b2["training"]["step_points"]) == 2
        assert len(b2["training"]["val_points"]) == 2
        assert b2["training"]["val_points"][-1]["val_score"] == pytest.approx(0.402)

        assert b3["state"] == "pruned"
        assert b3["pruned_round"] == 1
        assert b3["lease"] is None
        assert b3["training"]["is_active"] is False
        assert len(b3["training"]["step_points"]) == 1
        assert len(b3["training"]["val_points"]) == 1
        assert b3["training"]["val_points"][0]["val_score"] == pytest.approx(0.195)

        # 2. /ledger enriched evals, decisions, and branches list
        led_resp = client.get(f"/api/labs/{lab_id}/ledger", headers=headers)
        assert led_resp.status_code == 200
        led = led_resp.json()
        assert len(led["branches"]) == 3
        eval_by_id = {e["eval_id"]: e for e in led["evals"]}
        assert eval_by_id[2]["branch_id"] == "b1_dilated_cnn"
        assert eval_by_id[2]["round_id"] == 1
        assert eval_by_id[2]["branch_name"] == "Dilated CNN"
        assert eval_by_id[2]["branch_color_hex"] == branch_color_hex(0)
        assert eval_by_id[2]["branch_state"] == "active"
        assert eval_by_id[2]["architecture_family"] == "dilated_conv"
        assert eval_by_id[1]["branch_id"] == "b3_mlp_baseline"
        assert eval_by_id[1]["branch_state"] == "pruned"
        assert eval_by_id[1]["branch_color_hex"] == branch_color_hex(2)
        dec_by_eval = {d["eval_id"]: d for d in led["decisions"]}
        assert dec_by_eval[3]["branch_id"] == "b2_borzoi_unet"
        assert dec_by_eval[3]["branch_name"] == "Borzoi U-Net"
        assert dec_by_eval[3]["branch_color_hex"] == branch_color_hex(1)

        # 3. /leases enriched with branch_id, branch_name, branch_color_hex
        leases_resp = client.get(f"/api/labs/{lab_id}/leases", headers=headers)
        assert leases_resp.status_code == 200
        leases_data = leases_resp.json()
        assert len(leases_data["active_leases"]) == 2
        lease_map = {ls["lease_id"]: ls for ls in leases_data["leases"]}
        assert lease_map["lease-b1"]["branch_id"] == "b1_dilated_cnn"
        assert lease_map["lease-b1"]["branch_name"] == "Dilated CNN"
        assert lease_map["lease-b1"]["branch_color_hex"] == branch_color_hex(0)
        assert lease_map["lease-b2"]["branch_id"] == "b2_borzoi_unet"
        assert lease_map["lease-b2"]["branch_name"] == "Borzoi U-Net"
        assert lease_map["lease-b2"]["branch_color_hex"] == branch_color_hex(1)
        assert lease_map["lease-b3"]["branch_id"] == "b3_mlp_baseline"
        assert lease_map["lease-b3"]["branch_name"] == "MLP Baseline"
        assert lease_map["lease-b3"]["branch_color_hex"] == branch_color_hex(2)

        # 4. /summary portfolio counts and compact branch list
        sum_resp = client.get(f"/api/labs/{lab_id}/summary", headers=headers)
        assert sum_resp.status_code == 200
        summary = sum_resp.json()
        _assert_all_floats_finite(summary)
        pf_sum = summary["portfolio"]
        assert pf_sum["enabled"] is True
        assert pf_sum["current_round"] == 2
        assert pf_sum["max_parallel_branches"] == 2
        assert pf_sum["branch_count"] == 3
        assert pf_sum["active_branch_count"] == 2
        assert pf_sum["pruned_branch_count"] == 1
        assert [b["branch_id"] for b in pf_sum["branches"]] == [
            "b1_dilated_cnn",
            "b2_borzoi_unet",
            "b3_mlp_baseline",
        ]
        assert pf_sum["branches"][1]["best_eval_id"] == 3
        assert pf_sum["branches"][1]["best_score"] == pytest.approx(0.415)
        assert pf_sum["branches"][1]["cumulative_cost"] == pytest.approx(31.0)

        # 5. coordinator_active flips True when active & no active branch job & phase=="coordinator"
        for jid in ("job-b1", "job-b2"):
            jpath = paths.live_jobs_dir / f"{jid}.json"
            data = json.loads(jpath.read_text(encoding="utf-8"))
            data["state"] = "SUCCEEDED"
            data["finished_at"] = now.isoformat()
            atomic_write_text(jpath, json.dumps(data), mode=0o600)
        phase_box["phase"] = "coordinator"
        coord_live = client.get(f"/api/labs/{lab_id}/live", headers=headers).json()
        assert coord_live["portfolio"]["coordinator_active"] is True


def test_web_live_portfolio_concurrent_branches_distinct_episodes_preserve_turn_telemetry(
    sandbox_tmp_dir: Path,
) -> None:
    """HIGH #4: concurrent branches with distinct episode_ids keep isolated turn telemetry."""
    from weave.web.api import _normalize_turns
    from weave.web.server import create_web_app

    weave_home = sandbox_tmp_dir / ".weave_concurrent_turns"
    lab_id = "lab-pf-concurrent-turns"
    paths = LabPaths.for_lab(lab_id, weave_home=weave_home)
    paths.ensure_dirs(create_worktree=False)
    now = datetime.now(UTC)

    policy = CampaignPolicy(
        lab_id=lab_id,
        task_name="seq2function",
        primary_metric="fragment_all.pearson_r",
        higher_is_better=True,
        allowed_backends=["local", "colab"],
        allowed_gpus=["A100+HM", "L4"],
        max_compute_budget=100.0,
        reserve_budget=5.0,
        max_val_evals=10,
        exploration_mode=ExplorationMode.PORTFOLIO,
        portfolio_branches=2,
        max_parallel_branches=2,
        created_at=now - timedelta(minutes=30),
    )
    atomic_write_text(paths.policy_path, policy.canonical_json() + "\n", mode=0o600)
    atomic_write_text(paths.policy_sha256_path, policy.canonical_sha256() + "\n", mode=0o600)

    # 1. Direct unit check on `_normalize_turns` partitioning across (branch_id, episode_id)
    interleaved_turns: list[dict[str, Any]] = [
        {
            "id": 1,
            "event_type": "step_update",
            "lab_id": lab_id,
            "branch_id": "b1_cnn",
            "round_id": 2,
            "episode_id": 3,
            "turn_index": 0,
            "message": "",
            "data": {
                "step_update": {
                    "step_type": "tool",
                    "step_index": 1,
                    "state": "ACTIVE",
                    "tool_info": {
                        "name": "run_command",
                        "parameters": {"CommandLine": "weave exec status job-b1"},
                        "output": "",
                    },
                }
            },
            "timestamp": now - timedelta(seconds=50),
        },
        {
            "id": 2,
            "event_type": "step_update",
            "lab_id": lab_id,
            "branch_id": "b2_unet",
            "round_id": 2,
            "episode_id": 4,
            "turn_index": 0,
            "message": "",
            "data": {
                "step_update": {
                    "step_type": "tool",
                    "step_index": 1,
                    "state": "ACTIVE",
                    "tool_info": {
                        "name": "run_command",
                        "parameters": {"CommandLine": "weave exec status job-b2"},
                        "output": "",
                    },
                }
            },
            "timestamp": now - timedelta(seconds=45),
        },
        {
            "id": 3,
            "event_type": "step_update",
            "lab_id": lab_id,
            "branch_id": "b1_cnn",
            "round_id": 2,
            "episode_id": 3,
            "turn_index": 1,
            "message": "",
            "data": {
                "step_update": {
                    "step_type": "tool",
                    "step_index": 1,
                    "state": "ERROR",
                    "tool_info": {
                        "name": "run_command",
                        "parameters": {"CommandLine": "weave exec status job-b1"},
                        "output": "OOM on b1",
                    },
                }
            },
            "timestamp": now - timedelta(seconds=40),
        },
        {
            "id": 4,
            "event_type": "assistant",
            "lab_id": lab_id,
            "branch_id": "b2_unet",
            "round_id": 2,
            "episode_id": 4,
            "turn_index": 1,
            "message": "",
            "data": {
                "message": {
                    "content": [
                        {
                            "type": "tool_use",
                            "id": "tu-shared-id",
                            "name": "run_command",
                            "input": {"CommandLine": "weave exec logs job-b2"},
                        }
                    ]
                }
            },
            "timestamp": now - timedelta(seconds=35),
        },
        {
            "id": 5,
            "event_type": "assistant",
            "lab_id": lab_id,
            "branch_id": "b1_cnn",
            "round_id": 2,
            "episode_id": 3,
            "turn_index": 2,
            "message": "",
            "data": {
                "message": {
                    "content": [
                        {
                            "type": "tool_use",
                            "id": "tu-shared-id",
                            "name": "run_command",
                            "input": {"CommandLine": "weave exec logs job-b1"},
                        }
                    ]
                }
            },
            "timestamp": now - timedelta(seconds=34),
        },
        {
            "id": 6,
            "event_type": "session_completed",
            "lab_id": lab_id,
            "branch_id": "b1_cnn",
            "round_id": 2,
            "episode_id": 3,
            "turn_index": 3,
            "message": "b1 round done",
            "data": {},
            "timestamp": now - timedelta(seconds=30),
        },
        {
            "id": 7,
            "event_type": "user",
            "lab_id": lab_id,
            "branch_id": "b2_unet",
            "round_id": 2,
            "episode_id": 4,
            "turn_index": 2,
            "message": "",
            "data": {
                "message": {
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": "tu-shared-id",
                            "content": "Epoch 1/4 step 50/100 loss=0.88 val_r=0.77",
                            "is_error": False,
                        }
                    ]
                }
            },
            "timestamp": now - timedelta(seconds=20),
        },
    ]
    norm = _normalize_turns(interleaved_turns)
    # b1's session_completed must NOT wipe b2's still-active step_index=1 tool
    assert len(norm["open_active_tools"]) == 1
    assert norm["open_active_tools"][0]["parameters"]["CommandLine"] == "weave exec status job-b2"
    # b2's tool_result matched b2's tool_use (not wiped by b1's session_completed)
    assert len(norm["tool_outputs_by_branch"]["b2_unet"]) == 1
    assert (
        norm["tool_outputs_by_branch"]["b2_unet"][0]["parameters"]["CommandLine"]
        == "weave exec logs job-b2"
    )
    assert len(norm["tool_outputs_by_branch"]["b1_cnn"]) == 1
    assert norm["has_unresolved_failure_by_branch"]["b2_unet"] is False
    # b1's unresolved error at turn 3 was cleared by its tool_use at turn 5, let's check isolation
    assert norm["has_unresolved_failure_by_branch"]["b1_cnn"] is False

    # Re-verify unresolved failure isolation when b1 errors and b2 succeeds
    err_norm = _normalize_turns([*interleaved_turns[:3], interleaved_turns[6]])
    assert err_norm["has_unresolved_failure_by_branch"]["b1_cnn"] is True
    assert err_norm["has_unresolved_failure_by_branch"]["b2_unet"] is False

    # 2. End-to-end HTTP GET /api/labs/{id}/live with 2 concurrent branches on distinct episodes
    #    (NO live_jobs files on disk — purely turn-derived telemetry!)
    db = LabDB(paths.db_path)
    try:
        db.upsert_branch(
            BranchRecord(
                branch_id="b1_cnn",
                lab_id=lab_id,
                display_name="Dilated CNN",
                architecture_family="dilated_conv",
                hypothesis="Dilated residual convs",
                color_slot=0,
                state=BranchState.ACTIVE,
                created_round=1,
                created_at=now - timedelta(minutes=25),
                updated_at=now - timedelta(minutes=1),
            )
        )
        db.upsert_branch(
            BranchRecord(
                branch_id="b2_unet",
                lab_id=lab_id,
                display_name="Borzoi U-Net",
                architecture_family="residual_unet",
                hypothesis="Multi-scale U-Net",
                color_slot=1,
                state=BranchState.ACTIVE,
                created_round=1,
                created_at=now - timedelta(minutes=24),
                updated_at=now - timedelta(minutes=1),
            )
        )
        db.upsert_round_allocation(
            RoundAllocation(
                round_id=2,
                branch_id="b1_cnn",
                budget_cap=40.0,
                eval_cap=2,
                status="running",
            )
        )
        db.upsert_round_allocation(
            RoundAllocation(
                round_id=2,
                branch_id="b2_unet",
                budget_cap=40.0,
                eval_cap=2,
                status="running",
            )
        )

        # Stale Round 1 episode for b1_cnn (ep=1) — must be excluded once b1 has ep=2!
        db.insert_turn(
            TurnEvent(
                event_type="session_started",
                lab_id=lab_id,
                branch_id="b1_cnn",
                round_id=1,
                episode_id=1,
                turn_index=0,
                timestamp=now - timedelta(minutes=20),
            )
        )
        db.insert_turn(
            TurnEvent(
                event_type="step_update",
                lab_id=lab_id,
                branch_id="b1_cnn",
                round_id=1,
                episode_id=1,
                turn_index=1,
                data={
                    "step_update": {
                        "step_type": "tool",
                        "step_index": 1,
                        "state": "DONE",
                        "tool_info": {
                            "name": "run_command",
                            "parameters": {"CommandLine": "weave exec status job-b1-old"},
                            "output": (
                                '{"job_id":"job-b1-old","backend":"colab","state":"SUCCEEDED"}\n'
                                "--- LOGS ---\n"
                                "[model] StaleCNNv0 params=1,000,000 (1.0M)\n"
                                "Epoch 1/2 step 10/10 loss=9.990 val_r=0.111\n"
                            ),
                        },
                    }
                },
                timestamp=now - timedelta(minutes=18),
            )
        )
        db.insert_turn(
            TurnEvent(
                event_type="session_completed",
                lab_id=lab_id,
                branch_id="b1_cnn",
                round_id=1,
                episode_id=1,
                turn_index=2,
                timestamp=now - timedelta(minutes=16),
            )
        )

        # Interleaved concurrent Round 2 turns: b1_cnn on ep=2, b2_unet on ep=3, coordinator ep=4
        db.insert_turn(
            TurnEvent(
                event_type="session_started",
                lab_id=lab_id,
                branch_id="b1_cnn",
                round_id=2,
                episode_id=2,
                turn_index=0,
                timestamp=now - timedelta(minutes=8),
            )
        )
        db.insert_turn(
            TurnEvent(
                event_type="session_started",
                lab_id=lab_id,
                branch_id="b2_unet",
                round_id=2,
                episode_id=3,
                turn_index=0,
                timestamp=now - timedelta(minutes=7, seconds=30),
            )
        )
        db.insert_turn(
            TurnEvent(
                event_type="step_update",
                lab_id=lab_id,
                branch_id="b1_cnn",
                round_id=2,
                episode_id=2,
                turn_index=1,
                data={
                    "step_update": {
                        "step_type": "tool",
                        "step_index": 1,
                        "state": "DONE",
                        "tool_info": {
                            "name": "run_command",
                            "parameters": {"CommandLine": "weave exec status job-b1-r2"},
                            "output": (
                                '{"job_id":"job-b1-r2","backend":"colab","state":"RUNNING"}\n'
                                "--- LOGS ---\n"
                                "[model] DilatedCNNv2 params=12,500,000 (12.5M)\n"
                                "Epoch 1/6 step 100/200 loss=1.420\n"
                                "ep 1/6 | loss=1.350 val_r=0.742 tr=20s val=3s\n"
                            ),
                        },
                    }
                },
                timestamp=now - timedelta(minutes=5),
            )
        )
        db.insert_turn(
            TurnEvent(
                event_type="step_update",
                lab_id=lab_id,
                branch_id="b2_unet",
                round_id=2,
                episode_id=3,
                turn_index=1,
                data={
                    "step_update": {
                        "step_type": "tool",
                        "step_index": 1,
                        "state": "DONE",
                        "tool_info": {
                            "name": "run_command",
                            "parameters": {"CommandLine": "weave exec status job-b2-r2"},
                            "output": (
                                '{"job_id":"job-b2-r2","backend":"colab","state":"RUNNING"}\n'
                                "--- LOGS ---\n"
                                "# Sibling note referencing job-b1-r2 must not contaminate b1\n"
                                "[model] BorzoiUNetv2 params=26,000,000 (26.0M)\n"
                                "Epoch 2/8 step 150/300 loss=0.910\n"
                                "ep 2/8 | loss=0.880 val_r=0.831 tr=30s val=4s\n"
                            ),
                        },
                    }
                },
                timestamp=now - timedelta(minutes=4),
            )
        )
        # Newer coordinator turn with distinct episode_id=4 and branch_id=None!
        db.insert_turn(
            TurnEvent(
                event_type="assistant_turn",
                lab_id=lab_id,
                branch_id=None,
                round_id=2,
                episode_id=4,
                turn_index=0,
                message="Coordinator monitoring concurrent round 2 branches.",
                data={"role": "coordinator"},
                timestamp=now - timedelta(minutes=1),
            )
        )
    finally:
        db.close()

    token = "concurrent-turns-token"
    headers = {"Authorization": f"Bearer {token}"}
    app = create_web_app(weave_home, token)
    with TestClient(app) as client:
        resp = client.get(f"/api/labs/{lab_id}/live", headers=headers)
        assert resp.status_code == 200
        live = resp.json()
        _assert_all_floats_finite(live)
        pf = live["portfolio"]
        assert pf["enabled"] is True
        by_bid = {b["branch_id"]: b for b in pf["branches"]}
        assert set(by_bid) == {"b1_cnn", "b2_unet"}

        b1 = by_bid["b1_cnn"]
        assert b1["active_job"] is not None
        assert b1["active_job"]["job_id"] == "job-b1-r2"
        assert b1["training"]["model_name"] == "DilatedCNNv2"
        assert b1["training"]["latest_loss"] == pytest.approx(1.350)
        assert b1["training"]["latest_val_score"] == pytest.approx(0.742)
        assert b1["training"]["current_epoch"] == 1
        assert b1["training"]["total_epochs"] == 6

        b2 = by_bid["b2_unet"]
        assert b2["active_job"] is not None
        assert b2["active_job"]["job_id"] == "job-b2-r2"
        assert b2["training"]["model_name"] == "BorzoiUNetv2"
        assert b2["training"]["latest_loss"] == pytest.approx(0.880)
        assert b2["training"]["latest_val_score"] == pytest.approx(0.831)
        assert b2["training"]["current_epoch"] == 2
        assert b2["training"]["total_epochs"] == 8


def test_web_get_endpoints_read_only_legacy_premigration_db_zero_writes(
    sandbox_tmp_dir: Path,
) -> None:
    """MEDIUM #4: GET endpoints read 0o444 legacy pre-migration DB in 0o555 dir without writes."""
    import hashlib
    import os

    from weave.lab.ledger import GENESIS_HASH, compute_entry_hash
    from weave.types import LedgerEntry
    from weave.web.server import create_web_app

    weave_home = sandbox_tmp_dir / ".weave_ro_legacy"
    lab_id = "lab-legacy-ro"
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
        max_compute_budget=25.0,
        reserve_budget=2.0,
        max_val_evals=10,
        created_at=now - timedelta(minutes=30),
    )
    atomic_write_text(paths.policy_path, policy.canonical_json() + "\n", mode=0o600)
    atomic_write_text(paths.policy_sha256_path, policy.canonical_sha256() + "\n", mode=0o600)

    ev1 = EvalReceipt(
        eval_id=1,
        lab_id=lab_id,
        phase="research",
        primary_metric=policy.primary_metric,
        higher_is_better=True,
        primary_score=0.77,
        sbs_score=0.88,
        infer_s=1.2,
        ckpt_mb=15.0,
        compute_cost=1.5,
        backend="local",
        git_commit="aaa111",
        code_tree_sha256="a" * 64,
        checkpoint_sha256="b" * 64,
        created_at=now - timedelta(minutes=10),
    )
    dec1 = DecisionRecord(
        decision_id=1,
        lab_id=lab_id,
        action=DecisionAction.KEEP,
        rationale="Legacy eval kept",
        eval_id=1,
        promoted=True,
        best_eval_id=1,
        git_commit="aaa111",
        created_at=now - timedelta(minutes=9),
    )
    lease1 = LeaseRecord(
        lease_id="lease-legacy-1",
        lab_id=lab_id,
        idempotency_key=f"{lab_id}:colab:T4:1",
        backend="colab",
        gpu_shape="T4",
        state=LeaseState.TERMINATED,
        worker_ref="colab:vm-legacy",
        hard_ttl_s=3600,
        idle_reap_s=300,
        max_budget=10.0,
        estimated_cost=2.0,
        burn_rate_per_hr=1.5,
        created_at=now - timedelta(minutes=20),
        last_activity_at=now - timedelta(minutes=12),
        terminated_at=now - timedelta(minutes=12),
    )

    # Create a strictly legacy pre-migration SQLite DB (WAL mode, NO branches, NO portfolio_rounds,
    # NO branch_id/round_id/lease_id columns).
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
            CREATE TABLE turns (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                event_type TEXT NOT NULL,
                lab_id TEXT NOT NULL,
                episode_id INTEGER,
                turn_index INTEGER,
                isolation_tier TEXT NOT NULL,
                message TEXT NOT NULL,
                data_json TEXT NOT NULL,
                timestamp TEXT NOT NULL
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
            (now.isoformat(), "pypi.org", 443, "CONNECT", 1, "allowlist", "packages"),
        )
        conn.execute(
            """
            INSERT INTO turns (
                event_type, lab_id, episode_id, turn_index, isolation_tier,
                message, data_json, timestamp
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                "session_started",
                lab_id,
                1,
                0,
                IsolationTier.TIER_A_STRICT.value,
                "legacy start",
                "{}",
                (now - timedelta(minutes=15)).isoformat(),
            ),
        )
        conn.commit()
    finally:
        conn.close()

    # Legacy global_leases.db without branch_id column (WAL mode)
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

    # Valid hash-chained ledger matching ev1 + dec1
    ev_payload = ev1.model_dump(mode="json")
    h1 = compute_entry_hash(GENESIS_HASH, ev_payload)
    e1 = LedgerEntry(
        seq=1,
        kind="eval",
        lab_id=lab_id,
        timestamp=ev1.created_at,
        isolation_tier=ev1.isolation_tier,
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
        isolation_tier=dec1.isolation_tier,
        payload=dec_payload,
        prev_hash=h1,
        entry_hash=h2,
    )
    atomic_write_text(
        paths.ledger_path,
        e1.model_dump_json() + "\n" + e2.model_dump_json() + "\n",
        mode=0o444,
    )

    lab_db_sha_before = hashlib.sha256(paths.db_path.read_bytes()).hexdigest()
    leases_db_sha_before = hashlib.sha256(paths.global_leases_db.read_bytes()).hexdigest()
    lab_entries_before = sorted(p.name for p in paths.lab_home.iterdir())

    token = "legacy-ro-token"
    headers = {"Authorization": f"Bearer {token}"}
    app = create_web_app(weave_home, token)

    # Lock both DB files (0o444) and directories (0o555) read-only!
    os.chmod(paths.db_path, 0o444)
    os.chmod(paths.global_leases_db, 0o444)
    os.chmod(paths.lab_home, 0o555)
    os.chmod(weave_home, 0o555)
    try:
        with TestClient(app) as client:
            for endpoint in (
                "/api/labs",
                f"/api/labs/{lab_id}/live",
                f"/api/labs/{lab_id}/summary",
                f"/api/labs/{lab_id}/ledger",
                f"/api/labs/{lab_id}/receipts/1",
                f"/api/labs/{lab_id}/leases",
                f"/api/labs/{lab_id}/egress",
            ):
                resp = client.get(endpoint, headers=headers)
                assert resp.status_code == 200, f"{endpoint} failed: {resp.status_code} {resp.text}"
                payload = resp.json()
                _assert_all_floats_finite(payload)

            summary = client.get(f"/api/labs/{lab_id}/summary", headers=headers).json()
            assert summary["best_eval_id"] == 1
            assert summary["best_score"] == pytest.approx(0.77)
            assert summary["compute_used"] == pytest.approx(3.5)
            assert summary["integrity"]["policy_ok"] is True
            assert summary["integrity"]["chain_ok"] is True
            assert summary["portfolio"]["enabled"] is False

            ledger = client.get(f"/api/labs/{lab_id}/ledger", headers=headers).json()
            assert ledger["chain_ok"] is True
            assert len(ledger["evals"]) == 1

            leases = client.get(f"/api/labs/{lab_id}/leases", headers=headers).json()
            assert len(leases["leases"]) == 1
            assert leases["leases"][0]["lease_id"] == "lease-legacy-1"

            egress = client.get(f"/api/labs/{lab_id}/egress", headers=headers).json()
            assert egress["total_requests"] == 1
            assert egress["allowed_count"] == 1

            live = client.get(f"/api/labs/{lab_id}/live", headers=headers).json()
            assert live["compute"]["recorded_used"] == pytest.approx(3.5)
            assert live["portfolio"]["enabled"] is False

        # Also verify SSE fallback cursor/poll reads 0o444 legacy DB cleanly without writes
        from weave.web.api import _init_poll_cursor_sync, _poll_sqlite_changes_sync

        cursor = _init_poll_cursor_sync(paths, lab_id)
        assert cursor["eval_id"] == 1
        assert cursor["decision_id"] == 1
        assert _poll_sqlite_changes_sync(paths, lab_id, cursor) == []

        assert hashlib.sha256(paths.db_path.read_bytes()).hexdigest() == lab_db_sha_before
        assert (
            hashlib.sha256(paths.global_leases_db.read_bytes()).hexdigest() == leases_db_sha_before
        )
        assert sorted(p.name for p in paths.lab_home.iterdir()) == lab_entries_before
    finally:
        os.chmod(weave_home, 0o755)
        os.chmod(paths.lab_home, 0o755)
        os.chmod(paths.db_path, 0o644)
        os.chmod(paths.global_leases_db, 0o644)
        os.chmod(paths.ledger_path, 0o644)


def test_web_api_portfolio_polish_pareto_pruned_fallback_and_clean_feed(
    sandbox_tmp_dir: Path,
) -> None:
    """Verify /summary pareto branch metadata, no pruned-branch fallback, and clean agy feed."""
    from weave.web.server import create_web_app

    weave_home = sandbox_tmp_dir / ".weave"
    now = datetime.now(UTC)

    # 0. Single-branch lab: pareto_points must include branch fields defaulting to None.
    single_lab_id = "lab-single-pareto-defaults"
    _seed_lab(weave_home, single_lab_id)

    # 1. Multi-branch portfolio lab: 2 completed closed-form survivors + 1 pruned branch with logs.
    lab_id = "lab-portfolio-polish"
    paths = LabPaths.for_lab(lab_id, weave_home=weave_home)
    paths.ensure_dirs(create_worktree=False)

    policy = CampaignPolicy(
        lab_id=lab_id,
        task_name="seq2function",
        primary_metric="fragment_all.pearson_r",
        higher_is_better=True,
        allowed_backends=["local", "colab"],
        allowed_gpus=["L4"],
        max_compute_budget=100.0,
        reserve_budget=10.0,
        budget_unit="ccu",
        max_val_evals=12,
        feedback_mode=FeedbackMode.FULL,
        egress_profile=EgressProfile.PACKAGES_LITERATURE,
        eval_isolation_mode=EvalIsolationMode.STRICT_BLIND,
        isolation_tier=IsolationTier.TIER_A_STRICT,
        exploration_mode=ExplorationMode.PORTFOLIO,
        portfolio_branches=3,
        max_parallel_branches=2,
        portfolio_branch_specs=["Ridge Regression", "GBDT LightGBM", "PyTorch MLP"],
        created_at=now - timedelta(minutes=60),
    )
    atomic_write_text(paths.policy_path, policy.canonical_json() + "\n", mode=0o600)
    atomic_write_text(paths.policy_sha256_path, policy.canonical_sha256() + "\n", mode=0o600)

    db = LabDB(paths.db_path)
    try:
        ledger = LedgerStore(paths, db, policy.feedback_mode)
        ev1 = EvalReceipt(
            eval_id=1,
            lab_id=lab_id,
            branch_id="b3_pytorch_mlp",
            round_id=1,
            phase="research",
            primary_metric=policy.primary_metric,
            higher_is_better=True,
            primary_score=0.410,
            infer_s=2.4,
            ckpt_mb=24.0,
            compute_cost=6.0,
            backend="colab",
            gpu_shape="L4",
            git_commit="111aaaa",
            created_at=now - timedelta(minutes=40),
        )
        ev2 = EvalReceipt(
            eval_id=2,
            lab_id=lab_id,
            branch_id="b2_gbdt_lgbm",
            round_id=2,
            phase="research",
            primary_metric=policy.primary_metric,
            higher_is_better=True,
            primary_score=0.865,
            infer_s=0.4,
            ckpt_mb=4.0,
            compute_cost=1.0,
            backend="local",
            gpu_shape=None,
            git_commit="222bbbb",
            created_at=now - timedelta(minutes=20),
        )
        ev3 = EvalReceipt(
            eval_id=3,
            lab_id=lab_id,
            branch_id="b1_ridge_reg",
            round_id=2,
            phase="research",
            primary_metric=policy.primary_metric,
            higher_is_better=True,
            primary_score=0.910,
            infer_s=0.2,
            ckpt_mb=1.5,
            compute_cost=0.5,
            backend="local",
            gpu_shape=None,
            git_commit="333cccc",
            created_at=now - timedelta(minutes=10),
        )
        for ev in (ev1, ev2, ev3):
            ledger.append_eval(ev)

        ledger.append_decision(
            DecisionRecord(
                lab_id=lab_id,
                branch_id="b3_pytorch_mlp",
                round_id=1,
                action=DecisionAction.DISCARD,
                rationale="MLP overfit on small tabular split",
                eval_id=1,
                promoted=False,
                best_eval_id=None,
                git_commit="111aaaa",
                created_at=now - timedelta(minutes=39),
            )
        )
        ledger.append_decision(
            DecisionRecord(
                lab_id=lab_id,
                branch_id="b1_ridge_reg",
                round_id=2,
                action=DecisionAction.KEEP,
                rationale="Closed-form Ridge reached 0.910 Pearson r",
                eval_id=3,
                promoted=True,
                best_eval_id=3,
                git_commit="333cccc",
                created_at=now - timedelta(minutes=9),
            )
        )

        db.upsert_branch(
            BranchRecord(
                branch_id="b1_ridge_reg",
                lab_id=lab_id,
                display_name="Ridge Regression",
                architecture_family="linear_ridge",
                hypothesis="L2-regularized closed-form linear model",
                color_slot=0,
                state=BranchState.COMPLETED,
                best_eval_id=3,
                created_round=1,
                cumulative_cost=0.5,
                evals_used=1,
                round_budget_cap=30.0,
                round_eval_cap=2,
                created_at=now - timedelta(minutes=55),
                updated_at=now - timedelta(minutes=9),
            )
        )
        db.upsert_branch(
            BranchRecord(
                branch_id="b2_gbdt_lgbm",
                lab_id=lab_id,
                display_name="GBDT LightGBM",
                architecture_family="gbdt",
                hypothesis="Gradient boosted trees on motif features",
                color_slot=1,
                state=BranchState.COMPLETED,
                best_eval_id=2,
                created_round=1,
                cumulative_cost=1.0,
                evals_used=1,
                round_budget_cap=30.0,
                round_eval_cap=2,
                created_at=now - timedelta(minutes=54),
                updated_at=now - timedelta(minutes=19),
            )
        )
        db.upsert_branch(
            BranchRecord(
                branch_id="b3_pytorch_mlp",
                lab_id=lab_id,
                display_name="PyTorch MLP",
                architecture_family="mlp",
                hypothesis="3-layer MLP with cosine schedule",
                color_slot=2,
                state=BranchState.PRUNED,
                best_eval_id=1,
                created_round=1,
                pruned_round=1,
                prune_rationale="Pruned after Round 1 underperformance",
                cumulative_cost=6.0,
                evals_used=1,
                round_budget_cap=30.0,
                round_eval_cap=2,
                created_at=now - timedelta(minutes=53),
                updated_at=now - timedelta(minutes=38),
            )
        )

        db.upsert_round_allocation(
            RoundAllocation(
                round_id=1,
                branch_id="b3_pytorch_mlp",
                budget_cap=30.0,
                eval_cap=2,
                status="pruned",
                cost_spent=6.0,
                evals_used=1,
            )
        )
        db.upsert_round_allocation(
            RoundAllocation(
                round_id=2,
                branch_id="b1_ridge_reg",
                budget_cap=30.0,
                eval_cap=2,
                status="completed",
                cost_spent=0.5,
                evals_used=1,
            )
        )
        db.upsert_round_allocation(
            RoundAllocation(
                round_id=2,
                branch_id="b2_gbdt_lgbm",
                budget_cap=30.0,
                eval_cap=2,
                status="completed",
                cost_spent=1.0,
                evals_used=1,
            )
        )

        # Seed agy result events (clean response, dict-only dump, stringified dict dump, message
        # fallback), a file edit turn, a session_completed turn, and an untagged coordinator note.
        turn_seeds = [
            TurnEvent(
                event_type="result",
                lab_id=lab_id,
                branch_id="b3_pytorch_mlp",
                round_id=1,
                episode_id=1,
                turn_index=1,
                isolation_tier=IsolationTier.TIER_A_STRICT,
                message="",
                data={
                    "event": "result",
                    "result": (
                        "{'conversation_id': 'conv-raw-str', 'status': 'SUCCESS', "
                        "'usage': {'input_tokens': 110, 'output_tokens': 25}}"
                    ),
                },
                timestamp=now - timedelta(minutes=41),
            ),
            TurnEvent(
                event_type="result",
                lab_id=lab_id,
                branch_id="b2_gbdt_lgbm",
                round_id=2,
                episode_id=2,
                turn_index=1,
                isolation_tier=IsolationTier.TIER_A_STRICT,
                message="",
                data={
                    "event": "result",
                    "result": {
                        "conversation_id": "conv-dict-only",
                        "status": "SUCCESS",
                        "usage": {"input_tokens": 300, "output_tokens": 50},
                    },
                },
                timestamp=now - timedelta(minutes=22),
            ),
            TurnEvent(
                event_type="result",
                lab_id=lab_id,
                branch_id="b2_gbdt_lgbm",
                round_id=2,
                episode_id=2,
                turn_index=2,
                isolation_tier=IsolationTier.TIER_A_STRICT,
                message="LightGBM tuning converged cleanly at 400 trees.",
                data={
                    "event": "result",
                    "result": {
                        "conversation_id": "conv-msg-fallback",
                        "status": "SUCCESS",
                        "usage": {"input_tokens": 180, "output_tokens": 30},
                    },
                },
                timestamp=now - timedelta(minutes=21),
            ),
            TurnEvent(
                event_type="step_update",
                lab_id=lab_id,
                branch_id="b1_ridge_reg",
                round_id=2,
                episode_id=3,
                turn_index=1,
                isolation_tier=IsolationTier.TIER_A_STRICT,
                message="",
                data={
                    "step_update": {
                        "step_index": 1,
                        "step_type": "tool",
                        "state": "DONE",
                        "tool_info": {
                            "name": "write_file",
                            "parameters": {"Path": "ridge_solver.py"},
                            "output": "ok",
                        },
                    }
                },
                timestamp=now - timedelta(minutes=12),
            ),
            TurnEvent(
                event_type="result",
                lab_id=lab_id,
                branch_id="b1_ridge_reg",
                round_id=2,
                episode_id=3,
                turn_index=2,
                isolation_tier=IsolationTier.TIER_A_STRICT,
                message="",
                data={
                    "event": "result",
                    "result": {
                        "conversation_id": "conv-agy-clean",
                        "status": "SUCCESS",
                        "response": "Completed Ridge closed-form solve with Pearson r=0.910.",
                        "usage": {"input_tokens": 250, "output_tokens": 45},
                    },
                },
                timestamp=now - timedelta(minutes=11),
            ),
            TurnEvent(
                event_type="session_completed",
                lab_id=lab_id,
                branch_id="b1_ridge_reg",
                round_id=2,
                episode_id=3,
                turn_index=3,
                isolation_tier=IsolationTier.TIER_A_STRICT,
                message="Ridge branch round 2 session finished",
                data={},
                timestamp=now - timedelta(minutes=8),
            ),
            TurnEvent(
                event_type="assistant_turn",
                lab_id=lab_id,
                branch_id=None,
                round_id=None,
                episode_id=4,
                turn_index=1,
                isolation_tier=IsolationTier.TIER_A_STRICT,
                message="Coordinator selected Ridge Regression as campaign winner.",
                data={"role": "coordinator"},
                timestamp=now - timedelta(minutes=5),
            ),
        ]
        for turn in turn_seeds:
            db.insert_turn(turn)
    finally:
        db.close()

    # Seed ONLY the pruned branch with a Round 1 live_job + log curve (step_points & val_points).
    paths.live_jobs_dir.mkdir(parents=True, exist_ok=True)
    pruned_job_meta = {
        "job_id": "job-b3-r1",
        "branch_id": "b3_pytorch_mlp",
        "round_id": 1,
        "color_slot": 2,
        "backend": "colab",
        "gpu_shape": "L4",
        "command_line": "python3 train_mlp.py --epochs 4",
        "state": "SUCCEEDED",
        "started_at": (now - timedelta(minutes=41)).isoformat(),
        "updated_at": (now - timedelta(minutes=40)).isoformat(),
        "finished_at": (now - timedelta(minutes=40)).isoformat(),
    }
    pruned_job_log = "\n".join(
        [
            "[model] FlatMLP params=2,100,000 (2.1M)",
            "[ep 1/4 step 100/200] loss=2.8500 lr=1.0e-03",
            "[ep 1/4 step 200/200] loss=2.3100 lr=1.0e-03",
            "[VAL ep 1/4] pearson_r=0.3900",
        ]
    )
    atomic_write_text(
        paths.live_jobs_dir / "job-b3-r1.json", json.dumps(pruned_job_meta), mode=0o600
    )
    atomic_write_text(paths.live_jobs_dir / "job-b3-r1.log", pruned_job_log + "\n", mode=0o600)

    token = "portfolio-polish-token"
    headers = {"Authorization": f"Bearer {token}"}
    app = create_web_app(weave_home, token)

    with TestClient(app) as client:
        # 1a. Single-branch /summary pareto_points default branch fields to None.
        single_sum = client.get(f"/api/labs/{single_lab_id}/summary", headers=headers).json()
        assert len(single_sum["pareto_points"]) >= 1
        for pt in single_sum["pareto_points"]:
            assert pt["branch_id"] is None
            assert pt["round_id"] is None
            assert pt["branch_name"] is None
            assert pt["branch_color_hex"] is None

        # 1b. Portfolio /summary pareto_points match /ledger eval branch metadata.
        pf_sum = client.get(f"/api/labs/{lab_id}/summary", headers=headers).json()
        pf_led = client.get(f"/api/labs/{lab_id}/ledger", headers=headers).json()
        _assert_all_floats_finite(pf_sum)
        led_by_id = {ev["eval_id"]: ev for ev in pf_led["evals"]}
        pareto_by_id = {pt["eval_id"]: pt for pt in pf_sum["pareto_points"]}
        assert set(pareto_by_id) == {1, 2, 3}
        for eid in (1, 2, 3):
            for key in ("branch_id", "round_id", "branch_name", "branch_color_hex"):
                assert pareto_by_id[eid][key] == led_by_id[eid][key], (
                    f"pareto_points[{eid}][{key!r}] mismatch"
                )
        assert pareto_by_id[3]["branch_id"] == "b1_ridge_reg"
        assert pareto_by_id[3]["round_id"] == 2
        assert pareto_by_id[3]["branch_name"] == "Ridge Regression"
        assert pareto_by_id[3]["branch_color_hex"] == branch_color_hex(0)
        assert pareto_by_id[1]["branch_id"] == "b3_pytorch_mlp"
        assert pareto_by_id[1]["round_id"] == 1
        assert pareto_by_id[1]["branch_name"] == "PyTorch MLP"
        assert pareto_by_id[1]["branch_color_hex"] == branch_color_hex(2)

        # 2. /live must NOT fall back to the pruned branch in top-level training/active_job/briefing
        live_resp = client.get(f"/api/labs/{lab_id}/live", headers=headers)
        assert live_resp.status_code == 200
        live = live_resp.json()
        _assert_all_floats_finite(live)

        assert live["active_job"] is None
        tr = live["training"]
        assert tr["source"] == "none"
        assert tr["step_points"] == []
        assert tr["epoch_points"] == []
        assert tr["val_points"] == []
        assert tr["latest_loss"] is None
        assert tr["latest_val_score"] is None

        briefing = live["briefing"]
        assert briefing["branch_id"] == "b1_ridge_reg"
        assert briefing["branch_name"] == "Ridge Regression"
        assert briefing["model_name"] == "Ridge Regression"
        assert "Ridge Regression" in briefing["summary"]
        assert "0.9100" in briefing["summary"]
        assert "FlatMLP" not in briefing["summary"]
        assert "FlatMLP" not in briefing["headline"]
        assert "0.3900" not in briefing["summary"]
        assert "\u2014" not in briefing["summary"]
        assert " \u2013 " not in briefing["summary"]

        # Pruned branch still preserves its own telemetry inside portfolio.branches!
        branch_map = {b["branch_id"]: b for b in live["portfolio"]["branches"]}
        pruned_tr = branch_map["b3_pytorch_mlp"]["training"]
        assert pruned_tr["source"] == "logs"
        assert len(pruned_tr["step_points"]) == 2
        assert len(pruned_tr["val_points"]) == 1
        assert pruned_tr["val_points"][0]["val_score"] == pytest.approx(0.39)
        assert pruned_tr["model_name"] == "FlatMLP"

        # 3. /live feed carries branch metadata & suppresses raw agy dict repr dumps.
        feed = live["feed"]
        assert len(feed) >= 6
        for item in feed:
            for key in ("branch_id", "round_id", "branch_name", "branch_color_hex"):
                assert key in item, f"Feed item {item['id']} missing {key!r}"
            assert "conversation_id" not in str(item.get("detail") or "")
            assert "conversation_id" not in str(item.get("raw_excerpt") or "")
            assert not str(item.get("detail") or "").lstrip().startswith("{'")

        feed_by_id = {item["id"]: item for item in feed}
        assert feed_by_id["eval-3"]["branch_id"] == "b1_ridge_reg"
        assert feed_by_id["eval-3"]["round_id"] == 2
        assert feed_by_id["eval-3"]["branch_name"] == "Ridge Regression"
        assert feed_by_id["eval-3"]["branch_color_hex"] == branch_color_hex(0)
        assert feed_by_id["eval-1"]["branch_id"] == "b3_pytorch_mlp"
        assert feed_by_id["eval-1"]["round_id"] == 1
        assert feed_by_id["eval-1"]["branch_name"] == "PyTorch MLP"
        assert feed_by_id["eval-1"]["branch_color_hex"] == branch_color_hex(2)

        code_items = [item for item in feed if item["kind"] == "code"]
        assert len(code_items) == 1
        assert code_items[0]["branch_id"] == "b1_ridge_reg"
        assert code_items[0]["round_id"] == 2
        assert code_items[0]["branch_name"] == "Ridge Regression"
        assert code_items[0]["branch_color_hex"] == branch_color_hex(0)

        note_items = [item for item in feed if item["kind"] == "note"]
        note_details = [item["detail"] for item in note_items]
        assert any("Completed Ridge closed-form solve" in d for d in note_details)
        assert any("LightGBM tuning converged cleanly" in d for d in note_details)
        assert any("Coordinator selected Ridge Regression" in d for d in note_details)
        # Only the 3 clean notes should appear (dict-only & stringified-dict dumps suppressed).
        assert len(note_items) == 3

        ridge_note = next(
            it for it in note_items if "Completed Ridge closed-form solve" in it["detail"]
        )
        assert ridge_note["branch_id"] == "b1_ridge_reg"
        assert ridge_note["round_id"] == 2
        assert ridge_note["branch_name"] == "Ridge Regression"
        assert ridge_note["branch_color_hex"] == branch_color_hex(0)

        lgbm_note = next(
            it for it in note_items if "LightGBM tuning converged cleanly" in it["detail"]
        )
        assert lgbm_note["branch_id"] == "b2_gbdt_lgbm"
        assert lgbm_note["round_id"] == 2
        assert lgbm_note["branch_name"] == "GBDT LightGBM"
        assert lgbm_note["branch_color_hex"] == branch_color_hex(1)

        coord_note = next(
            it for it in note_items if "Coordinator selected Ridge Regression" in it["detail"]
        )
        assert coord_note["branch_id"] is None
        assert coord_note["round_id"] is None
        assert coord_note["branch_name"] is None
        assert coord_note["branch_color_hex"] is None

        job_items = [item for item in feed if item["id"].startswith("job-")]
        assert len(job_items) == 1
        assert job_items[0]["branch_id"] == "b3_pytorch_mlp"
        assert job_items[0]["round_id"] == 1
        assert job_items[0]["branch_name"] == "PyTorch MLP"
        assert job_items[0]["branch_color_hex"] == branch_color_hex(2)

        session_items = [item for item in feed if item["id"].startswith("session-")]
        assert len(session_items) == 1
        assert session_items[0]["branch_id"] == "b1_ridge_reg"
        assert session_items[0]["round_id"] == 2
        assert session_items[0]["branch_name"] == "Ridge Regression"
        assert session_items[0]["branch_color_hex"] == branch_color_hex(0)

        # 4. If all branches become pruned/failed, top-level training still stays clean (no leak).
        db_all_pruned = LabDB(paths.db_path)
        try:
            for bid in ("b1_ridge_reg", "b2_gbdt_lgbm"):
                rec = db_all_pruned.get_branch(bid)
                assert rec is not None
                db_all_pruned.upsert_branch(
                    rec.model_copy(update={"state": BranchState.PRUNED, "pruned_round": 2})
                )
        finally:
            db_all_pruned.close()

        all_pruned_live = client.get(f"/api/labs/{lab_id}/live", headers=headers).json()
        assert all_pruned_live["active_job"] is None
        assert all_pruned_live["training"]["source"] == "none"
        assert all_pruned_live["training"]["step_points"] == []
        assert all_pruned_live["training"]["val_points"] == []
        assert "FlatMLP" not in all_pruned_live["briefing"]["summary"]
        assert "FlatMLP" not in (all_pruned_live["briefing"]["model_name"] or "")
        # Pruned branch telemetry remains available inside portfolio.branches.
        ap_b3 = next(
            b
            for b in all_pruned_live["portfolio"]["branches"]
            if b["branch_id"] == "b3_pytorch_mlp"
        )
        assert len(ap_b3["training"]["step_points"]) == 2


def test_web_live_parses_multifold_epochs_cv_folds_aliases_and_prose_guards() -> None:
    """Parse real-world multi-fold neural, CV fold, and trial logs while rejecting prose rounds."""
    from weave.web.api import _line_has_training_signal, _parse_training_telemetry

    now = datetime.now(UTC)
    mpra_policy = CampaignPolicy(
        lab_id="lab-mpra-live",
        task_name="seq2function",
        primary_metric="fragment_all.pearson_r",
        higher_is_better=True,
    )

    # 1. Multi-fold PyTorch logs: `[fold F | ep E/T] loss=... val_r=... rmse=...`
    #    Must extract `val_r` (not `rmse`), and reset cleanly when fold advances `0 -> 1`.
    neural_log = "\n".join(
        [
            "=== Training r2_conv_sqrt | fold 0/4 ===",
            "[fold 0] start arch=conv params=162,376 warp=sqrt05",
            "[fold 0 | ep 01/11] loss=1.0785 val_r=0.5841 rmse=1.6094 lr=5.3e-04 t=17.5s",
            "[fold 0 | ep 02/11] loss=0.8526 val_r=0.6224 rmse=1.5542 lr=1.0e-03 t=37.2s",
            "[fold 0 | ep 11/11] loss=0.6099 val_r=0.7141 rmse=1.3318 lr=7.0e-06 t=214.9s",
            "=== Training r2_conv_sqrt | fold 1/4 ===",
            "[fold 1 | ep 01/11] loss=1.1077 val_r=0.4875 rmse=1.6311 lr=5.3e-04 t=19.8s",
            "[fold 1 | ep 02/11] loss=0.8701 val_r=0.5923 rmse=1.4670 lr=1.0e-03 t=39.9s",
            "[fold 1 | ep 03/11] loss=0.7791 val_r=0.6446 rmse=1.4337 lr=9.3e-04 t=80.5s",
        ]
    )
    assert _line_has_training_signal(
        "[fold 0 | ep 01/11] loss=1.0785 val_r=0.5841 rmse=1.6094",
        mpra_policy.primary_metric,
    )
    neural_tr, neural_meta = _parse_training_telemetry(
        [
            {
                "row_id": 1,
                "timestamp": now,
                "tool_name": "run_command",
                "parameters": {"CommandLine": "weave exec --backend local -- python3 train.py"},
                "output": neural_log,
            }
        ],
        None,
        mpra_policy,
        {},
    )
    assert neural_tr["source"] == "logs"
    assert neural_tr["x_axis_unit"] == "epoch"
    assert neural_tr["total_epochs"] == 11
    assert neural_tr["current_epoch"] == 3
    # Fold 1 reset must keep only fold 1's 3 epochs (not mix fold 0's ep 11!)
    assert [p["epoch"] for p in neural_tr["epoch_points"]] == [1, 2, 3]
    assert neural_tr["latest_loss"] == pytest.approx(0.7791)
    assert neural_tr["latest_val_score"] == pytest.approx(0.6446)
    assert neural_tr["latest_val_label"] == "val r"
    assert neural_meta["model_params"] == "162,376"

    # 2. Prefixed-tag epoch summaries: `[rkhs_cv ep 1/5] val_pearson_r=0.7172 val_rmse=1.3270`
    rkhs_log = "\n".join(
        [
            "[rkhs_cv ep 1/5] val_pearson_r=0.7172 val_rmse=1.3270 (20.9s)",
            "[rkhs_cv ep 2/5] val_pearson_r=0.7184 val_rmse=1.2718 (19.6s)",
            "[rkhs_cv ep 3/5] val_pearson_r=0.7225 val_rmse=1.2970 (19.5s)",
        ]
    )
    rkhs_tr, _ = _parse_training_telemetry(
        [
            {
                "row_id": 2,
                "timestamp": now,
                "tool_name": "run_command",
                "parameters": {"CommandLine": "python3 train.py --stage rkhs"},
                "output": rkhs_log,
            }
        ],
        None,
        mpra_policy,
        {},
    )
    assert rkhs_tr["x_axis_unit"] == "epoch"
    assert rkhs_tr["current_epoch"] == 3
    assert rkhs_tr["total_epochs"] == 5
    assert rkhs_tr["latest_val_score"] == pytest.approx(0.7225)

    # 3. CV fold progress lines: `[fold 1/5] val_frag_r=0.7290 | ... | val_rmse=1.2947`
    #    Must pick `val_frag_r` over `val_rmse` and expose x_axis_unit="fold", label="Fold".
    gbdt_log = "\n".join(
        [
            "[init] n_rows=6000 | n_gene_clusters=495 | folds=5 | threads=5",
            "[fold 1/5] val_frag_r=0.7290 | s1=0.7301 | val_rmse=1.2947 | val_feat_r=0.8465",
            "[fold 2/5] val_frag_r=0.7335 | s1=0.7393 | val_rmse=1.2341 | val_feat_r=0.8625",
            "[fold 3/5] val_frag_r=0.7638 | s1=0.7499 | val_rmse=1.2094 | val_feat_r=0.8701",
            "[fold 4/5] val_frag_r=0.7026 | s1=0.7068 | val_rmse=1.3199 | val_feat_r=0.8204",
            "[fold 5/5] val_frag_r=0.7544 | s1=0.7504 | val_rmse=1.2047 | val_feat_r=0.8906",
            "[OOF_ENSEMBLE] frag_r=0.7355 | rho=0.6126 | rmse=1.2534",
        ]
    )
    gbdt_tr, _ = _parse_training_telemetry(
        [
            {
                "row_id": 3,
                "timestamp": now,
                "tool_name": "run_command",
                "parameters": {"CommandLine": "weave exec --backend local -- python -u train.py"},
                "output": gbdt_log,
            }
        ],
        None,
        mpra_policy,
        {},
    )
    assert gbdt_tr["source"] == "logs"
    assert gbdt_tr["x_axis_unit"] == "fold"
    assert gbdt_tr["x_axis_label"] == "Fold"
    assert gbdt_tr["current_step"] == 5
    assert gbdt_tr["total_steps"] == 5
    assert len(gbdt_tr["val_points"]) == 5
    assert gbdt_tr["latest_val_score"] == pytest.approx(0.7544)
    assert gbdt_tr["best_local_val_score"] == pytest.approx(0.7638)
    assert gbdt_tr["latest_val_label"] == "val frag r"

    # 4. Trial progress lines: `trial 1/10: val_r=0.7012`
    trial_tr, _ = _parse_training_telemetry(
        [
            {
                "row_id": 4,
                "timestamp": now,
                "tool_name": "run_command",
                "parameters": {"CommandLine": "python3 tune.py"},
                "output": (
                    "trial 1/10: val_rmse=1.35 val_r=0.7012\n"
                    "trial 2/10: val_rmse=1.29 val_r=0.7245\n"
                ),
            }
        ],
        None,
        mpra_policy,
        {},
    )
    assert trial_tr["x_axis_unit"] == "trial"
    assert trial_tr["x_axis_label"] == "Trial"
    assert trial_tr["current_step"] == 2
    assert trial_tr["total_steps"] == 10
    # Prefixed `val_r` must win over earlier `val_rmse` when primary_metric is pearson_r!
    assert trial_tr["latest_val_score"] == pytest.approx(0.7245)

    # 5. Prose portfolio round header MUST NOT trigger standalone round progress!
    prose_line = (
        "Round 1 3-spec OOF : frag_r=0.7033 (s1=0.7037, s0=0.7048) "
        "| feat_r=0.8382 | rmse=1.3190"
    )
    assert not _line_has_training_signal(prose_line, mpra_policy.primary_metric)
    prose_tr, _ = _parse_training_telemetry(
        [
            {
                "row_id": 5,
                "timestamp": now,
                "tool_name": "run_command",
                "parameters": {"CommandLine": "python3 summarize.py"},
                "output": prose_line + "\n",
            }
        ],
        None,
        mpra_policy,
        {},
    )
    assert prose_tr["source"] == "none"
    assert prose_tr["val_points"] == []
    # Round-comparison lines (`Fold 0: R1=0.71 -> R2=0.73`) must NOT misparse `R2` as R-squared!
    assert not _line_has_training_signal(
        "Fold 0: R1=0.7192 -> R2=0.7131 (delta=-0.0060)",
        mpra_policy.primary_metric,
    )

    # 6. Terminal non-training `active_job` (e.g. `weave exec -- ls -la`) falls back to earlier
    #    training live_job / tool output, while a RUNNING new job stays blank until its own logs.
    live_jobs_map = {
        "job-train-1": {
            "job_id": "job-train-1",
            "backend": "local",
            "state": "SUCCEEDED",
            "command_line": "python3 train.py",
            "log_text": (
                "[ep 1/3] loss=1.50 val_pearson_r=0.7100\n"
                "[ep 2/3] loss=1.32 val_pearson_r=0.7320\n"
            ),
            "_started_dt": now - timedelta(minutes=5),
            "_updated_dt": now - timedelta(minutes=2),
        },
        "job-ls-2": {
            "job_id": "job-ls-2",
            "backend": "local",
            "state": "SUCCEEDED",
            "command_line": "ls -la checkpoints",
            "log_text": "total 12\nmodel.pt\n",
            "_started_dt": now - timedelta(minutes=1),
            "_updated_dt": now - timedelta(seconds=55),
        },
    }
    fallback_tr, _ = _parse_training_telemetry(
        [],
        {"job_id": "job-ls-2", "backend": "local", "state": "SUCCEEDED"},
        mpra_policy,
        {},
        live_jobs=live_jobs_map,
    )
    assert fallback_tr["source"] == "logs"
    assert fallback_tr["current_epoch"] == 2
    assert fallback_tr["latest_val_score"] == pytest.approx(0.7320)

    # A newly RUNNING job with no metrics yet must NOT inherit an older completed job's curve!
    running_tr, _ = _parse_training_telemetry(
        [],
        {"job_id": "job-ls-2", "backend": "local", "state": "RUNNING"},
        mpra_policy,
        {},
        live_jobs=live_jobs_map,
    )
    assert running_tr["source"] == "none"
    assert running_tr["epoch_points"] == []


def test_web_hardening_headers_host_origin_redirect_and_session_ttl(
    sandbox_tmp_dir: Path,
) -> None:
    import time

    from weave.web.server import create_web_app

    weave_home = sandbox_tmp_dir / ".weave"
    _seed_lab(weave_home, "lab-sec")
    token = "sec-token-123"
    app = create_web_app(weave_home, token, session_ttl_s=0.15)

    def _assert_security_headers(resp: Any) -> None:
        csp = resp.headers.get("content-security-policy", "")
        assert "default-src 'self'" in csp
        assert "object-src 'none'" in csp
        assert "frame-ancestors 'none'" in csp
        assert resp.headers.get("x-content-type-options") == "nosniff"
        assert resp.headers.get("x-frame-options") == "DENY"
        assert resp.headers.get("referrer-policy") == "no-referrer"

    with TestClient(app, raise_server_exceptions=False) as client:
        # 401 still carries full CSP + security headers.
        unauth = client.get("/")
        assert unauth.status_code == 401
        _assert_security_headers(unauth)

        # Query token + lab param -> 303 redirect preserving ?lab= and stripping token.
        redir = client.get(f"/?token={token}&lab=lab-sec", follow_redirects=False)
        assert redir.status_code == 303
        assert redir.headers.get("location") == "/?lab=lab-sec"
        assert "no-store" in redir.headers.get("cache-control", "").lower()
        _assert_security_headers(redir)
        set_cookie = "\n".join(redir.headers.get_list("set-cookie")).lower()
        assert "weave_session=" in set_cookie
        assert "httponly" in set_cookie
        assert "samesite=strict" in set_cookie
        assert "max-age=" in set_cookie

        # Follow redirect manually with cookie -> 200 HTML with headers.
        ok = client.get("/?lab=lab-sec")
        assert ok.status_code == 200
        _assert_security_headers(ok)

        # 404 / 405 framework responses also carry CSP + security headers.
        not_found = client.get("/no-such-route")
        assert not_found.status_code == 404
        _assert_security_headers(not_found)

        wrong_method = client.post("/api/labs")
        assert wrong_method.status_code == 405
        _assert_security_headers(wrong_method)

        # Loopback Host check rejects evil Host and cross-site Origin / Sec-Fetch-Site.
        bad_host = client.get("/api/labs", headers={"Host": "evil.com"})
        assert bad_host.status_code == 403
        _assert_security_headers(bad_host)

        bad_sfs = client.get("/api/labs", headers={"Sec-Fetch-Site": "cross-site"})
        assert bad_sfs.status_code == 403
        _assert_security_headers(bad_sfs)

        bad_origin = client.get("/api/labs", headers={"Origin": "https://evil.com"})
        assert bad_origin.status_code == 403

        null_origin = client.get("/api/labs", headers={"Origin": "null"})
        assert null_origin.status_code == 403

        # Session TTL expiration invalidates cookie cleanly.
        time.sleep(0.25)
        expired = client.get("/api/labs")
        assert expired.status_code == 401

    # HTTPS scheme sets Secure flag on weave_session cookie.
    https_app = create_web_app(weave_home, token)
    with TestClient(https_app, base_url="https://127.0.0.1") as https_client:
        https_redir = https_client.get(f"/?token={token}", follow_redirects=False)
        assert https_redir.status_code == 303
        https_cookie = "\n".join(https_redir.headers.get_list("set-cookie")).lower()
        assert "secure" in https_cookie

    # allow_remote=False rejects Host: testserver when client.host != testclient.
    with TestClient(https_app, client=("192.0.2.10", 50000)) as non_tc_client:
        spoof_resp = non_tc_client.get("/api/labs", headers={"Host": "testserver"})
        assert spoof_resp.status_code == 403


def test_web_remote_binding_warning_and_allow_remote_host_acceptance(
    sandbox_tmp_dir: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from weave.web.server import create_web_app, start_web_server

    weave_home = sandbox_tmp_dir / ".weave"
    _seed_lab(weave_home, "lab-remote")

    _url, _tok, stop_fn = start_web_server(
        weave_home,
        host="0.0.0.0",
        port=0,
        allow_remote=True,
    )
    try:
        err = capsys.readouterr().err
        assert "WARNING" in err
        assert "--allow-remote" in err
    finally:
        stop_fn()

    remote_app = create_web_app(weave_home, "remote-tok", allow_remote=True)
    with TestClient(remote_app, headers={"Authorization": "Bearer remote-tok"}) as client:
        resp = client.get("/api/labs", headers={"Host": "remote.example.internal:8420"})
        assert resp.status_code == 200


def test_web_steer_body_cap_bounds_and_uds_framing(
    sandbox_tmp_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import socket

    from weave.web.api import send_control_command
    from weave.web.server import create_web_app

    weave_home = sandbox_tmp_dir / ".weave"
    paths, _ = _seed_lab(weave_home, "lab-steer-sec")
    ctrl = LabControlServer(
        paths.run_dir / "control.sock",
        on_command=lambda cmd, p: {"ok": True, "command": cmd, "params": p},
    )
    asyncio.run(ctrl.start())
    try:
        app = create_web_app(weave_home, "steer-tok")
        with TestClient(app) as client:
            client.get("/?token=steer-tok")
            csrf = client.get("/api/session").json()["csrf_token"]
            headers = {"X-Weave-CSRF": csrf}

            # 413 on oversized POST body (> 64 KiB).
            oversized = json.dumps({"kind": "note", "note": "x" * 70_000})
            resp_413 = client.post(
                "/api/labs/lab-steer-sec/steer",
                content=oversized,
                headers={**headers, "Content-Type": "application/json"},
            )
            assert resp_413.status_code == 413

            # Bounds validation on author, reason, target_branch, and numeric ceilings.
            r_author = client.post(
                "/api/labs/lab-steer-sec/steer",
                json={"note": "hi", "author": "a" * 65},
                headers=headers,
            )
            assert r_author.status_code == 400
            assert "author exceeds" in r_author.json()["detail"]

            r_reason = client.post(
                "/api/labs/lab-steer-sec/steer",
                json={"note": "hi", "reason": "r" * 513},
                headers=headers,
            )
            assert r_reason.status_code == 400
            assert "reason exceeds" in r_reason.json()["detail"]

            r_branch = client.post(
                "/api/labs/lab-steer-sec/steer",
                json={"note": "hi", "target_branch": "../bad"},
                headers=headers,
            )
            assert r_branch.status_code == 400
            assert "branch" in r_branch.json()["detail"].lower()

            r_budget = client.post(
                "/api/labs/lab-steer-sec/steer",
                json={"max_compute_budget": 1e9},
                headers=headers,
            )
            assert r_budget.status_code == 400
            assert "max_compute_budget exceeds" in r_budget.json()["detail"]

            r_evals = client.post(
                "/api/labs/lab-steer-sec/steer",
                json={"max_val_evals": 999_999},
                headers=headers,
            )
            assert r_evals.status_code == 400
            assert "max_val_evals exceeds" in r_evals.json()["detail"]

        # send_control_command handles >16 MiB UDS lines (ValueError from readline) cleanly.
        raw_sock_path = sandbox_tmp_dir / "oversized_ctrl.sock"
        srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        srv.bind(str(raw_sock_path))
        srv.listen(1)

        import contextlib

        def _serve_oversized() -> None:
            conn, _ = srv.accept()
            with conn:
                conn.recv(4096)
                with contextlib.suppress(OSError):
                    conn.sendall(b"x" * (17 * 1024 * 1024) + b"\n")

        t = threading.Thread(target=_serve_oversized, daemon=True)
        t.start()
        try:
            assert asyncio.run(send_control_command(raw_sock_path, "ping", timeout_s=2.0)) is None
        finally:
            srv.close()
            t.join(timeout=2.0)
    finally:
        asyncio.run(ctrl.stop())


async def test_web_sse_connection_cap_returns_429_and_recovers(
    sandbox_tmp_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import weave.web.server as web_server

    weave_home = sandbox_tmp_dir / ".weave"
    _seed_lab(weave_home, "lab-sse-cap")

    orig_create = web_server.create_web_app

    def _capped_create(labs_root: Path, auth_token: str, **kwargs: Any) -> Any:
        kwargs["max_sse_connections"] = 1
        return orig_create(labs_root, auth_token, **kwargs)

    monkeypatch.setattr(web_server, "create_web_app", _capped_create)
    url_with_token, _tok, stop_web = web_server.start_web_server(
        weave_home,
        host="127.0.0.1",
        port=0,
    )
    base_url = url_with_token.split("/?", 1)[0]

    try:
        async with httpx.AsyncClient(
            trust_env=False,
            timeout=10.0,
            follow_redirects=True,
        ) as client:
            auth_resp = await client.get(url_with_token)
            assert auth_resp.status_code == 200

            async with client.stream("GET", f"{base_url}/api/labs/lab-sse-cap/events") as first:
                assert first.status_code == 200
                first_lines = first.aiter_lines()
                first_line = await asyncio.wait_for(anext(first_lines), timeout=5.0)
                assert first_line.startswith(":") or first_line.startswith("event:")

                async with client.stream(
                    "GET", f"{base_url}/api/labs/lab-sse-cap/events"
                ) as second:
                    assert second.status_code == 429

            # Give server a brief tick to finalize `finally:` slot decrement, then re-open.
            await asyncio.sleep(0.05)
            async with client.stream("GET", f"{base_url}/api/labs/lab-sse-cap/events") as third:
                assert third.status_code == 200
                third_lines = third.aiter_lines()
                third_line = await asyncio.wait_for(anext(third_lines), timeout=5.0)
                assert third_line.startswith(":") or third_line.startswith("event:")
    finally:
        stop_web()


def test_web_receipt_diversity_guard_redacts_under_ladder_and_thresholdout(
    sandbox_tmp_dir: Path,
) -> None:
    from weave.web.server import create_web_app

    weave_home = sandbox_tmp_dir / ".weave"
    paths, _policy = _seed_lab(weave_home, "lab-div-guard", feedback_mode=FeedbackMode.THRESHOLDOUT)
    db = LabDB(paths.db_path)
    try:
        zone1_receipt = EvalReceipt(
            eval_id=7,
            lab_id="lab-div-guard",
            phase="research",
            primary_metric="fragment_all.pearson_r",
            higher_is_better=True,
            primary_score=0.81,
            git_commit="abc1234",
            feedback_mode=FeedbackMode.THRESHOLDOUT,
            redacted=False,
            max_error_corr_to_prior=0.92,
            most_complementary_eval_id=3,
            most_complementary_error_corr=0.41,
        )
        sanitized_receipt = zone1_receipt.model_copy(update={"redacted": True})
        db.insert_eval(zone1_receipt, sanitized_receipt=sanitized_receipt)
    finally:
        db.close()

    app = create_web_app(weave_home, "div-tok")
    with TestClient(app, headers={"Authorization": "Bearer div-tok"}) as client:
        resp = client.get("/api/labs/lab-div-guard/receipts/7")
        assert resp.status_code == 200
        rec = resp.json()
        assert rec["redacted"] is False
        assert rec["max_error_corr_to_prior"] is None
        assert rec["most_complementary_eval_id"] is None
        assert rec["most_complementary_error_corr"] is None


def test_web_ro_sqlite_contention_ro_integrity_checks_and_worktree_persistence(
    sandbox_tmp_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import weave.web.api as web_api
    from weave.lab.ledger import compute_entry_hash
    from weave.paths import SymlinkViolationError
    from weave.web.api import _open_ro_sqlite, resolve_lab_paths
    from weave.web.server import create_web_app

    weave_home = sandbox_tmp_dir / ".weave"
    paths = LabPaths.for_lab("lab-int-web", weave_home=weave_home)
    paths.ensure_dirs(create_worktree=True)
    policy = CampaignPolicy(
        lab_id="lab-int-web",
        task_name="seq2function",
        primary_metric="fragment_all.pearson_r",
        higher_is_better=True,
        allowed_backends=["local"],
        feedback_mode=FeedbackMode.THRESHOLDOUT,
    )
    pol_text = policy.model_dump_json(indent=2)
    paths.policy_path.write_text(pol_text, encoding="utf-8")
    paths.policy_sha256_path.write_text(
        policy.canonical_sha256() + "\n",
        encoding="utf-8",
    )

    custom_worktree = sandbox_tmp_dir / "custom-ws"
    custom_worktree.mkdir(parents=True, exist_ok=True)
    db = LabDB(paths.db_path)
    try:
        db.set_meta("worktree_dir", str(custom_worktree))
        db.set_meta("policy", policy.model_dump(mode="json"))
        ledger = LedgerStore(paths, db, feedback_mode=FeedbackMode.THRESHOLDOUT)
        receipt = EvalReceipt(
            eval_id=1,
            lab_id="lab-int-web",
            phase="research",
            primary_metric="fragment_all.pearson_r",
            higher_is_better=True,
            primary_score=0.77,
            git_commit="deadbeef",
            feedback_mode=FeedbackMode.THRESHOLDOUT,
        )
        ledger.append_eval(receipt, sanitized_receipt=receipt)
    finally:
        db.close()

    # Worktree persistence: resolve_lab_paths restores persisted worktree_dir.
    resolved_paths = resolve_lab_paths(weave_home, "lab-int-web")
    assert resolved_paths.worktree_dir == custom_worktree.resolve()

    # Symlinked worktree_dir in campaign_meta is rejected.
    sym_ws = sandbox_tmp_dir / "sym-ws"
    sym_ws.symlink_to(custom_worktree)
    db = LabDB(paths.db_path)
    try:
        db.set_meta("worktree_dir", str(sym_ws))
    finally:
        db.close()
    with pytest.raises(SymlinkViolationError):
        resolve_lab_paths(weave_home, "lab-int-web")
    db = LabDB(paths.db_path)
    try:
        db.set_meta("worktree_dir", str(custom_worktree))
    finally:
        db.close()

    # SQLite OperationalError ('database is locked') returns None cleanly after bounded retries.
    def _always_locked(*_args: Any, **_kwargs: Any) -> Any:
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(web_api.sqlite3, "connect", _always_locked)
    assert _open_ro_sqlite(paths.db_path) is None
    monkeypatch.undo()

    # Missing sanitized_ledger.jsonl fails closed when DB has THRESHOLDOUT records.
    assert paths.sanitized_ledger_path.is_file()
    saved_san_bytes = paths.sanitized_ledger_path.read_bytes()
    paths.sanitized_ledger_path.unlink()

    app = create_web_app(weave_home, "int-tok")
    with TestClient(app, headers={"Authorization": "Bearer int-tok"}) as client:
        summary_missing_san = client.get("/api/labs/lab-int-web/summary").json()
        assert summary_missing_san["integrity"]["chain_ok"] is False
        assert summary_missing_san["integrity"]["sanitized_ledger_ok"] is False
        assert "sanitized" in summary_missing_san["integrity"]["sanitized_ledger_error"].lower()

        # Restore sanitized ledger -> clean pass.
        paths.sanitized_ledger_path.write_bytes(saved_san_bytes)
        summary_ok = client.get("/api/labs/lab-int-web/summary").json()
        assert summary_ok["integrity"]["chain_ok"] is True

        # Append second eval to DB only (simulating ledger tail truncation).
        db2 = LabDB(paths.db_path)
        try:
            receipt2 = receipt.model_copy(update={"eval_id": 2})
            db2.insert_eval(receipt2, sanitized_receipt=receipt2)
        finally:
            db2.close()
        summary_trunc = client.get("/api/labs/lab-int-web/summary").json()
        assert summary_trunc["integrity"]["chain_ok"] is False
        trunc_err = (summary_trunc["integrity"]["ledger_error"] or "").lower()
        assert "truncat" in trunc_err or "count" in trunc_err or "mismatch" in trunc_err

        # Corrupt v2 envelope hash detection & bad UTF-8 handling.
        entry_v2_payload = {"eval_id": 2, "lab_id": "lab-int-web", "primary_score": 0.77}
        last_line = json.loads(paths.ledger_path.read_text(encoding="utf-8").splitlines()[-1])
        bad_v2 = {
            "seq": 2,
            "kind": "eval",
            "lab_id": "lab-int-web",
            "timestamp": last_line["timestamp"],
            "isolation_tier": "host_only",
            "payload": entry_v2_payload,
            "prev_hash": last_line["entry_hash"],
            "entry_hash": compute_entry_hash(
                last_line["entry_hash"],
                entry_v2_payload,
                seq=2,
                kind="eval",
                lab_id="lab-int-web",
                timestamp=last_line["timestamp"],
                isolation_tier="host_only",
                hash_version=2,
            ),
            "hash_version": 2,
        }
        # Tamper v2 envelope metadata while keeping payload intact -> must fail!
        bad_v2["seq"] = 99
        paths.ledger_path.write_text(
            paths.ledger_path.read_text(encoding="utf-8") + json.dumps(bad_v2) + "\n",
            encoding="utf-8",
        )
        summary_v2_tamper = client.get("/api/labs/lab-int-web/summary").json()
        assert summary_v2_tamper["integrity"]["chain_ok"] is False

        # Corrupt UTF-8 bytes in ledger -> fails closed cleanly with error string.
        paths.ledger_path.write_bytes(b"\xff\xfe\xfd\n")
        summary_bad_utf8 = client.get("/api/labs/lab-int-web/summary").json()
        assert summary_bad_utf8["integrity"]["chain_ok"] is False













