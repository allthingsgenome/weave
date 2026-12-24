"""Integration tests for `weave web` static frontend assets, hygiene, auth, and JS syntax."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

from starlette.testclient import TestClient

from weave.web.server import create_web_app

_STATIC_DIR = Path(__file__).resolve().parents[2] / "src" / "weave" / "web" / "static"


def test_web_static_assets_serve_cleanly_and_pass_copy_and_css_hygiene(
    tmp_path: Path,
) -> None:
    app = create_web_app(tmp_path, "frontend-hygiene-token")

    with TestClient(app) as client:
        index_resp = client.get("/?token=frontend-hygiene-token")
        assert index_resp.status_code == 200
        assert "text/html" in index_resp.headers.get("content-type", "")
        assert "weave_session" in client.cookies

        assets: dict[str, str] = {"index.html": index_resp.text}
        expected_files = [
            ("styles.css", "text/css"),
            ("app.js", "javascript"),
            ("core_visual.js", "javascript"),
            ("training_view.js", "javascript"),
            ("ledger_view.js", "javascript"),
            ("environment_view.js", "javascript"),
        ]
        for filename, expected_mime in expected_files:
            resp = client.get(f"/static/{filename}")
            assert resp.status_code == 200, (
                f"Expected 200 for /static/{filename}, got {resp.status_code}"
            )
            assert expected_mime in resp.headers.get("content-type", "").lower()
            assert resp.text.strip(), f"/static/{filename} must not be empty"
            assets[filename] = resp.text

        for png_name in ("weave-icon.png", "weave-logo-dark.png"):
            disk_png = _STATIC_DIR / png_name
            assert disk_png.is_file() and not disk_png.is_symlink(), (
                f"{disk_png} must be a regular non-symlink file"
            )
            png_resp = client.get(f"/static/{png_name}")
            assert png_resp.status_code == 200, (
                f"Expected 200 for /static/{png_name}, got {png_resp.status_code}"
            )
            assert "image/png" in png_resp.headers.get("content-type", "").lower()
            assert png_resp.content.startswith(b"\x89PNG\r\n\x1a\n")

        # Low #6 cleanup: legacy unused static assets are removed and return 404.
        for removed in ("charts.js", "components.js", "weave-logo-light.png"):
            assert not (_STATIC_DIR / removed).exists()
            assert client.get(f"/static/{removed}").status_code == 404

        # Medium #5: app.js refreshes live view on telemetry, capacity_wait, and portfolio SSE.
        assert '"job_telemetry"' in assets["app.js"]
        assert '"capacity_wait"' in assets["app.js"]
        for pf_evt in (
            "portfolio_branch_created",
            "portfolio_branch_pruned",
            "portfolio_round_started",
            "portfolio_round_completed",
            "portfolio_shared_findings_updated",
            "steering_note",
            "budget_amended",
        ):
            assert f'"{pf_evt}"' in assets["app.js"], f"Missing SSE event {pf_evt} in app.js"
        assert "X-Weave-CSRF" in assets["app.js"]
        assert "/steer" in assets["app.js"]
        assert "/steering" in assets["app.js"]
        assert "ledger_view.js" in assets["app.js"]
        assert "dataset.role" in assets["training_view.js"]
        assert "portfolio-diversity-panel" in assets["training_view.js"]
        assert "REDACTED (ladder/thresholdout)" in assets["training_view.js"]
        assert "steering-note-form" in assets["ledger_view.js"]
        assert "steering-budget-form" in assets["ledger_view.js"]
        assert "innerHTML" not in assets["ledger_view.js"]
        assert "innerHTML" not in assets["training_view.js"]

    # Copy hygiene: zero em-dashes or spaced en-dashes in any frontend asset.
    for name, content in assets.items():
        assert "\u2014" not in content, f"Em-dash found in {name}"
        assert " \u2013 " not in content, f"Spaced en-dash found in {name}"

    # Zero-build-step dark-mode HTML hygiene: native ES module + local CSS, no external CDN deps.
    html = assets["index.html"]
    assert '/static/styles.css' in html
    assert re.search(r'<script\s+type="module"\s+src="/static/app\.js(?:\?[^"]*)?">', html)
    assert '<meta name="color-scheme" content="dark">' in html
    assert '/static/weave-logo-dark.png' in html
    assert 'id="weave-emblem-host"' in html
    assert 'id="training-hero-host"' in html
    assert 'id="ledger-host"' in html
    assert 'id="environment-hero-host"' in html
    for section_id in ("view-home", "view-training", "view-ledger", "view-environment"):
        assert f'id="{section_id}"' in html
    for label in ("Training", "Ledger", "Environment"):
        assert f">{label}</a>" in html
    assert not re.search(r'<script[^>]+src=["\']https?://', html, re.IGNORECASE)
    assert not re.search(r'<link[^>]+href=["\']https?://', html, re.IGNORECASE)

    # CSS hygiene: dark-only color-scheme, reduced-motion support, no `transition: all`.
    css = assets["styles.css"]
    assert not re.search(r"transition\s*:\s*all\b", css, re.IGNORECASE)
    assert not re.search(r"@import\s+[^;]*https?://", css, re.IGNORECASE)
    assert "@media (prefers-reduced-motion: reduce)" in css
    assert ":root" in css
    assert "color-scheme: dark;" in css
    assert "--bg-canvas" in css

    # Verify JS syntax with `node --check`.
    node_bin = shutil.which("node")
    assert node_bin is not None, "Node.js is required to syntax-check frontend ES modules"
    for js_file in (
        "app.js",
        "core_visual.js",
        "training_view.js",
        "ledger_view.js",
        "environment_view.js",
    ):
        disk_path = _STATIC_DIR / js_file
        assert disk_path.is_file() and not disk_path.is_symlink(), f"Invalid {disk_path}"
        proc = subprocess.run(
            [node_bin, "--check", str(disk_path)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"node --check failed for {js_file}: {proc.stderr}"

    # Verify semantic <progress> bar styles follow separate vendor pseudo-element rules.
    assert ".emblem-progress-bar::-webkit-progress-value" in css
    assert ".emblem-progress-bar::-moz-progress-bar" in css
    assert ".emblem-progress-bar.is-secondary" in css
    assert ".emblem-progress-item[hidden]" in css
    assert ".env-cluster-label" in css
    assert ".env-branch-badge-text" in css
    assert ".plot-model-title" in css
    assert ".portfolio-controls" in css
    assert ".branch-pill" in css
    assert ".mode-toggle" in css
    assert ".mode-toggle-btn" in css
    assert ".portfolio-diversity-panel" in css
    assert ".diversity-matrix-table" in css
    assert ".steering-forms-grid" in css
    assert ".steering-form-card" in css
    assert ".ledger-audit-table" in css
    assert not re.search(
        r"::-webkit-progress-[^\{]*::-moz-progress-|::-moz-progress-[^\{]*::-webkit-progress-",
        css,
    )

    # Verify adaptive 1-or-2 bar progress state across epoch+step, phase+step, summary-only,
    # step-only, round-only, CLI-prelaunch, and idle paradigms.
    tv_path = str((_STATIC_DIR / "training_view.js").resolve())
    bars_cases_json = json.dumps(
        [
            [
                {
                    "x_axis_unit": "epoch",
                    "x_axis_label": "Epoch",
                    "current_epoch": 4,
                    "total_epochs": 12,
                    "current_step": 1200,
                    "total_steps": 4647,
                    "overall_progress_pct": 27.2,
                    "is_active": True,
                },
                {"state": "RUNNING"},
                [
                    {
                        "labelText": "Epoch (4/12)",
                        "value": 27.2,
                        "max": 100,
                        "indeterminate": False,
                        "tone": "primary",
                    },
                    {
                        "labelText": "Step (1,200/4,647)",
                        "value": 1200,
                        "max": 4647,
                        "indeterminate": False,
                        "tone": "secondary",
                    },
                ],
            ],
            [
                {
                    "x_axis_unit": "epoch",
                    "x_axis_label": "Epoch",
                    "current_epoch": 1,
                    "total_epochs": None,
                    "current_step": 1161,
                    "total_steps": 4647,
                    "is_active": True,
                },
                {"state": "RUNNING"},
                [
                    {
                        "labelText": "Epoch (1/--)",
                        "value": None,
                        "max": 1,
                        "indeterminate": True,
                        "tone": "primary",
                    },
                    {
                        "labelText": "Step (1,161/4,647)",
                        "value": 1161,
                        "max": 4647,
                        "indeterminate": False,
                        "tone": "secondary",
                    },
                ],
            ],
            [
                {
                    "x_axis_unit": "phase",
                    "x_axis_label": "Phase",
                    "current_epoch": 1,
                    "total_epochs": None,
                    "current_step": 662,
                    "total_steps": 2651,
                    "is_active": True,
                },
                {"state": "RUNNING"},
                [
                    {
                        "labelText": "Phase (1/--)",
                        "value": None,
                        "max": 1,
                        "indeterminate": True,
                        "tone": "primary",
                    },
                    {
                        "labelText": "Step (662/2,651)",
                        "value": 662,
                        "max": 2651,
                        "indeterminate": False,
                        "tone": "secondary",
                    },
                ],
            ],
            [
                {
                    "x_axis_unit": "epoch",
                    "x_axis_label": "Epoch",
                    "current_epoch": 4,
                    "total_epochs": 12,
                    "overall_progress_pct": 29.2,
                    "is_active": True,
                },
                {"state": "RUNNING"},
                [
                    {
                        "labelText": "Epoch (4/12)",
                        "value": 29.2,
                        "max": 100,
                        "indeterminate": False,
                        "tone": "primary",
                    },
                ],
            ],
            [
                {
                    "x_axis_unit": "phase",
                    "x_axis_label": "Phase",
                    "current_epoch": 3,
                    "total_epochs": 3,
                    "overall_progress_pct": 100,
                    "is_active": False,
                },
                {"state": "SUCCEEDED"},
                [
                    {
                        "labelText": "Phase (3/3)",
                        "value": 100,
                        "max": 100,
                        "indeterminate": False,
                        "tone": "primary",
                    },
                ],
            ],
            [
                {
                    "x_axis_unit": "step",
                    "x_axis_label": "Step",
                    "current_step": 12500,
                    "total_steps": 50000,
                    "is_active": True,
                },
                {"state": "RUNNING"},
                [
                    {
                        "labelText": "Step (12.5k/50k)",
                        "value": 12500,
                        "max": 50000,
                        "indeterminate": False,
                        "tone": "primary",
                    },
                ],
            ],
            [
                {
                    "x_axis_unit": "round",
                    "x_axis_label": "Round",
                    "current_step": 450,
                    "total_steps": 1000,
                    "is_active": True,
                },
                {"state": "RUNNING"},
                [
                    {
                        "labelText": "Round (450/1,000)",
                        "value": 450,
                        "max": 1000,
                        "indeterminate": False,
                        "tone": "primary",
                    },
                ],
            ],
            [
                {
                    "x_axis_unit": "round",
                    "x_axis_label": "Round",
                    "current_step": 300,
                    "total_steps": None,
                    "is_active": True,
                },
                {"state": "RUNNING"},
                [
                    {
                        "labelText": "Round (300/--)",
                        "value": None,
                        "max": 1,
                        "indeterminate": True,
                        "tone": "primary",
                    },
                ],
            ],
            [
                {
                    "x_axis_unit": "epoch",
                    "x_axis_label": "Epoch",
                    "current_epoch": None,
                    "total_epochs": 10,
                    "is_active": True,
                },
                {"state": "RUNNING"},
                [
                    {
                        "labelText": "Epoch (--/10)",
                        "value": None,
                        "max": 1,
                        "indeterminate": True,
                        "tone": "primary",
                    },
                ],
            ],
            [
                {
                    "x_axis_unit": "fold",
                    "x_axis_label": "Fold",
                    "current_step": 3,
                    "total_steps": 5,
                    "is_active": True,
                },
                {"state": "RUNNING"},
                [
                    {
                        "labelText": "Fold (3/5)",
                        "value": 3,
                        "max": 5,
                        "indeterminate": False,
                        "tone": "primary",
                    },
                ],
            ],
            [
                {},
                None,
                [
                    {
                        "labelText": "Epoch (--/--)",
                        "value": 0,
                        "max": 1,
                        "indeterminate": False,
                        "tone": "primary",
                    },
                ],
            ],
        ]
    )
    eval_cases_json = json.dumps(
        [
            [
                {"val_evals_used": 4, "max_val_evals": 10},
                {"phase": "research"},
                None,
                {"labelText": "Evaluations (4/10)", "value": 4, "max": 10, "indeterminate": False},
            ],
            [
                {"baseline_evals_used": 1, "baseline_max_evals": 3, "val_evals_used": 0},
                {"phase": "baseline"},
                None,
                {
                    "labelText": "Baseline Evals (1/3)",
                    "value": 1,
                    "max": 3,
                    "indeterminate": False,
                },
            ],
            [
                {"policy": {"max_val_evals": 8}},
                {"phase": "research"},
                {"evals": [{"phase": "baseline"}, {"phase": "research"}, {"phase": "research"}]},
                {"labelText": "Evaluations (2/8)", "value": 2, "max": 8, "indeterminate": False},
            ],
            [
                None,
                None,
                None,
                {"labelText": "Evaluations (--/--)", "value": 0, "max": 1, "indeterminate": False},
            ],
        ]
    )
    model_cases_json = json.dumps(
        [
            [
                {
                    "briefing": {
                        "model_name": "v6_rc_dir_hybrid",
                        "architecture_hint": "hybrid_rope",
                    }
                },
                "MODEL: V6_RC_DIR_HYBRID",
            ],
            [
                {
                    "training": {"model_name": "resnet50_v2"},
                    "briefing": {"model_name": "older_model"},
                },
                "MODEL: RESNET50_V2",
            ],
            [
                {"briefing": {"architecture_hint": "lightgbm_gbdt"}},
                "MODEL: LIGHTGBM_GBDT",
            ],
            [None, "MODEL: --"],
        ]
    )
    node_test = (
        'import assert from "node:assert/strict";\n'
        "import { computeTrainingProgressBars, computePrimaryProgressState, "
        f"computeActiveModelLabel, computeEvaluationsProgressState }} from {tv_path!r};\n"
        f"const barCases = {bars_cases_json};\n"
        "for (const [tr, job, expected] of barCases) {\n"
        "  const bars = computeTrainingProgressBars(tr, job);\n"
        "  assert.deepEqual(bars, expected);\n"
        "  assert.deepEqual(computePrimaryProgressState(tr, job), expected[0]);\n"
        "}\n"
        f"const modelCases = {model_cases_json};\n"
        "for (const [lv, expected] of modelCases) {\n"
        "  assert.equal(computeActiveModelLabel(lv), expected);\n"
        "}\n"
        f"const evalCases = {eval_cases_json};\n"
        "for (const [sum, lv, led, expected] of evalCases) {\n"
        "  assert.deepEqual(computeEvaluationsProgressState(sum, lv, led), expected);\n"
        "}\n"
    )
    prog_proc = subprocess.run(
        [node_bin, "--input-type=module", "-e", node_test],
        capture_output=True,
        text=True,
        check=False,
    )
    assert prog_proc.returncode == 0, f"Progress state tests failed: {prog_proc.stderr}"

    # Verify task-agnostic compute cluster resolution for Environment view.
    env_path = str((_STATIC_DIR / "environment_view.js").resolve())
    cluster_cases_json = json.dumps(
        [
            [
                {"active_job": {"backend": "colab", "state": "RUNNING", "gpu_name": "NVIDIA L4"}},
                None,
                {
                    "active_leases": [
                        {"backend": "colab", "state": "ACTIVE", "burn_rate_per_hr": 2.73}
                    ]
                },
                {"label": "COLAB", "isActive": True, "gpuName": "NVIDIA L4"},
            ],
            [
                None,
                None,
                {
                    "active_leases": [
                        {"backend": "local", "state": "ACTIVE"},
                        {"backend": "slurm", "state": "ACTIVE", "gpu_shape": "A100"},
                    ]
                },
                {"label": "SLURM", "isActive": True, "gpuName": "A100"},
            ],
            [
                {"active_job": {"backend": "local", "state": "SUCCEEDED"}},
                None,
                None,
                {"label": "LOCAL", "isActive": False, "gpuName": None},
            ],
            [
                None,
                None,
                {"leases": [{"backend": "ssh", "state": "TERMINATED"}], "active_leases": []},
                {"label": "SSH", "isActive": False, "gpuName": None},
            ],
            [
                None,
                {"policy": {"allowed_backends": ["local"]}},
                {"leases": [], "active_leases": []},
                {"label": "LOCAL", "isActive": False, "gpuName": None},
            ],
            [
                None,
                {"policy": {"allowed_backends": ["local", "colab"]}},
                {"leases": [], "active_leases": []},
                {"label": "IDLE", "isActive": False, "gpuName": None},
            ],
            [
                None,
                None,
                None,
                {"label": "--", "isActive": False, "gpuName": None},
            ],
            [
                None,
                None,
                {
                    "leases": [
                        {
                            "lease_id": "l-prov",
                            "backend": "colab",
                            "gpu_shape": "A100+HM",
                            "state": "PROVISIONING",
                            "burn_rate_per_hr": 13.1,
                        }
                    ],
                    "active_leases": [
                        {
                            "lease_id": "l-prov",
                            "backend": "colab",
                            "gpu_shape": "A100+HM",
                            "state": "PROVISIONING",
                            "burn_rate_per_hr": 13.1,
                        }
                    ],
                },
                {
                    "label": "COLAB",
                    "isActive": False,
                    "isProvisioning": True,
                    "status": "PROVISIONING",
                    "gpuName": "A100+HM",
                    "activeLeaseCount": 0,
                    "burnRatePerHr": None,
                },
            ],
            [
                None,
                None,
                {
                    "leases": [
                        {
                            "lease_id": "l-idle",
                            "backend": "colab",
                            "gpu_shape": "A100+HM",
                            "state": "IDLE",
                            "burn_rate_per_hr": 13.1,
                        }
                    ],
                    "active_leases": [
                        {
                            "lease_id": "l-idle",
                            "backend": "colab",
                            "gpu_shape": "A100+HM",
                            "state": "IDLE",
                            "burn_rate_per_hr": 13.1,
                        }
                    ],
                },
                {
                    "label": "COLAB",
                    "isActive": False,
                    "isProvisioning": False,
                    "status": "IDLE",
                    "hasWarmLease": True,
                    "gpuName": "A100+HM",
                    "activeLeaseCount": 0,
                    "burnRatePerHr": 13.1,
                },
            ],
            [
                None,
                None,
                {
                    "leases": [
                        {
                            "lease_id": "l-term",
                            "backend": "colab",
                            "gpu_shape": "A100+HM",
                            "state": "TERMINATED",
                            "burn_rate_per_hr": 13.1,
                        }
                    ],
                    "active_leases": [],
                },
                {
                    "label": "COLAB",
                    "isActive": False,
                    "isProvisioning": False,
                    "status": "IDLE",
                    "hasWarmLease": False,
                    "gpuName": None,
                    "activeLeaseCount": 0,
                    "burnRatePerHr": None,
                },
            ],
            [
                {
                    "capacity_wait": {
                        "state": "WAITING_FOR_CAPACITY",
                        "backend": "colab",
                        "pool": ["G4", "A100+HM"],
                        "elapsed_wait_s": 45.0,
                        "ccu_cost": 0.0,
                    }
                },
                {"policy": {"allowed_backends": ["local", "colab"]}},
                {"leases": [], "active_leases": []},
                {
                    "label": "COLAB",
                    "isActive": False,
                    "isProvisioning": False,
                    "isWaitingForCapacity": True,
                    "status": "WAITING_FOR_CAPACITY",
                    "waitPool": ["G4", "A100+HM"],
                    "elapsedWaitS": 45.0,
                    "ccuCost": 0.0,
                    "burnRatePerHr": 0.0,
                    "gpuName": "G4, A100+HM",
                    "activeLeaseCount": 0,
                },
            ],
            [
                {
                    "active_job": {"backend": "colab", "state": "RUNNING", "gpu_name": "NVIDIA L4"},
                    "capacity_wait": {
                        "state": "WAITING_FOR_CAPACITY",
                        "backend": "colab",
                        "pool": ["A100+HM"],
                        "elapsed_wait_s": 15.0,
                    },
                },
                None,
                {
                    "active_leases": [
                        {"backend": "colab", "state": "ACTIVE", "burn_rate_per_hr": 1.62}
                    ]
                },
                {
                    "label": "COLAB",
                    "isActive": True,
                    "isWaitingForCapacity": False,
                    "status": "ACTIVE",
                    "gpuName": "NVIDIA L4",
                },
            ],
        ]
    )
    accel_cases_json = json.dumps(
        [
            [
                {"active_job": {"backend": "colab", "state": "RUNNING", "gpu_name": "NVIDIA L4"}},
                None,
                None,
                {"label": "L4", "isActive": True, "isCpu": False},
            ],
            [
                {
                    "active_job": {
                        "backend": "colab",
                        "state": "RUNNING",
                        "lease_id": "lease-l4",
                        "gpu_name": None,
                    }
                },
                None,
                {
                    "active_leases": [
                        {"lease_id": "lease-l4", "backend": "colab", "gpu_shape": "L4"}
                    ]
                },
                {"label": "L4", "isActive": True, "isCpu": False},
            ],
            [
                {
                    "active_job": {
                        "backend": "colab",
                        "state": "RUNNING",
                        "gpu_name": "NVIDIA A100-SXM4-40GB",
                    }
                },
                None,
                None,
                {"label": "A100", "isActive": True, "isCpu": False},
            ],
            [
                None,
                None,
                {"active_leases": [{"backend": "colab", "gpu_shape": "T4+HM", "state": "ACTIVE"}]},
                {"label": "T4", "isActive": True, "isCpu": False},
            ],
            [
                None,
                None,
                {"active_leases": [{"backend": "colab", "gpu_shape": "v5e1", "state": "ACTIVE"}]},
                {"label": "TPU V5E1", "isActive": True, "isCpu": False},
            ],
            [
                {"active_job": {"backend": "local", "state": "RUNNING", "gpu_name": None}},
                None,
                {"active_leases": [{"backend": "local", "gpu_shape": None, "state": "ACTIVE"}]},
                {"label": "CPU", "isActive": True, "isCpu": True},
            ],
            [
                None,
                {"policy": {"allowed_backends": ["local"], "allowed_gpus": []}},
                {"leases": [], "active_leases": []},
                {"label": "CPU", "isActive": False, "isCpu": True},
            ],
            [
                None,
                None,
                None,
                {"label": "--", "isActive": False, "isCpu": False},
            ],
            [
                None,
                None,
                {
                    "leases": [
                        {
                            "lease_id": "l-prov",
                            "backend": "colab",
                            "gpu_shape": "A100+HM",
                            "state": "PROVISIONING",
                            "burn_rate_per_hr": 13.1,
                        }
                    ],
                    "active_leases": [
                        {
                            "lease_id": "l-prov",
                            "backend": "colab",
                            "gpu_shape": "A100+HM",
                            "state": "PROVISIONING",
                            "burn_rate_per_hr": 13.1,
                        }
                    ],
                },
                {
                    "label": "A100",
                    "isActive": False,
                    "isProvisioning": True,
                    "status": "PROVISIONING",
                    "isCpu": False,
                    "burnRatePerHr": None,
                },
            ],
            [
                None,
                None,
                {
                    "leases": [
                        {
                            "lease_id": "l-idle",
                            "backend": "colab",
                            "gpu_shape": "A100+HM",
                            "state": "IDLE",
                            "burn_rate_per_hr": 13.1,
                        }
                    ],
                    "active_leases": [
                        {
                            "lease_id": "l-idle",
                            "backend": "colab",
                            "gpu_shape": "A100+HM",
                            "state": "IDLE",
                            "burn_rate_per_hr": 13.1,
                        }
                    ],
                },
                {
                    "label": "A100",
                    "isActive": False,
                    "isProvisioning": False,
                    "status": "IDLE",
                    "hasWarmLease": True,
                    "isCpu": False,
                    "burnRatePerHr": 13.1,
                },
            ],
            [
                None,
                None,
                {
                    "leases": [
                        {
                            "lease_id": "l-term",
                            "backend": "colab",
                            "gpu_shape": "A100+HM",
                            "state": "TERMINATED",
                            "burn_rate_per_hr": 13.1,
                        }
                    ],
                    "active_leases": [],
                },
                {
                    "label": "A100",
                    "isActive": False,
                    "isProvisioning": False,
                    "status": "IDLE",
                    "hasWarmLease": False,
                    "isCpu": False,
                    "burnRatePerHr": None,
                },
            ],
            [
                {
                    "capacity_wait": {
                        "state": "WAITING_FOR_CAPACITY",
                        "backend": "colab",
                        "pool": ["G4", "A100+HM"],
                        "elapsed_wait_s": 45.0,
                        "ccu_cost": 0.0,
                    }
                },
                {
                    "policy": {
                        "allowed_backends": ["local", "colab"],
                        "allowed_gpus": ["G4", "A100+HM"],
                    }
                },
                {"leases": [], "active_leases": []},
                {
                    "label": "G4 / A100",
                    "isActive": False,
                    "isProvisioning": False,
                    "isWaitingForCapacity": True,
                    "status": "WAITING_FOR_CAPACITY",
                    "waitPool": ["G4", "A100+HM"],
                    "elapsedWaitS": 45.0,
                    "ccuCost": 0.0,
                    "burnRatePerHr": 0.0,
                    "isCpu": False,
                },
            ],
            [
                {
                    "active_job": None,
                    "capacity_wait": {
                        "state": "WAITING_FOR_CAPACITY",
                        "backend": "colab",
                        "pool": ["A100+HM"],
                        "elapsed_wait_s": 30.0,
                    },
                },
                None,
                {
                    "active_leases": [
                        {
                            "lease_id": "l-act",
                            "backend": "colab",
                            "gpu_shape": "L4",
                            "state": "ACTIVE",
                            "burn_rate_per_hr": 1.62,
                        }
                    ]
                },
                {
                    "label": "L4",
                    "isActive": True,
                    "isWaitingForCapacity": False,
                    "status": "ACTIVE",
                    "isCpu": False,
                },
            ],
        ]
    )
    fmt_accel_cases_json = json.dumps(
        [
            ["NVIDIA L4", "L4"],
            ["Tesla T4", "T4"],
            ["NVIDIA H100 80GB HBM3", "H100"],
            ["NVIDIA GeForce RTX 4090", "RTX 4090"],
            ["A100+HM", "A100"],
            ["cpu", "CPU"],
        ]
    )
    task_cases_json = json.dumps(
        [
            [
                {"active_job": {"state": "RUNNING"}},
                {
                    "lab_id": "k562_promoter_v1",
                    "active": True,
                    "policy": {
                        "task_name": "seq2function",
                        "primary_metric": "fragment_all.pearson_r",
                        "higher_is_better": True,
                        "task_config": {"target_cols": ["Log2RPM_K562"]},
                    },
                },
                {
                    "label": "SEQ2FUNCTION",
                    "rawTask": "seq2function",
                    "primaryMetric": "fragment_all.pearson_r",
                    "isActive": True,
                },
            ],
            [
                None,
                {
                    "active": False,
                    "policy": {
                        "task_name": "seq2profile_epic",
                        "primary_metric": "jsd",
                        "higher_is_better": False,
                    },
                },
                {
                    "label": "SEQ2PROFILE EPIC",
                    "rawTask": "seq2profile_epic",
                    "primaryMetric": "jsd",
                    "isActive": False,
                },
            ],
            [
                None,
                None,
                {
                    "label": "--",
                    "rawTask": None,
                    "primaryMetric": None,
                    "isActive": False,
                },
            ],
            [
                {"active_job": {"state": "RUNNING"}},
                {
                    "lab_id": "plodia_epic_v1",
                    "active": True,
                    "policy": {
                        "task_name": "seq2initiation",
                        "primary_metric": "epic.geom_mean",
                        "higher_is_better": True,
                        "task_config": {"preset": "epic"},
                    },
                    "dataset": {
                        "target_kind": "profile_1d",
                        "target_columns": ["csRNA"],
                        "n_train": 10000,
                        "n_val": 2000,
                        "geometry": "multi_species",
                        "species": ["plodia", "octopus"],
                        "val_mask": "mask1",
                    },
                },
                {
                    "label": "SEQ2INITIATION",
                    "rawTask": "seq2initiation",
                    "primaryMetric": "epic.geom_mean",
                    "isActive": True,
                    "targetKind": "profile_1d",
                    "preset": "epic",
                    "geometry": "multi_species",
                    "species": ["plodia", "octopus"],
                    "targets": ["csRNA"],
                },
            ],
        ]
    )
    env_node_test = (
        'import assert from "node:assert/strict";\n'
        "import { computeClusterInfo, computeAcceleratorInfo, formatAcceleratorName, "
        f"computeTaskInfo }} from {env_path!r};\n"
        f"const clusterCases = {cluster_cases_json};\n"
        "for (const [lv, sm, ls, expected] of clusterCases) {\n"
        "  const got = computeClusterInfo(lv, sm, ls);\n"
        "  assert.equal(got.label, expected.label);\n"
        "  assert.equal(got.isActive, expected.isActive);\n"
        "  assert.equal(got.gpuName, expected.gpuName);\n"
        "  if (expected.isProvisioning !== undefined)\n"
        "    assert.equal(got.isProvisioning, expected.isProvisioning);\n"
        "  if (expected.isWaitingForCapacity !== undefined)\n"
        "    assert.equal(got.isWaitingForCapacity, expected.isWaitingForCapacity);\n"
        "  if (expected.status !== undefined) assert.equal(got.status, expected.status);\n"
        "  if (expected.waitPool !== undefined)\n"
        "    assert.deepEqual(got.waitPool, expected.waitPool);\n"
        "  if (expected.elapsedWaitS !== undefined)\n"
        "    assert.equal(got.elapsedWaitS, expected.elapsedWaitS);\n"
        "  if (expected.ccuCost !== undefined)\n"
        "    assert.equal(got.ccuCost, expected.ccuCost);\n"
        "  if (expected.hasWarmLease !== undefined)\n"
        "    assert.equal(got.hasWarmLease, expected.hasWarmLease);\n"
        "  if (expected.activeLeaseCount !== undefined)\n"
        "    assert.equal(got.activeLeaseCount, expected.activeLeaseCount);\n"
        "  if (expected.burnRatePerHr !== undefined)\n"
        "    assert.equal(got.burnRatePerHr, expected.burnRatePerHr);\n"
        "}\n"
        f"const accelCases = {accel_cases_json};\n"
        "for (const [lv, sm, ls, expected] of accelCases) {\n"
        "  const got = computeAcceleratorInfo(lv, sm, ls);\n"
        "  assert.equal(got.label, expected.label);\n"
        "  assert.equal(got.isActive, expected.isActive);\n"
        "  assert.equal(got.isCpu, expected.isCpu);\n"
        "  if (expected.isProvisioning !== undefined)\n"
        "    assert.equal(got.isProvisioning, expected.isProvisioning);\n"
        "  if (expected.isWaitingForCapacity !== undefined)\n"
        "    assert.equal(got.isWaitingForCapacity, expected.isWaitingForCapacity);\n"
        "  if (expected.status !== undefined) assert.equal(got.status, expected.status);\n"
        "  if (expected.waitPool !== undefined)\n"
        "    assert.deepEqual(got.waitPool, expected.waitPool);\n"
        "  if (expected.elapsedWaitS !== undefined)\n"
        "    assert.equal(got.elapsedWaitS, expected.elapsedWaitS);\n"
        "  if (expected.ccuCost !== undefined)\n"
        "    assert.equal(got.ccuCost, expected.ccuCost);\n"
        "  if (expected.hasWarmLease !== undefined)\n"
        "    assert.equal(got.hasWarmLease, expected.hasWarmLease);\n"
        "  if (expected.burnRatePerHr !== undefined)\n"
        "    assert.equal(got.burnRatePerHr, expected.burnRatePerHr);\n"
        "}\n"
        f"const fmtCases = {fmt_accel_cases_json};\n"
        "for (const [raw, expected] of fmtCases) {\n"
        "  assert.equal(formatAcceleratorName(raw), expected);\n"
        "}\n"
        f"const taskCases = {task_cases_json};\n"
        "for (const [lv, sm, expected] of taskCases) {\n"
        "  const got = computeTaskInfo(lv, sm);\n"
        "  assert.equal(got.label, expected.label);\n"
        "  assert.equal(got.rawTask, expected.rawTask);\n"
        "  assert.equal(got.primaryMetric, expected.primaryMetric);\n"
        "  assert.equal(got.isActive, expected.isActive);\n"
        "  if (expected.targetKind !== undefined)\n"
        "    assert.equal(got.targetKind, expected.targetKind);\n"
        "  if (expected.preset !== undefined) assert.equal(got.preset, expected.preset);\n"
        "  if (expected.geometry !== undefined) assert.equal(got.geometry, expected.geometry);\n"
        "  if (expected.species !== undefined) assert.deepEqual(got.species, expected.species);\n"
        "  if (expected.targets !== undefined) assert.deepEqual(got.targets, expected.targets);\n"
        "}\n"
    )
    env_proc = subprocess.run(
        [node_bin, "--input-type=module", "-e", env_node_test],
        capture_output=True,
        text=True,
        check=False,
    )
    assert env_proc.returncode == 0, f"Environment tests failed: {env_proc.stderr}"

    # Verify initiation abbreviations, eval sub-metrics, tooltip a11y, and ?v=rebuild36.
    init_node_test = (
        'import assert from "node:assert/strict";\n'
        f"import {{ shortMetricLabel, extractEvalSubMetrics }} from {tv_path!r};\n"
        'assert.equal(shortMetricLabel("epic.geom_mean"), "GEOM MEAN");\n'
        'assert.equal(shortMetricLabel("profile.geom_mean"), "GEOM MEAN");\n'
        'assert.equal(shortMetricLabel("epic.macro_geom_mean"), "MACRO GEOM MEAN");\n'
        'assert.equal(shortMetricLabel("active.log_count_pearson"), "LOG COUNT R");\n'
        'assert.equal(shortMetricLabel("active.log_count_spearman"), "LOG COUNT RHO");\n'
        'assert.equal(shortMetricLabel("multiscale.10bp_pearson"), "10BP PEARSON");\n'
        'assert.equal(shortMetricLabel("0.95"), "0.95");\n'
        'assert.equal(shortMetricLabel("   "), "METRIC");\n'
        'assert.equal(shortMetricLabel(""), "METRIC");\n'
        'assert.equal(shortMetricLabel(null), "METRIC");\n'
        'assert.equal(shortMetricLabel("fragment_all.pearson_r"), "PEARSON R");\n'
        "const subs1 = extractEvalSubMetrics({\n"
        '  primary_metric: "epic.geom_mean",\n'
        "  secondary_metrics: {\n"
        "    epic: { geom_mean: 0.312, prauc: 0.221, spearman: 0.440 },\n"
        "    active: { jsd: 0.19 },\n"
        "    diagnostics: { q_gap: { quantization_spearman_loss: 0.005, "
        "quantization_prauc_loss: 0.002 } },\n"
        "  },\n"
        "  audit_flags: [],\n"
        "});\n"
        "assert.equal(subs1.length, 3);\n"
        'assert.deepEqual(subs1.map((s) => s.label), ["PRAUC", "Spearman", "Active JSD"]);\n'
        "const subs2 = extractEvalSubMetrics({\n"
        '  primary_metric: "epic.geom_mean",\n'
        "  secondary_metrics: {\n"
        "    diagnostics: { q_gap: { quantization_spearman_loss: 0.015 } },\n"
        "  },\n"
        '  audit_flags: ["out_of_unit_interval"],\n'
        "});\n"
        'assert.deepEqual(subs2.map((s) => s.label), ["Q-gap", "Flags"]);\n'
        'assert.equal(subs2[1].value, "out_of_unit_interval");\n'
    )
    init_proc = subprocess.run(
        [node_bin, "--input-type=module", "-e", init_node_test],
        capture_output=True,
        text=True,
        check=False,
    )
    assert init_proc.returncode == 0, f"Initiation frontend tests failed: {init_proc.stderr}"

    # Verify cache-bust ?v=rebuild37 consistency and tooltip role="tooltip" + Escape dismissal.
    assert "?v=rebuild37" in assets["index.html"]
    assert "?v=rebuild36" not in assets["index.html"]
    for js_name in ("app.js", "environment_view.js", "training_view.js", "ledger_view.js"):
        assert "?v=rebuild37" in assets[js_name], f"Expected ?v=rebuild37 in {js_name}"
        assert "?v=rebuild36" not in assets[js_name], f"Stale ?v=rebuild36 in {js_name}"
    for view_name in ("environment_view.js", "training_view.js"):
        assert 'role", "tooltip"' in assets[view_name] or "'role', 'tooltip'" in assets[view_name]
        assert '"Escape"' in assets[view_name] or "'Escape'" in assets[view_name]
    assert "WAITING FOR CAPACITY" in assets["environment_view.js"]
    assert "Elapsed wait" in assets["environment_view.js"]
    assert "ACCENT_AMBER" in assets["environment_view.js"]

    # Verify multi-branch portfolio frontend pure helpers via Node ESM.
    live_portfolio_json = json.dumps(
        {
            "phase": "research",
            "training": {"higher_is_better": True, "primary_metric": "epic.macro_geom_mean"},
            "portfolio": {
                "enabled": True,
                "current_round": 2,
                "max_parallel_branches": 2,
                "target_branches": 3,
                "coordinator_active": False,
                "palette": ["#2AD2CB", "#E99F2D", "#A78BFA"],
                "branches": [
                    {
                        "branch_id": "b1_cnn",
                        "display_name": "Dilated CNN",
                        "architecture_family": "dilated_conv",
                        "state": "active",
                        "color_slot": 0,
                        "color_hex": "#2AD2CB",
                        "evals_used": 1,
                        "round_eval_cap": 2,
                        "active_job": {"job_id": "j1", "state": "RUNNING", "backend": "colab"},
                        "lease": {
                            "lease_id": "l1",
                            "branch_id": "b1_cnn",
                            "backend": "colab",
                            "gpu_shape": "A100+HM",
                            "state": "ACTIVE",
                        },
                        "training": {
                            "is_active": True,
                            "x_axis_unit": "epoch",
                            "x_axis_label": "Epoch",
                            "current_epoch": 2,
                            "total_epochs": 10,
                            "current_step": 250,
                            "total_steps": 500,
                            "overall_progress_pct": 15.0,
                            "step_points": [
                                {
                                    "epoch": 1,
                                    "step": 250,
                                    "total_steps": 500,
                                    "progress_x": 0.5,
                                    "loss": 2.2,
                                },
                                {
                                    "epoch": 2,
                                    "step": 250,
                                    "total_steps": 500,
                                    "progress_x": 1.5,
                                    "loss": 1.8,
                                },
                            ],
                            "epoch_points": [],
                            "val_points": [
                                {"x": 1, "val_score": 0.31, "epoch": 1},
                                {"x": 2, "val_score": 0.36, "epoch": 2},
                            ],
                        },
                    },
                    {
                        "branch_id": "b2_unet",
                        "display_name": "Borzoi U-Net",
                        "architecture_family": "residual_unet",
                        "state": "active",
                        "color_slot": 1,
                        "color_hex": "#E99F2D",
                        "evals_used": 1,
                        "round_eval_cap": 2,
                        "active_job": {"job_id": "j2", "state": "RUNNING", "backend": "colab"},
                        "lease": {
                            "lease_id": "l2",
                            "branch_id": "b2_unet",
                            "backend": "colab",
                            "gpu_shape": "L4",
                            "state": "ACTIVE",
                        },
                        "training": {
                            "is_active": True,
                            "x_axis_unit": "epoch",
                            "x_axis_label": "Epoch",
                            "current_epoch": 3,
                            "total_epochs": 10,
                            "overall_progress_pct": 30.0,
                            "step_points": [
                                {
                                    "epoch": 1,
                                    "step": 400,
                                    "total_steps": 400,
                                    "progress_x": 1.0,
                                    "loss": 1.5,
                                }
                            ],
                            "epoch_points": [],
                            "val_points": [{"x": 1, "val_score": 0.42, "epoch": 1}],
                        },
                    },
                    {
                        "branch_id": "b3_mlp",
                        "display_name": "MLP Baseline",
                        "architecture_family": "mlp",
                        "state": "pruned",
                        "color_slot": 2,
                        "color_hex": "#A78BFA",
                        "evals_used": 1,
                        "round_eval_cap": 2,
                        "active_job": {"job_id": "j3", "state": "SUCCEEDED", "backend": "colab"},
                        "lease": None,
                        "training": {
                            "is_active": False,
                            "x_axis_unit": "epoch",
                            "x_axis_label": "Epoch",
                            "step_points": [
                                {
                                    "epoch": 1,
                                    "step": 200,
                                    "total_steps": 400,
                                    "progress_x": 0.5,
                                    "loss": 3.1,
                                }
                            ],
                            "epoch_points": [],
                            "val_points": [{"x": 1, "val_score": 0.19, "epoch": 1}],
                        },
                    },
                ],
            },
        }
    )
    ledger_portfolio_json = json.dumps(
        {
            "evals": [
                {
                    "eval_id": 1,
                    "branch_id": "b3_mlp",
                    "round_id": 1,
                    "primary_score": 0.21,
                    "primary_metric": "epic.macro_geom_mean",
                    "higher_is_better": True,
                },
                {
                    "eval_id": 2,
                    "branch_id": "b1_cnn",
                    "round_id": 1,
                    "primary_score": 0.38,
                    "primary_metric": "epic.macro_geom_mean",
                    "higher_is_better": True,
                },
                {
                    "eval_id": 3,
                    "branch_id": "b2_unet",
                    "round_id": 2,
                    "primary_score": 0.44,
                    "primary_metric": "epic.macro_geom_mean",
                    "higher_is_better": True,
                },
                {
                    "eval_id": 4,
                    "branch_id": "b1_cnn",
                    "round_id": 2,
                    "primary_score": 0.41,
                    "primary_metric": "epic.macro_geom_mean",
                    "higher_is_better": True,
                },
            ],
            "decisions": [
                {"eval_id": 2, "action": "keep", "promoted": True},
                {"eval_id": 3, "action": "keep", "promoted": True},
            ],
        }
    )
    hom_leases_json = json.dumps(
        {
            "active_leases": [
                {
                    "lease_id": "la",
                    "branch_id": "b1_cnn",
                    "backend": "colab",
                    "gpu_shape": "A100+HM",
                    "state": "ACTIVE",
                },
                {
                    "lease_id": "lb",
                    "branch_id": "b2_unet",
                    "backend": "colab",
                    "gpu_shape": "A100+HM",
                    "state": "ACTIVE",
                },
            ]
        }
    )
    multi_backend_leases_json = json.dumps(
        {
            "active_leases": [
                {
                    "lease_id": "la",
                    "branch_id": "b1_cnn",
                    "backend": "colab",
                    "gpu_shape": "A100+HM",
                    "state": "ACTIVE",
                },
                {
                    "lease_id": "lb",
                    "branch_id": "b2_unet",
                    "backend": "ssh",
                    "gpu_shape": "H100",
                    "state": "ACTIVE",
                },
            ]
        }
    )
    portfolio_node_test = (
        'import assert from "node:assert/strict";\n'
        "import { isPortfolioMode, buildPortfolioTrainingSeries, buildPortfolioEvalSeries, "
        f"computePortfolioProgressBars }} from {tv_path!r};\n"
        f"import {{ computePortfolioEnvironmentInfo }} from {env_path!r};\n"
        f"const livePortfolio = {live_portfolio_json};\n"
        f"const ledgerPortfolio = {ledger_portfolio_json};\n"
        f"const homLeases = {hom_leases_json};\n"
        f"const multiBackendLeases = {multi_backend_leases_json};\n"
        "\n"
        "// 1. isPortfolioMode detection & single-branch fallback\n"
        "assert.equal(isPortfolioMode(null, null), false);\n"
        "assert.equal(isPortfolioMode({ portfolio: { enabled: false, branches: [] } }, null),"
        " false);\n"
        "assert.equal(\n"
        "  isPortfolioMode({ portfolio: { enabled: true, branches: [{ branch_id: 'b1' }] } },"
        " null),\n"
        "  false\n"
        ");\n"
        "assert.equal(isPortfolioMode(livePortfolio, null), true);\n"
        "assert.equal(isPortfolioMode(null, ledgerPortfolio), true);\n"
        "assert.equal(\n"
        "  isPortfolioMode(null, { evals: [{ eval_id: 1, branch_id: 'b1' },"
        " { eval_id: 2, branch_id: 'b1' }] }),\n"
        "  false\n"
        ");\n"
        "\n"
        "// 2. buildPortfolioTrainingSeries: both / metric / loss / solo focus\n"
        "const bothS = buildPortfolioTrainingSeries(livePortfolio, {\n"
        "  metricMode: 'both',\n"
        "  selectedBranchId: null,\n"
        "});\n"
        "assert.equal(bothS.series.length, 3);\n"
        "assert.equal(bothS.hasLoss, true);\n"
        "assert.equal(bothS.hasMetric, true);\n"
        "assert.ok(bothS.lossBounds[0] < 1.5 && bothS.lossBounds[1] > 3.1);\n"
        "assert.ok(bothS.metricBounds[0] < 0.19 && bothS.metricBounds[1] > 0.42);\n"
        "assert.equal(bothS.series[0].isActive, true);\n"
        "assert.equal(bothS.series[0].isDimmed, false);\n"
        "assert.equal(bothS.series[2].isPruned, true);\n"
        "assert.equal(bothS.series[2].isDimmed, true);\n"
        "\n"
        "const metricOnly = buildPortfolioTrainingSeries(\n"
        "  livePortfolio, { metricMode: 'metric' }\n"
        ");\n"
        "assert.equal(metricOnly.hasLoss, false);\n"
        "assert.equal(metricOnly.lossBounds, null);\n"
        "assert.equal(metricOnly.series[0].lossPts.length, 0);\n"
        "assert.equal(metricOnly.series[0].metricPts.length, 2);\n"
        "\n"
        "const lossOnly = buildPortfolioTrainingSeries(livePortfolio, { metricMode: 'loss' });\n"
        "assert.equal(lossOnly.hasMetric, false);\n"
        "assert.equal(lossOnly.metricBounds, null);\n"
        "assert.equal(lossOnly.series[0].metricPts.length, 0);\n"
        "assert.equal(lossOnly.series[0].lossPts.length, 2);\n"
        "\n"
        "const soloPruned = buildPortfolioTrainingSeries(livePortfolio, {\n"
        "  metricMode: 'both',\n"
        "  selectedBranchId: 'b3_mlp',\n"
        "});\n"
        "assert.equal(soloPruned.series[0].isDimmed, true);\n"
        "assert.equal(soloPruned.series[1].isDimmed, true);\n"
        "assert.equal(soloPruned.series[2].isFocused, true);\n"
        "assert.equal(soloPruned.series[2].isDimmed, false);\n"
        "\n"
        "// 3. buildPortfolioEvalSeries\n"
        "const evalRes = buildPortfolioEvalSeries(ledgerPortfolio, livePortfolio, {\n"
        "  selectedBranchId: null,\n"
        "});\n"
        "assert.equal(evalRes.globalBestEvalId, 3);\n"
        "assert.equal(evalRes.series.length, 3);\n"
        "assert.equal(evalRes.series[0].branchId, 'b1_cnn');\n"
        "assert.equal(evalRes.series[0].points.length, 2);\n"
        "assert.equal(evalRes.series[0].colorHex, '#2AD2CB');\n"
        "assert.equal(evalRes.series[2].isPruned, true);\n"
        "assert.equal(evalRes.series[2].isDimmed, true);\n"
        "\n"
        "const evalSolo = buildPortfolioEvalSeries(ledgerPortfolio, livePortfolio, {\n"
        "  selectedBranchId: 'b2_unet',\n"
        "});\n"
        "assert.equal(evalSolo.series[0].isDimmed, true);\n"
        "assert.equal(evalSolo.series[1].isFocused, true);\n"
        "assert.equal(evalSolo.series[1].isDimmed, false);\n"
        "\n"
        "// 4. computePortfolioProgressBars\n"
        "const sumPf = { val_evals_used: 4, max_val_evals: 15, phase: 'research' };\n"
        "const allBars = computePortfolioProgressBars(livePortfolio, sumPf, ledgerPortfolio,"
        " null);\n"
        "assert.equal(allBars.topBars.length, 1);\n"
        "assert.equal(allBars.topBars[0].labelText, 'Round 2 \u00b7 2/3 Active');\n"
        "assert.equal(allBars.topBars[0].value, 22.5);\n"
        "assert.equal(allBars.evalBar.labelText, 'Evaluations (4/15)');\n"
        "\n"
        "const brBars = computePortfolioProgressBars(\n"
        "  livePortfolio, sumPf, ledgerPortfolio, 'b1_cnn'\n"
        ");\n"
        "assert.equal(brBars.topBars.length, 2);\n"
        "assert.equal(brBars.topBars[0].labelText, 'Epoch (2/10)');\n"
        "assert.equal(brBars.topBars[1].labelText, 'Step (250/500)');\n"
        "assert.equal(brBars.evalBar.labelText, 'Dilated CNN Evals (1/2)');\n"
        "assert.equal(brBars.evalBar.value, 1);\n"
        "assert.equal(brBars.evalBar.max, 2);\n"
        "\n"
        "const coordLive = {\n"
        "  ...livePortfolio,\n"
        "  portfolio: { ...livePortfolio.portfolio, coordinator_active: true },\n"
        "};\n"
        "const coordBars = computePortfolioProgressBars(coordLive, sumPf, ledgerPortfolio,"
        " null);\n"
        "assert.equal(coordBars.topBars[0].labelText, 'Round 2 \u00b7 Coordinator');\n"
        "assert.equal(coordBars.topBars[0].indeterminate, true);\n"
        "\n"
        "// 5. computePortfolioEnvironmentInfo\n"
        "const singleEnv = computePortfolioEnvironmentInfo(\n"
        "  { portfolio: { enabled: false, branches: [] } }, null\n"
        ");\n"
        "assert.equal(singleEnv.enabled, false);\n"
        "assert.equal(singleEnv.totalActiveCount, 0);\n"
        "assert.equal(singleEnv.clusterBadgeText, null);\n"
        "assert.equal(singleEnv.gpuBadgeText, null);\n"
        "\n"
        "const hetEnv = computePortfolioEnvironmentInfo(livePortfolio, null);\n"
        "assert.equal(hetEnv.enabled, true);\n"
        "assert.equal(hetEnv.totalActiveCount, 2);\n"
        "assert.equal(hetEnv.clusterBadgeText, 'COLAB \u00b7 2 ACTIVE');\n"
        "assert.equal(hetEnv.gpuBadgeText, 'A100 / L4');\n"
        "assert.equal(hetEnv.activeBranchLeases[0].colorHex, '#2AD2CB');\n"
        "assert.equal(hetEnv.activeBranchLeases[1].colorHex, '#E99F2D');\n"
        "\n"
        "const homEnv = computePortfolioEnvironmentInfo(livePortfolio, homLeases);\n"
        "assert.equal(homEnv.gpuBadgeText, '2x A100');\n"
        "assert.equal(homEnv.clusterBadgeText, 'COLAB \u00b7 2 ACTIVE');\n"
        "\n"
        "const mbEnv = computePortfolioEnvironmentInfo(livePortfolio, multiBackendLeases);\n"
        "assert.equal(mbEnv.clusterBadgeText, 'COLAB / SSH \u00b7 2 ACTIVE');\n"
        "assert.equal(mbEnv.gpuBadgeText, 'A100 / H100');\n"
        "assert.equal(mbEnv.isActive, true);\n"
        "assert.equal(mbEnv.isProvisioning, false);\n"
        "assert.equal(mbEnv.status, 'ACTIVE');\n"
        "\n"
        "// 5b. computePortfolioEnvironmentInfo distinguishes ACTIVE vs PROVISIONING vs IDLE\n"
        "const noLeaseLive = {\n"
        "  portfolio: {\n"
        "    enabled: true,\n"
        "    palette: ['#2AD2CB', '#E99F2D', '#A78BFA'],\n"
        "    branches: [\n"
        "      { branch_id: 'b1_cnn', display_name: 'Dilated CNN', color_slot: 0,\n"
        "        color_hex: '#2AD2CB', lease: null },\n"
        "      { branch_id: 'b2_unet', display_name: 'Borzoi U-Net', color_slot: 1,\n"
        "        color_hex: '#E99F2D', lease: null },\n"
        "      { branch_id: 'b3_mlp', display_name: 'MLP Baseline', color_slot: 2,\n"
        "        color_hex: '#A78BFA', lease: null },\n"
        "    ],\n"
        "  },\n"
        "};\n"
        "const provOnlyEnv = computePortfolioEnvironmentInfo(noLeaseLive, {\n"
        "  active_leases: [\n"
        "    { lease_id: 'lp1', branch_id: 'b1_cnn', backend: 'colab',\n"
        "      gpu_shape: 'A100+HM', state: 'PROVISIONING' },\n"
        "  ],\n"
        "});\n"
        "assert.equal(provOnlyEnv.enabled, true);\n"
        "assert.equal(provOnlyEnv.totalActiveCount, 0);\n"
        "assert.equal(provOnlyEnv.activeBranchLeases.length, 0);\n"
        "assert.equal(provOnlyEnv.totalProvisioningCount, 1);\n"
        "assert.equal(provOnlyEnv.provisioningBranchLeases.length, 1);\n"
        "assert.equal(provOnlyEnv.isActive, false);\n"
        "assert.equal(provOnlyEnv.isProvisioning, true);\n"
        "assert.equal(provOnlyEnv.status, 'PROVISIONING');\n"
        "assert.equal(provOnlyEnv.clusterBadgeText, 'COLAB \u00b7 1 PROVISIONING');\n"
        "assert.equal(provOnlyEnv.gpuBadgeText, 'A100');\n"
        "\n"
        "const idleOnlyEnv = computePortfolioEnvironmentInfo(noLeaseLive, {\n"
        "  active_leases: [\n"
        "    { lease_id: 'li1', branch_id: 'b1_cnn', backend: 'colab',\n"
        "      gpu_shape: 'A100+HM', state: 'IDLE' },\n"
        "    { lease_id: 'li2', branch_id: 'b2_unet', backend: 'colab',\n"
        "      gpu_shape: 'L4', state: 'IDLE' },\n"
        "  ],\n"
        "});\n"
        "assert.equal(idleOnlyEnv.totalActiveCount, 0);\n"
        "assert.equal(idleOnlyEnv.totalProvisioningCount, 0);\n"
        "assert.equal(idleOnlyEnv.totalIdleCount, 2);\n"
        "assert.equal(idleOnlyEnv.idleBranchLeases.length, 2);\n"
        "assert.equal(idleOnlyEnv.isActive, false);\n"
        "assert.equal(idleOnlyEnv.isProvisioning, false);\n"
        "assert.equal(idleOnlyEnv.hasWarmLease, true);\n"
        "assert.equal(idleOnlyEnv.status, 'IDLE');\n"
        "assert.equal(idleOnlyEnv.clusterBadgeText, null);\n"
        "assert.equal(idleOnlyEnv.gpuBadgeText, null);\n"
        "\n"
        "const mixedEnv = computePortfolioEnvironmentInfo(noLeaseLive, {\n"
        "  active_leases: [\n"
        "    { lease_id: 'lm1', branch_id: 'b1_cnn', backend: 'colab',\n"
        "      gpu_shape: 'A100+HM', state: 'ACTIVE' },\n"
        "    { lease_id: 'lm2', branch_id: 'b2_unet', backend: 'colab',\n"
        "      gpu_shape: 'L4', state: 'PROVISIONING' },\n"
        "    { lease_id: 'lm3', branch_id: 'b3_mlp', backend: 'colab',\n"
        "      gpu_shape: 'T4', state: 'IDLE' },\n"
        "  ],\n"
        "});\n"
        "assert.equal(mixedEnv.totalActiveCount, 1);\n"
        "assert.equal(mixedEnv.activeBranchLeases.length, 1);\n"
        "assert.equal(mixedEnv.activeBranchLeases[0].branchId, 'b1_cnn');\n"
        "assert.equal(mixedEnv.totalProvisioningCount, 1);\n"
        "assert.equal(mixedEnv.provisioningBranchLeases[0].branchId, 'b2_unet');\n"
        "assert.equal(mixedEnv.totalIdleCount, 1);\n"
        "assert.equal(mixedEnv.idleBranchLeases[0].branchId, 'b3_mlp');\n"
        "assert.equal(mixedEnv.isActive, true);\n"
        "assert.equal(mixedEnv.isProvisioning, false);\n"
        "assert.equal(mixedEnv.hasWarmLease, true);\n"
        "assert.equal(mixedEnv.status, 'ACTIVE');\n"
        "assert.equal(mixedEnv.clusterBadgeText, 'COLAB \u00b7 1 ACTIVE');\n"
        "assert.equal(mixedEnv.gpuBadgeText, 'A100');\n"
        "\n"
        "const termOnlyEnv = computePortfolioEnvironmentInfo(noLeaseLive, {\n"
        "  leases: [\n"
        "    { lease_id: 'lt1', branch_id: 'b1_cnn', backend: 'colab',\n"
        "      gpu_shape: 'A100+HM', state: 'TERMINATED' },\n"
        "  ],\n"
        "  active_leases: [],\n"
        "});\n"
        "assert.equal(termOnlyEnv.totalActiveCount, 0);\n"
        "assert.equal(termOnlyEnv.totalProvisioningCount, 0);\n"
        "assert.equal(termOnlyEnv.totalIdleCount, 0);\n"
        "assert.equal(termOnlyEnv.hasWarmLease, false);\n"
        "assert.equal(termOnlyEnv.status, 'IDLE');\n"
        "assert.equal(termOnlyEnv.clusterBadgeText, null);\n"
        "assert.equal(termOnlyEnv.gpuBadgeText, null);\n"
        "\n"
        "// 5c. Portfolio local CPU active_job fallback (no DB leases in ephemeral_local mode)\n"
        "const localActiveLive = {\n"
        "  portfolio: {\n"
        "    enabled: true,\n"
        "    palette: ['#2AD2CB', '#E99F2D', '#A78BFA'],\n"
        "    branches: [\n"
        "      { branch_id: 'b1_kernel', display_name: 'Pos Kernel', color_slot: 0,\n"
        "        color_hex: '#2AD2CB', lease: null,\n"
        "        active_job: { job_id: 'j-loc-1', backend: 'local', state: 'RUNNING',\n"
        "                      gpu_name: null } },\n"
        "      { branch_id: 'b2_gbdt', display_name: 'Motif GBDT', color_slot: 1,\n"
        "        color_hex: '#E99F2D', lease: null,\n"
        "        active_job: { job_id: 'j-loc-2', backend: 'local', state: 'RUNNING',\n"
        "                      gpu_name: null } },\n"
        "      { branch_id: 'b3_conv', display_name: 'RC ConvNet', color_slot: 2,\n"
        "        color_hex: '#A78BFA', lease: null,\n"
        "        active_job: { job_id: 'j-loc-3', backend: 'local', state: 'SUCCEEDED',\n"
        "                      gpu_name: null } },\n"
        "    ],\n"
        "  },\n"
        "};\n"
        "const localEnv = computePortfolioEnvironmentInfo(localActiveLive, {\n"
        "  leases: [], active_leases: [],\n"
        "});\n"
        "assert.equal(localEnv.enabled, true);\n"
        "assert.equal(localEnv.isActive, true);\n"
        "assert.equal(localEnv.status, 'ACTIVE');\n"
        "assert.equal(localEnv.totalActiveCount, 2);\n"
        "assert.equal(localEnv.clusterBadgeText, 'LOCAL \u00b7 2 ACTIVE');\n"
        "assert.equal(localEnv.gpuBadgeText, '2x CPU');\n"
        "assert.equal(localEnv.activeBranchLeases[0].branchId, 'b1_kernel');\n"
        "assert.equal(localEnv.activeBranchLeases[1].branchId, 'b2_gbdt');\n"
        "\n"
        "// 6. Fold x-axis unit keeps compact xMax (does not stretch 5 folds out to 10)\n"
        "const foldLive = {\n"
        "  training: { primary_metric: 'fragment_all.pearson_r' },\n"
        "  portfolio: {\n"
        "    enabled: true,\n"
        "    palette: ['#2AD2CB', '#E99F2D'],\n"
        "    branches: [\n"
        "      { branch_id: 'b1_gbdt', display_name: 'Motif GBDT', color_slot: 0,\n"
        "        state: 'active', training: {\n"
        "          x_axis_unit: 'fold', x_axis_label: 'Fold',\n"
        "          current_step: 5, total_steps: 5,\n"
        "          val_points: [\n"
        "            { x: 1, val_score: 0.72, step: 1 },\n"
        "            { x: 5, val_score: 0.75, step: 5 },\n"
        "          ],\n"
        "        } },\n"
        "    ],\n"
        "  },\n"
        "};\n"
        "const foldSeries = buildPortfolioTrainingSeries(foldLive, { metricMode: 'both' });\n"
        "assert.equal(foldSeries.xUnit, 'fold');\n"
        "assert.equal(foldSeries.xLabel, 'Fold');\n"
        "assert.ok(\n"
        "  foldSeries.xMax < 6.0,\n"
        "  `Expected compact xMax < 6 for 5 folds, got ${foldSeries.xMax}`\n"
        ");\n"
    )
    pf_proc = subprocess.run(
        [node_bin, "--input-type=module", "-e", portfolio_node_test],
        capture_output=True,
        text=True,
        check=False,
    )
    assert pf_proc.returncode == 0, f"Portfolio frontend tests failed: {pf_proc.stderr}"

    # Verify LOW #2: reconcileBranchPillsDOM preserves DOM node identity and keyboard focus
    # during live state updates and restores focus + roving tabindex when branch list changes.
    pill_focus_node_test = (
        'import assert from "node:assert/strict";\n'
        f"import {{ reconcileBranchPillsDOM }} from {tv_path!r};\n"
        "\n"
        "function makeMockDoc() {\n"
        "  const doc = { activeElement: null };\n"
        "  class MockEl {\n"
        "    constructor(tag) {\n"
        "      this.tagName = tag.toUpperCase();\n"
        "      this.type = '';\n"
        "      this.className = '';\n"
        "      this.dataset = {};\n"
        "      this.attrs = {};\n"
        "      this.title = '';\n"
        "      this.tabIndex = 0;\n"
        "      this.textContent = '';\n"
        "      this.children = [];\n"
        "      this.parentNode = null;\n"
        "      this.listeners = {};\n"
        "      this.focusCount = 0;\n"
        "      this.styleProps = {};\n"
        "      this.style = {\n"
        "        backgroundColor: '',\n"
        "        setProperty: (k, v) => { this.styleProps[k] = v; },\n"
        "        getPropertyValue: (k) => this.styleProps[k] || '',\n"
        "      };\n"
        "      this.classList = {\n"
        "        contains: (c) => this.className.split(/\\s+/).filter(Boolean).includes(c),\n"
        "        toggle: (c, force) => {\n"
        "          const set = new Set(this.className.split(/\\s+/).filter(Boolean));\n"
        "          const on = force === undefined ? !set.has(c) : Boolean(force);\n"
        "          if (on) set.add(c); else set.delete(c);\n"
        "          this.className = Array.from(set).join(' ');\n"
        "          return on;\n"
        "        },\n"
        "      };\n"
        "    }\n"
        "    setAttribute(k, v) { this.attrs[k] = String(v); }\n"
        "    getAttribute(k) { return k in this.attrs ? this.attrs[k] : null; }\n"
        "    append(...nodes) { for (const n of nodes) this.appendChild(n); }\n"
        "    appendChild(n) {\n"
        "      n.parentNode = this;\n"
        "      this.children.push(n);\n"
        "      return n;\n"
        "    }\n"
        "    remove() {\n"
        "      if (!this.parentNode) return;\n"
        "      const idx = this.parentNode.children.indexOf(this);\n"
        "      if (idx >= 0) this.parentNode.children.splice(idx, 1);\n"
        "      this.parentNode = null;\n"
        "    }\n"
        "    replaceChildren(...nodes) {\n"
        "      for (const c of this.children) {\n"
        "        if (doc.activeElement === c) doc.activeElement = null;\n"
        "        c.parentNode = null;\n"
        "      }\n"
        "      this.children = [];\n"
        "      this.append(...nodes);\n"
        "    }\n"
        "    contains(target) {\n"
        "      let cur = target;\n"
        "      while (cur) { if (cur === this) return true; cur = cur.parentNode; }\n"
        "      return false;\n"
        "    }\n"
        "    addEventListener(ev, fn) {\n"
        "      (this.listeners[ev] ||= []).push(fn);\n"
        "    }\n"
        "    focus() {\n"
        "      this.focusCount += 1;\n"
        "      doc.activeElement = this;\n"
        "      for (const fn of (this.listeners.focus || [])) fn({ target: this });\n"
        "    }\n"
        "    _matches(sel) {\n"
        "      if (sel.startsWith('.')) return this.classList.contains(sel.slice(1));\n"
        "      return this.tagName === sel.toUpperCase();\n"
        "    }\n"
        "    querySelectorAll(sel) {\n"
        "      const out = [];\n"
        "      const walk = (node) => {\n"
        "        for (const c of node.children) {\n"
        "          if (c._matches(sel)) out.push(c);\n"
        "          walk(c);\n"
        "        }\n"
        "      };\n"
        "      walk(this);\n"
        "      return out;\n"
        "    }\n"
        "    querySelector(sel) { return this.querySelectorAll(sel)[0] || null; }\n"
        "  }\n"
        "  doc.createElement = (tag) => new MockEl(tag);\n"
        "  return doc;\n"
        "}\n"
        "\n"
        "const doc = makeMockDoc();\n"
        "const toolbar = doc.createElement('div');\n"
        "const pillsHost = doc.createElement('div');\n"
        "const modeBtn = doc.createElement('button');\n"
        "modeBtn.className = 'mode-toggle-btn';\n"
        "toolbar.append(pillsHost, modeBtn);\n"
        "\n"
        "const initialBranches = [\n"
        "  { branchId: 'b1', displayName: 'Dilated CNN', colorHex: '#2AD2CB',\n"
        "    state: 'active', isActive: true, isPruned: false },\n"
        "  { branchId: 'b2', displayName: 'Borzoi U-Net', colorHex: '#E99F2D',\n"
        "    state: 'active', isActive: true, isPruned: false },\n"
        "];\n"
        "let syncCalls = 0;\n"
        "const syncRoving = () => {\n"
        "  syncCalls += 1;\n"
        "  const items = toolbar.querySelectorAll('button');\n"
        "  const hasZero = items.some((b) => b.tabIndex === 0);\n"
        "  items.forEach((b, i) => {\n"
        "    if (b === doc.activeElement) b.tabIndex = 0;\n"
        "    else if (!hasZero) b.tabIndex = i === 0 ? 0 : -1;\n"
        "  });\n"
        "};\n"
        "\n"
        "// 1. Initial build\n"
        "reconcileBranchPillsDOM({\n"
        "  doc, containerEl: pillsHost, toolbarEl: toolbar,\n"
        "  branches: initialBranches, selectedBranchId: null, leaderBranchId: 'b1',\n"
        "  supportsFocusGroup: false, syncToolbarRovingTabindex: syncRoving,\n"
        "});\n"
        "const firstPills = pillsHost.querySelectorAll('.branch-pill');\n"
        "assert.equal(firstPills.length, 2);\n"
        "const pillB1 = firstPills[0];\n"
        "const pillB2 = firstPills[1];\n"
        "pillB2.focus();\n"
        "pillB1.tabIndex = -1; pillB2.tabIndex = 0; modeBtn.tabIndex = -1;\n"
        "const b2FocusBefore = pillB2.focusCount;\n"
        "\n"
        "// 2. Live state update with SAME ordered branchIds: must patch IN PLACE!\n"
        "const updatedBranches = [\n"
        "  { branchId: 'b1', displayName: 'Dilated CNN v2', colorHex: '#22C55E',\n"
        "    state: 'pruned', isActive: false, isPruned: true },\n"
        "  { branchId: 'b2', displayName: 'Borzoi U-Net', colorHex: '#E99F2D',\n"
        "    state: 'round_complete', isActive: false, isPruned: false },\n"
        "];\n"
        "reconcileBranchPillsDOM({\n"
        "  doc, containerEl: pillsHost, toolbarEl: toolbar,\n"
        "  branches: updatedBranches, selectedBranchId: 'b2', leaderBranchId: 'b2',\n"
        "  supportsFocusGroup: false, syncToolbarRovingTabindex: syncRoving,\n"
        "});\n"
        "const afterInPlace = pillsHost.querySelectorAll('.branch-pill');\n"
        "assert.equal(afterInPlace[0], pillB1, 'pillB1 DOM node must be preserved in place');\n"
        "assert.equal(afterInPlace[1], pillB2, 'pillB2 DOM node must be preserved in place');\n"
        "assert.equal(doc.activeElement, pillB2, 'keyboard focus must stay on pillB2');\n"
        "assert.equal(\n"
        "  pillB2.focusCount, b2FocusBefore, 'must not blur/refocus on in-place patch'\n"
        ");\n"
        "assert.equal(pillB1.classList.contains('is-pruned'), true);\n"
        "assert.equal(pillB1.classList.contains('is-active'), false);\n"
        "assert.equal(pillB1.querySelector('.branch-pill-status').textContent, 'PRUNED');\n"
        "assert.equal(pillB1.style.getPropertyValue('--branch-color'), '#22C55E');\n"
        "assert.equal(pillB1.querySelector('.branch-pill-name').textContent, 'Dilated CNN v2');\n"
        "assert.equal(pillB2.getAttribute('aria-pressed'), 'true');\n"
        "assert.equal(pillB2.classList.contains('is-leader'), true);\n"
        "assert.equal(pillB2.querySelector('.branch-pill-status'), null);\n"
        "assert.ok(pillB1.title.includes('Dilated CNN v2'));\n"
        "\n"
        "// 3. Branch list changes (b3 added): rebuilds + restores focus & roving tabindex!\n"
        "const expandedBranches = [\n"
        "  ...updatedBranches,\n"
        "  { branchId: 'b3', displayName: 'Hybrid SSM', colorHex: '#A78BFA',\n"
        "    state: 'active', isActive: true, isPruned: false },\n"
        "];\n"
        "reconcileBranchPillsDOM({\n"
        "  doc, containerEl: pillsHost, toolbarEl: toolbar,\n"
        "  branches: expandedBranches, selectedBranchId: 'b2', leaderBranchId: 'b2',\n"
        "  supportsFocusGroup: false, syncToolbarRovingTabindex: syncRoving,\n"
        "});\n"
        "const afterRebuild = pillsHost.querySelectorAll('.branch-pill');\n"
        "assert.equal(afterRebuild.length, 3);\n"
        "assert.equal(\n"
        "  doc.activeElement, afterRebuild[1], 'focus must be restored to rebuilt b2'\n"
        ");\n"
        "assert.equal(afterRebuild[1].dataset.branchId, 'b2');\n"
        "assert.equal(afterRebuild[1].tabIndex, 0, 'restored pill must have roving tabIndex=0');\n"
        "assert.equal(afterRebuild[0].tabIndex, -1);\n"
        "assert.equal(afterRebuild[2].tabIndex, -1);\n"
        "assert.equal(modeBtn.tabIndex, -1);\n"
        "\n"
        "// 4. Focused branch removed: cleans up without crashing and maintains valid tabIndex=0\n"
        "reconcileBranchPillsDOM({\n"
        "  doc, containerEl: pillsHost, toolbarEl: toolbar,\n"
        "  branches: [expandedBranches[0], expandedBranches[2]],\n"
        "  selectedBranchId: null, leaderBranchId: 'b3',\n"
        "  supportsFocusGroup: false, syncToolbarRovingTabindex: syncRoving,\n"
        "});\n"
        "const afterRemoval = pillsHost.querySelectorAll('.branch-pill');\n"
        "assert.equal(afterRemoval.length, 2);\n"
        "assert.equal(afterRemoval[0].tabIndex, 0);\n"
        "assert.ok(syncCalls >= 2);\n"
    )
    pill_proc = subprocess.run(
        [node_bin, "--input-type=module", "-e", pill_focus_node_test],
        capture_output=True,
        text=True,
        check=False,
    )
    assert pill_proc.returncode == 0, f"Branch pill focus tests failed: {pill_proc.stderr}"

    # Verify M6 Portfolio Diversity Matrix + Redaction + Operator Steering Inbox pure helpers.
    lv_path = str((_STATIC_DIR / "ledger_view.js").resolve())
    m6_node_test = (
        'import assert from "node:assert/strict";\n'
        "import { computePortfolioDiversityState, renderPortfolioDiversityPanel } "
        f"from {tv_path!r};\n"
        "import { buildSteerNotePayload, buildSteerTopUpPayload, "
        "computeSteeringNotesState, formatLedgerEntrySummary } "
        f"from {lv_path!r};\n"
        "\n"
        "function makeMockDoc() {\n"
        "  class MockEl {\n"
        "    constructor(tag) {\n"
        "      this.tagName = tag.toUpperCase();\n"
        "      this.className = '';\n"
        "      this.dataset = {};\n"
        "      this.attrs = {};\n"
        "      this.title = '';\n"
        "      this.hidden = false;\n"
        "      this.tabIndex = 0;\n"
        "      this.textContent = '';\n"
        "      this.children = [];\n"
        "      this.style = {};\n"
        "      this.classList = {\n"
        "        add: (...cls) => {\n"
        "          const set = new Set(this.className.split(/\\s+/).filter(Boolean));\n"
        "          for (const c of cls) set.add(c);\n"
        "          this.className = Array.from(set).join(' ');\n"
        "        },\n"
        "        contains: (c) => this.className.split(/\\s+/).filter(Boolean).includes(c),\n"
        "      };\n"
        "    }\n"
        "    setAttribute(k, v) { this.attrs[k] = String(v); }\n"
        "    append(...nodes) { for (const n of nodes) this.children.push(n); }\n"
        "    appendChild(n) { this.children.push(n); return n; }\n"
        "    replaceChildren(...nodes) { this.children = [...nodes]; }\n"
        "    querySelectorAll(sel) {\n"
        "      const out = [];\n"
        "      const walk = (node) => {\n"
        "        for (const c of node.children) {\n"
        "          if (sel.startsWith('.') ? c.classList.contains(sel.slice(1)) : "
        "c.tagName === sel.toUpperCase()) out.push(c);\n"
        "          walk(c);\n"
        "        }\n"
        "      };\n"
        "      walk(this);\n"
        "      return out;\n"
        "    }\n"
        "    querySelector(sel) { return this.querySelectorAll(sel)[0] || null; }\n"
        "  }\n"
        "  return { createElement: (t) => new MockEl(t) };\n"
        "}\n"
        "\n"
        "const doc = makeMockDoc();\n"
        "const panel = doc.createElement('aside');\n"
        "\n"
        "// 1. Non-redacted 2x2 matrix + best pair blend gain + XSS-safe textContent\n"
        "const divLive = {\n"
        "  portfolio: {\n"
        "    enabled: true,\n"
        "    branches: [\n"
        "      { branch_id: 'b1', display_name: '<img onerror=1>', color_hex: '#2AD2CB' },\n"
        "      { branch_id: 'b2', display_name: 'Borzoi U-Net', color_hex: '#E99F2D' },\n"
        "    ],\n"
        "    diversity: {\n"
        "      redacted: false,\n"
        "      branch_ids: ['b1', 'b2'],\n"
        "      eval_ids: { b1: 1, b2: 2 },\n"
        "      error_correlation_matrix: [[1.0, 0.244], [0.244, null]],\n"
        "      best_pair_blend_gain: {\n"
        "        branch_a: 'b1', branch_b: 'b2', eval_a: 1, eval_b: 2,\n"
        "        blend_score: 0.7823, best_single_score: 0.7700, blend_gain: 0.0123,\n"
        "      },\n"
        "    },\n"
        "  },\n"
        "};\n"
        "const stOk = computePortfolioDiversityState(divLive, null);\n"
        "assert.equal(stOk.visible, true);\n"
        "assert.equal(stOk.redacted, false);\n"
        "renderPortfolioDiversityPanel(panel, stOk, { doc });\n"
        "assert.equal(panel.hidden, false);\n"
        "const cells = panel.querySelectorAll('td');\n"
        "assert.equal(cells.length, 4);\n"
        "assert.deepEqual(cells.map((c) => c.textContent), ['1.00', '0.24', '0.24', '-']);\n"
        "const bestVal = panel.querySelector('.diversity-best-value');\n"
        "assert.ok(bestVal.textContent.includes('<img onerror=1> + Borzoi U-Net: +0.0123'));\n"
        "\n"
        "// 2. Redacted under ladder/thresholdout: zero numeric cells or blend gain\n"
        "const redLive = {\n"
        "  portfolio: {\n"
        "    enabled: true,\n"
        "    branches: divLive.portfolio.branches,\n"
        "    diversity: {\n"
        "      redacted: true,\n"
        "      branch_ids: ['b1', 'b2'],\n"
        "      error_correlation_matrix: null,\n"
        "      best_pair_blend_gain: null,\n"
        "    },\n"
        "  },\n"
        "};\n"
        "const stRed = computePortfolioDiversityState(redLive, null);\n"
        "assert.equal(stRed.visible, true);\n"
        "assert.equal(stRed.redacted, true);\n"
        "renderPortfolioDiversityPanel(panel, stRed, { doc });\n"
        "assert.equal(panel.hidden, false);\n"
        "assert.equal(panel.querySelectorAll('td').length, 0);\n"
        "assert.equal(panel.querySelector('.diversity-best-value'), null);\n"
        "assert.equal(\n"
        "  panel.querySelector('.diversity-redacted-badge').textContent,\n"
        "  'REDACTED (ladder/thresholdout)'\n"
        ");\n"
        "\n"
        "// 3. Ledger & steering helpers\n"
        "assert.equal(buildSteerNotePayload({ note: '   ' }).ok, false);\n"
        "assert.equal(buildSteerNotePayload({ note: 'hi\\x00' }).ok, false);\n"
        "assert.deepEqual(\n"
        "  buildSteerNotePayload({ note: '  try cosine lr ', targetBranch: 'b1', "
        "portfolioEnabled: true }),\n"
        "  { ok: true, payload: { note: 'try cosine lr', target_branch: 'b1' } }\n"
        ");\n"
        "assert.deepEqual(\n"
        "  buildSteerNotePayload({ note: 'try cosine lr', targetBranch: 'b1', "
        "portfolioEnabled: false }),\n"
        "  { ok: true, payload: { note: 'try cosine lr' } }\n"
        ");\n"
        "assert.equal(buildSteerTopUpPayload({ mode: 'add', budgetRaw: '', evalsRaw: '' }).ok, "
        "false);\n"
        "assert.equal(buildSteerTopUpPayload({ mode: 'add', budgetRaw: '-1' }).ok, false);\n"
        "assert.equal(\n"
        "  buildSteerTopUpPayload({ mode: 'set', budgetRaw: '15', currentBudget: 20 }).ok,\n"
        "  false\n"
        ");\n"
        "assert.deepEqual(\n"
        "  buildSteerTopUpPayload(\n"
        "    { mode: 'add', budgetRaw: '5.5', evalsRaw: '3', reason: 'more' }\n"
        "  ),\n"
        "  { ok: true, payload: { add_budget: 5.5, add_evals: 3, reason: 'more' } }\n"
        ");\n"
        "assert.deepEqual(\n"
        "  buildSteerTopUpPayload({ mode: 'set', budgetRaw: '30', evalsRaw: '16', "
        "currentBudget: 20, currentEvals: 12 }),\n"
        "  { ok: true, payload: { max_compute_budget: 30, max_val_evals: 16 } }\n"
        ");\n"
        "assert.ok(\n"
        "  formatLedgerEntrySummary({\n"
        "    kind: 'event',\n"
        "    payload: { event: 'steering_note', note_id: 2, target_branch: 'b1', "
        "message: 'focus conv' },\n"
        "  }).includes('steering_note #2 -> b1: focus conv')\n"
        ");\n"
        "assert.ok(\n"
        "  formatLedgerEntrySummary({\n"
        "    kind: 'event',\n"
        "    payload: { event: 'budget_amended', new_max_compute_budget: 25.0, "
        "new_max_val_evals: 15 },\n"
        "  }).includes('budget=25.00, evals=15')\n"
        ");\n"
        "const stNotes = computeSteeringNotesState(\n"
        "  { active: true, max_compute_budget: 25, max_val_evals: 15, budget_unit: 'ccu',\n"
        "    notes: [{ note_id: 1, message: 'first' }, { note_id: 2, message: 'second' }] },\n"
        "  null,\n"
        "  divLive\n"
        ");\n"
        "assert.equal(stNotes.active, true);\n"
        "assert.equal(stNotes.portfolioEnabled, true);\n"
        "assert.deepEqual(stNotes.notes.map((n) => n.note_id), [2, 1]);\n"
    )
    m6_proc = subprocess.run(
        [node_bin, "--input-type=module", "-e", m6_node_test],
        capture_output=True,
        text=True,
        check=False,
    )
    assert m6_proc.returncode == 0, f"M6 frontend tests failed: {m6_proc.stderr}"



def test_web_static_assets_require_auth_and_block_traversal(tmp_path: Path) -> None:
    app = create_web_app(tmp_path, "frontend-auth-token")

    with TestClient(app) as anon_client:
        assert anon_client.get("/static/styles.css").status_code == 401
        assert anon_client.get("/static/app.js").status_code == 401

    with TestClient(app) as authed_client:
        login = authed_client.get("/?token=frontend-auth-token")
        assert login.status_code == 200

        for bad_path in (
            "/static/..%2fserver.py",
            "/static/%2e%2e",
            "/static/../server.py",
            "/static/%2e%2e/api.py",
            "/static/does-not-exist.js",
        ):
            resp = authed_client.get(bad_path)
            assert resp.status_code in {400, 403, 404}, (
                f"Expected 400/403/404 for {bad_path}, got {resp.status_code}"
            )


def test_web_frontend_m5_layout_zindex_and_lifecycle_guards() -> None:
    training_js = (_STATIC_DIR / "training_view.js").read_text(encoding="utf-8")
    styles_css = (_STATIC_DIR / "styles.css").read_text(encoding="utf-8")
    app_js = (_STATIC_DIR / "app.js").read_text(encoding="utf-8")

    # M14: Diversity panel must not cap maxWidth below full 2-column grid span.
    assert "diversityPanel.style.maxWidth" not in training_js

    # M14: Plot tooltip renders above panels and wrapped branch pills cannot overlap panels.
    tooltip_match = re.search(r"\.plot-tooltip\s*\{([^}]*)\}", styles_css, re.DOTALL)
    assert tooltip_match is not None
    z_match = re.search(r"z-index:\s*(\d+)", tooltip_match.group(1))
    assert z_match is not None and int(z_match.group(1)) >= 10
    assert ".portfolio-controls" in styles_css
    assert ".portfolio-panels-grid" in styles_css

    # M15: EventSource closes on pagehide, stale LIVE DAEMON cleared, popstate handles ?lab=.
    assert "pagehide" in app_js
    assert "closeLiveStream" in app_js
    assert "markDaemonOfflineOnError" in app_js
    assert "popstate" in app_js
    assert "switchToLab" in app_js

    # Hygiene invariants still hold: zero innerHTML, zero em-dash, valid JS syntax.
    for path in _STATIC_DIR.iterdir():
        if not path.is_file() or path.suffix not in {".html", ".css", ".js"}:
            continue
        text = path.read_text(encoding="utf-8")
        assert "\u2014" not in text, f"Forbidden em-dash found in {path.name}"
        if path.suffix == ".js":
            assert "innerHTML" not in text, f"Forbidden innerHTML found in {path.name}"
            node = shutil.which("node")
            if node is not None:
                proc = subprocess.run([node, "--check", str(path)], capture_output=True, text=True)
                assert proc.returncode == 0, proc.stderr

