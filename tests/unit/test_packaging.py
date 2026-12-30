"""Unit tests verifying wheel packaging of non-Python runtime assets and legal metadata."""

from __future__ import annotations

import subprocess
import sys
import zipfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]

EXPECTED_WHEEL_ASSETS: tuple[str, ...] = (
    # 9 web static UI assets
    "weave/web/static/app.js",
    "weave/web/static/core_visual.js",
    "weave/web/static/environment_view.js",
    "weave/web/static/index.html",
    "weave/web/static/ledger_view.js",
    "weave/web/static/styles.css",
    "weave/web/static/training_view.js",
    "weave/web/static/weave-icon.png",
    "weave/web/static/weave-logo-dark.png",
    # 5 connector docs
    "weave/connectors/docs/README.md",
    "weave/connectors/docs/colab.md",
    "weave/connectors/docs/local_gpu.md",
    "weave/connectors/docs/slurm.md",
    "weave/connectors/docs/ssh.md",
    # 2 task briefs
    "weave/tasks/seq2function/brief.md",
    "weave/tasks/seq2initiation/brief.md",
)


def test_legal_files_exist_at_repo_root() -> None:
    license_path = REPO_ROOT / "LICENSE"
    security_path = REPO_ROOT / "SECURITY.md"

    assert license_path.is_file(), f"Missing {license_path}"
    assert security_path.is_file(), f"Missing {security_path}"

    license_text = license_path.read_text(encoding="utf-8")
    assert "MIT License" in license_text
    assert "Copyright (c) 2026 Carlos Guzman (allthingsgenome)" in license_text

    security_text = security_path.read_text(encoding="utf-8")
    assert "Reporting a Vulnerability" in security_text


def test_wheel_packages_all_runtime_assets_and_license_metadata(tmp_path: Path) -> None:
    wheel_dir = tmp_path / "wheelhouse"
    wheel_dir.mkdir(parents=True, exist_ok=True)

    build_script = (
        "import sys; "
        "from setuptools import build_meta; "
        "whl = build_meta.build_wheel(sys.argv[1]); "
        "print(whl)"
    )
    proc = subprocess.run(
        [sys.executable, "-c", build_script, str(wheel_dir)],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert proc.returncode == 0, f"build_wheel failed:\n{proc.stdout}\n{proc.stderr}"

    wheels = list(wheel_dir.glob("*.whl"))
    assert len(wheels) == 1, f"Expected exactly 1 wheel in {wheel_dir}, found {wheels}"
    wheel_path = wheels[0]

    assert len(EXPECTED_WHEEL_ASSETS) == 16
    with zipfile.ZipFile(wheel_path, "r") as zf:
        members = set(zf.namelist())
        missing = [asset for asset in EXPECTED_WHEEL_ASSETS if asset not in members]
        assert not missing, f"Missing packaged runtime assets in {wheel_path.name}: {missing}"

        for asset in EXPECTED_WHEEL_ASSETS:
            assert len(zf.read(asset)) > 0, f"Empty asset in wheel: {asset}"

        metadata_names = [m for m in members if m.endswith(".dist-info/METADATA")]
        assert len(metadata_names) == 1, f"Expected 1 METADATA in wheel, found {metadata_names}"
        metadata_text = zf.read(metadata_names[0]).decode("utf-8")

    assert "Name: weave" in metadata_text
    assert (
        "License-Expression: MIT" in metadata_text
        or "License: MIT" in metadata_text
    ), f"Missing MIT license metadata in wheel METADATA:\n{metadata_text}"
    assert "Carlos Guzman" in metadata_text

    # PEP 639 (`license = "MIT"` + `license-files`) requires setuptools >= 77.0.3.
    pyproject_text = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert "setuptools>=77.0.3" in pyproject_text
