from __future__ import annotations

import shutil
import tempfile
from collections.abc import Iterator
from pathlib import Path

import pytest

from weave.paths import LabPaths


def _sandbox_runs_base() -> Path:
    """Return a short non-/tmp base directory for live sandbox test fixtures."""
    home = Path.home().resolve()
    if not (home.is_relative_to(Path("/tmp")) or home.is_relative_to(Path("/var/tmp"))):
        base = home / ".cache" / "weave-pytest"
    else:
        base = Path(__file__).resolve().parents[1] / ".pytest_cache" / "s"
    base.mkdir(parents=True, exist_ok=True)
    return base


@pytest.fixture
def sandbox_tmp_dir() -> Iterator[Path]:
    """Provide an isolated temporary directory strictly outside host /tmp and /var/tmp."""
    base = _sandbox_runs_base()
    run_dir = Path(tempfile.mkdtemp(prefix="t_", dir=base))
    try:
        yield run_dir
    finally:
        shutil.rmtree(run_dir, ignore_errors=True)


@pytest.fixture
def tmp_lab_paths(sandbox_tmp_dir: Path) -> LabPaths:
    """Create isolated LabPaths rooted outside host /tmp for live sandbox compatibility."""
    return LabPaths.for_lab("test-lab", weave_home=sandbox_tmp_dir / ".weave")
