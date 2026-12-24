"""Unit & integration tests for third-party ComputeConnector `gpu_catalog` and `docs_path` hooks."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import pandas as pd
import pytest

from weave.connectors.base import (
    CapacityQuote,
    ComputeConnector,
    HeartbeatStatus,
    JobRef,
    JobSpec,
    JobState,
    JobStatus,
    StageManifest,
    VerifiedManifest,
    WorkerHandle,
    resolve_connector_docs_path,
    resolve_connector_gpu_catalog,
)
from weave.lab.db import LabDB
from weave.lab.engine import CampaignEngine, LabDaemon
from weave.lab.grader import GraderError
from weave.lab.ledger import LedgerStore
from weave.lab.workspace import WorkspaceManager
from weave.paths import LabPaths, PathContainmentError, SymlinkViolationError
from weave.sandbox.bwrap import BwrapSandbox
from weave.tasks.base import DatasetBundle
from weave.tasks.seq2function import TASK as SEQ2FUNCTION_TASK
from weave.types import (
    CampaignPolicy,
    EgressProfile,
    GpuSkuInfo,
    ResourceSpec,
    resolve_gpu_pool_for_min_vram,
)


class _FakeGcpConnector:
    """Minimal third-party GCP connector implementing `gpu_catalog()` and `docs_path`."""

    def __init__(
        self,
        *,
        docs_path: Path | None = None,
        catalog: Mapping[str, GpuSkuInfo] | None = None,
    ) -> None:
        self.docs_path = docs_path
        self._catalog = dict(catalog) if catalog is not None else {
            "g2-standard-4": GpuSkuInfo(
                shape="g2-standard-4",
                vram_gb=24.0,
                default_burn_rate_per_hr=0.84,
                high_burn=False,
            ),
            "a2-highgpu-1g": GpuSkuInfo(
                shape="a2-highgpu-1g",
                vram_gb=40.0,
                default_burn_rate_per_hr=3.67,
                high_burn=True,
            ),
            "tpu-custom-1": GpuSkuInfo(
                shape="tpu-custom-1",
                vram_gb=32.0,
                default_burn_rate_per_hr=1.90,
                high_burn=True,
            ),
        }

    @property
    def name(self) -> str:
        return "gcp"

    def gpu_catalog(self) -> dict[str, GpuSkuInfo]:
        return dict(self._catalog)

    def probe(self, spec: ResourceSpec) -> CapacityQuote:
        sku = (spec.gpu or "G2-STANDARD-4").upper()
        info = self._catalog.get(sku.lower())
        return CapacityQuote(
            backend="gcp",
            available=info is not None,
            gpu_shape=sku,
            estimated_burn_rate_per_hr=info.default_burn_rate_per_hr if info else 0.0,
            budget_unit="usd",
        )

    def provision(
        self,
        spec: ResourceSpec,
        *,
        lease_id: str,
        hard_ttl_s: int = 43200,
        idle_reap_s: int = 900,
    ) -> WorkerHandle:
        return WorkerHandle(
            lease_id=lease_id,
            backend="gcp",
            worker_ref=f"gcp:{lease_id}",
            gpu_shape=spec.gpu,
            work_dir="/var/tmp/gcp_work",
            burn_rate_per_hr=0.84,
        )

    def stage_in(
        self,
        handle: WorkerHandle,
        local_src: Path,
        remote_dst: str,
        *,
        cache_sha256: str | None = None,
        exclude_dirs: frozenset[str] = frozenset(),
    ) -> StageManifest:
        return StageManifest(remote_path=remote_dst, local_path=local_src, sha256="a" * 64)

    def submit(self, handle: WorkerHandle, job: JobSpec) -> JobRef:
        return JobRef(
            job_id=job.job_id,
            lease_id=handle.lease_id,
            backend="gcp",
            worker_ref=handle.worker_ref,
            work_dir=handle.work_dir,
        )

    def poll(self, ref: JobRef) -> JobStatus:
        return JobStatus(job_id=ref.job_id, state=JobState.SUCCEEDED, exit_code=0)

    def tail_logs(
        self, ref: JobRef, *, offset: int = 0, max_bytes: int = 65536
    ) -> tuple[bytes, int]:
        return b"", offset

    def stage_out(
        self,
        handle: WorkerHandle,
        remote_src: str,
        local_dst: Path,
    ) -> VerifiedManifest:
        return VerifiedManifest(remote_path=remote_src, local_path=local_dst, sha256="b" * 64)

    def heartbeat(self, handle: WorkerHandle) -> HeartbeatStatus:
        return HeartbeatStatus(lease_id=handle.lease_id, alive=True, gpu_shape=handle.gpu_shape)

    def terminate(self, handle: WorkerHandle) -> None:
        return None

    def list_leases(self) -> list[WorkerHandle]:
        return []


def test_resolve_connector_gpu_catalog_and_docs_path_validation(sandbox_tmp_dir: Path) -> None:
    """Validate optional `gpu_catalog` and `docs_path` helper normalization and symlink guards."""
    doc_file = sandbox_tmp_dir / "gcp_guide.md"
    doc_file.write_text("# GCP Guide\n", encoding="utf-8")
    conn = _FakeGcpConnector(docs_path=doc_file)
    assert isinstance(conn, ComputeConnector)

    cat = resolve_connector_gpu_catalog(conn)
    assert cat is not None
    assert set(cat) == {"G2-STANDARD-4", "A2-HIGHGPU-1G", "TPU-CUSTOM-1"}
    assert cat["G2-STANDARD-4"].shape == "G2-STANDARD-4"
    assert cat["TPU-CUSTOM-1"].high_burn is True

    # `high_burn=True` SKU is excluded when allow_high_burn=False even if rate <= 2.5.
    low_pool = resolve_gpu_pool_for_min_vram(
        24.0,
        "gcp",
        ["G2-STANDARD-4", "TPU-CUSTOM-1", "A2-HIGHGPU-1G"],
        allow_high_burn=False,
        extra_catalog=cat,
    )
    assert low_pool == ["G2-STANDARD-4"]

    all_pool = resolve_gpu_pool_for_min_vram(
        24.0,
        "gcp",
        ["G2-STANDARD-4", "TPU-CUSTOM-1", "A2-HIGHGPU-1G"],
        allow_high_burn=True,
        extra_catalog=cat,
    )
    assert all_pool == ["G2-STANDARD-4", "TPU-CUSTOM-1", "A2-HIGHGPU-1G"]

    # Static dict attribute is also accepted; invalid types fail closed.
    class _StaticAttrConn:
        name = "aws"
        gpu_catalog: ClassVar[dict[str, GpuSkuInfo]] = {
            "g5.xlarge": GpuSkuInfo(
                shape="g5.xlarge", vram_gb=24.0, default_burn_rate_per_hr=1.01, high_burn=False
            )
        }

    aws_cat = resolve_connector_gpu_catalog(_StaticAttrConn())
    assert aws_cat is not None and "G5.XLARGE" in aws_cat

    class _BadCatalogConn:
        name = "bad"
        gpu_catalog: ClassVar[dict[str, Any]] = {"X": "not-a-gpu-sku-info"}

    with pytest.raises(TypeError, match="GpuSkuInfo"):
        resolve_connector_gpu_catalog(_BadCatalogConn())

    # docs_path accepts regular .md file or clean dir; rejects symlinks and non-.md files.
    assert resolve_connector_docs_path(conn) == doc_file

    bad_ext = sandbox_tmp_dir / "gcp.txt"
    bad_ext.write_text("hi", encoding="utf-8")
    with pytest.raises(PathContainmentError, match=r"\.md"):
        resolve_connector_docs_path(_FakeGcpConnector(docs_path=bad_ext))

    sym_doc = sandbox_tmp_dir / "sym_gcp.md"
    sym_doc.symlink_to(doc_file)
    with pytest.raises(SymlinkViolationError, match="Symlink"):
        resolve_connector_docs_path(_FakeGcpConnector(docs_path=sym_doc))


def test_daemon_and_grader_wire_custom_connector_gpu_catalog_and_compute_docs(
    sandbox_tmp_dir: Path,
) -> None:
    """Third-party connectors power `--min-vram-gb`, high-burn policy, and `/lab/compute/`."""
    data_dir = sandbox_tmp_dir / "data"
    data_dir.mkdir()
    rng = np.random.default_rng(7)
    bases = np.array(list("ACGT"))

    def _write_split(path: Path, n: int, chrom: str, prefix: str) -> None:
        rows: list[dict[str, Any]] = []
        for i in range(n):
            seq = "".join(rng.choice(bases, size=80))
            rows.append(
                {
                    "row_id": f"{prefix}_{i}",
                    "sequence": seq,
                    "feat_id": f"{prefix}_f_{i}",
                    "chrom": chrom,
                    "sense": "+",
                    "activity": float(rng.normal()),
                }
            )
        pd.DataFrame(rows).to_parquet(path, index=False)

    tr_p = data_dir / "train.parquet"
    va_p = data_dir / "val.parquet"
    _write_split(tr_p, 24, "chr1", "tr")
    _write_split(va_p, 12, "chr2", "va")

    gcp_doc = sandbox_tmp_dir / "gcp_guide.md"
    gcp_doc.write_text(
        "# GCP Connector\nUse `G2-STANDARD-4` or `A2-HIGHGPU-1G`.\n",
        encoding="utf-8",
    )
    gcp_conn = _FakeGcpConnector(docs_path=gcp_doc)

    policy = CampaignPolicy(
        lab_id="lab-custom-gcp",
        task_name="seq2function",
        primary_metric="fragment_all.pearson_r",
        higher_is_better=True,
        allowed_backends=["local", "gcp"],
        allowed_gpus=["G2-STANDARD-4", "TPU-CUSTOM-1", "A2-HIGHGPU-1G"],
        allow_high_burn=False,
        egress_profile=EgressProfile.OFFLINE,
        max_compute_budget=20.0,
        budget_unit="usd",
        max_val_evals=4,
    )
    paths = LabPaths.for_lab(
        "lab-custom-gcp",
        weave_home=sandbox_tmp_dir / "weave_home",
    )
    paths.ensure_dirs(create_worktree=False)
    paths.policy_path.write_text(policy.canonical_json() + "\n", encoding="utf-8")
    paths.policy_sha256_path.write_text(policy.canonical_sha256() + "\n", encoding="utf-8")

    prepared = SEQ2FUNCTION_TASK.prepare_dataset(
        DatasetBundle(train_path=tr_p, val_path=va_p, task_config={}),
        public_dir=paths.lab_home / "public",
        sealed_dir=paths.sealed_dir,
        seed=42,
    )
    db = LabDB(paths.db_path)
    try:
        db.set_meta("prepared_splits", prepared.model_dump(mode="json"))
        ledger = LedgerStore(paths, db, policy.feedback_mode)
        trivial = SEQ2FUNCTION_TASK.compute_trivial_floor(
            prepared, primary_metric=policy.primary_metric
        )
        ledger.write_anchors({"trivial": trivial})
    finally:
        db.close()

    ws = WorkspaceManager(paths, lab_id=policy.lab_id)
    ws.init_greenfield({"train.py": "print('ok')\n"})

    daemon = LabDaemon(
        paths,
        task=SEQ2FUNCTION_TASK,
        sandbox=BwrapSandbox(),
        connectors={"gcp": gcp_conn},
    )
    daemon.start()
    try:
        # 1. --min-vram-gb resolves against gcp_conn.gpu_catalog() and allow_high_burn=False.
        pool, _, _ = daemon._resolve_requested_gpu_pool(
            {"min_vram_gb": 24.0}, backend="gcp"
        )
        assert pool == ["G2-STANDARD-4"]

        # 2. Both LabDaemon._validate_exec_policy and BlindedGrader enforce custom SKU high_burn!
        daemon._validate_exec_policy(backend="gcp", gpu="G2-STANDARD-4")
        with pytest.raises(GraderError, match="High-burn"):
            daemon._validate_exec_policy(backend="gcp", gpu="A2-HIGHGPU-1G")
        with pytest.raises(GraderError, match="High-burn"):
            daemon._validate_exec_policy(backend="gcp", gpu="TPU-CUSTOM-1")

        grader = daemon.grader
        grader._validate_gpu_candidates(["G2-STANDARD-4"], backend="gcp")
        with pytest.raises(GraderError, match="High-burn"):
            grader._validate_gpu_candidates(["A2-HIGHGPU-1G"], backend="gcp")
        with pytest.raises(GraderError, match="High-burn"):
            grader._validate_gpu_candidates(["TPU-CUSTOM-1"], backend="gcp")

        # 3. Zone 2 ro_docs/compute stages gcp.md (0o444) alongside built-in README.md!
        engine = CampaignEngine(daemon)
        raw_compute_dir = daemon._resolve_compute_docs_dir()
        extra_docs = daemon._collect_extra_compute_docs()
        assert extra_docs == [("gcp.md", gcp_doc)]
        _, staged_compute = engine._stage_ro_docs(
            SEQ2FUNCTION_TASK.brief_path,
            raw_compute_dir,
            extra_compute_docs=extra_docs,
        )
        assert staged_compute is not None
        assert (staged_compute / "README.md").is_file()
        assert (staged_compute / "gcp.md").is_file()
        assert "G2-STANDARD-4" in (staged_compute / "gcp.md").read_text(encoding="utf-8")
        assert (staged_compute / "gcp.md").stat().st_mode & 0o777 == 0o444
        assert staged_compute.stat().st_mode & 0o777 == 0o555

        # 4. Local exec mounts pick up staged ro_docs/compute -> /lab/compute!
        local_mounts = daemon._build_local_exec_mounts()
        compute_mount = next(m for m in local_mounts if m.container_path == "/lab/compute")
        assert compute_mount.host_path == staged_compute
        assert compute_mount.read_only is True
    finally:
        daemon.stop()
