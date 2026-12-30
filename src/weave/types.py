"""Pure Pydantic v2 schemas, enums, and deterministic JSON helpers for Weave."""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

PORTFOLIO_PALETTE: tuple[str, ...] = (
    "#2AD2CB",
    "#E99F2D",
    "#A78BFA",
    "#FB7185",
    "#84CC16",
    "#38BDF8",
    "#F472B6",
    "#FACC15",
)


def branch_color_hex(color_slot: int) -> str:
    """Return the deterministic dark-mode palette hex color for `color_slot`."""
    return PORTFOLIO_PALETTE[color_slot % len(PORTFOLIO_PALETTE)]


def canonical_json(data: Any) -> str:
    """Serialize JSON-compatible data deterministically without NaN or Infinity."""
    return json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False)


def normalize_gpu_shape(gpu: str | None) -> str | None:
    """Return canonical uppercase GPU/TPU shape (e.g. `t4+hm` -> `T4+HM`), or `None`."""
    if gpu is None:
        return None
    cleaned = gpu.strip().upper()
    return cleaned or None


@dataclass(frozen=True)
class GpuSkuInfo:
    """Static hardware VRAM and default burn-rate metadata for a GPU/TPU/CPU SKU."""

    shape: str
    vram_gb: float
    default_burn_rate_per_hr: float
    high_burn: bool
    kind: Literal["cpu", "gpu", "tpu"] = "gpu"


HIGH_BURN_RATE_THRESHOLD: float = 2.5

COLAB_GPU_CATALOG: dict[str, GpuSkuInfo] = {
    "CPU": GpuSkuInfo(
        shape="CPU", vram_gb=0.0, default_burn_rate_per_hr=0.07, high_burn=False, kind="cpu"
    ),
    "CPU+HM": GpuSkuInfo(
        shape="CPU+HM", vram_gb=0.0, default_burn_rate_per_hr=0.14, high_burn=False, kind="cpu"
    ),
    "T4": GpuSkuInfo(
        shape="T4", vram_gb=15.0, default_burn_rate_per_hr=1.13, high_burn=False, kind="gpu"
    ),
    "T4+HM": GpuSkuInfo(
        shape="T4+HM", vram_gb=15.0, default_burn_rate_per_hr=1.27, high_burn=False, kind="gpu"
    ),
    "L4": GpuSkuInfo(
        shape="L4", vram_gb=24.0, default_burn_rate_per_hr=1.62, high_burn=False, kind="gpu"
    ),
    "V5E1": GpuSkuInfo(
        shape="V5E1", vram_gb=16.0, default_burn_rate_per_hr=3.03, high_burn=True, kind="tpu"
    ),
    "V6E1": GpuSkuInfo(
        shape="V6E1", vram_gb=32.0, default_burn_rate_per_hr=3.90, high_burn=True, kind="tpu"
    ),
    "A100": GpuSkuInfo(
        shape="A100", vram_gb=40.0, default_burn_rate_per_hr=5.35, high_burn=True, kind="gpu"
    ),
    "A100+HM": GpuSkuInfo(
        shape="A100+HM", vram_gb=80.0, default_burn_rate_per_hr=7.15, high_burn=True, kind="gpu"
    ),
    "G4": GpuSkuInfo(
        shape="G4", vram_gb=96.0, default_burn_rate_per_hr=8.80, high_burn=True, kind="gpu"
    ),
    "H100": GpuSkuInfo(
        shape="H100", vram_gb=80.0, default_burn_rate_per_hr=18.05, high_burn=True, kind="gpu"
    ),
}

HIGH_BURN_GPU_SHAPES: frozenset[str] = frozenset(
    shape for shape, info in COLAB_GPU_CATALOG.items() if info.high_burn
)

NON_COLAB_GPU_CATALOG: dict[str, GpuSkuInfo] = {
    "V100": GpuSkuInfo(
        shape="V100", vram_gb=16.0, default_burn_rate_per_hr=0.0, high_burn=False, kind="gpu"
    ),
    "V100-32GB": GpuSkuInfo(
        shape="V100-32GB", vram_gb=32.0, default_burn_rate_per_hr=0.0, high_burn=False, kind="gpu"
    ),
    "A10G": GpuSkuInfo(
        shape="A10G", vram_gb=24.0, default_burn_rate_per_hr=0.0, high_burn=False, kind="gpu"
    ),
    "RTX3090": GpuSkuInfo(
        shape="RTX3090", vram_gb=24.0, default_burn_rate_per_hr=0.0, high_burn=False, kind="gpu"
    ),
    "3090": GpuSkuInfo(
        shape="3090", vram_gb=24.0, default_burn_rate_per_hr=0.0, high_burn=False, kind="gpu"
    ),
    "RTX4090": GpuSkuInfo(
        shape="RTX4090", vram_gb=24.0, default_burn_rate_per_hr=0.0, high_burn=False, kind="gpu"
    ),
    "4090": GpuSkuInfo(
        shape="4090", vram_gb=24.0, default_burn_rate_per_hr=0.0, high_burn=False, kind="gpu"
    ),
    "A40": GpuSkuInfo(
        shape="A40", vram_gb=48.0, default_burn_rate_per_hr=0.0, high_burn=False, kind="gpu"
    ),
    "A6000": GpuSkuInfo(
        shape="A6000", vram_gb=48.0, default_burn_rate_per_hr=0.0, high_burn=False, kind="gpu"
    ),
    "RTXA6000": GpuSkuInfo(
        shape="RTXA6000", vram_gb=48.0, default_burn_rate_per_hr=0.0, high_burn=False, kind="gpu"
    ),
    "L40": GpuSkuInfo(
        shape="L40", vram_gb=48.0, default_burn_rate_per_hr=0.0, high_burn=False, kind="gpu"
    ),
    "L40S": GpuSkuInfo(
        shape="L40S", vram_gb=48.0, default_burn_rate_per_hr=0.0, high_burn=False, kind="gpu"
    ),
    "A100-40GB": GpuSkuInfo(
        shape="A100-40GB", vram_gb=40.0, default_burn_rate_per_hr=0.0, high_burn=False, kind="gpu"
    ),
    "A100-80GB": GpuSkuInfo(
        shape="A100-80GB", vram_gb=80.0, default_burn_rate_per_hr=0.0, high_burn=False, kind="gpu"
    ),
    "H200": GpuSkuInfo(
        shape="H200", vram_gb=141.0, default_burn_rate_per_hr=0.0, high_burn=False, kind="gpu"
    ),
}


def parse_gpu_pool(raw_gpu: str | Sequence[str] | None) -> list[str]:
    """Parse a single GPU, comma-separated pool, or sequence into ordered unique GPU shapes."""
    if raw_gpu is None:
        return []
    result: list[str] = []
    seen: set[str] = set()
    if isinstance(raw_gpu, str):
        if "," not in raw_gpu:
            norm = normalize_gpu_shape(raw_gpu)
            return [norm] if norm is not None else []
        for segment in raw_gpu.split(","):
            norm = normalize_gpu_shape(segment)
            if norm is None:
                raise ValueError(
                    f"Malformed GPU pool {raw_gpu!r}: empty entry in comma-separated list"
                )
            if norm not in seen:
                seen.add(norm)
                result.append(norm)
        return result
    if isinstance(raw_gpu, (bytes, bytearray)):
        raise ValueError("GPU pool sequence cannot be bytes")
    for item in raw_gpu:
        if not isinstance(item, str):
            raise ValueError(f"GPU pool entries must be strings, got {type(item).__name__}")
        norm = normalize_gpu_shape(item)
        if norm is None:
            raise ValueError(f"Malformed GPU pool {raw_gpu!r}: empty entry")
        if norm not in seen:
            seen.add(norm)
            result.append(norm)
    return result


def resolve_gpu_pool_for_min_vram(
    min_vram_gb: float,
    backend: str,
    allowed_gpus: Sequence[str],
    allow_high_burn: bool,
    *,
    rate_overrides: Mapping[str, float] | None = None,
    extra_catalog: Mapping[str, GpuSkuInfo] | None = None,
) -> list[str]:
    """Resolve an ordered cheapest-first GPU pool satisfying `min_vram_gb` and policy."""
    if (
        isinstance(min_vram_gb, bool)
        or not isinstance(min_vram_gb, (int, float))
        or not math.isfinite(float(min_vram_gb))
        or float(min_vram_gb) <= 0.0
    ):
        raise ValueError(f"min_vram_gb must be a finite number > 0, got {min_vram_gb!r}")
    min_vram = float(min_vram_gb)
    backend_norm = backend.strip().lower()
    if backend_norm == "local":
        raise ValueError("--min-vram-gb is not supported on backend 'local'")

    if extra_catalog is not None:
        catalog: dict[str, GpuSkuInfo] = {}
        for k, v in extra_catalog.items():
            nk = normalize_gpu_shape(k) or k
            ns = normalize_gpu_shape(v.shape) or nk
            catalog[nk] = GpuSkuInfo(
                shape=ns,
                vram_gb=v.vram_gb,
                default_burn_rate_per_hr=v.default_burn_rate_per_hr,
                high_burn=v.high_burn,
                kind=v.kind,
            )
    elif backend_norm == "colab":
        catalog = COLAB_GPU_CATALOG
    else:
        colab_unpriced = {
            k: GpuSkuInfo(
                shape=v.shape,
                vram_gb=v.vram_gb,
                default_burn_rate_per_hr=0.0,
                high_burn=False,
                kind=v.kind,
            )
            for k, v in COLAB_GPU_CATALOG.items()
        }
        catalog = {**NON_COLAB_GPU_CATALOG, **colab_unpriced}

    norm_allowed: list[str] = []
    seen_allowed: set[str] = set()
    for g in allowed_gpus:
        ng = normalize_gpu_shape(g)
        if ng is not None and ng not in seen_allowed:
            seen_allowed.add(ng)
            norm_allowed.append(ng)

    if norm_allowed:
        candidates = norm_allowed
    elif backend_norm == "colab":
        candidates = [k for k, v in COLAB_GPU_CATALOG.items() if v.kind != "cpu"]
    elif extra_catalog is not None:
        candidates = [k for k, v in catalog.items() if v.kind != "cpu"]
    else:
        raise ValueError(
            f"--min-vram-gb on backend {backend!r} requires policy.allowed_gpus to specify "
            "candidate GPU shapes"
        )

    norm_overrides: dict[str, float] = {}
    if rate_overrides:
        for k, val in rate_overrides.items():
            if (
                isinstance(val, bool)
                or not isinstance(val, (int, float))
                or not math.isfinite(float(val))
                or float(val) < 0.0
            ):
                raise ValueError(
                    f"rate_overrides[{k!r}] must be a finite number >= 0, got {val!r}"
                )
            norm_key = normalize_gpu_shape(k)
            if norm_key is not None:
                norm_overrides[norm_key] = float(val)

    known_vram_infos: list[GpuSkuInfo] = []
    for cand in candidates:
        info = catalog.get(cand)
        if info is not None and info.kind != "cpu" and info.vram_gb > 0.0:
            known_vram_infos.append(info)

    if not known_vram_infos:
        raise ValueError(
            f"Cannot resolve --min-vram-gb={min_vram_gb} on backend {backend!r}: "
            f"none of policy.allowed_gpus {list(allowed_gpus)!r} have known VRAM metadata "
            "in catalog"
        )

    eligible: list[tuple[float, float, str]] = []
    for info in known_vram_infos:
        if info.vram_gb + 1e-9 < min_vram:
            continue
        norm_shape = normalize_gpu_shape(info.shape) or info.shape
        has_override = norm_shape in norm_overrides
        eff_rate = (
            norm_overrides[norm_shape]
            if has_override
            else float(info.default_burn_rate_per_hr)
        )
        if not allow_high_burn:
            if backend_norm == "colab":
                if (
                    info.high_burn
                    or eff_rate > HIGH_BURN_RATE_THRESHOLD
                    or norm_shape in HIGH_BURN_GPU_SHAPES
                ):
                    continue
            else:
                if eff_rate > HIGH_BURN_RATE_THRESHOLD:
                    continue
                if info.high_burn and not (
                    has_override and eff_rate <= HIGH_BURN_RATE_THRESHOLD
                ):
                    continue
                if norm_shape in HIGH_BURN_GPU_SHAPES and not (
                    has_override and eff_rate <= HIGH_BURN_RATE_THRESHOLD
                ):
                    continue
        eligible.append((eff_rate, float(info.vram_gb), norm_shape))

    if not eligible:
        raise ValueError(
            f"No GPU in allowed_gpus={list(allowed_gpus)!r} on backend {backend!r} satisfies "
            f"min_vram_gb={min_vram_gb} with allow_high_burn={allow_high_burn}"
        )

    eligible.sort(key=lambda item: (item[0], item[1], item[2]))
    return [shape for _, _, shape in eligible]


class IsolationTier(StrEnum):
    """Runtime isolation guarantee recorded on ledger entries and receipts."""

    TIER_A_STRICT = "tier_a_strict"
    TIER_B_EXTERNAL_OAUTH = "tier_b_external_oauth"


class FeedbackMode(StrEnum):
    """Validation score disclosure regime."""

    FULL = "full"
    LADDER = "ladder"
    THRESHOLDOUT = "thresholdout"


class EvalIsolationMode(StrEnum):
    """Isolation policy for validation inputs during agent runs."""

    STRICT_BLIND = "strict-blind"
    PUBLIC_VAL_INPUTS = "public-val-inputs"


class EgressProfile(StrEnum):
    """Host egress proxy domain allowlist profiles."""

    OFFLINE = "offline"
    PACKAGES_ONLY = "packages-only"
    PACKAGES_LITERATURE = "packages+literature"
    PACKAGES_LITERATURE_HF = "packages+literature+hf"
    OPEN = "open"


class DecisionAction(StrEnum):
    """Campaign checkpointing and termination actions."""

    KEEP = "keep"
    PIVOT = "pivot"
    DISCARD = "discard"
    STOP = "stop"


class TargetKind(StrEnum):
    """Task prediction target geometry."""

    SCALAR = "scalar"
    PROFILE_1D = "profile_1d"


class ExplorationMode(StrEnum):
    """Campaign trajectory topology (`single` linear vs. `portfolio` multi-branch)."""

    SINGLE = "single"
    PORTFOLIO = "portfolio"


class PortfolioSchedule(StrEnum):
    """Portfolio scheduling strategy (`sync` round barriers vs. `async` continuous slot filling)."""

    SYNC = "sync"
    ASYNC = "async"


class BranchState(StrEnum):
    """Lifecycle states for a branch inside a multi-branch portfolio campaign."""

    PENDING = "pending"
    ACTIVE = "active"
    ROUND_COMPLETE = "round_complete"
    PRUNED = "pruned"
    COMPLETED = "completed"
    FAILED = "failed"


class LeaseState(StrEnum):
    """Write-ahead lifecycle states for compute worker leases."""

    PROVISIONING = "PROVISIONING"
    ACTIVE = "ACTIVE"
    IDLE = "IDLE"
    TERMINATING = "TERMINATING"
    TERMINATED = "TERMINATED"
    PREEMPTED = "PREEMPTED"
    FAILED = "FAILED"


class ResourceSpec(BaseModel):
    """Compute resource request submitted to connectors and lease manager."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    backend: str = Field(default="local", min_length=1)
    gpu: str | None = None
    cpus: int | None = Field(default=None, ge=1)
    memory_gb: float | None = Field(default=None, gt=0.0)
    allow_high_burn: bool = False

    @field_validator("gpu", mode="before")
    @classmethod
    def _normalize_gpu(cls, value: Any) -> Any:
        if value is None or isinstance(value, str):
            return normalize_gpu_shape(value)
        return value


LIMIT_EXCEEDED_PREFIX = "limit_exceeded:"
_METRIC_LIMIT_PREFIXES = ("limit_exceeded:metric_floor:", "limit_exceeded:metric_ceiling:")
_MODEL_TIER_KEY_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,31}$")
_MODEL_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:/@-]{0,127}$")


class EvalLimits(BaseModel):
    """Opt-in host-enforced deployment and secondary-metric limits checked in Zone 1."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    max_infer_s: float | None = Field(default=None, gt=0.0)
    max_ckpt_mb: float | None = Field(default=None, gt=0.0)
    metric_floors: dict[str, float] = Field(default_factory=dict)
    metric_ceilings: dict[str, float] = Field(default_factory=dict)

    @field_validator("metric_floors", "metric_ceilings", mode="after")
    @classmethod
    def _validate_metric_bounds(cls, mapping: dict[str, float]) -> dict[str, float]:
        cleaned: dict[str, float] = {}
        for raw_key, raw_val in mapping.items():
            key = str(raw_key).strip()
            if not key:
                raise ValueError("Metric limit key must be non-empty")
            fval = float(raw_val)
            if not math.isfinite(fval):
                raise ValueError(f"Metric limit for {key!r} must be finite, got {raw_val!r}")
            cleaned[key] = fval
        return cleaned

    def is_empty(self) -> bool:
        """Return True when no deployment or metric limits are configured."""
        return (
            self.max_infer_s is None
            and self.max_ckpt_mb is None
            and not self.metric_floors
            and not self.metric_ceilings
        )


def has_limit_violation(audit_flags: Sequence[str]) -> bool:
    """Return True if `audit_flags` contains any host-enforced `limit_exceeded:*` flag."""
    return any(isinstance(f, str) and f.startswith(LIMIT_EXCEEDED_PREFIX) for f in audit_flags)


def has_metric_limit_violation(audit_flags: Sequence[str]) -> bool:
    """Return True if `audit_flags` contains any secondary-metric floor/ceiling violation."""
    return any(
        isinstance(f, str) and f.startswith(_METRIC_LIMIT_PREFIXES) for f in audit_flags
    )


def has_resource_limit_violation(audit_flags: Sequence[str]) -> bool:
    """Return True if `audit_flags` contains a non-label resource limit violation."""
    return any(
        isinstance(f, str)
        and f.startswith(LIMIT_EXCEEDED_PREFIX)
        and not f.startswith(_METRIC_LIMIT_PREFIXES)
        for f in audit_flags
    )


def strip_metric_limit_flags(audit_flags: Sequence[str]) -> list[str]:
    """Strip label-derived secondary-metric limit flags while keeping resource-only flags."""
    return [
        f
        for f in audit_flags
        if not (isinstance(f, str) and f.startswith(_METRIC_LIMIT_PREFIXES))
    ]


def _lookup_nested_metric(metrics: Mapping[str, Any], key: str) -> float | None:
    if key in metrics:
        raw = metrics[key]
        if isinstance(raw, (int, float)) and not isinstance(raw, bool):
            fval = float(raw)
            return fval if math.isfinite(fval) else None
    current: Any = metrics
    for part in key.split("."):
        if not isinstance(current, Mapping) or part not in current:
            return None
        current = current[part]
    if isinstance(current, (int, float)) and not isinstance(current, bool):
        fval = float(current)
        return fval if math.isfinite(fval) else None
    return None


def check_eval_limits(
    limits: EvalLimits,
    *,
    infer_s: float,
    ckpt_mb: float,
    secondary_metrics: Mapping[str, Any],
) -> list[str]:
    """Evaluate `EvalLimits` against observed inference latency, size, and secondary metrics."""
    if limits.is_empty():
        return []
    flags: list[str] = []
    if limits.max_infer_s is not None and (
        not math.isfinite(infer_s) or float(infer_s) > float(limits.max_infer_s)
    ):
        flags.append("limit_exceeded:max_infer_s")
    if limits.max_ckpt_mb is not None and (
        not math.isfinite(ckpt_mb) or float(ckpt_mb) > float(limits.max_ckpt_mb)
    ):
        flags.append("limit_exceeded:max_ckpt_mb")
    for name in sorted(limits.metric_floors):
        floor = limits.metric_floors[name]
        val = _lookup_nested_metric(secondary_metrics, name)
        if val is None or val < floor:
            flags.append(f"limit_exceeded:metric_floor:{name}")
    for name in sorted(limits.metric_ceilings):
        ceiling = limits.metric_ceilings[name]
        val = _lookup_nested_metric(secondary_metrics, name)
        if val is None or val > ceiling:
            flags.append(f"limit_exceeded:metric_ceiling:{name}")
    return flags


class CampaignPolicy(BaseModel):
    """Host-anchored immutable policy governing a research campaign."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    schema_version: int = Field(default=1, ge=1)
    lab_id: str = Field(default="default", min_length=1)
    task_name: str = Field(default="seq2function", min_length=1)
    primary_metric: str = Field(default="fragment_all.pearson_r", min_length=1)
    higher_is_better: bool = True
    allowed_backends: list[str] = Field(default_factory=lambda: ["local"])
    allowed_gpus: list[str] = Field(default_factory=list)
    allow_high_burn: bool = False
    max_compute_budget: float = Field(default=0.0, ge=0.0)
    reserve_budget: float = Field(default=0.0, ge=0.0)
    budget_unit: str = Field(default="ccu", min_length=1)
    max_val_evals: int = Field(default=50, ge=1)
    max_episodes: int | None = Field(default=None, ge=1)
    idle_reap_s: int = Field(default=900, ge=1)
    hard_ttl_s: int = Field(default=43200, ge=1)
    checkpoint_sync_interval_s: int = Field(default=600, ge=1)
    checkpoint_mirror_keep_last: int = Field(default=2, ge=1)
    auto_resume_on_preempt: bool = True
    max_preempt_retries: int = Field(default=2, ge=0)
    feedback_mode: FeedbackMode = FeedbackMode.FULL
    ladder_step: float = Field(default=0.005, ge=0.0)
    thresholdout_threshold: float = Field(default=0.02, ge=0.0)
    thresholdout_sigma: float = Field(default=0.01, ge=0.0)
    eval_isolation_mode: EvalIsolationMode = EvalIsolationMode.STRICT_BLIND
    separate_eval_vm: bool = False
    egress_profile: EgressProfile = EgressProfile.PACKAGES_LITERATURE
    extra_egress_domains: list[str] = Field(default_factory=list)
    isolation_tier: IsolationTier = IsolationTier.TIER_A_STRICT
    sandbox_backend: str = Field(default="auto", min_length=1)
    baseline_budget_min: int = Field(default=90, ge=1)
    baseline_max_evals: int = Field(default=6, ge=1)
    rc_consistency_enabled: bool = True
    homology_threshold: float = Field(default=0.5, gt=0.0, le=1.0)
    reference_score: float | None = None
    task_config: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime | None = None
    exploration_mode: ExplorationMode = ExplorationMode.SINGLE
    portfolio_branches: int = Field(default=1, ge=1, le=64)
    max_parallel_branches: int = Field(default=1, ge=1, le=64)
    portfolio_branch_specs: list[str] = Field(default_factory=list)
    portfolio_schedule: PortfolioSchedule = PortfolioSchedule.SYNC
    coordinator_wake_every: int | None = Field(default=None, ge=1, le=64)
    shared_eda_enabled: bool = True
    eval_limits: EvalLimits = Field(default_factory=EvalLimits)
    min_evals_before_prune: int = Field(default=0, ge=0, le=64)
    branch_model_tiers: dict[str, str] = Field(default_factory=dict)

    @field_validator("min_evals_before_prune", mode="before")
    @classmethod
    def _reject_bool_min_evals_before_prune(cls, value: Any) -> Any:
        if isinstance(value, bool):
            raise ValueError("min_evals_before_prune must be an integer, not bool")
        return value

    @field_validator("branch_model_tiers", mode="after")
    @classmethod
    def _validate_branch_model_tiers(cls, mapping: dict[str, str]) -> dict[str, str]:
        cleaned: dict[str, str] = {}
        for raw_key, raw_model in mapping.items():
            if not isinstance(raw_key, str) or not _MODEL_TIER_KEY_RE.fullmatch(raw_key):
                raise ValueError(
                    f"Invalid branch_model_tiers key {raw_key!r}: must match "
                    f"{_MODEL_TIER_KEY_RE.pattern}"
                )
            if not isinstance(raw_model, str):
                raise ValueError(
                    f"Invalid model for tier {raw_key!r}: expected non-empty string"
                )
            model = raw_model.strip()
            if not model or _MODEL_ID_RE.fullmatch(model) is None:
                raise ValueError(
                    f"Invalid model identifier for tier {raw_key!r}: {raw_model!r} "
                    f"(must match {_MODEL_ID_RE.pattern})"
                )
            cleaned[raw_key] = model
        return cleaned

    @field_validator("allowed_gpus", mode="before")
    @classmethod
    def _normalize_allowed_gpus(cls, value: Any) -> Any:
        if isinstance(value, (list, tuple)):
            normalized: list[str] = []
            for item in value:
                if not isinstance(item, str):
                    return value
                norm = normalize_gpu_shape(item)
                if norm is not None:
                    normalized.append(norm)
            return normalized
        return value

    @model_validator(mode="after")
    def _validate_portfolio_settings(self) -> CampaignPolicy:
        if self.exploration_mode == ExplorationMode.PORTFOLIO and self.portfolio_branches < 2:
            raise ValueError(
                "portfolio_branches must be >= 2 when exploration_mode is 'portfolio'"
            )
        if self.max_parallel_branches > self.portfolio_branches:
            raise ValueError(
                f"max_parallel_branches ({self.max_parallel_branches}) cannot exceed "
                f"portfolio_branches ({self.portfolio_branches})"
            )
        return self

    def canonical_json(self) -> str:
        """Return canonical JSON representation of the policy.

        Omits portfolio keys when all five equal single-branch defaults so pre-portfolio
        host-anchored `policy.sha256` files continue verifying byte-for-byte.
        """
        dumped = self.model_dump(mode="json")
        if (
            self.exploration_mode == ExplorationMode.SINGLE
            and self.portfolio_branches == 1
            and self.max_parallel_branches == 1
            and not self.portfolio_branch_specs
            and self.shared_eda_enabled
        ):
            for key in (
                "exploration_mode",
                "portfolio_branches",
                "max_parallel_branches",
                "portfolio_branch_specs",
                "shared_eda_enabled",
            ):
                dumped.pop(key, None)
        if self.portfolio_schedule == PortfolioSchedule.SYNC:
            dumped.pop("portfolio_schedule", None)
        if self.coordinator_wake_every is None:
            dumped.pop("coordinator_wake_every", None)
        if self.eval_limits.is_empty():
            dumped.pop("eval_limits", None)
        if self.min_evals_before_prune == 0:
            dumped.pop("min_evals_before_prune", None)
        if not self.branch_model_tiers:
            dumped.pop("branch_model_tiers", None)
        return canonical_json(dumped)

    def canonical_sha256(self) -> str:
        """Compute deterministic SHA-256 hex digest over canonical policy JSON."""
        return hashlib.sha256(self.canonical_json().encode("utf-8")).hexdigest()


class BranchRecord(BaseModel):
    """Persistent Zone 1 record describing one branch in a portfolio campaign."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    branch_id: str = Field(min_length=1)
    lab_id: str = Field(min_length=1)
    display_name: str = Field(min_length=1)
    architecture_family: str
    hypothesis: str = ""
    color_slot: int = Field(default=0, ge=0)
    state: BranchState = BranchState.PENDING
    parent_branch_id: str | None = None
    parent_commit: str | None = None
    secondary_parent_ids: list[str] = Field(default_factory=list)
    secondary_parent_commits: dict[str, str] = Field(default_factory=dict)
    base_commit: str | None = None
    head_commit: str | None = None
    best_eval_id: int | None = Field(default=None, ge=1)
    created_round: int = Field(default=1, ge=0)
    pruned_round: int | None = Field(default=None, ge=0)
    prune_rationale: str | None = None
    cumulative_cost: float = Field(default=0.0, ge=0.0)
    evals_used: int = Field(default=0, ge=0)
    round_budget_cap: float | None = Field(default=None, ge=0.0)
    round_eval_cap: int | None = Field(default=None, ge=0)
    model_override: str | None = None
    model_tier: str | None = None
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))

    @field_validator("model_override", mode="before")
    @classmethod
    def _clean_optional_model_override(cls, value: Any) -> Any:
        if value is None:
            return None
        if isinstance(value, str):
            cleaned = value.strip()
            if not cleaned:
                return None
            if _MODEL_ID_RE.fullmatch(cleaned) is None:
                raise ValueError(
                    f"Invalid model_override {value!r}: must match {_MODEL_ID_RE.pattern}"
                )
            return cleaned
        return value

    @field_validator("model_tier", mode="before")
    @classmethod
    def _clean_optional_model_tier(cls, value: Any) -> Any:
        if value is None:
            return None
        if isinstance(value, str):
            cleaned = value.strip()
            if not cleaned:
                return None
            if _MODEL_TIER_KEY_RE.fullmatch(cleaned) is None:
                raise ValueError(
                    f"Invalid model_tier {value!r}: must match {_MODEL_TIER_KEY_RE.pattern}"
                )
            return cleaned
        return value


class RoundAllocation(BaseModel):
    """Per-round compute budget, eval cap, and directives assigned to a portfolio branch."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    round_id: int = Field(ge=1)
    branch_id: str = Field(min_length=1)
    budget_cap: float = Field(ge=0.0)
    eval_cap: int = Field(ge=0)
    max_turns: int | None = Field(default=None, ge=1, le=500)
    time_limit_s: float | None = Field(default=None, gt=0.0)
    directives: str = ""
    status: Literal["pending", "running", "completed", "pruned", "failed"] = "pending"
    cost_spent: float = Field(default=0.0, ge=0.0)
    evals_used: int = Field(default=0, ge=0)
    started_at: datetime | None = None
    finished_at: datetime | None = None

    @field_validator("max_turns", mode="before")
    @classmethod
    def _reject_bool_max_turns(cls, value: Any) -> Any:
        if isinstance(value, bool):
            raise ValueError("max_turns must be an integer, not bool")
        return value

    @field_validator("time_limit_s", mode="before")
    @classmethod
    def _reject_bool_time_limit_s(cls, value: Any) -> Any:
        if isinstance(value, bool):
            raise ValueError("time_limit_s must be a positive finite number, not bool")
        return value


class LeaseRecord(BaseModel):
    """Persistent write-ahead record for a warm or active compute worker lease."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    lease_id: str = Field(min_length=1)
    lab_id: str = Field(min_length=1)
    branch_id: str | None = None
    idempotency_key: str = Field(min_length=1)
    backend: str = Field(min_length=1)
    gpu_shape: str | None = None
    state: LeaseState = LeaseState.PROVISIONING
    worker_ref: str | None = None
    hard_ttl_s: int = Field(default=43200, ge=1)
    idle_reap_s: int = Field(default=900, ge=1)
    max_budget: float = Field(default=0.0, ge=0.0)
    estimated_cost: float = Field(default=0.0, ge=0.0)
    burn_rate_per_hr: float = Field(default=0.0, ge=0.0)
    dataset_sha256: str | None = None
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    last_activity_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    terminated_at: datetime | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("gpu_shape", mode="before")
    @classmethod
    def _normalize_gpu_shape(cls, value: Any) -> Any:
        if value is None or isinstance(value, str):
            return normalize_gpu_shape(value)
        return value


class CheckpointMirrorRecord(BaseModel):
    """Verified periodic mid-job checkpoint mirror entry."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    mirror_id: str = Field(min_length=1)
    lab_id: str = Field(min_length=1)
    branch_id: str | None = None
    job_id: str = Field(min_length=1)
    lease_id: str | None = None
    remote_path: str = Field(min_length=1)
    local_path: str = Field(min_length=1)
    snapshot_path: str = Field(min_length=1)
    manifest_sha256: str = Field(min_length=1)
    total_bytes: int = Field(default=0, ge=0)
    file_count: int = Field(default=0, ge=0)
    verified: bool = True
    synced_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class EvalReceipt(BaseModel):
    """Structured multi-axis evaluation receipt (raw Zone 1 or feedback-sanitized)."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    eval_id: int = Field(ge=1)
    lab_id: str = Field(min_length=1)
    branch_id: str | None = None
    round_id: int | None = Field(default=None, ge=0)
    phase: Literal["baseline", "research", "ood_test"] = "research"
    primary_metric: str = Field(min_length=1)
    higher_is_better: bool = True
    primary_score: float | None = None
    feedback_mode: FeedbackMode = FeedbackMode.FULL
    redacted: bool = False
    feedback_message: str | None = None
    oof_score: float | None = None
    oof_val_gap: float | None = None
    oof_val_gap_band: str | None = None
    secondary_metrics: dict[str, Any] = Field(default_factory=dict)
    bootstrap_ci: dict[str, Any] | None = None
    sbs_score: float | None = None
    max_error_corr_to_prior: float | None = None
    most_complementary_eval_id: int | None = Field(default=None, ge=1)
    most_complementary_error_corr: float | None = None
    infer_s: float = Field(default=0.0, ge=0.0)
    ckpt_mb: float = Field(default=0.0, ge=0.0)
    compute_cost: float = Field(default=0.0, ge=0.0)
    lease_id: str | None = None
    backend: str = Field(default="local", min_length=1)
    gpu_shape: str | None = None
    isolation_tier: IsolationTier = IsolationTier.TIER_A_STRICT
    eval_isolation_mode: EvalIsolationMode = EvalIsolationMode.STRICT_BLIND
    git_commit: str | None = None
    code_tree_sha256: str | None = None
    checkpoint_sha256: str | None = None
    audit_flags: list[str] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class DecisionRecord(BaseModel):
    """Agent or campaign decision attached to git state and evaluation lineage."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    decision_id: int | None = Field(default=None, ge=1)
    lab_id: str = Field(min_length=1)
    branch_id: str | None = None
    round_id: int | None = Field(default=None, ge=0)
    action: DecisionAction
    rationale: str = ""
    eval_id: int | None = Field(default=None, ge=1)
    promoted: bool = False
    best_eval_id: int | None = Field(default=None, ge=1)
    git_commit: str | None = None
    rollback_commit: str | None = None
    isolation_tier: IsolationTier = IsolationTier.TIER_A_STRICT
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class SteeringNoteRecord(BaseModel):
    """Audited human operator steering note persisted in Zone 1 SQLite & ledger."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    note_id: int | None = Field(default=None, ge=1)
    lab_id: str = Field(min_length=1)
    ledger_seq: int | None = Field(default=None, ge=1)
    author: str = Field(default="operator", min_length=1)
    target_branch: str | None = None
    message: str = Field(min_length=1)
    injected_round: int | None = Field(default=None, ge=0)
    injected_at: datetime | None = None
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class LedgerEntry(BaseModel):
    """Hash-chained immutable ledger entry stored in Zone 1 and mirrored to Zone 2."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    seq: int = Field(ge=1)
    kind: Literal["eval", "decision", "crash", "anchor", "event"]
    lab_id: str = Field(min_length=1)
    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))
    isolation_tier: IsolationTier = IsolationTier.TIER_A_STRICT
    hash_version: int = Field(default=1, ge=1, le=2)
    payload: dict[str, Any]
    prev_hash: str = Field(min_length=1)
    entry_hash: str = Field(min_length=1)


class TurnEvent(BaseModel):
    """Structured IPC/telemetry event emitted by agent adapters and lab daemon."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    event_type: str = Field(min_length=1)
    lab_id: str = ""
    branch_id: str | None = None
    round_id: int | None = Field(default=None, ge=0)
    episode_id: int | None = Field(default=None, ge=1)
    turn_index: int | None = Field(default=None, ge=0)
    isolation_tier: IsolationTier = IsolationTier.TIER_A_STRICT
    message: str = ""
    data: dict[str, Any] = Field(default_factory=dict)
    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))


class CapacityWaitStatus(BaseModel):
    """Persistent status snapshot for an active capacity-wait polling loop."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    state: Literal["WAITING_FOR_CAPACITY"] = "WAITING_FOR_CAPACITY"
    request_id: str = Field(min_length=1)
    operation: Literal["exec", "eval"]
    backend: str = Field(min_length=1)
    pool: list[str]
    min_vram_gb: float | None = None
    acquire_timeout_s: float | None = None
    started_at: datetime
    updated_at: datetime
    round: int = Field(default=1, ge=1)
    elapsed_wait_s: float = Field(default=0.0, ge=0.0)
    next_retry_s: float | None = Field(default=None, ge=0.0)
    ccu_cost: float = Field(default=0.0, ge=0.0)
    burn_rate_per_hr: float = Field(default=0.0, ge=0.0)
    last_error: str | None = None
    active_waits: list[dict[str, Any]] = Field(default_factory=list)


def index_decisions_by_eval[DecisionT: (DecisionRecord, Mapping[str, Any])](
    decisions: Sequence[DecisionT],
) -> dict[int, DecisionT]:
    """Map each `eval_id` to its canonical decision without letting `stop` overwrite `keep`."""
    by_eval: dict[int, DecisionT] = {}
    for dec in decisions:
        if isinstance(dec, Mapping):
            raw_eid = dec.get("eval_id")
            curr_promoted = bool(dec.get("promoted"))
            curr_action = str(dec.get("action") or "").strip().lower()
        else:
            raw_eid = dec.eval_id
            curr_promoted = bool(dec.promoted)
            curr_action = str(dec.action.value).strip().lower()
        if not isinstance(raw_eid, int) or isinstance(raw_eid, bool):
            continue
        prev = by_eval.get(raw_eid)
        if prev is None:
            by_eval[raw_eid] = dec
            continue
        if isinstance(prev, Mapping):
            prev_promoted = bool(prev.get("promoted"))
            prev_action = str(prev.get("action") or "").strip().lower()
        else:
            prev_promoted = bool(prev.promoted)
            prev_action = str(prev.action.value).strip().lower()
        if curr_promoted and not prev_promoted:
            by_eval[raw_eid] = dec
        elif (prev_promoted and not curr_promoted) or (
            prev_action != "stop" and curr_action == "stop"
        ):
            continue
        else:
            by_eval[raw_eid] = dec
    return by_eval


LEASE_TTL_WARN_THRESHOLD_S: int = 3600
LEASE_PRE_EXPIRY_SYNC_S: int = 600
DETACHED_MIN_REMAINING_TTL_S: int = 1800


def compute_lease_ttl_fields(
    lease: LeaseRecord,
    *,
    now_utc: datetime | None = None,
    warn_threshold_s: int = LEASE_TTL_WARN_THRESHOLD_S,
) -> dict[str, Any]:
    """Compute `lease_age_s`, `remaining_ttl_s`, and optional low-TTL warning for a lease."""
    if lease.state == LeaseState.PROVISIONING:
        return {
            "lease_age_s": 0.0,
            "remaining_ttl_s": round(float(lease.hard_ttl_s), 1),
            "ttl_warning": None,
        }
    now = now_utc if now_utc is not None else datetime.now(UTC)
    created = (
        lease.created_at.replace(tzinfo=UTC)
        if lease.created_at.tzinfo is None
        else lease.created_at.astimezone(UTC)
    )
    age_s = max(0.0, (now - created).total_seconds())
    remaining_s = max(0.0, float(lease.hard_ttl_s) - age_s)
    warning: str | None = None
    if lease.backend != "local" and remaining_s <= float(warn_threshold_s):
        rem_min = round(remaining_s / 60.0)
        ttl_hr = lease.hard_ttl_s / 3600.0
        warning = (
            f"Lease {lease.lease_id} ({lease.backend}"
            + (f"/{lease.gpu_shape}" if lease.gpu_shape else "")
            + f") has only ~{rem_min}m remaining before its {ttl_hr:g}h hard TTL; "
            "pass --fresh-lease before starting a long job."
        )
    return {
        "lease_age_s": round(age_s, 1),
        "remaining_ttl_s": round(remaining_s, 1),
        "ttl_warning": warning,
    }


def compute_live_lease_accrual(
    leases: Sequence[LeaseRecord],
    *,
    now_utc: datetime | None = None,
) -> float:
    """Compute incremental unbilled cost accrued on live (non-provisioning) leases."""
    now = now_utc if now_utc is not None else datetime.now(UTC)
    accrued = 0.0
    for lease in leases:
        if lease.state == LeaseState.PROVISIONING:
            continue
        if lease.burn_rate_per_hr <= 0.0 or lease.created_at is None:
            continue
        created = (
            lease.created_at.replace(tzinfo=UTC)
            if lease.created_at.tzinfo is None
            else lease.created_at.astimezone(UTC)
        )
        elapsed_s = max(0.0, (now - created).total_seconds())
        if lease.hard_ttl_s > 0:
            elapsed_s = min(elapsed_s, float(lease.hard_ttl_s))
        wall_cost = (elapsed_s / 3600.0) * float(lease.burn_rate_per_hr)
        accrued += max(0.0, wall_cost - float(lease.estimated_cost))
    return accrued


__all__ = [
    "COLAB_GPU_CATALOG",
    "DETACHED_MIN_REMAINING_TTL_S",
    "HIGH_BURN_GPU_SHAPES",
    "HIGH_BURN_RATE_THRESHOLD",
    "LEASE_PRE_EXPIRY_SYNC_S",
    "LEASE_TTL_WARN_THRESHOLD_S",
    "LIMIT_EXCEEDED_PREFIX",
    "NON_COLAB_GPU_CATALOG",
    "PORTFOLIO_PALETTE",
    "BranchRecord",
    "BranchState",
    "CampaignPolicy",
    "CapacityWaitStatus",
    "CheckpointMirrorRecord",
    "DecisionAction",
    "DecisionRecord",
    "EgressProfile",
    "EvalIsolationMode",
    "EvalLimits",
    "EvalReceipt",
    "ExplorationMode",
    "FeedbackMode",
    "GpuSkuInfo",
    "IsolationTier",
    "LeaseRecord",
    "LeaseState",
    "LedgerEntry",
    "PortfolioSchedule",
    "ResourceSpec",
    "RoundAllocation",
    "SteeringNoteRecord",
    "TargetKind",
    "TurnEvent",
    "branch_color_hex",
    "canonical_json",
    "check_eval_limits",
    "compute_lease_ttl_fields",
    "compute_live_lease_accrual",
    "has_limit_violation",
    "has_metric_limit_violation",
    "has_resource_limit_violation",
    "index_decisions_by_eval",
    "normalize_gpu_shape",
    "parse_gpu_pool",
    "resolve_gpu_pool_for_min_vram",
    "strip_metric_limit_flags",
]
