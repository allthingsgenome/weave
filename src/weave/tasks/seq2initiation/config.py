"""Configuration schema for `seq2initiation` (`TargetKind.PROFILE_1D`)."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class Seq2InitiationConfig(BaseModel):
    """Configuration for `seq2initiation` dataset ingestion, split audit, and scoring."""

    model_config = ConfigDict(extra="ignore", allow_inf_nan=False)

    preset: Literal["general", "epic"] = "general"
    require_unit_interval: bool | None = None
    val_mask: Literal["auto", "mask1", "all"] = "auto"
    score_scale: int = Field(default=100_000, ge=1)
    noise_threshold: float = Field(default=0.0, ge=0.0)
    active_min_total: float = Field(default=10.0, ge=0.0)
    profile_window_bp: int = Field(default=1_000, ge=1)
    bootstrap_block_bp: int = Field(default=50_000, ge=1)
    rc_probe_max_full_bp: int = Field(default=10_000_000, ge=0)
    rc_probe_bp: int = Field(default=2_000_000, ge=1)
    rc_probe_flank_bp: int = Field(default=65_536, ge=0)
    haplotig_audit_mode: Literal["error", "warn", "off"] = "error"
    haplotig_tile_bp: int = Field(default=10_000, ge=1)
    haplotig_containment_threshold: float = Field(default=0.5, gt=0.0, le=1.0)
    allow_same_contig_windows: bool = False
    minus_track_sign: Literal["auto", "nonnegative", "negate"] = "auto"
    input_format: Literal[
        "auto", "windowed", "epic_archive", "manifest", "multi_species"
    ] = "auto"

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any] | None) -> Seq2InitiationConfig:
        """Construct configuration from an optional mapping, defaulting cleanly."""
        if not raw:
            return cls()
        return cls.model_validate(dict(raw))

    def requires_unit_interval(self, primary_metric: str | None = None) -> bool:
        """Return whether predictions must lie in `[0.0, 1.0]` for the active mode."""
        if self.require_unit_interval is not None:
            return bool(self.require_unit_interval)
        return self.preset == "epic" or (
            primary_metric is not None and primary_metric.startswith("epic.")
        )


__all__ = ["Seq2InitiationConfig"]
