"""Dual SHA-256 hash-chained ledger and read-only Zone 2 mirror management."""

from __future__ import annotations

import contextlib
import hashlib
import json
import math
import os
import stat
import threading
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import ValidationError

from weave.lab.db import LabDB
from weave.paths import LabPaths, SymlinkViolationError, atomic_write_text
from weave.types import (
    CampaignPolicy,
    DecisionRecord,
    EvalReceipt,
    FeedbackMode,
    IsolationTier,
    LedgerEntry,
    SteeringNoteRecord,
    canonical_json,
    has_limit_violation,
    index_decisions_by_eval,
    strip_metric_limit_flags,
)

GENESIS_HASH = "GENESIS"


def _normalize_utc(dt: datetime) -> datetime:
    """Normalize naive or offset-aware datetimes to timezone-aware UTC."""
    return dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt.astimezone(UTC)


def _select_best_revealed_eval(
    receipts: Sequence[EvalReceipt],
    *,
    primary_metric: str | None = None,
    higher_is_better: bool = True,
) -> EvalReceipt | None:
    """Return the best non-redacted, non-violating receipt from `receipts`, or None."""
    best: EvalReceipt | None = None
    best_score: float | None = None
    for rec in receipts:
        if rec.redacted or rec.primary_score is None:
            continue
        if primary_metric is not None and rec.primary_metric != primary_metric:
            continue
        if has_limit_violation(rec.audit_flags):
            continue
        score = float(rec.primary_score)
        if not math.isfinite(score):
            continue
        eff_hib = rec.higher_is_better if primary_metric is None else higher_is_better
        if (
            best is None
            or best_score is None
            or (eff_hib and score > best_score)
            or (not eff_hib and score < best_score)
        ):
            best = rec
            best_score = score
    return best


def _verify_sanitized_ledger_parity(
    raw_entries: Sequence[LedgerEntry],
    san_entries: Sequence[LedgerEntry],
) -> str | None:
    """Verify 1:1 structural parity between Zone 1 `ledger.jsonl` and `sanitized_ledger.jsonl`."""
    if len(san_entries) != len(raw_entries):
        return (
            f"sanitized_ledger.jsonl entry count ({len(san_entries)}) != "
            f"ledger.jsonl entry count ({len(raw_entries)})"
        )
    for raw_e, san_e in zip(raw_entries, san_entries, strict=True):
        if san_e.seq != raw_e.seq:
            return f"sanitized_ledger.jsonl seq mismatch: {san_e.seq} != {raw_e.seq}"
        if san_e.kind != raw_e.kind:
            return (
                f"sanitized_ledger.jsonl kind mismatch at seq {raw_e.seq}: "
                f"{san_e.kind!r} != {raw_e.kind!r}"
            )
        if san_e.lab_id != raw_e.lab_id:
            return (
                f"sanitized_ledger.jsonl lab_id mismatch at seq {raw_e.seq}: "
                f"{san_e.lab_id!r} != {raw_e.lab_id!r}"
            )
        if san_e.isolation_tier != raw_e.isolation_tier:
            return (
                f"sanitized_ledger.jsonl isolation_tier mismatch at seq {raw_e.seq}: "
                f"{san_e.isolation_tier.value!r} != {raw_e.isolation_tier.value!r}"
            )
        if raw_e.kind == "eval" and san_e.payload.get("eval_id") != raw_e.payload.get("eval_id"):
            return (
                f"sanitized_ledger.jsonl eval_id mismatch at seq {raw_e.seq}: "
                f"{san_e.payload.get('eval_id')!r} != {raw_e.payload.get('eval_id')!r}"
            )
        if raw_e.kind == "decision" and (
            san_e.payload.get("decision_id") != raw_e.payload.get("decision_id")
            or san_e.payload.get("action") != raw_e.payload.get("action")
        ):
            return f"sanitized_ledger.jsonl decision mismatch at seq {raw_e.seq}"
        if (
            raw_e.kind == "event"
            and raw_e.payload.get("event") == "steering_note"
            and (
                san_e.payload.get("event") != "steering_note"
                or san_e.payload.get("note_id") != raw_e.payload.get("note_id")
            )
        ):
            return f"sanitized_ledger.jsonl steering_note mismatch at seq {raw_e.seq}"
    return None

_RESULTS_TSV_HEADER = (
    "eval_id\tphase\tprimary_metric\thigher_is_better\tprimary_score\tsbs_score\t"
    "oof_score\toof_val_gap\toof_val_gap_band\tinfer_s\tckpt_mb\tcompute_cost\t"
    "backend\tgpu_shape\tisolation_tier\taction\tpromoted\tgit_commit\t"
    "redacted\tfeedback_message\taudit_flags\tcreated_at\n"
)


def compute_entry_hash(
    prev_hash: str,
    payload: dict[str, Any],
    *,
    seq: int | None = None,
    kind: str | None = None,
    lab_id: str | None = None,
    timestamp: datetime | str | None = None,
    isolation_tier: IsolationTier | str | None = None,
    hash_version: int = 1,
) -> str:
    """Compute SHA-256 hash chain digest for v1 (payload-only) or v2 (envelope-authenticated)."""
    if hash_version == 1:
        canonical_payload = canonical_json(payload)
        return hashlib.sha256((prev_hash + canonical_payload).encode("utf-8")).hexdigest()
    if hash_version == 2:
        if (
            seq is None
            or kind is None
            or lab_id is None
            or timestamp is None
            or isolation_tier is None
        ):
            raise ValueError(
                "hash_version=2 requires seq, kind, lab_id, timestamp, and isolation_tier"
            )
        if isinstance(timestamp, datetime):
            ts_norm = (
                timestamp.replace(tzinfo=UTC)
                if timestamp.tzinfo is None
                else timestamp.astimezone(UTC)
            )
            ts_iso = ts_norm.isoformat()
        else:
            raw_ts = str(timestamp)
            try:
                parsed_ts = datetime.fromisoformat(raw_ts)
                ts_norm = (
                    parsed_ts.replace(tzinfo=UTC)
                    if parsed_ts.tzinfo is None
                    else parsed_ts.astimezone(UTC)
                )
                ts_iso = ts_norm.isoformat()
            except ValueError:
                ts_iso = raw_ts
        tier_val = (
            isolation_tier.value
            if isinstance(isolation_tier, IsolationTier)
            else str(isolation_tier)
        )
        envelope = {
            "v": 2,
            "seq": int(seq),
            "kind": str(kind),
            "lab_id": str(lab_id),
            "timestamp": ts_iso,
            "isolation_tier": tier_val,
            "payload": payload,
        }
        canonical_envelope = canonical_json(envelope)
        return hashlib.sha256((prev_hash + canonical_envelope).encode("utf-8")).hexdigest()
    raise ValueError(f"Unsupported ledger hash_version: {hash_version!r}")


def redact_eval_receipt(receipt: EvalReceipt, feedback_mode: FeedbackMode) -> EvalReceipt:
    """Construct a fail-closed sanitized receipt hiding withheld validation scores."""
    message = receipt.feedback_message
    if not message:
        message = (
            "no_significant_improvement" if feedback_mode == FeedbackMode.LADDER else "redacted"
        )
    return receipt.model_copy(
        update={
            "primary_score": None,
            "feedback_mode": feedback_mode,
            "redacted": True,
            "feedback_message": message,
            "oof_val_gap": None,
            "oof_val_gap_band": None,
            "secondary_metrics": {},
            "bootstrap_ci": None,
            "sbs_score": None,
            "max_error_corr_to_prior": None,
            "most_complementary_eval_id": None,
            "most_complementary_error_corr": None,
            "audit_flags": strip_metric_limit_flags(receipt.audit_flags),
        }
    )


def _render_steering_notes_md(notes: Sequence[SteeringNoteRecord]) -> str:
    """Render deterministic read-only markdown for operator steering notes."""
    lines = ["# Operator Steering Notes", ""]
    for note in notes:
        nid = note.note_id if note.note_id is not None else "?"
        created = note.created_at
        created = created.replace(tzinfo=UTC) if created.tzinfo is None else created.astimezone(UTC)
        meta_parts = [created.isoformat(), f"author={note.author}"]
        if note.target_branch:
            meta_parts.append(f"branch={note.target_branch}")
        if note.injected_round is not None:
            meta_parts.append(f"injected_round={note.injected_round}")
        lines.append(f"- **Note #{nid}** ({', '.join(meta_parts)}):")
        for msg_line in note.message.splitlines() or [note.message]:
            lines.append(f"  {msg_line}")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def _tsv_cell(value: Any) -> str:
    if value is None:
        return ""
    text = str(value)
    return text.replace("\t", " ").replace("\r", " ").replace("\n", " ")


def _format_score(value: float | None, *, redacted: bool) -> str:
    if value is None:
        return "REDACTED" if redacted else ""
    return f"{value:.6g}"


def _build_results_tsv(
    receipts: list[EvalReceipt],
    decisions: list[DecisionRecord],
    *,
    sanitized: bool,
) -> str:
    decision_by_eval: dict[int, DecisionRecord] = index_decisions_by_eval(decisions)

    lines = [_RESULTS_TSV_HEADER]
    for r in receipts:
        linked_dec = decision_by_eval.get(r.eval_id)
        is_redacted = sanitized and r.redacted
        lines.append(
            "\t".join(
                [
                    _tsv_cell(r.eval_id),
                    _tsv_cell(r.phase),
                    _tsv_cell(r.primary_metric),
                    _tsv_cell(str(r.higher_is_better).lower()),
                    _format_score(r.primary_score, redacted=is_redacted),
                    _format_score(r.sbs_score, redacted=is_redacted),
                    _format_score(r.oof_score, redacted=False),
                    _format_score(r.oof_val_gap, redacted=is_redacted),
                    _tsv_cell("REDACTED" if is_redacted else r.oof_val_gap_band),
                    f"{r.infer_s:.6g}",
                    f"{r.ckpt_mb:.6g}",
                    f"{r.compute_cost:.6g}",
                    _tsv_cell(r.backend),
                    _tsv_cell(r.gpu_shape),
                    _tsv_cell(r.isolation_tier.value),
                    _tsv_cell(linked_dec.action.value if linked_dec is not None else ""),
                    _tsv_cell(str(linked_dec.promoted).lower() if linked_dec is not None else ""),
                    _tsv_cell(r.git_commit),
                    _tsv_cell(str(r.redacted).lower()),
                    _tsv_cell(r.feedback_message),
                    _tsv_cell(",".join(r.audit_flags)),
                    _tsv_cell(r.created_at.isoformat()),
                ]
            )
            + "\n"
        )
    return "".join(lines)


class LedgerStore:
    """Host Zone 1 dual hash-chained ledger and `:ro` Zone 2 mirror manager."""

    def __init__(self, paths: LabPaths, db: LabDB, feedback_mode: FeedbackMode) -> None:
        self.paths = paths
        self.db = db
        self.feedback_mode = feedback_mode
        self._lock = threading.RLock()
        self.paths.ensure_dirs()

    def _use_sanitized_mirror(self) -> bool:
        return self.feedback_mode in (FeedbackMode.LADDER, FeedbackMode.THRESHOLDOUT)

    @property
    def zone1_results_path(self) -> Path:
        """Unredacted Zone 1 TSV summary path."""
        return self.paths.lab_home / "results.tsv"

    def _policy_lab_id(self) -> str | None:
        pol_path = self.paths.policy_path
        if os.path.islink(pol_path) or not pol_path.is_file():
            return None
        try:
            raw = json.loads(pol_path.read_text(encoding="utf-8"))
        except Exception:
            return None
        if isinstance(raw, dict) and isinstance(raw.get("lab_id"), str) and raw["lab_id"].strip():
            return raw["lab_id"].strip()
        return None

    def _db_has_ledgered_records(self) -> bool:
        return (
            self.db.count_evals() > 0
            or bool(self.db.list_decisions())
            or self.db.count_steering_notes() > 0
        )

    def _verify_writable_chains(self) -> None:
        """Fail closed before mutating SQLite or ledgers if any active chain is corrupted."""
        ok, count, err = self.verify_chain(None)
        if not ok:
            raise ValueError(
                f"Refusing to mutate corrupted ledger {self.paths.ledger_path} "
                f"(verified={count}): {err}"
            )
        db_has_records = self._db_has_ledgered_records()
        if self._use_sanitized_mirror() and (
            self.paths.sanitized_ledger_path.exists()
            or os.path.islink(self.paths.sanitized_ledger_path)
            or db_has_records
            or count > 0
        ):
            ok_san, count_san, err_san = self.verify_chain(self.paths.sanitized_ledger_path)
            if not ok_san:
                raise ValueError(
                    f"Refusing to mutate corrupted ledger {self.paths.sanitized_ledger_path} "
                    f"(verified={count_san}): {err_san}"
                )
            parity_err = _verify_sanitized_ledger_parity(
                self.read_entries(self.paths.ledger_path),
                self.read_entries(self.paths.sanitized_ledger_path),
            )
            if parity_err is not None:
                raise ValueError(
                    f"Refusing to mutate desynchronized ledger {self.paths.sanitized_ledger_path}: "
                    f"{parity_err}"
                )

    def assert_mirror_paths_safe(self) -> None:
        """Fail closed if any Zone 2 `:ro` mirror directory or file is a symlink."""
        with self._lock:
            if self._use_sanitized_mirror():
                target_dir = self.paths.sanitized_records_dir
                ledger_mirror = self.paths.sanitized_ledger_path
                results_name = "sanitized_results.tsv"
            else:
                target_dir = self.paths.records_dir
                ledger_mirror = target_dir / "ledger.jsonl"
                results_name = "results.tsv"

            for cand in (
                target_dir,
                target_dir / "receipts",
                target_dir / "steering_notes.md",
                ledger_mirror,
                target_dir / results_name,
                target_dir / "anchors.json",
            ):
                if os.path.islink(cand):
                    raise SymlinkViolationError(f"Symlink disallowed in mirror path: {cand}")

    def append_eval(
        self,
        receipt: EvalReceipt,
        *,
        sanitized_receipt: EvalReceipt | None = None,
    ) -> LedgerEntry:
        """Persist an evaluation to SQLite WAL, hash-chained ledgers, and `:ro` mirror."""
        with self._lock:
            self.assert_mirror_paths_safe()
            self._verify_writable_chains()
            norm_receipt = receipt.model_copy(
                update={"created_at": _normalize_utc(receipt.created_at)}
            )
            effective_sanitized = self._resolve_sanitized_receipt(
                norm_receipt,
                sanitized_receipt,
            )
            effective_sanitized = effective_sanitized.model_copy(
                update={"created_at": _normalize_utc(effective_sanitized.created_at)}
            )
            raw_payload = norm_receipt.model_dump(mode="json")
            # Validate canonical JSON serialization before mutating DB or ledger files.
            canonical_json(raw_payload)
            sanitized_payload = effective_sanitized.model_dump(mode="json")
            canonical_json(sanitized_payload)

            self.db.insert_eval(norm_receipt, sanitized_receipt=effective_sanitized)

            raw_entry = self._append_line(
                self.paths.ledger_path,
                kind="eval",
                lab_id=norm_receipt.lab_id,
                timestamp=norm_receipt.created_at,
                isolation_tier=norm_receipt.isolation_tier,
                payload=raw_payload,
                mode=0o600,
            )
            if self._use_sanitized_mirror():
                self._append_line(
                    self.paths.sanitized_ledger_path,
                    kind="eval",
                    lab_id=effective_sanitized.lab_id,
                    timestamp=effective_sanitized.created_at,
                    isolation_tier=effective_sanitized.isolation_tier,
                    payload=sanitized_payload,
                    mode=0o444,
                )

            self._write_zone1_results()
            self.refresh_ro_mirror()
            return raw_entry

    def append_decision(self, decision: DecisionRecord) -> LedgerEntry:
        """Persist a campaign decision to SQLite WAL, hash-chained ledgers, and `:ro` mirror."""
        with self._lock:
            self.assert_mirror_paths_safe()
            self._verify_writable_chains()
            norm_decision = decision.model_copy(
                update={"created_at": _normalize_utc(decision.created_at)}
            )
            canonical_json(norm_decision.model_dump(mode="json"))
            stored = self.db.insert_decision(norm_decision)
            stored = stored.model_copy(update={"created_at": _normalize_utc(stored.created_at)})
            payload = stored.model_dump(mode="json")
            canonical_json(payload)

            raw_entry = self._append_line(
                self.paths.ledger_path,
                kind="decision",
                lab_id=stored.lab_id,
                timestamp=stored.created_at,
                isolation_tier=stored.isolation_tier,
                payload=payload,
                mode=0o600,
            )
            if self._use_sanitized_mirror():
                self._append_line(
                    self.paths.sanitized_ledger_path,
                    kind="decision",
                    lab_id=stored.lab_id,
                    timestamp=stored.created_at,
                    isolation_tier=stored.isolation_tier,
                    payload=payload,
                    mode=0o444,
                )

            self._write_zone1_results()
            self.refresh_ro_mirror()
            return raw_entry

    def append_steering_note(
        self,
        *,
        lab_id: str,
        message: str,
        author: str = "operator",
        target_branch: str | None = None,
        isolation_tier: IsolationTier = IsolationTier.TIER_A_STRICT,
        created_at: datetime | None = None,
    ) -> tuple[SteeringNoteRecord, LedgerEntry]:
        """Atomically persist a steering note in SQLite WAL, hash-chained ledgers, and mirror."""
        with self._lock:
            self.assert_mirror_paths_safe()
            self._verify_writable_chains()
            note_ts = _normalize_utc(created_at if created_at is not None else datetime.now(UTC))
            inserted = self.db.insert_steering_note(
                lab_id=lab_id,
                author=author,
                target_branch=target_branch,
                message=message,
                created_at=note_ts,
            )
            assert inserted.note_id is not None
            note_payload: dict[str, Any] = {
                "event": "steering_note",
                "note_id": inserted.note_id,
                "author": inserted.author,
                "target_branch": inserted.target_branch,
                "message": inserted.message,
                "lab_id": lab_id,
                "isolation_tier": isolation_tier.value,
                "created_at": note_ts.isoformat(),
            }
            canonical_json(note_payload)
            raw_entry = self._append_line(
                self.paths.ledger_path,
                kind="event",
                lab_id=lab_id,
                isolation_tier=isolation_tier,
                payload=note_payload,
                mode=0o600,
                timestamp=note_ts,
            )
            if self._use_sanitized_mirror():
                self._append_line(
                    self.paths.sanitized_ledger_path,
                    kind="event",
                    lab_id=lab_id,
                    isolation_tier=isolation_tier,
                    payload=note_payload,
                    mode=0o444,
                    timestamp=raw_entry.timestamp,
                )
            self.db.update_steering_note_seq(inserted.note_id, raw_entry.seq)
            stored_note = inserted.model_copy(
                update={"ledger_seq": raw_entry.seq, "created_at": note_ts}
            )
            self.refresh_ro_mirror()
            return stored_note, raw_entry

    def verify_sanitized_parity(self) -> str | None:
        """Verify structural parity between Zone 1 `ledger.jsonl` and `sanitized_ledger.jsonl`."""
        with self._lock:
            return _verify_sanitized_ledger_parity(
                self.read_entries(self.paths.ledger_path),
                self.read_entries(self.paths.sanitized_ledger_path),
            )

    def sanitize_anchors_for_mirror(self, anchors: Mapping[str, Any]) -> dict[str, Any]:
        """Derive Zone 2 anchors strictly from sanitized receipts under LADDER/THRESHOLDOUT."""
        if not self._use_sanitized_mirror():
            return dict(anchors)

        out: dict[str, Any] = {}
        sanitized_baseline: list[EvalReceipt] | None = None

        def _get_san_baseline() -> list[EvalReceipt]:
            nonlocal sanitized_baseline
            if sanitized_baseline is None:
                sanitized_baseline = self.db.list_sanitized_evals(phase="baseline")
            return sanitized_baseline

        for key, entry in anchors.items():
            if key == "auto_baseline":
                if self.feedback_mode == FeedbackMode.THRESHOLDOUT:
                    redacted_entry: dict[str, Any] = {
                        "eval_id": None,
                        "primary_score": None,
                        "redacted": True,
                        "feedback_mode": self.feedback_mode.value,
                    }
                    if isinstance(entry, Mapping):
                        if entry.get("primary_metric") is not None:
                            redacted_entry["primary_metric"] = entry["primary_metric"]
                        if entry.get("higher_is_better") is not None:
                            redacted_entry["higher_is_better"] = entry["higher_is_better"]
                    out[key] = redacted_entry
                    continue

                # LADDER: derive strictly from non-redacted sanitized baseline receipts.
                raw_metric = (
                    str(entry["primary_metric"])
                    if isinstance(entry, Mapping) and entry.get("primary_metric") is not None
                    else None
                )
                raw_hib = (
                    bool(entry["higher_is_better"])
                    if isinstance(entry, Mapping) and entry.get("higher_is_better") is not None
                    else True
                )
                best_san = _select_best_revealed_eval(
                    _get_san_baseline(),
                    primary_metric=raw_metric,
                    higher_is_better=raw_hib,
                )
                if best_san is not None:
                    out[key] = {
                        "eval_id": best_san.eval_id,
                        "primary_metric": best_san.primary_metric,
                        "higher_is_better": best_san.higher_is_better,
                        "primary_score": best_san.primary_score,
                        "git_commit": best_san.git_commit,
                        "code_tree_sha256": best_san.code_tree_sha256,
                        "checkpoint_sha256": best_san.checkpoint_sha256,
                        "infer_s": best_san.infer_s,
                        "ckpt_mb": best_san.ckpt_mb,
                        "redacted": False,
                        "feedback_mode": self.feedback_mode.value,
                    }
                else:
                    redacted_ladder: dict[str, Any] = {
                        "eval_id": None,
                        "primary_score": None,
                        "redacted": True,
                        "feedback_mode": self.feedback_mode.value,
                    }
                    if raw_metric is not None:
                        redacted_ladder["primary_metric"] = raw_metric
                    if isinstance(entry, Mapping) and entry.get("higher_is_better") is not None:
                        redacted_ladder["higher_is_better"] = raw_hib
                    out[key] = redacted_ladder
                continue

            if isinstance(entry, Mapping) and entry.get("eval_id") is not None:
                raw_eid = entry.get("eval_id")
                san_rec = (
                    self.db.get_sanitized_eval(int(raw_eid))
                    if isinstance(raw_eid, int) and not isinstance(raw_eid, bool)
                    else None
                )
                if (
                    self.feedback_mode == FeedbackMode.THRESHOLDOUT
                    or san_rec is None
                    or san_rec.redacted
                ):
                    red_other = dict(entry)
                    red_other["eval_id"] = None
                    red_other["primary_score"] = None
                    red_other["redacted"] = True
                    red_other["feedback_mode"] = self.feedback_mode.value
                    out[key] = red_other
                    continue
            out[key] = entry
        return out

    def get_sanitized_anchors(self) -> dict[str, Any]:
        """Return anchors safe for Zone 2 consumption (sanitized under LADDER/THRESHOLDOUT)."""
        return self.sanitize_anchors_for_mirror(self.db.get_anchors())

    def _sanitize_event_payload_for_mirror(
        self,
        kind: Literal["crash", "anchor", "event"],
        payload: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Defense-in-depth redaction for Zone 2 `sanitized_ledger.jsonl` non-eval events."""
        san = dict(payload)
        if not self._use_sanitized_mirror():
            return san
        if kind == "anchor":
            anchor_name = san.get("anchor")
            if anchor_name == "auto_baseline":
                derived = self.sanitize_anchors_for_mirror({"auto_baseline": san}).get(
                    "auto_baseline"
                )
                if isinstance(derived, Mapping):
                    merged = {
                        "anchor": "auto_baseline",
                        **dict(derived),
                    }
                    for env_key in ("lab_id", "isolation_tier", "created_at"):
                        if env_key in san:
                            merged[env_key] = san[env_key]
                    return merged
            san["eval_id"] = None
            san["primary_score"] = None
            san["redacted"] = True
            san["feedback_mode"] = self.feedback_mode.value
            return san
        if kind == "event" and san.get("event") == "portfolio_campaign_completed":
            san["best_eval_id"] = None
            san["winner_branch_id"] = None
            san["winner_commit"] = None
            san["redacted"] = True
            san["feedback_mode"] = self.feedback_mode.value
            return san
        return san

    def append_event(
        self,
        kind: Literal["crash", "anchor", "event"],
        lab_id: str,
        payload: dict[str, Any],
        *,
        isolation_tier: IsolationTier = IsolationTier.TIER_A_STRICT,
        timestamp: datetime | None = None,
        sanitized_payload: dict[str, Any] | None = None,
    ) -> LedgerEntry:
        """Append a crash, anchor, or campaign lifecycle event to the hash-chained ledger."""
        with self._lock:
            self.assert_mirror_paths_safe()
            self._verify_writable_chains()
            enriched = dict(payload)
            if timestamp is not None:
                event_ts = _normalize_utc(timestamp)
            elif "created_at" in enriched:
                raw_created = enriched["created_at"]
                if isinstance(raw_created, datetime):
                    event_ts = _normalize_utc(raw_created)
                else:
                    try:
                        event_ts = _normalize_utc(datetime.fromisoformat(str(raw_created)))
                    except ValueError:
                        event_ts = datetime.now(UTC)
            else:
                event_ts = datetime.now(UTC)

            enriched.setdefault("lab_id", lab_id)
            enriched.setdefault("isolation_tier", isolation_tier.value)
            if "created_at" in enriched:
                raw_created = enriched["created_at"]
                if isinstance(raw_created, datetime):
                    enriched["created_at"] = _normalize_utc(raw_created).isoformat()
                else:
                    with contextlib.suppress(ValueError):
                        enriched["created_at"] = _normalize_utc(
                            datetime.fromisoformat(str(raw_created))
                        ).isoformat()
            else:
                enriched["created_at"] = event_ts.isoformat()
            canonical_json(enriched)

            raw_entry = self._append_line(
                self.paths.ledger_path,
                kind=kind,
                lab_id=lab_id,
                isolation_tier=isolation_tier,
                payload=enriched,
                mode=0o600,
                timestamp=event_ts,
            )
            if self._use_sanitized_mirror():
                if sanitized_payload is not None:
                    san_enriched = dict(sanitized_payload)
                    san_enriched["lab_id"] = lab_id
                    san_enriched["isolation_tier"] = isolation_tier.value
                    san_enriched["created_at"] = raw_entry.timestamp.isoformat()
                else:
                    san_enriched = self._sanitize_event_payload_for_mirror(kind, enriched)
                    san_enriched["created_at"] = raw_entry.timestamp.isoformat()
                canonical_json(san_enriched)
                self._append_line(
                    self.paths.sanitized_ledger_path,
                    kind=kind,
                    lab_id=lab_id,
                    isolation_tier=isolation_tier,
                    payload=san_enriched,
                    mode=0o444,
                    timestamp=raw_entry.timestamp,
                )
            self.refresh_ro_mirror()
            return raw_entry

    def _resolve_lab_id(
        self,
        *,
        explicit_lab_id: str | None,
        payload: dict[str, Any],
    ) -> str:
        if explicit_lab_id is not None:
            clean_explicit = explicit_lab_id.strip()
            if not clean_explicit:
                raise ValueError("lab_id must be non-empty when provided")
            raw_payload_lab = payload.get("lab_id")
            if raw_payload_lab is not None and str(raw_payload_lab) != clean_explicit:
                raise ValueError(
                    f"Conflicting lab_id: payload has {raw_payload_lab!r}, "
                    f"explicit lab_id is {clean_explicit!r}"
                )
            return clean_explicit

        payload_lab = payload.get("lab_id")
        if isinstance(payload_lab, str) and payload_lab.strip():
            return payload_lab.strip()

        existing = self.read_entries()
        if existing:
            return existing[0].lab_id

        pol_path = self.paths.policy_path
        if not os.path.islink(pol_path) and pol_path.is_file():
            try:
                raw_pol = json.loads(pol_path.read_text(encoding="utf-8"))
                if (
                    isinstance(raw_pol, dict)
                    and isinstance(raw_pol.get("lab_id"), str)
                    and raw_pol["lab_id"].strip()
                ):
                    return raw_pol["lab_id"].strip()
            except Exception:
                pass

        branches = self.db.list_branches()
        if branches:
            return branches[0].lab_id
        evals = self.db.list_evals()
        if evals:
            return evals[0].lab_id
        return self.paths.lab_home.name or "default"

    def record_portfolio_event(
        self,
        event_name: str,
        payload: dict[str, Any],
        *,
        lab_id: str | None = None,
        isolation_tier: IsolationTier = IsolationTier.TIER_A_STRICT,
        timestamp: datetime | None = None,
        sanitized_payload: dict[str, Any] | None = None,
    ) -> LedgerEntry:
        """Record a portfolio lifecycle event into the hash-chained ledger and mirror."""
        clean_name = event_name.strip()
        if not clean_name:
            raise ValueError("event_name must be non-empty")
        with self._lock:
            resolved_lab_id = self._resolve_lab_id(explicit_lab_id=lab_id, payload=payload)
            event_payload = {**payload, "event": clean_name}
            san_event_payload = (
                {**sanitized_payload, "event": clean_name}
                if sanitized_payload is not None
                else None
            )
            return self.append_event(
                "event",
                resolved_lab_id,
                event_payload,
                isolation_tier=isolation_tier,
                timestamp=timestamp,
                sanitized_payload=san_event_payload,
            )

    def write_anchors(self, anchors: dict[str, Any]) -> None:
        """Persist `anchors.json` in Zone 1 + SQLite meta and refresh the `:ro` mirror."""
        with self._lock:
            self.assert_mirror_paths_safe()
            canonical_text = json.dumps(anchors, indent=2, sort_keys=True, allow_nan=False) + "\n"
            self.db.save_anchors(anchors)
            atomic_write_text(self.paths.anchors_path, canonical_text, mode=0o600)
            self.refresh_ro_mirror()

    def refresh_ro_mirror(self) -> None:
        """Atomically mirror Zone 2 visible records with `0444` file permissions."""
        with self._lock:
            self.assert_mirror_paths_safe()
            decisions = self.db.list_decisions()
            anchors = self.db.get_anchors()

            if self._use_sanitized_mirror():
                target_dir = self.paths.sanitized_records_dir
                if os.path.islink(target_dir):
                    raise SymlinkViolationError(
                        f"Symlink disallowed at sanitized records dir: {target_dir}"
                    )
                receipts_dir = target_dir / "receipts"
                receipts_dir.mkdir(parents=True, exist_ok=True)

                sanitized_evals = self.db.list_sanitized_evals()
                sanitized_anchors = self.sanitize_anchors_for_mirror(anchors)
                sanitized_anchors_text = (
                    json.dumps(sanitized_anchors, indent=2, sort_keys=True, allow_nan=False)
                    + "\n"
                )
                if not self.paths.sanitized_ledger_path.exists():
                    atomic_write_text(self.paths.sanitized_ledger_path, "", mode=0o444)
                else:
                    # Re-assert 0444 without altering existing verified content.
                    self.paths.sanitized_ledger_path.chmod(0o444)

                tsv_text = _build_results_tsv(sanitized_evals, decisions, sanitized=True)
                atomic_write_text(
                    target_dir / "sanitized_results.tsv",
                    tsv_text,
                    mode=0o444,
                )
                atomic_write_text(target_dir / "anchors.json", sanitized_anchors_text, mode=0o444)
                for rec in sanitized_evals:
                    atomic_write_text(
                        receipts_dir / f"eval_{rec.eval_id:04d}.json",
                        rec.model_dump_json(indent=2) + "\n",
                        mode=0o444,
                    )
            else:
                target_dir = self.paths.records_dir
                if os.path.islink(target_dir):
                    raise SymlinkViolationError(
                        f"Symlink disallowed at records dir: {target_dir}"
                    )
                receipts_dir = target_dir / "receipts"
                receipts_dir.mkdir(parents=True, exist_ok=True)

                raw_evals = self.db.list_evals()
                anchors_text = (
                    json.dumps(anchors, indent=2, sort_keys=True, allow_nan=False) + "\n"
                )
                ledger_text = (
                    self.paths.ledger_path.read_text(encoding="utf-8")
                    if self.paths.ledger_path.exists()
                    else ""
                )
                atomic_write_text(target_dir / "ledger.jsonl", ledger_text, mode=0o444)
                tsv_text = _build_results_tsv(raw_evals, decisions, sanitized=False)
                atomic_write_text(target_dir / "results.tsv", tsv_text, mode=0o444)
                atomic_write_text(target_dir / "anchors.json", anchors_text, mode=0o444)
                for rec in raw_evals:
                    atomic_write_text(
                        receipts_dir / f"eval_{rec.eval_id:04d}.json",
                        rec.model_dump_json(indent=2) + "\n",
                        mode=0o444,
                    )

            steering_notes_path = target_dir / "steering_notes.md"
            if os.path.islink(steering_notes_path):
                raise SymlinkViolationError(
                    f"Symlink disallowed at steering_notes.md: {steering_notes_path}"
                )
            notes = self.db.list_steering_notes()
            if notes:
                atomic_write_text(
                    steering_notes_path,
                    _render_steering_notes_md(notes),
                    mode=0o444,
                )
            elif os.path.lexists(steering_notes_path) and steering_notes_path.is_file():
                steering_notes_path.unlink()

    def read_entries(self, path: Path | None = None) -> list[LedgerEntry]:
        """Parse all `LedgerEntry` lines from `path` (defaults to Zone 1 `ledger.jsonl`)."""
        target = path if path is not None else self.paths.ledger_path
        if not target.exists():
            return []
        content = target.read_text(encoding="utf-8")
        if not content:
            return []
        lines = content.splitlines()
        return [LedgerEntry.model_validate_json(line) for line in lines]

    def verify_chain(
        self,
        path: Path | None = None,
        *,
        check_db_counts: bool = True,
        expected_lab_id: str | None = None,
    ) -> tuple[bool, int, str | None]:
        """Verify SHA-256 hash chain integrity, sequence continuity, and payload consistency."""
        with self._lock:
            return self._verify_chain_locked(
                path,
                check_db_counts=check_db_counts,
                expected_lab_id=expected_lab_id,
            )

    def _verify_chain_locked(
        self,
        path: Path | None = None,
        *,
        check_db_counts: bool = True,
        expected_lab_id: str | None = None,
    ) -> tuple[bool, int, str | None]:
        target = path if path is not None else self.paths.ledger_path
        if os.path.islink(target):
            return False, 0, f"Symlink disallowed in ledger path: {target}"
        if not target.exists():
            if path is None:
                if check_db_counts and self._db_has_ledgered_records():
                    return False, 0, f"Ledger file missing while DB has entries: {target}"
                return True, 0, None
            return False, 0, f"Ledger file not found: {target}"

        try:
            st = os.lstat(target)
        except OSError as exc:
            return False, 0, f"Failed to stat ledger {target}: {exc}"
        if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
            return False, 0, f"Non-regular ledger file disallowed: {target}"

        try:
            raw_text = target.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError) as exc:
            return False, 0, f"Failed to read ledger {target}: {exc}"

        if not raw_text:
            if check_db_counts and self._db_has_ledgered_records():
                return (
                    False,
                    0,
                    f"Ledger file truncated to 0 bytes while DB has records: {target}",
                )
            return True, 0, None

        lines = raw_text.splitlines()
        prev_hash = GENESIS_HASH
        effective_expected_lab_id: str | None = (
            expected_lab_id if expected_lab_id is not None else self._policy_lab_id()
        )
        seen_v2 = False
        eval_entries = 0
        decision_entries = 0
        steering_note_entries = 0

        for idx, line in enumerate(lines, start=1):
            if not line.strip():
                return False, idx - 1, f"Empty ledger line at seq {idx}"
            try:
                entry = LedgerEntry.model_validate_json(line)
            except (ValidationError, ValueError) as exc:
                return False, idx - 1, f"Malformed ledger entry at seq {idx}: {exc}"

            if entry.seq != idx:
                return False, idx - 1, f"Sequence mismatch at line {idx}: got {entry.seq}"
            if entry.prev_hash != prev_hash:
                return (
                    False,
                    idx - 1,
                    f"prev_hash mismatch at seq {idx}: expected {prev_hash}, got {entry.prev_hash}",
                )

            if entry.hash_version == 2:
                seen_v2 = True
            elif entry.hash_version == 1 and seen_v2:
                return (
                    False,
                    idx - 1,
                    f"hash_version downgrade at seq {idx}: v2 -> v1 disallowed",
                )

            if effective_expected_lab_id is None:
                effective_expected_lab_id = entry.lab_id
            elif entry.lab_id != effective_expected_lab_id:
                return (
                    False,
                    idx - 1,
                    f"lab_id mismatch at seq {idx}: expected {effective_expected_lab_id}, "
                    f"got {entry.lab_id}",
                )

            payload_err = _validate_entry_payload_consistency(entry)
            if payload_err is not None:
                return False, idx - 1, f"Payload consistency error at seq {idx}: {payload_err}"

            try:
                expected_hash = compute_entry_hash(
                    entry.prev_hash,
                    entry.payload,
                    seq=entry.seq,
                    kind=entry.kind,
                    lab_id=entry.lab_id,
                    timestamp=entry.timestamp,
                    isolation_tier=entry.isolation_tier,
                    hash_version=entry.hash_version,
                )
            except (TypeError, ValueError) as exc:
                return False, idx - 1, f"Canonical JSON error at seq {idx}: {exc}"

            if entry.entry_hash != expected_hash:
                return (
                    False,
                    idx - 1,
                    f"entry_hash mismatch at seq {idx}: expected {expected_hash}, "
                    f"got {entry.entry_hash}",
                )

            if entry.kind == "eval":
                eval_entries += 1
            elif entry.kind == "decision":
                decision_entries += 1
            elif entry.kind == "event" and entry.payload.get("event") == "steering_note":
                steering_note_entries += 1

            prev_hash = entry.entry_hash

        if check_db_counts:
            db_evals = self.db.count_evals()
            db_decisions = len(self.db.list_decisions())
            db_steering_notes = self.db.count_steering_notes()
            if (
                eval_entries < db_evals
                or decision_entries < db_decisions
                or steering_note_entries < db_steering_notes
            ):
                return (
                    False,
                    len(lines),
                    "Ledger truncated relative to SQLite "
                    f"(evals: ledger={eval_entries} vs db={db_evals}, "
                    f"decisions: ledger={decision_entries} vs db={db_decisions}, "
                    f"steering_notes: ledger={steering_note_entries} vs db={db_steering_notes})",
                )
            if (
                eval_entries != db_evals
                or decision_entries != db_decisions
                or steering_note_entries != db_steering_notes
            ):
                return (
                    False,
                    len(lines),
                    "Ledger/SQLite record count mismatch "
                    f"(evals: ledger={eval_entries} vs db={db_evals}, "
                    f"decisions: ledger={decision_entries} vs db={db_decisions}, "
                    f"steering_notes: ledger={steering_note_entries} vs db={db_steering_notes})",
                )

        return True, len(lines), None

    def _resolve_sanitized_receipt(
        self,
        receipt: EvalReceipt,
        sanitized_receipt: EvalReceipt | None,
    ) -> EvalReceipt:
        if not self._use_sanitized_mirror():
            return sanitized_receipt if sanitized_receipt is not None else receipt
        if sanitized_receipt is None:
            return redact_eval_receipt(receipt, self.feedback_mode)
        if sanitized_receipt.eval_id != receipt.eval_id:
            raise ValueError(
                f"sanitized_receipt.eval_id ({sanitized_receipt.eval_id}) != "
                f"receipt.eval_id ({receipt.eval_id})"
            )
        if sanitized_receipt.lab_id != receipt.lab_id:
            raise ValueError(
                f"sanitized_receipt.lab_id ({sanitized_receipt.lab_id!r}) != "
                f"receipt.lab_id ({receipt.lab_id!r})"
            )
        if (
            sanitized_receipt.branch_id is not None
            and sanitized_receipt.branch_id != receipt.branch_id
        ):
            raise ValueError(
                f"sanitized_receipt.branch_id ({sanitized_receipt.branch_id!r}) != "
                f"receipt.branch_id ({receipt.branch_id!r})"
            )
        if (
            sanitized_receipt.round_id is not None
            and sanitized_receipt.round_id != receipt.round_id
        ):
            raise ValueError(
                f"sanitized_receipt.round_id ({sanitized_receipt.round_id!r}) != "
                f"receipt.round_id ({receipt.round_id!r})"
            )
        updates: dict[str, Any] = {}
        if sanitized_receipt.branch_id is None and receipt.branch_id is not None:
            updates["branch_id"] = receipt.branch_id
        if sanitized_receipt.round_id is None and receipt.round_id is not None:
            updates["round_id"] = receipt.round_id
        if sanitized_receipt.redacted:
            updates.update(
                {
                    "oof_val_gap": None,
                    "oof_val_gap_band": None,
                    "secondary_metrics": {},
                    "bootstrap_ci": None,
                    "sbs_score": None,
                    "max_error_corr_to_prior": None,
                    "most_complementary_eval_id": None,
                    "most_complementary_error_corr": None,
                    "audit_flags": strip_metric_limit_flags(sanitized_receipt.audit_flags),
                }
            )
            if self.feedback_mode == FeedbackMode.LADDER:
                updates["primary_score"] = None
        if updates:
            return sanitized_receipt.model_copy(update=updates)
        return sanitized_receipt

    def _write_zone1_results(self) -> None:
        raw_evals = self.db.list_evals()
        decisions = self.db.list_decisions()
        tsv_text = _build_results_tsv(raw_evals, decisions, sanitized=False)
        atomic_write_text(self.zone1_results_path, tsv_text, mode=0o600)

    def _append_line(
        self,
        ledger_file: Path,
        *,
        kind: Literal["eval", "decision", "crash", "anchor", "event"],
        lab_id: str,
        isolation_tier: IsolationTier,
        payload: dict[str, Any],
        mode: int,
        timestamp: datetime | None = None,
    ) -> LedgerEntry:
        if os.path.islink(ledger_file):
            raise SymlinkViolationError(f"Symlink disallowed in ledger path: {ledger_file}")
        if ledger_file.exists():
            ok, count, err = self.verify_chain(ledger_file, check_db_counts=False)
            if not ok:
                raise ValueError(
                    f"Refusing to append to corrupted ledger {ledger_file} "
                    f"(verified={count}): {err}"
                )
        existing_entries = self.read_entries(ledger_file)
        if existing_entries:
            next_seq = existing_entries[-1].seq + 1
            prev_hash = existing_entries[-1].entry_hash
        else:
            next_seq = 1
            prev_hash = GENESIS_HASH

        entry_ts = timestamp if timestamp is not None else datetime.now(UTC)
        entry_ts = (
            entry_ts.replace(tzinfo=UTC)
            if entry_ts.tzinfo is None
            else entry_ts.astimezone(UTC)
        )
        entry_hash = compute_entry_hash(
            prev_hash,
            payload,
            seq=next_seq,
            kind=kind,
            lab_id=lab_id,
            timestamp=entry_ts,
            isolation_tier=isolation_tier,
            hash_version=2,
        )
        entry = LedgerEntry(
            seq=next_seq,
            kind=kind,
            lab_id=lab_id,
            timestamp=entry_ts,
            isolation_tier=isolation_tier,
            hash_version=2,
            payload=payload,
            prev_hash=prev_hash,
            entry_hash=entry_hash,
        )
        existing_entries.append(entry)
        serialized = "".join(item.model_dump_json() + "\n" for item in existing_entries)
        atomic_write_text(ledger_file, serialized, mode=mode)
        return entry


def _validate_entry_payload_consistency(entry: LedgerEntry) -> str | None:
    payload = entry.payload
    if "lab_id" in payload and payload["lab_id"] != entry.lab_id:
        return f"payload lab_id {payload['lab_id']!r} != entry lab_id {entry.lab_id!r}"
    if "isolation_tier" in payload and payload["isolation_tier"] != entry.isolation_tier.value:
        return (
            f"payload isolation_tier {payload['isolation_tier']!r} != "
            f"entry isolation_tier {entry.isolation_tier.value!r}"
        )
    if "created_at" in payload:
        try:
            payload_dt = datetime.fromisoformat(str(payload["created_at"]))
        except ValueError as exc:
            return f"invalid payload created_at: {exc}"
        if (payload_dt.tzinfo is None) != (entry.timestamp.tzinfo is None):
            return (
                f"payload created_at timezone mismatch: {payload_dt.isoformat()} "
                f"vs {entry.timestamp.isoformat()}"
            )
        try:
            if payload_dt != entry.timestamp:
                return f"payload created_at {payload_dt.isoformat()} != entry.timestamp"
        except TypeError as exc:
            return f"payload created_at comparison error: {exc}"
    if entry.kind == "eval" and ("eval_id" not in payload or "primary_metric" not in payload):
        return "eval entry missing eval_id or primary_metric"
    if entry.kind == "decision" and "action" not in payload:
        return "decision entry missing action"
    return None


def verify_lab_integrity(paths: LabPaths) -> tuple[CampaignPolicy | None, dict[str, Any]]:
    """Verify host `policy.json`/`policy.sha256` and SHA-256 ledger chains read-only."""
    policy: CampaignPolicy | None = None
    policy_ok = False
    policy_sha: str | None = None
    policy_error: str | None = None

    pol_path = paths.policy_path
    sha_path = paths.policy_sha256_path
    if os.path.islink(pol_path) or os.path.islink(sha_path):
        policy_error = "policy.json or policy.sha256 cannot be a symlink"
    elif not pol_path.is_file() or not sha_path.is_file():
        policy_error = (
            f"Missing policy anchor (policy.json={pol_path.is_file()}, "
            f"policy.sha256={sha_path.is_file()})"
        )
    else:
        try:
            tokens = sha_path.read_text(encoding="utf-8").strip().split()
            expected_sha = tokens[0] if tokens else ""
            if not expected_sha:
                policy_error = "Empty policy.sha256 file"
            else:
                policy = CampaignPolicy.model_validate_json(pol_path.read_text(encoding="utf-8"))
                policy_sha = policy.canonical_sha256()
                if policy_sha == expected_sha:
                    policy_ok = True
                else:
                    policy_error = (
                        f"SHA-256 mismatch (disk={policy_sha} != anchor={expected_sha})"
                    )
        except Exception as exc:
            policy = None
            policy_error = f"Malformed or unreadable policy anchor: {exc}"

    ledger_ok = False
    ledger_entries = 0
    ledger_error: str | None = None
    sanitized_ok: bool | None = None
    sanitized_entries: int | None = None
    sanitized_error: str | None = None

    if policy is None:
        ledger_error = "Cannot verify ledger without valid policy.json"
    elif os.path.islink(paths.db_path) or not paths.db_path.is_file():
        ledger_error = f"Lab database not found: {paths.db_path}"
    else:
        db = LabDB(paths.db_path)
        try:
            ledger = LedgerStore(paths, db, policy.feedback_mode)
            ledger_ok, ledger_entries, ledger_error = ledger.verify_chain(
                None,
                expected_lab_id=policy.lab_id,
            )
            db_has_records = ledger._db_has_ledgered_records()
            if policy.feedback_mode in (FeedbackMode.LADDER, FeedbackMode.THRESHOLDOUT) and (
                paths.sanitized_ledger_path.exists()
                or os.path.islink(paths.sanitized_ledger_path)
                or db_has_records
                or ledger_entries > 0
            ):
                sanitized_ok, sanitized_entries, sanitized_error = ledger.verify_chain(
                    paths.sanitized_ledger_path,
                    expected_lab_id=policy.lab_id,
                )
                if ledger_ok and sanitized_ok:
                    parity_err = _verify_sanitized_ledger_parity(
                        ledger.read_entries(paths.ledger_path),
                        ledger.read_entries(paths.sanitized_ledger_path),
                    )
                    if parity_err is not None:
                        sanitized_ok = False
                        sanitized_error = parity_err
        finally:
            db.close()

    integrity = {
        "policy_ok": policy_ok,
        "policy_sha256": policy_sha,
        "policy_error": policy_error,
        "ledger_ok": ledger_ok,
        "ledger_entries": ledger_entries,
        "ledger_error": ledger_error,
        "sanitized_ledger_ok": sanitized_ok,
        "sanitized_ledger_entries": sanitized_entries,
        "sanitized_ledger_error": sanitized_error,
    }
    return policy, integrity


__all__ = [
    "GENESIS_HASH",
    "LedgerStore",
    "compute_entry_hash",
    "redact_eval_receipt",
    "verify_lab_integrity",
]
