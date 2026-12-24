"""Dual SHA-256 hash-chained ledger and read-only Zone 2 mirror management."""

from __future__ import annotations

import hashlib
import json
import os
import stat
import threading
from collections.abc import Sequence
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
    index_decisions_by_eval,
    strip_metric_limit_flags,
)

GENESIS_HASH = "GENESIS"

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

    def _verify_writable_chains(self) -> None:
        """Fail closed before mutating SQLite or ledgers if any active chain is corrupted."""
        ok, count, err = self.verify_chain(None)
        if not ok:
            raise ValueError(
                f"Refusing to mutate corrupted ledger {self.paths.ledger_path} "
                f"(verified={count}): {err}"
            )
        db_has_records = self.db.count_evals() > 0 or bool(self.db.list_decisions())
        if self._use_sanitized_mirror() and (
            self.paths.sanitized_ledger_path.exists()
            or os.path.islink(self.paths.sanitized_ledger_path)
            or db_has_records
        ):
            ok_san, count_san, err_san = self.verify_chain(self.paths.sanitized_ledger_path)
            if not ok_san:
                raise ValueError(
                    f"Refusing to mutate corrupted ledger {self.paths.sanitized_ledger_path} "
                    f"(verified={count_san}): {err_san}"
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
            effective_sanitized = self._resolve_sanitized_receipt(receipt, sanitized_receipt)
            raw_payload = receipt.model_dump(mode="json")
            # Validate canonical JSON serialization before mutating DB or ledger files.
            canonical_json(raw_payload)
            sanitized_payload = effective_sanitized.model_dump(mode="json")
            canonical_json(sanitized_payload)

            self.db.insert_eval(receipt, sanitized_receipt=effective_sanitized)

            raw_entry = self._append_line(
                self.paths.ledger_path,
                kind="eval",
                lab_id=receipt.lab_id,
                timestamp=receipt.created_at,
                isolation_tier=receipt.isolation_tier,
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
            canonical_json(decision.model_dump(mode="json"))
            stored = self.db.insert_decision(decision)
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

    def append_event(
        self,
        kind: Literal["crash", "anchor", "event"],
        lab_id: str,
        payload: dict[str, Any],
        *,
        isolation_tier: IsolationTier = IsolationTier.TIER_A_STRICT,
        timestamp: datetime | None = None,
    ) -> LedgerEntry:
        """Append a crash, anchor, or campaign lifecycle event to the hash-chained ledger."""
        with self._lock:
            self.assert_mirror_paths_safe()
            self._verify_writable_chains()
            event_ts = timestamp if timestamp is not None else datetime.now(UTC)
            enriched = dict(payload)
            enriched.setdefault("lab_id", lab_id)
            enriched.setdefault("isolation_tier", isolation_tier.value)
            enriched.setdefault("created_at", event_ts.isoformat())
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
                self._append_line(
                    self.paths.sanitized_ledger_path,
                    kind=kind,
                    lab_id=lab_id,
                    isolation_tier=isolation_tier,
                    payload=enriched,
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
    ) -> LedgerEntry:
        """Record a portfolio lifecycle event into the hash-chained ledger and mirror."""
        clean_name = event_name.strip()
        if not clean_name:
            raise ValueError("event_name must be non-empty")
        with self._lock:
            resolved_lab_id = self._resolve_lab_id(explicit_lab_id=lab_id, payload=payload)
            event_payload = {**payload, "event": clean_name}
            return self.append_event(
                "event",
                resolved_lab_id,
                event_payload,
                isolation_tier=isolation_tier,
                timestamp=timestamp,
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
            anchors_text = json.dumps(anchors, indent=2, sort_keys=True, allow_nan=False) + "\n"

            if self._use_sanitized_mirror():
                target_dir = self.paths.sanitized_records_dir
                if os.path.islink(target_dir):
                    raise SymlinkViolationError(
                        f"Symlink disallowed at sanitized records dir: {target_dir}"
                    )
                receipts_dir = target_dir / "receipts"
                receipts_dir.mkdir(parents=True, exist_ok=True)

                sanitized_evals = self.db.list_sanitized_evals()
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
                atomic_write_text(target_dir / "anchors.json", anchors_text, mode=0o444)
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
    ) -> tuple[bool, int, str | None]:
        """Verify SHA-256 hash chain integrity, sequence continuity, and payload consistency."""
        target = path if path is not None else self.paths.ledger_path
        if os.path.islink(target):
            return False, 0, f"Symlink disallowed in ledger path: {target}"
        if not target.exists():
            if path is None:
                if check_db_counts and (self.db.count_evals() > 0 or self.db.list_decisions()):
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
            if check_db_counts and (self.db.count_evals() > 0 or self.db.list_decisions()):
                return (
                    False,
                    0,
                    f"Ledger file truncated to 0 bytes while DB has records: {target}",
                )
            return True, 0, None

        lines = raw_text.splitlines()
        prev_hash = GENESIS_HASH
        expected_lab_id: str | None = None
        eval_entries = 0
        decision_entries = 0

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

            if expected_lab_id is None:
                expected_lab_id = entry.lab_id
            elif entry.lab_id != expected_lab_id:
                return (
                    False,
                    idx - 1,
                    f"lab_id mismatch at seq {idx}: expected {expected_lab_id}, got {entry.lab_id}",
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

            prev_hash = entry.entry_hash

        if check_db_counts:
            db_evals = self.db.count_evals()
            db_decisions = len(self.db.list_decisions())
            if eval_entries < db_evals or decision_entries < db_decisions:
                return (
                    False,
                    len(lines),
                    f"Ledger truncated vs SQLite counts (evals: {eval_entries} < {db_evals}, "
                    f"decisions: {decision_entries} < {db_decisions})",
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
        if payload_dt != entry.timestamp:
            return f"payload created_at {payload_dt.isoformat()} != entry.timestamp"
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
            ledger_ok, ledger_entries, ledger_error = ledger.verify_chain(None)
            db_has_records = db.count_evals() > 0 or bool(db.list_decisions())
            if policy.feedback_mode in (FeedbackMode.LADDER, FeedbackMode.THRESHOLDOUT) and (
                paths.sanitized_ledger_path.exists()
                or os.path.islink(paths.sanitized_ledger_path)
                or db_has_records
            ):
                sanitized_ok, sanitized_entries, sanitized_error = ledger.verify_chain(
                    paths.sanitized_ledger_path
                )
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
