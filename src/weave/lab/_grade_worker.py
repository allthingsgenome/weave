"""Isolated Zone 1 host scoring worker invoked exclusively via `python -I`."""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import stat
import sys
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from weave.lab.diversity import (
    compute_signature_binned_corr,
    compute_signature_error_corr,
    load_error_signature,
    select_representative_priors,
)
from weave.paths import SymlinkViolationError, atomic_write_text
from weave.tasks.base import PreparedSplitFiles, sanitize_json_numbers
from weave.tasks.registry import get_task
from weave.tasks.stats import safe_finite_float
from weave.types import canonical_json


def _assert_regular_no_symlink(path: Path, *, label: str) -> Path:
    if os.path.islink(path):
        raise SymlinkViolationError(f"Symlink disallowed for {label}: {path}")
    if not path.exists():
        raise FileNotFoundError(f"Missing {label}: {path}")
    st = os.lstat(path)
    if not stat.S_ISREG(st.st_mode):
        raise ValueError(f"Expected regular file for {label}: {path}")
    return path


def _execute_request(req: dict[str, Any]) -> dict[str, Any]:
    if not sys.flags.isolated:
        raise RuntimeError("_grade_worker must be executed with Python isolated mode (-I)")

    mode = str(req.get("mode", "")).strip()
    task_name = str(req.get("task_name", "")).strip()
    if not task_name:
        raise ValueError("Missing required 'task_name' in grade worker request")

    prepared = PreparedSplitFiles.model_validate(req["prepared_splits"])
    task = get_task(task_name)
    raw_task_config = req.get("task_config")
    task_config = dict(raw_task_config) if isinstance(raw_task_config, dict) else None

    if mode == "val":
        preds_path = _assert_regular_no_symlink(
            Path(str(req["predictions_path"])), label="predictions_path"
        )
        base_raw = req.get("baseline_predictions_path")
        base_path = (
            _assert_regular_no_symlink(Path(str(base_raw)), label="baseline_predictions_path")
            if base_raw is not None
            else None
        )
        rc_raw = req.get("rc_predictions_path")
        rc_path = (
            _assert_regular_no_symlink(Path(str(rc_raw)), label="rc_predictions_path")
            if rc_raw is not None
            else None
        )

        report = task.evaluate(
            prepared,
            preds_path,
            primary_metric=req.get("primary_metric"),
            baseline_predictions_path=base_path,
            rc_predictions_path=rc_path,
            trivial_score=req.get("trivial_score"),
            reference_score=req.get("reference_score"),
            n_resamples=int(req.get("n_resamples", 5000)),
            seed=int(req.get("seed", 42)),
            task_config=task_config,
        )
        diversity_payload: dict[str, Any] | None = None
        sig_out_raw = req.get("signature_out_path")
        build_sig_fn = getattr(task, "build_error_signature", None)
        if (
            report.primary_score is not None
            and sig_out_raw is not None
            and callable(build_sig_fn)
        ):
            sig_out_path = Path(str(sig_out_raw))
            if os.path.islink(sig_out_path) or os.path.islink(sig_out_path.parent):
                raise SymlinkViolationError(
                    f"Symlink disallowed for signature_out_path: {sig_out_path}"
                )
            sig_meta = build_sig_fn(
                prepared,
                preds_path,
                sig_out_path,
                primary_metric=report.primary_metric,
                task_config=task_config,
            )
            curr_sig = load_error_signature(sig_out_path)
            raw_priors = req.get("prior_evals")
            prior_items = raw_priors if isinstance(raw_priors, list) else []
            sorted_priors = sorted(
                [p for p in prior_items if isinstance(p, Mapping)],
                key=lambda p: int(p.get("eval_id", 0)),
            )

            max_corr: float | None = None
            min_corr: float | None = None
            most_comp_id: int | None = None
            binned_corr_comp: float | None = None
            n_prior_compared = 0
            compared_records: list[dict[str, Any]] = []

            with tempfile.TemporaryDirectory(
                prefix="weave_lazy_sigs_",
                dir=str(sig_out_path.parent),
            ) as lazy_dir_str:
                lazy_dir = Path(lazy_dir_str)
                for p_item in sorted_priors:
                    raw_eid = p_item.get("eval_id")
                    if isinstance(raw_eid, bool) or not isinstance(raw_eid, int) or raw_eid < 1:
                        continue

                    raw_sig_p = p_item.get("signature_path")
                    raw_preds_p = p_item.get("preds_path")

                    resolved_preds_p: Path | None = None
                    if isinstance(raw_preds_p, str) and raw_preds_p.strip():
                        cand_preds = Path(raw_preds_p)
                        if os.path.islink(cand_preds):
                            raise SymlinkViolationError(
                                f"Symlink disallowed for prior preds_path: {cand_preds}"
                            )
                        if cand_preds.exists():
                            resolved_preds_p = _assert_regular_no_symlink(
                                cand_preds, label=f"prior_eval[{raw_eid}].preds_path"
                            )

                    resolved_sig_p: Path | None = None
                    if isinstance(raw_sig_p, str) and raw_sig_p.strip():
                        cand_sig = Path(raw_sig_p)
                        if os.path.islink(cand_sig):
                            raise SymlinkViolationError(
                                f"Symlink disallowed for prior signature_path: {cand_sig}"
                            )
                        if cand_sig.exists():
                            resolved_sig_p = _assert_regular_no_symlink(
                                cand_sig, label=f"prior_eval[{raw_eid}].signature_path"
                            )

                    if resolved_sig_p is None and resolved_preds_p is not None:
                        lazy_sig_p = lazy_dir / f"eval_{raw_eid:04d}.npz"
                        try:
                            build_sig_fn(
                                prepared,
                                resolved_preds_p,
                                lazy_sig_p,
                                primary_metric=report.primary_metric,
                                task_config=task_config,
                            )
                            resolved_sig_p = lazy_sig_p
                        except Exception:
                            resolved_sig_p = None

                    if resolved_sig_p is None:
                        continue

                    try:
                        prior_sig = load_error_signature(resolved_sig_p)
                    except SymlinkViolationError:
                        raise
                    except Exception:
                        continue

                    corr = safe_finite_float(compute_signature_error_corr(curr_sig, prior_sig))
                    b_corr = safe_finite_float(compute_signature_binned_corr(curr_sig, prior_sig))
                    if corr is not None:
                        n_prior_compared += 1
                        if max_corr is None or corr > max_corr:
                            max_corr = corr
                        # Strict `<` preserves lowest `eval_id` on tie since sorted ascending.
                        if min_corr is None or corr < min_corr:
                            min_corr = corr
                            most_comp_id = raw_eid
                            binned_corr_comp = b_corr

                    compared_records.append(
                        {
                            "eval_id": raw_eid,
                            "branch_id": p_item.get("branch_id"),
                            "primary_score": safe_finite_float(p_item.get("primary_score")),
                            "error_corr": corr,
                            "binned_error_corr": b_corr,
                            "signature_path": str(resolved_sig_p),
                            "preds_path": (
                                str(resolved_preds_p) if resolved_preds_p is not None else None
                            ),
                        }
                    )

                rep_priors = select_representative_priors(
                    compared_records,
                    most_complementary_eval_id=most_comp_id,
                    current_branch_id=(
                        str(req["branch_id"])
                        if isinstance(req.get("branch_id"), str) and req["branch_id"].strip()
                        else None
                    ),
                    higher_is_better=report.higher_is_better,
                    max_pairs=32,
                )
                blend_fn = getattr(task, "compute_pair_blend_gain", None)
                pairs_out: list[dict[str, Any]] = []
                for rep in rep_priors:
                    rep_eid = int(rep["eval_id"])
                    blend_score: float | None = None
                    best_single_score: float | None = None
                    blend_gain: float | None = None
                    rep_preds_str = rep.get("preds_path")
                    rep_sig_str = rep.get("signature_path")
                    if (
                        callable(blend_fn)
                        and isinstance(rep_preds_str, str)
                        and rep_preds_str
                    ):
                        blend_res = blend_fn(
                            prepared,
                            Path(rep_preds_str),
                            preds_path,
                            primary_metric=report.primary_metric,
                            sig_a_path=Path(rep_sig_str) if rep_sig_str else None,
                            sig_b_path=sig_out_path,
                            task_config=task_config,
                        )
                        if isinstance(blend_res, Mapping):
                            blend_score = safe_finite_float(blend_res.get("blend_score"))
                            best_single_score = safe_finite_float(
                                blend_res.get("best_single_score")
                            )
                            blend_gain = safe_finite_float(blend_res.get("blend_gain"))
                    pairs_out.append(
                        {
                            "eval_id": rep_eid,
                            "error_corr": rep.get("error_corr"),
                            "blend_score": blend_score,
                            "best_single_score": best_single_score,
                            "blend_gain": blend_gain,
                        }
                    )

            sig_kind = (
                str(sig_meta.get("signature_kind"))
                if isinstance(sig_meta, Mapping) and sig_meta.get("signature_kind") is not None
                else str(curr_sig["signature_kind"])
            )
            diversity_payload = {
                "max_error_corr_to_prior": max_corr,
                "most_complementary_eval_id": most_comp_id,
                "most_complementary_error_corr": min_corr,
                "binned_error_corr_to_complementary": binned_corr_comp,
                "n_prior_compared": n_prior_compared,
                "signature_kind": sig_kind,
                "pairs": pairs_out,
            }

        return {
            "ok": True,
            "isolated": True,
            "report": sanitize_json_numbers(report.model_dump(mode="json")),
            "diversity": sanitize_json_numbers(diversity_payload),
        }

    if mode == "ood":
        raw_preds = req.get("ood_predictions")
        if not isinstance(raw_preds, dict) or not raw_preds:
            raise ValueError("Missing or empty 'ood_predictions' mapping in OOD grade request")
        ood_preds: dict[str, Path] = {}
        for suite_name, raw_path in raw_preds.items():
            ood_preds[str(suite_name)] = _assert_regular_no_symlink(
                Path(str(raw_path)), label=f"ood_predictions[{suite_name!r}]"
            )
        ood_results = task.evaluate_ood(prepared, ood_preds, task_config=task_config)
        return {
            "ok": True,
            "isolated": True,
            "ood_results": sanitize_json_numbers(ood_results),
        }

    if mode == "validate":
        raw_preds_val = req.get("raw_preds_path")
        unpermuted_val = req.get("unpermuted_out_path")
        if not raw_preds_val:
            raise ValueError("Missing required 'raw_preds_path' in validate grade request")
        if not unpermuted_val:
            raise ValueError("Missing required 'unpermuted_out_path' in validate grade request")

        raw_preds_path = _assert_regular_no_symlink(
            Path(str(raw_preds_val)), label="raw_preds_path"
        )
        unpermuted_out_path = Path(str(unpermuted_val))
        if os.path.islink(unpermuted_out_path) or os.path.islink(unpermuted_out_path.parent):
            raise SymlinkViolationError(
                f"Symlink disallowed for unpermuted_out_path: {unpermuted_out_path}"
            )

        validator = getattr(task, "validate_and_unpermute_predictions", None)
        if not callable(validator):
            raise ValueError(
                f"Task {task_name!r} does not implement validate_and_unpermute_predictions"
            )

        out_path = Path(
            validator(
                prepared,
                raw_preds_path,
                unpermuted_out_path,
                is_rc=bool(req.get("is_rc", False)),
                task_config=task_config,
            )
        )
        _assert_regular_no_symlink(out_path, label="unpermuted_path")
        return {
            "ok": True,
            "isolated": True,
            "unpermuted_path": str(out_path),
        }

    raise ValueError(f"Unsupported grade worker mode: {mode!r}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Weave isolated host grading worker")
    parser.add_argument("--request", type=Path, required=True, help="Input request JSON path")
    parser.add_argument("--output", type=Path, required=True, help="Output result JSON path")
    args = parser.parse_args(argv)

    try:
        req_path = _assert_regular_no_symlink(args.request, label="request")
        req_data = json.loads(req_path.read_text(encoding="utf-8"))
        if not isinstance(req_data, dict):
            raise ValueError("Grade worker request payload must be a JSON object")
        result = _execute_request(req_data)
        atomic_write_text(args.output, canonical_json(result) + "\n", mode=0o600)
        return 0
    except Exception as exc:
        err_type = "ValueError" if isinstance(exc, ValueError) else type(exc).__name__
        err_payload = {
            "ok": False,
            "isolated": bool(sys.flags.isolated),
            "error_type": err_type,
            "error": str(exc),
        }
        with contextlib.suppress(Exception):
            atomic_write_text(args.output, canonical_json(err_payload) + "\n", mode=0o600)
        sys.stderr.write(f"{type(exc).__name__}: {exc}\n")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
