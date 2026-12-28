"""Pre-release regression tests for Waves 1 + 2 Agents & Tasks audit fixes.

Covers: C4, H4, H8, H9, H10, H20, M15, M16, M17, L8, L9, L12.
"""

from __future__ import annotations

import gzip
import io
import json
import math
import os
import struct
import sys
import threading
import time
import zipfile
from datetime import UTC, datetime, timedelta
from email.utils import format_datetime
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pandas as pd
import pytest
import yaml

from weave.agents.base import AgentContext, MeterSnapshot
from weave.agents.cli_harnesses import (
    AgyAdapter,
    ClaudeCodeAdapter,
    CodexAdapter,
    _build_agy_settings_json,
    _extract_usage_from_event,
)
from weave.agents.freehand_api import (
    FreehandApiAdapter,
    _has_pending_tool_call,
    _read_transcript_bounded,
)
from weave.agents.prompt import format_meter_line
from weave.agents.providers import (
    AnthropicMessagesProvider,
    GeminiProvider,
    OpenAIResponsesProvider,
    ProviderError,
    UsageTokens,
    _compute_cost_usd,
    create_provider,
)
from weave.paths import PathContainmentError
from weave.sandbox.bwrap import BwrapSandbox
from weave.tasks._minhash import find_tiled_containment_homologs
from weave.tasks.base import DatasetBundle, read_npy_header
from weave.tasks.seq2function.data import prepare_seq2function_dataset
from weave.tasks.seq2function.metrics import _aggregate_allelic_deltas
from weave.tasks.seq2function.ood import evaluate_seq2function_ood
from weave.tasks.seq2initiation.data import (
    prepare_seq2initiation_dataset,
    validate_and_unpermute_seq2initiation_predictions,
)
from weave.tasks.seq2initiation.fasta import reverse_complement_preserve_case
from weave.tasks.seq2initiation.ood import evaluate_seq2initiation_ood
from weave.tasks.seq2initiation.splits import audit_seq2initiation_splits
from weave.tasks.stats import spearman_inf_safe


def _write_gz(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as handle:
        handle.write(text)


def _rand_dna(
    rng: np.random.Generator,
    length: int,
    *,
    lowercase: bool = False,
    gc_prob: float = 0.5,
) -> str:
    at_p = (1.0 - gc_prob) / 2.0
    gc_p = gc_prob / 2.0
    bases = np.array(["a", "c", "g", "t"] if lowercase else ["A", "C", "G", "T"])
    idx = rng.choice(4, size=length, p=[at_p, gc_p, gc_p, at_p])
    return "".join(bases[idx].tolist())


def _make_native_manifests(
    root: Path,
    *,
    fasta_contigs: dict[str, str],
    train_bed_lines: list[str],
    val_bed_lines: list[str],
    train_species: str | None = None,
    val_species: str | None = None,
    train_name: str = "train.init.yaml",
    val_name: str = "val.init.yaml",
) -> DatasetBundle:
    root.mkdir(parents=True, exist_ok=True)
    fa_path = root / "genome.fa"
    fa_path.write_text(
        "".join(f">{k}\n{v}\n" for k, v in fasta_contigs.items()),
        encoding="utf-8",
    )
    tr_bed = root / "train.bed.gz"
    va_bed = root / "val.bed.gz"
    _write_gz(tr_bed, "".join(f"{line}\n" for line in train_bed_lines))
    _write_gz(va_bed, "".join(f"{line}\n" for line in val_bed_lines))

    def _bed_len(lines: list[str]) -> int:
        return sum(int(line.split("\t")[2]) - int(line.split("\t")[1]) for line in lines)

    tr_track = root / "train.txt.gz"
    va_track = root / "val.txt.gz"
    _write_gz(tr_track, "0.1\n" * _bed_len(train_bed_lines))
    _write_gz(va_track, "0.2\n" * _bed_len(val_bed_lines))

    tr_doc: dict[str, Any] = {
        "genome_fasta": fa_path.name,
        "template_bed": tr_bed.name,
        "csrna_track": tr_track.name,
    }
    if train_species is not None:
        tr_doc["species"] = train_species
    va_doc: dict[str, Any] = {
        "genome_fasta": fa_path.name,
        "template_bed": va_bed.name,
        "csrna_track": va_track.name,
    }
    if val_species is not None:
        va_doc["species"] = val_species

    tr_yaml = root / train_name
    va_yaml = root / val_name
    tr_yaml.write_text(yaml.safe_dump(tr_doc), encoding="utf-8")
    va_yaml.write_text(yaml.safe_dump(va_doc), encoding="utf-8")
    return DatasetBundle(train_path=tr_yaml, val_path=va_yaml)


# ---------------------------------------------------------------------------
# C4: Single-species native audit regardless of omitted/mismatched species
# ---------------------------------------------------------------------------


def test_c4_native_audit_catches_leakage_when_species_omitted_or_mismatched(
    tmp_path: Path,
) -> None:
    rng = np.random.default_rng(101)
    c1 = _rand_dna(rng, 25_000, gc_prob=0.72)
    c2 = _rand_dna(rng, 25_000, gc_prob=0.28)

    # 1. Omitted `species:` in both manifests (inferred "train.init" vs "val.init") with shared chr1
    shared_bundle = _make_native_manifests(
        tmp_path / "omitted_shared",
        fasta_contigs={"chr1": c1},
        train_bed_lines=["chr1\t0\t500\t.\t0\t+", "chr1\t0\t500\t.\t0\t-"],
        val_bed_lines=["chr1\t1000\t1500\t.\t0\t+", "chr1\t1000\t1500\t.\t0\t-"],
        train_species=None,
        val_species=None,
    )
    shared_prep = prepare_seq2initiation_dataset(
        shared_bundle, public_dir=tmp_path / "p1", sealed_dir=tmp_path / "s1"
    )
    rep_shared = audit_seq2initiation_splits(shared_prep)
    assert rep_shared.ok is False
    assert any("contig_disjointness" in e for e in rep_shared.errors)

    # 2. Omitted `species:` with strand split (+ in train, - in val)
    strand_bundle = _make_native_manifests(
        tmp_path / "omitted_strand",
        fasta_contigs={"chr1": c1},
        train_bed_lines=["chr1\t0\t500\t.\t0\t+"],
        val_bed_lines=["chr1\t0\t500\t.\t0\t-"],
        train_species=None,
        val_species=None,
    )
    strand_prep = prepare_seq2initiation_dataset(
        strand_bundle, public_dir=tmp_path / "p2", sealed_dir=tmp_path / "s2"
    )
    rep_strand = audit_seq2initiation_splits(strand_prep)
    assert rep_strand.ok is False
    assert any("strand_split_contigs" in e for e in rep_strand.errors)

    # 3. Omitted `species:` with haplotig overlap on distinct contig names
    hap = _rand_dna(rng, 14_000)
    hap_bundle = _make_native_manifests(
        tmp_path / "omitted_hap",
        fasta_contigs={"chr1": _rand_dna(rng, 5_000) + hap + _rand_dna(rng, 6_000), "chr2_h": hap},
        train_bed_lines=["chr1\t0\t500\t.\t0\t+", "chr1\t0\t500\t.\t0\t-"],
        val_bed_lines=["chr2_h\t0\t500\t.\t0\t+", "chr2_h\t0\t500\t.\t0\t-"],
        train_species=None,
        val_species=None,
    )
    hap_prep = prepare_seq2initiation_dataset(
        hap_bundle, public_dir=tmp_path / "p3", sealed_dir=tmp_path / "s3"
    )
    rep_hap = audit_seq2initiation_splits(hap_prep)
    assert rep_hap.ok is False
    assert any("haplotig" in e for e in rep_hap.errors)

    # 4. Omitted `species:` with disjoint contigs + GC skew still computes gc_balance warning
    gc_bundle = _make_native_manifests(
        tmp_path / "omitted_gc",
        fasta_contigs={"chr1": c1, "chr2": c2},
        train_bed_lines=["chr1\t0\t500\t.\t0\t+", "chr1\t0\t500\t.\t0\t-"],
        val_bed_lines=["chr2\t0\t500\t.\t0\t+", "chr2\t0\t500\t.\t0\t-"],
        train_species=None,
        val_species=None,
    )
    gc_prep = prepare_seq2initiation_dataset(
        gc_bundle, public_dir=tmp_path / "p4", sealed_dir=tmp_path / "s4"
    )
    rep_gc = audit_seq2initiation_splits(gc_prep)
    assert rep_gc.ok is True
    assert any("gc_balance" in w for w in rep_gc.warnings)
    assert rep_gc.checks["species_consistency"]["mismatch"] is True
    assert rep_gc.checks["species_consistency"]["train_explicit"] is False
    assert rep_gc.checks["species_consistency"]["val_explicit"] is False

    # 5. Explicit species mismatch emits warning AND still checks contigs/GC/haplotigs
    mismatch_bundle = _make_native_manifests(
        tmp_path / "explicit_mismatch",
        fasta_contigs={"chr1": c1, "chr2": c2},
        train_bed_lines=["chr1\t0\t500\t.\t0\t+", "chr1\t0\t500\t.\t0\t-"],
        val_bed_lines=["chr1\t1000\t1500\t.\t0\t+", "chr1\t1000\t1500\t.\t0\t-"],
        train_species="species_a",
        val_species="species_b",
    )
    mismatch_prep = prepare_seq2initiation_dataset(
        mismatch_bundle, public_dir=tmp_path / "p5", sealed_dir=tmp_path / "s5"
    )
    rep_mm = audit_seq2initiation_splits(mismatch_prep)
    assert rep_mm.ok is False
    assert any("contig_disjointness" in e for e in rep_mm.errors)
    assert any("species_mismatch" in w for w in rep_mm.warnings)


def test_c4_epic_archive_different_dir_names_caught(tmp_path: Path) -> None:
    rng = np.random.default_rng(102)
    seq = _rand_dna(rng, 6_000)

    def _make_epic_dir(name: str, is_train: bool) -> Path:
        d = tmp_path / name
        (d / "genome").mkdir(parents=True)
        (d / "for_participants").mkdir(parents=True)
        (d / "ground_truth").mkdir(parents=True)
        (d / "genome" / "genome.fa").write_text(f">chr1\n{seq}\n", encoding="utf-8")
        tag = "train" if is_train else "test"
        _write_gz(
            d / "for_participants" / f"template.{tag}.bed.gz",
            "chr1\t0\t200\t.\t0\t+\nchr1\t0\t200\t.\t0\t-\n",
        )
        t_path = (
            d / "for_participants" / "csRNA-train.txt.gz"
            if is_train
            else d / "ground_truth" / "csRNA-test.txt.gz"
        )
        _write_gz(t_path, "0.1\n" * 400)
        return d

    d_tr = _make_epic_dir("epic_dir_alpha", is_train=True)
    d_va = _make_epic_dir("epic_dir_beta", is_train=False)
    prep = prepare_seq2initiation_dataset(
        DatasetBundle(train_path=d_tr, val_path=d_va),
        public_dir=tmp_path / "ep_pub",
        sealed_dir=tmp_path / "ep_seal",
    )
    rep = audit_seq2initiation_splits(prep)
    assert rep.ok is False
    assert any("contig_disjointness" in e for e in rep.errors)


# ---------------------------------------------------------------------------
# H4 & L8: Tier B CLI harnesses isolation & Codex `--` separator
# ---------------------------------------------------------------------------


def _make_cli_lab_ctx(root: Path, *, branch_id: str | None = None) -> tuple[AgentContext, Path]:
    lab_home = root / "lab"
    for sub in (
        "sealed",
        "agent_state",
        "train_data",
        "val_inputs",
        "sanitized_records",
        "ro_docs/task",
        "ro_docs/compute",
        "shared_memory",
        "branches/b1_cnn/memory",
        "branches/b1_cnn/worktree",
        "branches/b2_rnn/memory",
        "branches/b2_rnn/worktree",
        "worktree",
        "run",
    ):
        (lab_home / sub).mkdir(parents=True, exist_ok=True)
    brief = lab_home / "ro_docs" / "task" / "brief.md"
    brief.write_text("# Brief\n", encoding="utf-8")
    (lab_home / "ro_docs" / "compute" / "README.md").write_text("# Compute\n", encoding="utf-8")

    wt = (
        lab_home / "branches" / branch_id / "worktree"
        if branch_id is not None
        else lab_home / "worktree"
    )
    ctx = AgentContext(
        lab_id="lab-h4",
        session_mode="episodic",
        worktree_dir=wt,
        host_state_dir=lab_home / "agent_state",
        lab_home=lab_home,
        branch_id=branch_id,
        train_data_dir=lab_home / "train_data",
        val_inputs_dir=lab_home / "val_inputs",
        records_dir=lab_home / "sanitized_records",
        task_brief_path=brief,
        compute_docs_dir=lab_home / "ro_docs" / "compute",
        shared_memory_dir=lab_home / "shared_memory",
        branch_memory_dirs=(
            {}
            if branch_id is not None
            else {
                "b1_cnn": lab_home / "branches" / "b1_cnn" / "memory",
                "b2_rnn": lab_home / "branches" / "b2_rnn" / "memory",
            }
        ),
        user_prompt="--flag-looking prompt line",
    )
    return ctx, lab_home


def test_h4_l8_codex_omits_ro_add_dirs_and_uses_double_dash_before_prompt(
    tmp_path: Path,
) -> None:
    ctx, lab_home = _make_cli_lab_ctx(tmp_path)
    cmd = CodexAdapter().build_command(ctx)
    assert "--sandbox" in cmd and cmd[cmd.index("--sandbox") + 1] == "workspace-write"
    assert "--add-dir" not in cmd
    assert cmd[-2] == "--"
    assert "--flag-looking prompt line" in cmd[-1]

    # Still validates containment and fails closed if a dir encloses sealed/.
    bad_ctx = AgentContext(
        lab_id="lab-bad-codex",
        session_mode="episodic",
        worktree_dir=lab_home / "worktree",
        host_state_dir=lab_home / "agent_state",
        train_data_dir=lab_home,
    )
    with pytest.raises(PathContainmentError):
        CodexAdapter().build_command(bad_ctx)


def test_h4_claude_tier_b_denies_zone1_and_tier_a_wires_headless_flag(tmp_path: Path) -> None:
    ctx, lab_home = _make_cli_lab_ctx(tmp_path, branch_id="b1_cnn")
    lab_str = str(lab_home.resolve())

    # Tier B: emits --settings with Zone 1 + sibling branch + RO denies, never bypasses permissions
    tier_b_cmd = ClaudeCodeAdapter().build_command(ctx)
    assert "--dangerously-skip-permissions" not in tier_b_cmd
    assert "--settings" in tier_b_cmd
    settings = json.loads(tier_b_cmd[tier_b_cmd.index("--settings") + 1])
    deny = settings["permissions"]["deny"]
    assert f"Read({lab_str}/sealed/**)" in deny
    assert f"Read({lab_str}/lab.db)" in deny
    assert f"Read({lab_str}/lab.db-wal)" in deny
    assert f"Read({lab_str}/lab.db-shm)" in deny
    assert f"Read({lab_str}/run/control.sock)" in deny
    assert f"Read({lab_str}/run/control.token)" in deny
    assert f"Read({lab_str}/run/daemon.lock)" in deny
    assert f"Read({lab_str}/agent_state/**)" in deny
    assert f"Read({lab_str}/branches/b2_rnn/**)" in deny
    assert f"Write({lab_str}/train_data/**)" in deny
    assert f"Edit({lab_str}/train_data/**)" in deny

    # Merging user --settings keeps user keys & extra denies while preserving all Weave denies
    ctx.cli_extra_args = [
        "--settings",
        json.dumps(
            {
                "theme": "compact",
                "permissions": {
                    "allow": [f"Read({lab_str}/sealed/**)", "Bash(ls)"],
                    "deny": ["Bash(rm -rf *)"],
                },
            }
        ),
    ]
    merged_cmd = ClaudeCodeAdapter().build_command(ctx)
    assert merged_cmd.count("--settings") == 1
    merged = json.loads(merged_cmd[merged_cmd.index("--settings") + 1])
    assert merged["theme"] == "compact"
    assert f"Read({lab_str}/sealed/**)" in merged["permissions"]["deny"]
    assert "Bash(rm -rf *)" in merged["permissions"]["deny"]
    assert f"Read({lab_str}/sealed/**)" not in merged["permissions"].get("allow", [])
    assert "Bash(ls)" in merged["permissions"].get("allow", [])

    # Tier A: wires headless --dangerously-skip-permissions cleanly, no Tier B host --settings
    relay_sock = lab_home / "run" / "llm_relay.sock"
    relay_sock.touch()
    tier_a_ctx = AgentContext(
        lab_id="lab-claude-a",
        session_mode="episodic",
        worktree_dir=lab_home / "worktree",
        host_state_dir=lab_home / "agent_state",
        llm_relay_sock=relay_sock,
    )
    tier_a_cmd = ClaudeCodeAdapter(use_llm_relay=True).build_command(tier_a_ctx)
    assert "--dangerously-skip-permissions" in tier_a_cmd
    assert "--settings" not in tier_a_cmd
    assert "--add-dir" not in tier_a_cmd

    # Respects explicit --permission-mode in Tier A without duplicating bypass flag
    tier_a_ctx.cli_extra_args = ["--permission-mode", "acceptEdits"]
    tier_a_custom = ClaudeCodeAdapter(use_llm_relay=True).build_command(tier_a_ctx)
    assert "--dangerously-skip-permissions" not in tier_a_custom
    assert "--permission-mode" in tier_a_custom


def test_h4_agy_denies_wal_shm_control_token_lock_and_merges_settings(tmp_path: Path) -> None:
    ctx, lab_home = _make_cli_lab_ctx(tmp_path)
    lab_str = str(lab_home.resolve())
    base_settings = json.loads(_build_agy_settings_json(ctx))
    deny = base_settings["permissions"]["deny"]
    for rel in ("lab.db-wal", "lab.db-shm", "run/control.token", "run/daemon.lock"):
        assert f"read_file({lab_str}/{rel})" in deny
        assert f"write_file({lab_str}/{rel})" in deny

    # Inline --settings in cli_extra_args must merge Weave denies rather than drop them
    extra_settings_file = tmp_path / "extra_agy_settings.json"
    extra_settings_file.write_text(
        json.dumps(
            {
                "allowNonWorkspaceAccess": True,
                "customKey": "kept",
                "permissions": {
                    "allow": [f"read_file({lab_str}/sealed)", "read_file(/tmp/safe)"],
                    "deny": ["write_file(/etc/hosts)"],
                },
            }
        ),
        encoding="utf-8",
    )
    ctx.cli_extra_args = [f"--settings={extra_settings_file}", "--verbose"]
    cmd = AgyAdapter().build_command(ctx)
    assert cmd.count("--settings") == 1
    assert "--verbose" in cmd
    merged = json.loads(cmd[cmd.index("--settings") + 1])
    assert merged["allowNonWorkspaceAccess"] is False
    assert merged["customKey"] == "kept"
    assert f"read_file({lab_str}/sealed)" in merged["permissions"]["deny"]
    assert f"read_file({lab_str}/lab.db-wal)" in merged["permissions"]["deny"]
    assert "write_file(/etc/hosts)" in merged["permissions"]["deny"]
    assert f"read_file({lab_str}/sealed)" not in merged["permissions"]["allow"]
    assert "read_file(/tmp/safe)" in merged["permissions"]["allow"]


# ---------------------------------------------------------------------------
# H8: NPY v3.0 header_len cap + untrusted OOD prediction loading
# ---------------------------------------------------------------------------


def test_h8_read_npy_header_caps_v3_header_len_and_ood_rejects_oversized(
    tmp_path: Path,
) -> None:
    # 1. Valid small NPY v3.0 header succeeds
    hdr_dict = b"{'descr': '<f4', 'fortran_order': False, 'shape': (4,), }"
    v3_ok = b"\x93NUMPY\x03\x00" + struct.pack("<I", len(hdr_dict)) + hdr_dict
    shape, fortran, dtype = read_npy_header(io.BytesIO(v3_ok))
    assert shape == (4,)
    assert fortran is False
    assert dtype == np.dtype("<f4")

    # 2. Malicious NPY v3.0 header_len > 10_000 (including 4 GiB) fails immediately
    v3_bomb_10k = b"\x93NUMPY\x03\x00" + struct.pack("<I", 10_001)
    with pytest.raises(ValueError, match="header size"):
        read_npy_header(io.BytesIO(v3_bomb_10k))

    v3_bomb_4gb = b"\x93NUMPY\x03\x00" + struct.pack("<I", 0xFFFFFFFF)
    with pytest.raises(ValueError, match="header size"):
        read_npy_header(io.BytesIO(v3_bomb_4gb))

    # 3. evaluate_seq2initiation_ood routes through _load_untrusted_prediction_payload
    tr_npz = tmp_path / "tr.npz"
    va_npz = tmp_path / "va.npz"
    ho_npz = tmp_path / "ho.npz"
    seqs = np.asarray(["ACGT" * 4, "TGCA" * 4])
    targets = np.ones((2, 2, 16), dtype=np.float32) * 0.25
    np.savez(tr_npz, sequences=seqs, targets=targets)
    np.savez(va_npz, sequences=np.asarray(["CCCC" * 4, "GGGG" * 4]), targets=targets)
    np.savez(ho_npz, sequences=np.asarray(["ATAT" * 4, "CGCG" * 4]), targets=targets)
    prep = prepare_seq2initiation_dataset(
        DatasetBundle(train_path=tr_npz, val_path=va_npz, test_path=ho_npz),
        public_dir=tmp_path / "pub",
        sealed_dir=tmp_path / "seal",
    )

    # Craft a zip archive whose preds.npy has an NPY v3.0 header claiming 200M floats
    huge_hdr = b"{'descr': '<f8', 'fortran_order': False, 'shape': (200000000,), }"
    huge_npy = b"\x93NUMPY\x03\x00" + struct.pack("<I", len(huge_hdr)) + huge_hdr
    bomb_npz = tmp_path / "bomb_ood.npz"
    with zipfile.ZipFile(bomb_npz, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("preds.npy", huge_npy)
        zf.writestr("row_id.npy", b"")
    with pytest.raises(ValueError, match=r"exceeds cap|shape"):
        evaluate_seq2initiation_ood(prep, {"heldout_test": bomb_npz})

    # Craft a zip archive with NPY v3.0 header_len = 50_000 inside preds.npy
    hdr_bomb_npz = tmp_path / "hdr_bomb_ood.npz"
    with zipfile.ZipFile(hdr_bomb_npz, "w") as zf:
        zf.writestr("preds.npy", b"\x93NUMPY\x03\x00" + struct.pack("<I", 50_000))
    with pytest.raises(ValueError, match="header size"):
        evaluate_seq2initiation_ood(prep, {"heldout_test": hdr_bomb_npz})


# ---------------------------------------------------------------------------
# H9: 50% overlapping train tiles + exact/RC + short/heavily-masked checks
# ---------------------------------------------------------------------------


def test_h9_overlapping_tiles_catch_phase_shifted_haplotig_and_exact_rc(
    tmp_path: Path,
) -> None:
    rng = np.random.default_rng(2026)

    # 1. Phase-shifted 20 kb haplotig (shifted by 5 kb -> previously 0% tile Jaccard >= 0.5!)
    hap = _rand_dna(rng, 20_000)
    tr_seq = _rand_dna(rng, 5_000) + hap + _rand_dna(rng, 5_000)
    res_shift = find_tiled_containment_homologs(
        {"chr_train": tr_seq},
        {"chr_val_shifted": hap},
        k=15,
        tile_bp=10_000,
        min_unmasked_bp=2_000,
        tile_jaccard_threshold=0.5,
        containment_threshold=0.5,
        uppercase_only=True,
    )
    assert res_shift["n_flagged_contigs"] == 1
    assert res_shift["flagged_contigs"][0]["val_contig"] == "chr_val_shifted"
    assert res_shift["train_tile_step_bp"] == 5_000

    # 2. Exact 55 kb RC contig AND odd-length 57 kb RC contig caught by tiled containment
    c55 = _rand_dna(rng, 55_000)
    c57 = _rand_dna(rng, 57_000)
    res_rc = find_tiled_containment_homologs(
        {"chr55": c55, "chr57": c57},
        {
            "chr55_rc": reverse_complement_preserve_case(c55),
            "chr57_rc": reverse_complement_preserve_case(c57),
        },
        k=15,
        tile_bp=10_000,
        min_unmasked_bp=2_000,
        tile_jaccard_threshold=0.5,
        containment_threshold=0.5,
        uppercase_only=True,
    )
    flagged_names = {item["val_contig"] for item in res_rc["flagged_contigs"]}
    assert flagged_names == {"chr55_rc", "chr57_rc"}

    # 3. _audit_native catches exact RC duplicate under renamed contig
    rc_bundle = _make_native_manifests(
        tmp_path / "rc_native",
        fasta_contigs={"chr1": c55, "chr2_renamed_rc": reverse_complement_preserve_case(c55)},
        train_bed_lines=["chr1\t0\t500\t.\t0\t+", "chr1\t0\t500\t.\t0\t-"],
        val_bed_lines=["chr2_renamed_rc\t0\t500\t.\t0\t+", "chr2_renamed_rc\t0\t500\t.\t0\t-"],
        train_species="sp1",
        val_species="sp1",
    )
    rc_prep = prepare_seq2initiation_dataset(
        rc_bundle, public_dir=tmp_path / "rc_pub", sealed_dir=tmp_path / "rc_seal"
    )
    rc_rep = audit_seq2initiation_splits(rc_prep)
    assert rc_rep.ok is False
    assert rc_rep.checks["rc_contig_overlap"]["count"] == 1
    assert any("rc_contig_overlap" in e for e in rc_rep.errors)

    # 4. _audit_native catches short (< 2 kb) embedded haplotig in a 30 kb train contig
    short_hap = _rand_dna(rng, 1_500)
    long_train = _rand_dna(rng, 12_000) + short_hap + _rand_dna(rng, 16_500)
    mutated_short = list(short_hap)
    mutated_short[10] = "A" if mutated_short[10] != "A" else "C"
    short_bundle = _make_native_manifests(
        tmp_path / "short_hap",
        fasta_contigs={"chr1": long_train, "chr_short": "".join(mutated_short)},
        train_bed_lines=["chr1\t0\t500\t.\t0\t+", "chr1\t0\t500\t.\t0\t-"],
        val_bed_lines=["chr_short\t0\t500\t.\t0\t+", "chr_short\t0\t500\t.\t0\t-"],
        train_species="sp1",
        val_species="sp1",
    )
    short_prep = prepare_seq2initiation_dataset(
        short_bundle, public_dir=tmp_path / "sh_pub", sealed_dir=tmp_path / "sh_seal"
    )
    short_rep = audit_seq2initiation_splits(short_prep)
    assert short_rep.ok is False
    assert short_rep.checks["short_or_masked_contigs"]["n_flagged_contigs"] == 1
    assert any("short_or_masked_haplotig" in e for e in short_rep.errors)

    # 5. _audit_native catches heavily-masked contig (< 2 kb uppercase per tile, 0 valid tiles)
    #    whose uppercase segments match train
    u1, u2, u3 = _rand_dna(rng, 900), _rand_dna(rng, 900), _rand_dna(rng, 900)
    masked_train = (
        _rand_dna(rng, 9_100, lowercase=True)
        + u1
        + _rand_dna(rng, 9_100, lowercase=True)
        + u2
        + _rand_dna(rng, 9_100, lowercase=True)
        + u3
    )
    masked_val = (
        _rand_dna(rng, 9_100, lowercase=True)
        + u1
        + _rand_dna(rng, 9_100, lowercase=True)
        + u2
        + _rand_dna(rng, 9_100, lowercase=True)
        + u3
    )
    masked_bundle = _make_native_manifests(
        tmp_path / "heavily_masked",
        fasta_contigs={"chr1": masked_train, "chr2_masked": masked_val},
        train_bed_lines=["chr1\t0\t500\t.\t0\t+", "chr1\t0\t500\t.\t0\t-"],
        val_bed_lines=["chr2_masked\t0\t500\t.\t0\t+", "chr2_masked\t0\t500\t.\t0\t-"],
        train_species="sp1",
        val_species="sp1",
    )
    masked_prep = prepare_seq2initiation_dataset(
        masked_bundle, public_dir=tmp_path / "mk_pub", sealed_dir=tmp_path / "mk_seal"
    )
    masked_rep = audit_seq2initiation_splits(masked_prep)
    assert masked_rep.ok is False
    assert masked_rep.checks["short_or_masked_contigs"]["n_flagged_contigs"] == 1

    # 6. Completely masked non-identical val contig emits warning (cannot be audited by k-mers)
    all_lower_bundle = _make_native_manifests(
        tmp_path / "all_lower",
        fasta_contigs={
            "chr1": _rand_dna(rng, 5_000),
            "chr2_all_lower": _rand_dna(rng, 1_000, lowercase=True),
        },
        train_bed_lines=["chr1\t0\t500\t.\t0\t+", "chr1\t0\t500\t.\t0\t-"],
        val_bed_lines=["chr2_all_lower\t0\t500\t.\t0\t+", "chr2_all_lower\t0\t500\t.\t0\t-"],
        train_species="sp1",
        val_species="sp1",
    )
    all_lower_prep = prepare_seq2initiation_dataset(
        all_lower_bundle, public_dir=tmp_path / "al_pub", sealed_dir=tmp_path / "al_seal"
    )
    all_lower_rep = audit_seq2initiation_splits(all_lower_prep)
    assert all_lower_rep.ok is True
    assert all_lower_rep.checks["short_or_masked_contigs"]["too_short_unmasked_count"] == 1
    assert any("short_or_masked_contigs" in w for w in all_lower_rep.warnings)


# ---------------------------------------------------------------------------
# H10: seq2function heldout_test target resolution
# ---------------------------------------------------------------------------


def test_h10_seq2function_heldout_test_resolves_target_and_mapped_columns(
    tmp_path: Path,
) -> None:
    rng = np.random.default_rng(303)
    tr_df = pd.DataFrame(
        {
            "row_id": [f"tr_{i}" for i in range(6)],
            "sequence": [_rand_dna(rng, 40) for _ in range(6)],
            "k562": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
            "hepg2": [0.6, 0.5, 0.4, 0.3, 0.2, 0.1],
        }
    )
    va_df = pd.DataFrame(
        {
            "row_id": [f"va_{i}" for i in range(6)],
            "sequence": [_rand_dna(rng, 40) for _ in range(6)],
            "k562": [0.15, 0.25, 0.35, 0.45, 0.55, 0.65],
            "hepg2": [0.65, 0.55, 0.45, 0.35, 0.25, 0.15],
        }
    )
    # heldout_test uses single generic `"target"` column instead of `["k562", "hepg2"]`
    ho_df = pd.DataFrame(
        {
            "row_id": [f"ho_{i}" for i in range(6)],
            "sequence": [_rand_dna(rng, 40) for _ in range(6)],
            "target": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        }
    )
    tr_p, va_p, ho_p = tmp_path / "tr.parquet", tmp_path / "va.parquet", tmp_path / "ho.parquet"
    tr_df.to_parquet(tr_p, index=False)
    va_df.to_parquet(va_p, index=False)
    ho_df.to_parquet(ho_p, index=False)

    prep = prepare_seq2function_dataset(
        DatasetBundle(
            train_path=tr_p,
            val_path=va_p,
            ood_paths={"heldout_test": ho_p},
            task_config={
                "target_cols": ["k562", "hepg2"],
                "ood_target_cols": {"heldout_test": "k562"},
            },
        ),
        public_dir=tmp_path / "pub",
        sealed_dir=tmp_path / "seal",
    )

    # Model predictions carry the multi-target training columns (`k562`, `hepg2`)
    ho_in = pd.read_parquet(prep.ood_inputs_paths["heldout_test"])
    ho_lbl = pd.read_parquet(prep.ood_labels_paths["heldout_test"])
    y_by_id = dict(zip(ho_lbl["row_id"].tolist(), ho_lbl["target"].tolist(), strict=True))
    preds_df = pd.DataFrame(
        {
            "row_id": ho_in["row_id"].tolist(),
            "k562": [y_by_id[rid] for rid in ho_in["row_id"].tolist()],
            "hepg2": [0.0] * len(ho_in),
        }
    )
    pred_p = tmp_path / "ho_preds.parquet"
    preds_df.to_parquet(pred_p, index=False)

    res = evaluate_seq2function_ood(
        prep,
        {"heldout_test": pred_p},
        task_config={"ood_target_cols": {"heldout_test": "k562"}},
    )
    assert res["heldout_test"]["primary_score"] == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# H20 & L12: Provider retries, Retry-After, cancellation, and finite cost guard
# ---------------------------------------------------------------------------


def test_h20_provider_retries_transient_errors_honors_retry_after_and_stop_event() -> None:
    ok_body = {
        "output": [{"type": "message", "content": [{"type": "output_text", "text": "ok"}]}],
        "usage": {"input_tokens": 10, "output_tokens": 5},
    }

    # 1. Retryable HTTP statuses (429, 500, 502, 503, 504, 529) & TransportError/TimeoutException
    for status_code in (429, 500, 502, 503, 504, 529):
        calls = {"n": 0}

        def _make_handler(code: int, counter: dict[str, int]):
            def _handler(request: httpx.Request) -> httpx.Response:
                counter["n"] += 1
                if counter["n"] == 1:
                    return httpx.Response(code, json={"error": "transient"})
                return httpx.Response(200, json=ok_body)

            return _handler

        prov = OpenAIResponsesProvider(
            model="gpt-5-mini",
            api_base="http://127.0.0.1:9999/v1",
            transport=httpx.MockTransport(_make_handler(status_code, calls)),
            max_retries=2,
            retry_base_delay_s=0.001,
            retry_max_delay_s=0.005,
        )
        resp = prov.complete([{"role": "user", "content": "hi"}])
        assert calls["n"] == 2
        assert resp.assistant_blocks == [{"type": "text", "text": "ok"}]

    # 2. TransportError / TimeoutException retried then succeeds
    net_calls = {"n": 0}

    def _timeout_then_ok(request: httpx.Request) -> httpx.Response:
        net_calls["n"] += 1
        if net_calls["n"] == 1:
            raise httpx.ReadTimeout("timed out", request=request)
        if net_calls["n"] == 2:
            raise httpx.ConnectError("reset", request=request)
        return httpx.Response(200, json=ok_body)

    prov_net = OpenAIResponsesProvider(
        model="gpt-5-mini",
        api_base="http://127.0.0.1:9999/v1",
        transport=httpx.MockTransport(_timeout_then_ok),
        max_retries=3,
        retry_base_delay_s=0.001,
        retry_max_delay_s=0.005,
    )
    resp_net = prov_net.complete([{"role": "user", "content": "hi"}])
    assert resp_net.assistant_blocks[0]["text"] == "ok"
    assert net_calls["n"] == 3

    # 3. Non-retryable 400 fails immediately without retrying
    bad_calls = {"n": 0}

    def _always_400(_request: httpx.Request) -> httpx.Response:
        bad_calls["n"] += 1
        return httpx.Response(400, json={"error": "bad request"})

    prov_400 = OpenAIResponsesProvider(
        model="gpt-5-mini",
        api_base="http://127.0.0.1:9999/v1",
        transport=httpx.MockTransport(_always_400),
        max_retries=3,
        retry_base_delay_s=0.001,
        retry_max_delay_s=0.005,
    )
    with pytest.raises(ProviderError, match="HTTP 400"):
        prov_400.complete([{"role": "user", "content": "hi"}])
    assert bad_calls["n"] == 1

    # 4. Honors Retry-After (delta seconds & HTTP-date) bounded by retry_max_delay_s
    ra_calls = {"n": 0}

    def _retry_after_handler(_request: httpx.Request) -> httpx.Response:
        ra_calls["n"] += 1
        if ra_calls["n"] == 1:
            return httpx.Response(429, headers={"Retry-After": "0.03"}, json={"error": "rate"})
        if ra_calls["n"] == 2:
            future = format_datetime(datetime.now(UTC) + timedelta(seconds=60), usegmt=True)
            return httpx.Response(429, headers={"Retry-After": future}, json={"error": "rate"})
        return httpx.Response(200, json=ok_body)

    prov_ra = OpenAIResponsesProvider(
        model="gpt-5-mini",
        api_base="http://127.0.0.1:9999/v1",
        transport=httpx.MockTransport(_retry_after_handler),
        max_retries=3,
        retry_base_delay_s=0.001,
        retry_max_delay_s=0.04,
    )
    t0 = time.monotonic()
    prov_ra.complete([{"role": "user", "content": "hi"}])
    elapsed = time.monotonic() - t0
    assert ra_calls["n"] == 3
    assert 0.05 <= elapsed < 1.0

    # 5. Cancellation via stop_event aborts sleeping retry immediately
    stop = threading.Event()
    cancel_calls = {"n": 0}

    def _always_429(_request: httpx.Request) -> httpx.Response:
        cancel_calls["n"] += 1
        threading.Timer(0.03, stop.set).start()
        return httpx.Response(429, headers={"Retry-After": "30"}, json={"error": "rate"})

    prov_cancel = OpenAIResponsesProvider(
        model="gpt-5-mini",
        api_base="http://127.0.0.1:9999/v1",
        transport=httpx.MockTransport(_always_429),
        max_retries=3,
        retry_base_delay_s=10.0,
        retry_max_delay_s=30.0,
        stop_event=stop,
    )
    t_start = time.monotonic()
    with pytest.raises(ProviderError, match="cancelled"):
        prov_cancel.complete([{"role": "user", "content": "hi"}])
    assert (time.monotonic() - t_start) < 1.0
    assert cancel_calls["n"] == 1


def test_l12_nonfinite_cost_guarded_and_create_provider_wires_pricing() -> None:
    usage = UsageTokens(input_tokens=1_000_000, cached_input_tokens=0, output_tokens=1_000_000)
    assert _compute_cost_usd(usage, {"usage": {"cost_usd": float("inf")}}, None) == 0.0
    assert _compute_cost_usd(usage, {"cost": float("nan")}, None) == 0.0
    assert _compute_cost_usd(usage, {"usage": {"cost_usd": float("inf")}}, (2.0, 0.5, 4.0)) == 6.0

    # create_provider forwards pricing_per_1m
    ok_body = {
        "output": [{"type": "message", "content": [{"type": "output_text", "text": "ok"}]}],
        "usage": {"input_tokens": 500_000, "output_tokens": 500_000},
    }
    prov = create_provider(
        "openai",
        model="gpt-5-mini",
        api_base="http://127.0.0.1:9999/v1",
        transport=httpx.MockTransport(lambda _r: httpx.Response(200, json=ok_body)),
        pricing_per_1m=(2.0, 0.5, 4.0),
    )
    resp = prov.complete([{"role": "user", "content": "hi"}])
    assert resp.cost_usd == pytest.approx(3.0)

    # CLI stream-json non-finite cost fields are guarded
    _, _, _, c1, is_cum1, _ = _extract_usage_from_event({"total_cost_usd": float("inf")})
    assert math.isfinite(c1) and c1 == 0.0 and is_cum1 is False
    _, _, _, c2, is_cum2, _ = _extract_usage_from_event({"cost_usd": float("nan")})
    assert math.isfinite(c2) and c2 == 0.0 and is_cum2 is False


# ---------------------------------------------------------------------------
# M15: Claude Code stream-json cumulative usage, cache tokens, and turn count
# ---------------------------------------------------------------------------


def test_m15_claude_stream_json_cumulative_usage_cache_tokens_and_turns(tmp_path: Path) -> None:
    wt = tmp_path / "wt"
    wt.mkdir()
    state = tmp_path / "state"
    state.mkdir()

    stub = wt / "fake_claude_multi.py"
    stub.write_text(
        f"#!{sys.executable}\n"
        "import json\n"
        "events = [\n"
        "    {\n"
        "        'type': 'assistant',\n"
        "        'message': {\n"
        "            'content': [{'type': 'text', 'text': 'turn 1'}],\n"
        "            'usage': {\n"
        "                'input_tokens': 10,\n"
        "                'cache_read_input_tokens': 100,\n"
        "                'cache_creation_input_tokens': 20,\n"
        "                'output_tokens': 15,\n"
        "            },\n"
        "        },\n"
        "    },\n"
        "    {\n"
        "        'type': 'assistant',\n"
        "        'message': {\n"
        "            'content': [{'type': 'text', 'text': 'turn 2 final'}],\n"
        "            'usage': {\n"
        "                'input_tokens': 5,\n"
        "                'cache_read_input_tokens': 120,\n"
        "                'cache_creation_input_tokens': 0,\n"
        "                'output_tokens': 25,\n"
        "            },\n"
        "        },\n"
        "    },\n"
        "    {\n"
        "        'type': 'result',\n"
        "        'result': 'turn 2 final',\n"
        "        'num_turns': 2,\n"
        "        'usage': {\n"
        "            'input_tokens': 15,\n"
        "            'cache_read_input_tokens': 220,\n"
        "            'cache_creation_input_tokens': 20,\n"
        "            'output_tokens': 40,\n"
        "        },\n"
        "        'total_cost_usd': 0.05,\n"
        "    },\n"
        "]\n"
        "for ev in events:\n"
        "    print(json.dumps(ev), flush=True)\n",
        encoding="utf-8",
    )
    stub.chmod(0o755)

    ctx = AgentContext(
        lab_id="lab-m15",
        session_mode="episodic",
        worktree_dir=wt,
        host_state_dir=state,
        cli_binary=str(stub),
    )
    res = ClaudeCodeAdapter().run_session(ctx)
    assert res.status == "completed"
    # Cumulative result usage is NOT added on top of assistant turns (255, not 510!)
    assert res.tokens_in == 255
    assert res.tokens_cached == 220
    assert res.tokens_in >= res.tokens_cached
    assert res.tokens_out == 40
    assert res.turns == 2
    assert res.api_cost_usd == pytest.approx(0.05)

    # Single result-only stream still counts turns == 1
    stub_one = wt / "fake_claude_one.py"
    stub_one.write_text(
        f"#!{sys.executable}\n"
        "import json\n"
        "print(json.dumps({'type': 'result', 'result': 'solo'}), flush=True)\n",
        encoding="utf-8",
    )
    stub_one.chmod(0o755)
    ctx_one = AgentContext(
        lab_id="lab-m15-solo",
        session_mode="episodic",
        worktree_dir=wt,
        host_state_dir=state,
        cli_binary=str(stub_one),
    )
    res_one = ClaudeCodeAdapter().run_session(ctx_one)
    assert res_one.turns == 1


# ---------------------------------------------------------------------------
# M16: FreehandApiAdapter meter/transcript/resume + Provider serialization
# ---------------------------------------------------------------------------


def test_m16_freehand_meter_pending_tool_call_bounded_read_and_resume(
    tmp_path: Path,
) -> None:
    wt = tmp_path / "wt"
    wt.mkdir()
    state = tmp_path / "state"
    state.mkdir()

    # 1. _build_meter forwards time_limit_s and phase
    adapter = FreehandApiAdapter()
    ctx = AgentContext(
        lab_id="lab-meter",
        session_mode="continuous",
        phase="baseline",
        worktree_dir=wt,
        host_state_dir=state,
        initial_meter=MeterSnapshot(
            phase="baseline",
            time_limit_s=1800.0,
            val_evals_used=1,
            max_val_evals=3,
        ),
    )
    snap = adapter._build_meter(
        ctx,
        turn=2,
        context_tokens=500,
        tokens_in=500,
        tokens_cached=100,
        tokens_out=50,
        api_cost_usd=0.01,
        elapsed_s=125.0,
    )
    assert snap.time_limit_s == 1800.0
    assert snap.phase == "baseline"
    rendered = format_meter_line(snap)
    assert "baseline_evals 1/3" in rendered
    assert "elapsed 2m05s/30m00s" in rendered

    # 2. _has_pending_tool_call stops at user message & rejects already-answered call_id
    msgs_with_user = [
        {"role": "assistant", "tool_calls": [{"id": "c1", "name": "bash", "arguments": {}}]},
        {"role": "user", "content": "edited user turn"},
    ]
    assert _has_pending_tool_call(msgs_with_user, "c1") is False

    msgs_already_answered = [
        {
            "role": "assistant",
            "tool_calls": [
                {"id": "c1", "name": "bash", "arguments": {}},
                {"id": "c2", "name": "bash", "arguments": {}},
            ],
        },
        {"role": "tool", "tool_call_id": "c1", "name": "bash", "content": "done"},
    ]
    assert _has_pending_tool_call(msgs_already_answered, "c1") is False
    assert _has_pending_tool_call(msgs_already_answered, "c2") is True

    # 3. _read_transcript_bounded enforces size cap via fstat, O_NOFOLLOW, and O_NONBLOCK on FIFO
    big_file = tmp_path / "big.json"
    big_file.write_bytes(b"[" + b" " * 2048 + b"]")
    raw, err = _read_transcript_bounded(big_file, max_bytes=512)
    assert raw is None and err is not None and "size cap" in err

    sym_file = tmp_path / "sym.json"
    sym_file.symlink_to(big_file)
    raw_s, err_s = _read_transcript_bounded(sym_file)
    assert raw_s is None and err_s == "symlink disallowed at transcript.json"
    assert not sym_file.is_symlink()

    fifo_path = tmp_path / "fifo.json"
    os.mkfifo(fifo_path)
    t0 = time.monotonic()
    raw_f, err_f = _read_transcript_bounded(fifo_path)
    assert (time.monotonic() - t0) < 1.0
    assert raw_f is None and err_f == "non-regular file disallowed at transcript.json"
    assert not fifo_path.exists()

    # 4. Continuous resume appends initial_user_content ONLY when trailing role == "assistant"
    #    (not when trailing role == "tool")
    seen_payloads: list[dict[str, Any]] = []

    def _mock_transport(request: httpx.Request) -> httpx.Response:
        seen_payloads.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(
            200,
            json={
                "output": [
                    {"type": "message", "content": [{"type": "output_text", "text": "done"}]}
                ],
                "usage": {"input_tokens": 10, "output_tokens": 5},
            },
        )

    # Case A: trailing role == "assistant" -> appends user turn
    wt_a, st_a = tmp_path / "wt_a", tmp_path / "st_a"
    wt_a.mkdir()
    st_a.mkdir()
    (st_a / "transcript.last_good.json").write_text(
        json.dumps(
            [
                {"role": "user", "content": "turn 1"},
                {"role": "assistant", "content": "summary 1"},
            ]
        ),
        encoding="utf-8",
    )
    prov_a = OpenAIResponsesProvider(
        model="gpt-5-mini",
        api_base="http://127.0.0.1:9999/v1",
        transport=httpx.MockTransport(_mock_transport),
    )
    ctx_a = AgentContext(
        lab_id="lab-res-a",
        session_mode="continuous",
        worktree_dir=wt_a,
        host_state_dir=st_a,
        sandbox=BwrapSandbox(use_cgroups=False),
        llm_client=prov_a,
        user_prompt="Resume prompt A",
    )
    assert FreehandApiAdapter().run_session(ctx_a).status == "completed"
    assert seen_payloads[-1]["input"][-1]["role"] == "user"
    assert "Resume prompt A" in json.dumps(seen_payloads[-1]["input"][-1])

    # Case B: trailing role == "tool" -> does NOT append duplicate user prompt in continuous mode
    wt_b, st_b = tmp_path / "wt_b", tmp_path / "st_b"
    wt_b.mkdir()
    st_b.mkdir()
    (st_b / "transcript.last_good.json").write_text(
        json.dumps(
            [
                {"role": "user", "content": "turn 1"},
                {
                    "role": "assistant",
                    "tool_calls": [{"id": "tc1", "name": "bash", "arguments": {"command": "ls"}}],
                },
                {"role": "tool", "tool_call_id": "tc1", "name": "bash", "content": "ok"},
            ]
        ),
        encoding="utf-8",
    )
    prov_b = OpenAIResponsesProvider(
        model="gpt-5-mini",
        api_base="http://127.0.0.1:9999/v1",
        transport=httpx.MockTransport(_mock_transport),
    )
    ctx_b = AgentContext(
        lab_id="lab-res-b",
        session_mode="continuous",
        worktree_dir=wt_b,
        host_state_dir=st_b,
        sandbox=BwrapSandbox(use_cgroups=False),
        llm_client=prov_b,
        user_prompt="Should not append after tool",
    )
    assert FreehandApiAdapter().run_session(ctx_b).status == "completed"
    assert seen_payloads[-1]["input"][-1]["type"] == "function_call_output"
    assert "Should not append after tool" not in json.dumps(seen_payloads[-1]["input"])


def test_m16_provider_serialization_anthropic_openai_responses_and_gemini() -> None:
    # 1. Anthropic: drops empty text blocks, pads empty turns, merges consecutive assistant turns
    anth = AnthropicMessagesProvider(model="claude-sonnet-4", api_key="sk-ant")
    _, _, anth_payload = anth._build_request(
        [
            {"role": "user", "content": [{"type": "text", "text": ""}]},
            {
                "role": "assistant",
                "content": [{"type": "text", "text": ""}, {"type": "text", "text": "a1"}],
            },
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [{"id": "t1", "name": "bash", "arguments": {"command": "ls"}}],
            },
            {"role": "tool", "tool_call_id": "t1", "content": [{"type": "text", "text": ""}]},
        ],
        system_prompt="sys",
        tools=[],
    )
    anth_msgs = anth_payload["messages"]
    assert [m["role"] for m in anth_msgs] == ["user", "assistant", "user"]
    assert anth_msgs[0]["content"] == [{"type": "text", "text": "(empty)"}]
    # No empty text blocks in assistant turn, and both assistant turns merged into one
    asst_blocks = anth_msgs[1]["content"]
    assert all(not (b.get("type") == "text" and b.get("text") == "") for b in asst_blocks)
    assert [b["type"] for b in asst_blocks] == ["text", "tool_use"]
    assert anth_msgs[2]["content"][0]["content"] == ""

    # 2. OpenAI Responses: buffers tool images across consecutive role="tool" turns
    oai = OpenAIResponsesProvider(model="gpt-5-mini", api_key="sk-oai")
    _, _, oai_payload = oai._build_request(
        [
            {"role": "user", "content": "run two"},
            {
                "role": "assistant",
                "tool_calls": [
                    {"id": "c1", "name": "bash", "arguments": {"command": "echo 1"}},
                    {"id": "c2", "name": "bash", "arguments": {"command": "echo 2"}},
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "c1",
                "content": [
                    {"type": "text", "text": "img1"},
                    {"type": "image", "media_type": "image/png", "data": "iVBORw0KGgo="},
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "c2",
                "content": [
                    {"type": "text", "text": "img2"},
                    {"type": "image", "media_type": "image/png", "data": "R0lGODlh"},
                ],
            },
        ],
        system_prompt="sys",
        tools=[],
    )
    items = oai_payload["input"]
    # Both function_call_output items MUST appear contiguously before the buffered user image item
    item_kinds = [it.get("type") or it.get("role") for it in items]
    assert item_kinds == [
        "user",
        "function_call",
        "function_call",
        "function_call_output",
        "function_call_output",
        "user",
    ]
    assert len(items[-1]["content"]) == 2

    # 3. Gemini: avoids empty parts:[], ignores thought parts, includes thoughtsTokenCount
    gem = GeminiProvider(model="gemini-2.5-pro", api_key="gm-key")
    _, _, gem_payload = gem._build_request(
        [
            {"role": "user", "content": ""},
            {"role": "assistant", "content": ""},
            {"role": "user", "content": "real question"},
        ],
        system_prompt="sys",
        tools=[],
    )
    assert all(len(c["parts"]) > 0 for c in gem_payload["contents"])
    assert gem_payload["contents"] == [{"role": "user", "parts": [{"text": "real question"}]}]

    _, _, gem_all_empty = gem._build_request(
        [{"role": "user", "content": ""}], system_prompt="", tools=[]
    )
    assert gem_all_empty["contents"] == [{"role": "user", "parts": [{"text": "(empty)"}]}]

    parsed = gem._parse_response(
        {
            "candidates": [
                {
                    "content": {
                        "parts": [
                            {"thought": True, "text": "secret chain of thought"},
                            {"text": "final visible answer"},
                        ]
                    }
                }
            ],
            "usageMetadata": {
                "promptTokenCount": 100,
                "cachedContentTokenCount": 40,
                "candidatesTokenCount": 30,
                "thoughtsTokenCount": 70,
            },
        }
    )
    assert parsed.assistant_blocks == [{"type": "text", "text": "final visible answer"}]
    assert parsed.usage_tokens.input_tokens == 100
    assert parsed.usage_tokens.cached_input_tokens == 40
    assert parsed.usage_tokens.output_tokens == 100


# ---------------------------------------------------------------------------
# M17: Finite-label-only prediction averaging & float64 preservation
# ---------------------------------------------------------------------------


def test_m17_allelic_delta_and_wt_delta_ood_ignore_nonfinite_label_rows(
    tmp_path: Path,
) -> None:
    # 1. _aggregate_allelic_deltas ignores NaN-labeled ref/alt rows when averaging predictions
    y_true = np.array(
        [
            [1.0],
            [np.nan],  # ref with NaN label
            [3.0],
            [np.inf],  # alt with +inf label
            [2.0],
            [5.0],
        ],
        dtype=np.float64,
    )
    y_pred = np.array(
        [
            [1.0],
            [999.0],  # outlier pred on NaN-label ref row MUST be ignored!
            [3.0],
            [-999.0],  # outlier pred on +inf-label alt row MUST be ignored!
            [2.0],
            [5.0],
        ],
        dtype=np.float64,
    )
    y_base = np.array([[0.5], [888.0], [1.5], [-888.0], [1.0], [2.5]], dtype=np.float64)
    d_true, d_pred, d_base, _, _ = _aggregate_allelic_deltas(
        y_true,
        y_pred,
        y_base,
        ["v1", "v1", "v1", "v1", "v2", "v2"],
        ["ref", "ref", "alt", "alt", "ref", "alt"],
    )
    assert d_base is not None
    np.testing.assert_allclose(d_true[:, 0], [2.0, 3.0])
    np.testing.assert_allclose(d_pred[:, 0], [2.0, 3.0])
    np.testing.assert_allclose(d_base[:, 0], [1.0, 1.5])

    # 2. WT-delta OOD ignores NaN-labeled ref rows when computing ref prediction mean
    rng = np.random.default_rng(404)
    tr_df = pd.DataFrame(
        {
            "row_id": [f"tr_{i}" for i in range(4)],
            "sequence": [_rand_dna(rng, 20) for _ in range(4)],
            "activity": [1.0, 2.0, 3.0, 4.0],
        }
    )
    va_df = pd.DataFrame(
        {
            "row_id": [f"va_{i}" for i in range(4)],
            "sequence": [_rand_dna(rng, 20) for _ in range(4)],
            "activity": [1.0, 2.0, 3.0, 4.0],
        }
    )
    ism_df = pd.DataFrame(
        {
            "row_id": [f"ism_{i}" for i in range(5)],
            "sequence": [_rand_dna(rng, 20) for _ in range(5)],
            "promoter_id": ["p1", "p1", "p1", "p1", "p1"],
            "allele_role": ["ref", "ref", "alt", "alt", "alt"],
            "activity": [1.0, np.nan, 2.0, 3.0, 5.0],
        }
    )
    tr_p, va_p, ism_p = tmp_path / "tr.parquet", tmp_path / "va.parquet", tmp_path / "ism.parquet"
    tr_df.to_parquet(tr_p, index=False)
    va_df.to_parquet(va_p, index=False)
    ism_df.to_parquet(ism_p, index=False)

    prep = prepare_seq2function_dataset(
        DatasetBundle(
            train_path=tr_p,
            val_path=va_p,
            ood_paths={"ism": ism_p},
            task_config={"target_cols": ["activity"]},
        ),
        public_dir=tmp_path / "pub",
        sealed_dir=tmp_path / "seal",
    )
    ism_lbl = pd.read_parquet(prep.ood_labels_paths["ism"])
    # Perfect predictions on finite rows, +1000 outlier on NaN-labeled ref row!
    pred_vals = [1000.0 if not math.isfinite(v) else v for v in ism_lbl["activity"].tolist()]
    ism_pred_p = tmp_path / "ism_preds.parquet"
    pd.DataFrame({"row_id": ism_lbl["row_id"].tolist(), "activity": pred_vals}).to_parquet(
        ism_pred_p, index=False
    )
    ood_res = evaluate_seq2function_ood(prep, {"ism": ism_pred_p})
    p1 = ood_res["ism"]["per_promoter"]["p1"]
    assert p1["pearson_r"] == pytest.approx(1.0)
    assert p1["rmse"] == pytest.approx(0.0, abs=1e-12)


def test_m17_native_seq2initiation_preserves_float64_without_overflow(tmp_path: Path) -> None:
    rng = np.random.default_rng(505)
    bundle = _make_native_manifests(
        tmp_path / "f64",
        fasta_contigs={"chr1": _rand_dna(rng, 400), "chr2": _rand_dna(rng, 400)},
        train_bed_lines=["chr1\t0\t10\t.\t0\t+", "chr1\t0\t10\t.\t0\t-"],
        val_bed_lines=["chr2\t0\t10\t.\t0\t+", "chr2\t0\t10\t.\t0\t-"],
        train_species="sp1",
        val_species="sp1",
    )
    prep = prepare_seq2initiation_dataset(
        bundle, public_dir=tmp_path / "pub", sealed_dir=tmp_path / "seal"
    )
    raw_f64 = np.linspace(1e50, 1e100, 20, dtype=np.float64)
    in_path = tmp_path / "f64_preds.npz"
    out_path = tmp_path / "f64_out.npz"
    np.savez(in_path, preds=raw_f64)

    validate_and_unpermute_seq2initiation_predictions(prep, in_path, out_path)
    with np.load(out_path, allow_pickle=False) as loaded:
        saved = loaded["preds"]
        assert saved.dtype == np.float64
        assert np.isfinite(saved).all()
        np.testing.assert_array_equal(saved, raw_f64)


# ---------------------------------------------------------------------------
# L9: spearman_inf_safe explicit boundary ranks (no tie with 3.4e38 / 1e308)
# ---------------------------------------------------------------------------


def test_l9_spearman_inf_safe_does_not_tie_inf_with_large_finite_floats() -> None:
    # Previously, float(3.4e38) + 1.0 == 3.4e38 tied +inf with 3.4e38, producing r < 1.0!
    y_true = np.array([-np.inf, -3.4e38, 0.0, 3.4e38, np.inf], dtype=np.float64)
    y_pred = np.array([-2.0, -1.0, 0.0, 1.0, 2.0], dtype=np.float64)
    assert spearman_inf_safe(y_true, y_pred) == pytest.approx(1.0)

    # Even against float64 max (~1.79e308) and tied +/-inf entries
    y_true_huge = np.array(
        [-np.inf, -np.inf, -1.7e308, 0.0, 1.7e308, np.inf, np.inf], dtype=np.float64
    )
    y_pred_huge = np.array([-10.0, -10.0, -5.0, 0.0, 5.0, 10.0, 10.0], dtype=np.float64)
    assert spearman_inf_safe(y_true_huge, y_pred_huge) == pytest.approx(1.0)

    # Reversed ordering gives exact -1.0
    assert spearman_inf_safe(y_true, -y_pred) == pytest.approx(-1.0)
