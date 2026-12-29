/**
 * Task-agnostic Training section view:
 * - Static (non-animated) 2D Weave emblem (~306px, 1.5x scale) anchored in the center of the page
 * - Upper-right strand (`teal-sw-lower`) unwinds seamlessly up-right into the Top-Right Training
 *   curve plot (Train Loss + active local validation metric).
 * - Lower-right strand (`outer-se-top`) unwinds seamlessly down-right into the Bottom-Right
 *   Evaluation Trajectory plot (sealed `weave eval` scores across iterations).
 * - Both plots share an identical minimal, borderless `#E0E6ED` L-axis style with vertical 90-degree
 *   Y-axis labels, zero header/legend clutter, and full task-agnostic scaling.
 */

import {
  buildExactWeaveIcon,
  drawTaperedRibbon,
  drawUnwindingWeaveEmblem,
} from "./core_visual.js?v=rebuild37";

const SVG_NS = "http://www.w3.org/2000/svg";
const LOSS_COLOR = "#E99F2D";
const METRIC_COLOR = "#2AD2CB";
const AXIS_BAR_COLOR = "#E0E6ED";
const REF_COLOR = "rgba(224, 230, 237, 0.30)";
const PORTFOLIO_PALETTE = [
  "#2AD2CB",
  "#E99F2D",
  "#A78BFA",
  "#FB7185",
  "#84CC16",
  "#38BDF8",
  "#F472B6",
  "#FACC15",
];

function hexToRgba(hex, alpha) {
  const cleaned = String(hex || "").trim().replace(/^#/, "");
  if (!/^[0-9a-fA-F]{6}$/.test(cleaned)) {
    return `rgba(42, 210, 203, ${alpha})`;
  }
  const r = parseInt(cleaned.slice(0, 2), 16);
  const g = parseInt(cleaned.slice(2, 4), 16);
  const b = parseInt(cleaned.slice(4, 6), 16);
  return `rgba(${r}, ${g}, ${b}, ${alpha})`;
}

function shortBranchName(rawName, maxLen = 18) {
  const s = String(rawName || "").trim();
  if (!s) return "--";
  return s.length > maxLen ? `${s.slice(0, maxLen - 1)}.` : s;
}

function svgEl(tag, attrs = {}) {
  const node = document.createElementNS(SVG_NS, tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v !== null && v !== undefined) {
      node.setAttribute(k, String(v));
    }
  }
  return node;
}

function isFiniteNum(v) {
  return typeof v === "number" && Number.isFinite(v);
}

function niceBounds(values, padFrac = 0.14) {
  const nums = values.filter(isFiniteNum);
  if (nums.length === 0) return [0, 1];
  const lo = Math.min(...nums);
  const hi = Math.max(...nums);
  const span = hi - lo;
  if (span < 1e-12) {
    const pad = Math.abs(lo) > 0 ? Math.abs(lo) * 0.08 : 0.01;
    const minB = lo >= 0 ? Math.max(0, lo - pad) : lo - pad;
    return [minB, hi + pad];
  }
  const paddedLo = lo - span * padFrac;
  const minB = lo >= 0 ? Math.max(0, paddedLo) : paddedLo;
  return [minB, hi + span * padFrac];
}

function linearTicks(lo, hi, count = 4) {
  const out = [];
  if (count <= 1 || hi <= lo) return [lo];
  const step = (hi - lo) / (count - 1);
  for (let i = 0; i < count; i += 1) {
    out.push(lo + i * step);
  }
  return out;
}

function fmtCompactInt(n) {
  const abs = Math.abs(n);
  if (abs >= 999_950_000) {
    const v = n / 1e9;
    return `${Math.abs(v - Math.round(v)) < 0.05 ? Math.round(v) : v.toFixed(1)}B`;
  }
  if (abs >= 999_950) {
    const v = n / 1e6;
    return `${Math.abs(v - Math.round(v)) < 0.05 ? Math.round(v) : v.toFixed(1)}M`;
  }
  if (abs >= 1000) {
    const v = n / 1e3;
    return `${Math.abs(v - Math.round(v)) < 0.05 ? Math.round(v) : v.toFixed(1)}k`;
  }
  return String(Math.round(n));
}

function fmtProgressCount(n) {
  if (!isFiniteNum(n)) return "--";
  if (Math.abs(n) >= 10_000) return fmtCompactInt(n);
  return Math.round(n).toLocaleString();
}

export function computeTrainingProgressBars(training, activeJob) {
  const t = training && typeof training === "object" ? training : {};
  const xUnit = String(t.x_axis_unit || "epoch").toLowerCase();
  const xLabel = String(t.x_axis_label || (xUnit === "epoch" ? "Epoch" : "Step"));
  const isEpochParadigm = xUnit === "epoch" || xUnit === "phase";
  const jobState = activeJob && activeJob.state ? String(activeJob.state).toUpperCase() : "";
  const isActive = Boolean(t.is_active || jobState === "RUNNING");

  const curEp = isFiniteNum(t.current_epoch) ? t.current_epoch : null;
  const totEp = isFiniteNum(t.total_epochs) && t.total_epochs > 0 ? t.total_epochs : null;
  const curStep = isFiniteNum(t.current_step) ? t.current_step : null;
  const totSteps = isFiniteNum(t.total_steps) && t.total_steps > 0 ? t.total_steps : null;
  const overallPct = isFiniteNum(t.overall_progress_pct) ? t.overall_progress_pct : null;
  const epochPct = isFiniteNum(t.epoch_progress_pct) ? t.epoch_progress_pct : null;

  const hasEpoch = isEpochParadigm && (curEp !== null || totEp !== null);
  const hasStep = curStep !== null || totSteps !== null;

  function buildEpochBar() {
    if (curEp !== null && totEp !== null) {
      const pct =
        overallPct !== null
          ? Math.min(100, Math.max(0, overallPct))
          : Math.min(100, Math.max(0, (curEp / totEp) * 100));
      return {
        labelText: `${xLabel} (${fmtProgressCount(curEp)}/${fmtProgressCount(totEp)})`,
        value: pct,
        max: 100,
        indeterminate: false,
        tone: "primary",
      };
    }
    if (curEp !== null) {
      const labelText = `${xLabel} (${fmtProgressCount(curEp)}/--)`;
      if (isActive) {
        return { labelText, value: null, max: 1, indeterminate: true, tone: "primary" };
      }
      if (jobState === "SUCCEEDED") {
        return { labelText, value: 1, max: 1, indeterminate: false, tone: "primary" };
      }
      if (!hasStep && epochPct !== null) {
        return {
          labelText,
          value: Math.min(100, Math.max(0, epochPct)),
          max: 100,
          indeterminate: false,
          tone: "primary",
        };
      }
      return { labelText, value: 0, max: 1, indeterminate: false, tone: "primary" };
    }
    const labelText = `${xLabel} (--/${fmtProgressCount(totEp)})`;
    if (isActive) {
      return { labelText, value: null, max: 1, indeterminate: true, tone: "primary" };
    }
    return { labelText, value: 0, max: totEp, indeterminate: false, tone: "primary" };
  }

  function buildStepBar(unitLbl, tone) {
    if (curStep !== null && totSteps !== null) {
      return {
        labelText: `${unitLbl} (${fmtProgressCount(curStep)}/${fmtProgressCount(totSteps)})`,
        value: Math.min(totSteps, Math.max(0, curStep)),
        max: totSteps,
        indeterminate: false,
        tone,
      };
    }
    if (curStep !== null) {
      const labelText = `${unitLbl} (${fmtProgressCount(curStep)}/--)`;
      if (isActive) {
        return { labelText, value: null, max: 1, indeterminate: true, tone };
      }
      if (epochPct !== null) {
        return {
          labelText,
          value: Math.min(100, Math.max(0, epochPct)),
          max: 100,
          indeterminate: false,
          tone,
        };
      }
      if (jobState === "SUCCEEDED") {
        return { labelText, value: 1, max: 1, indeterminate: false, tone };
      }
      return { labelText, value: 0, max: 1, indeterminate: false, tone };
    }
    const labelText = `${unitLbl} (--/${fmtProgressCount(totSteps)})`;
    if (isActive) {
      return { labelText, value: null, max: 1, indeterminate: true, tone };
    }
    return { labelText, value: 0, max: totSteps, indeterminate: false, tone };
  }

  // 1. Both Epoch/Phase AND Step present -> 2-bar stack: blue (Epoch/Phase) + orange (Step)
  if (hasEpoch && hasStep) {
    return [buildEpochBar(), buildStepBar("Step", "secondary")];
  }

  // 2. Epoch/Phase only -> single blue bar
  if (hasEpoch) {
    return [buildEpochBar()];
  }

  // 3. Step / Round / Iter / Timestep only -> single blue bar (primary color)
  if (hasStep) {
    const unitLbl = isEpochParadigm ? "Step" : xLabel;
    return [buildStepBar(unitLbl, "primary")];
  }

  // 4. Waiting for first training telemetry point (active vs idle) -> single blue bar
  const labelText = `${xLabel} (--/--)`;
  if (isActive) {
    return [{ labelText, value: null, max: 1, indeterminate: true, tone: "primary" }];
  }
  return [{ labelText, value: 0, max: 1, indeterminate: false, tone: "primary" }];
}

export function computePrimaryProgressState(training, activeJob) {
  return computeTrainingProgressBars(training, activeJob)[0];
}

export function computeActiveModelLabel(live) {
  const lv = live && typeof live === "object" ? live : null;
  const tr = lv && lv.training && typeof lv.training === "object" ? lv.training : null;
  const br = lv && lv.briefing && typeof lv.briefing === "object" ? lv.briefing : null;

  const raw =
    (tr && typeof tr.model_name === "string" && tr.model_name.trim()) ||
    (br && typeof br.model_name === "string" && br.model_name.trim()) ||
    (tr && typeof tr.architecture_hint === "string" && tr.architecture_hint.trim()) ||
    (br && typeof br.architecture_hint === "string" && br.architecture_hint.trim()) ||
    "";

  if (!raw) return "MODEL: --";
  const upper = raw.toUpperCase();
  const display = upper.length > 36 ? `${upper.slice(0, 35)}...` : upper;
  return `MODEL: ${display}`;
}

export function computeEvaluationsProgressState(summary, live, ledger) {
  const s = summary && typeof summary === "object" ? summary : null;
  const l = live && typeof live === "object" ? live : null;
  const g = ledger && typeof ledger === "object" ? ledger : null;
  const phase = String((l && l.phase) || (s && s.phase) || "research").toLowerCase();

  if (phase === "baseline" && s) {
    const bUsed = isFiniteNum(s.baseline_evals_used) ? s.baseline_evals_used : null;
    const bMax =
      isFiniteNum(s.baseline_max_evals) && s.baseline_max_evals > 0
        ? s.baseline_max_evals
        : s.policy && isFiniteNum(s.policy.baseline_max_evals) && s.policy.baseline_max_evals > 0
          ? s.policy.baseline_max_evals
          : null;
    if (bUsed !== null && bMax !== null) {
      return {
        labelText: `Baseline Evals (${fmtProgressCount(bUsed)}/${fmtProgressCount(bMax)})`,
        value: Math.min(bMax, Math.max(0, bUsed)),
        max: bMax,
        indeterminate: false,
      };
    }
  }

  let used = s && isFiniteNum(s.val_evals_used) ? s.val_evals_used : null;
  if (used === null && g && Array.isArray(g.evals)) {
    used = g.evals.filter((ev) => !ev || String(ev.phase || "research") !== "baseline").length;
  }

  let total =
    s && isFiniteNum(s.max_val_evals) && s.max_val_evals > 0
      ? s.max_val_evals
      : s && s.policy && isFiniteNum(s.policy.max_val_evals) && s.policy.max_val_evals > 0
        ? s.policy.max_val_evals
        : null;

  if (used !== null && total !== null) {
    return {
      labelText: `Evaluations (${fmtProgressCount(used)}/${fmtProgressCount(total)})`,
      value: Math.min(total, Math.max(0, used)),
      max: total,
      indeterminate: false,
    };
  }
  if (used !== null) {
    return {
      labelText: `Evaluations (${fmtProgressCount(used)}/--)`,
      value: 0,
      max: 1,
      indeterminate: false,
    };
  }
  return {
    labelText: "Evaluations (--/--)",
    value: 0,
    max: 1,
    indeterminate: false,
  };
}

function extractTrainingPoints(training, fallbackMetricLabel) {
  const t = training && typeof training === "object" ? training : {};
  const xUnit = String(t.x_axis_unit || "epoch").toLowerCase();
  const xLabel = String(t.x_axis_label || (xUnit === "epoch" ? "Epoch" : "Step"));
  const fullMetricLabel = t.latest_val_label || t.primary_metric || fallbackMetricLabel || "val metric";

  const stepPoints = Array.isArray(t.step_points) ? t.step_points : [];
  const epochPoints = Array.isArray(t.epoch_points) ? t.epoch_points : [];
  const rawValPoints = Array.isArray(t.val_points) ? t.val_points : [];

  const lossSeries = [];
  const epochsWithStepLoss = new Set();
  let minStepLossX = Infinity;
  let maxStepLossX = -Infinity;
  for (const sp of stepPoints) {
    if (sp && isFiniteNum(sp.progress_x) && isFiniteNum(sp.loss)) {
      minStepLossX = Math.min(minStepLossX, sp.progress_x);
      maxStepLossX = Math.max(maxStepLossX, sp.progress_x);
      if (isFiniteNum(sp.epoch)) {
        epochsWithStepLoss.add(sp.epoch);
      }
      lossSeries.push({
        x: sp.progress_x,
        loss: sp.loss,
        epoch: isFiniteNum(sp.epoch) ? sp.epoch : null,
        phaseLabel: sp.phase_label || null,
        step: isFiniteNum(sp.step) ? sp.step : null,
        totalSteps: isFiniteNum(sp.total_steps) ? sp.total_steps : null,
        lr: isFiniteNum(sp.lr) ? sp.lr : null,
        rate: sp.rate || null,
        isSummary: false,
      });
    }
  }
  const epochLossPts = [];
  for (const ep of epochPoints) {
    if (!ep) continue;
    const epX = isFiniteNum(ep.progress_x) ? ep.progress_x : ep.epoch;
    if (isFiniteNum(epX) && isFiniteNum(ep.loss)) {
      const pt = {
        x: epX,
        loss: ep.loss,
        epoch: isFiniteNum(ep.epoch) ? ep.epoch : null,
        phaseLabel: ep.phase_label || null,
        step: null,
        totalSteps: null,
        lr: null,
        rate: null,
        isSummary: true,
      };
      epochLossPts.push(pt);
      if (
        lossSeries.length > 0 &&
        ((pt.epoch !== null && !epochsWithStepLoss.has(pt.epoch)) ||
          epX < minStepLossX - 0.05 ||
          epX > maxStepLossX + 0.05)
      ) {
        lossSeries.push(pt);
      }
    }
  }
  if (lossSeries.length > 1) {
    lossSeries.sort((a, b) => a.x - b.x);
  }
  const lossPts = lossSeries.length > 0 ? lossSeries : epochLossPts;

  const metricPts = [];
  if (rawValPoints.length > 0) {
    for (const vp of rawValPoints) {
      if (vp && isFiniteNum(vp.x) && isFiniteNum(vp.val_score)) {
        metricPts.push({
          x: vp.x,
          val: vp.val_score,
          loss: isFiniteNum(vp.loss) ? vp.loss : null,
          epoch: isFiniteNum(vp.epoch) ? vp.epoch : null,
          phaseLabel: vp.phase_label || null,
          step: isFiniteNum(vp.step) ? vp.step : null,
          totalSteps: null,
          trS: isFiniteNum(vp.tr_s) ? vp.tr_s : null,
          valLabel: vp.val_label || fullMetricLabel,
        });
      }
    }
  } else {
    for (const ep of epochPoints) {
      if (!ep) continue;
      const epX = isFiniteNum(ep.progress_x) ? ep.progress_x : ep.epoch;
      if (isFiniteNum(epX) && isFiniteNum(ep.val_score)) {
        metricPts.push({
          x: epX,
          val: ep.val_score,
          loss: isFiniteNum(ep.loss) ? ep.loss : null,
          epoch: isFiniteNum(ep.epoch) ? ep.epoch : null,
          phaseLabel: ep.phase_label || null,
          step: null,
          totalSteps: null,
          trS: isFiniteNum(ep.tr_s) ? ep.tr_s : null,
          valLabel: ep.val_label || fullMetricLabel,
        });
      }
    }
  }
  if (metricPts.length > 1) {
    metricPts.sort((a, b) => a.x - b.x);
  }

  return { lossPts, metricPts, xUnit, xLabel, fullMetricLabel };
}

function indexDecisionsByEvalId(rawDecisions) {
  const decisionByEvalId = new Map();
  for (const dec of rawDecisions) {
    if (!dec || !Number.isInteger(dec.eval_id)) continue;
    const eid = dec.eval_id;
    const prev = decisionByEvalId.get(eid);
    if (!prev) {
      decisionByEvalId.set(eid, dec);
      continue;
    }
    const prevPromoted = Boolean(prev.promoted);
    const currPromoted = Boolean(dec.promoted);
    const prevAction = prev.action ? String(prev.action).toLowerCase() : "";
    const currAction = dec.action ? String(dec.action).toLowerCase() : "";
    if (currPromoted && !prevPromoted) {
      decisionByEvalId.set(eid, dec);
    } else if (
      (prevPromoted && !currPromoted) ||
      (prevAction !== "stop" && currAction === "stop")
    ) {
      continue;
    } else {
      decisionByEvalId.set(eid, dec);
    }
  }
  return decisionByEvalId;
}

export function isPortfolioMode(live, ledger) {
  const lv = live && typeof live === "object" ? live : null;
  const pf = lv && lv.portfolio && typeof lv.portfolio === "object" ? lv.portfolio : null;
  if (pf && pf.enabled && Array.isArray(pf.branches) && pf.branches.length > 1) {
    return true;
  }
  const led = ledger && typeof ledger === "object" ? ledger : null;
  if (led && Array.isArray(led.evals)) {
    const distinctBranches = new Set();
    for (const ev of led.evals) {
      if (ev && typeof ev.branch_id === "string" && ev.branch_id.trim()) {
        distinctBranches.add(ev.branch_id.trim());
        if (distinctBranches.size > 1) return true;
      }
    }
  }
  return false;
}

export function buildPortfolioTrainingSeries(live, options = {}) {
  const lv = live && typeof live === "object" ? live : null;
  const pf = lv && lv.portfolio && typeof lv.portfolio === "object" ? lv.portfolio : null;
  const rawBranches = pf && Array.isArray(pf.branches) ? pf.branches : [];
  const palette =
    pf && Array.isArray(pf.palette) && pf.palette.length > 0 ? pf.palette : PORTFOLIO_PALETTE;

  const rawMode = String(options && options.metricMode ? options.metricMode : "both").toLowerCase();
  const metricMode = rawMode === "metric" || rawMode === "loss" ? rawMode : "both";
  const showLoss = metricMode === "both" || metricMode === "loss";
  const showMetric = metricMode === "both" || metricMode === "metric";

  const selectedBranchId =
    options && typeof options.selectedBranchId === "string" && options.selectedBranchId.trim()
      ? options.selectedBranchId.trim()
      : null;
  const hoveredBranchId =
    options && typeof options.hoveredBranchId === "string" && options.hoveredBranchId.trim()
      ? options.hoveredBranchId.trim()
      : null;
  const focusBranchId = hoveredBranchId || selectedBranchId || null;

  const fallbackMetric =
    (lv && lv.training && (lv.training.latest_val_label || lv.training.primary_metric)) ||
    "val metric";

  const ordered = [...rawBranches].sort((a, b) => {
    const sa = a && isFiniteNum(a.color_slot) ? a.color_slot : 999;
    const sb = b && isFiniteNum(b.color_slot) ? b.color_slot : 999;
    if (sa !== sb) return sa - sb;
    return String((a && a.branch_id) || "").localeCompare(String((b && b.branch_id) || ""));
  });

  const series = [];
  const allXs = [];
  const allLossVals = [];
  const allMetricVals = [];

  ordered.forEach((b, idx) => {
    if (!b || !b.branch_id) return;
    const branchId = String(b.branch_id);
    const displayName = String(b.display_name || branchId);
    const family = String(b.architecture_family || "");
    const state = String(b.state || "pending").toLowerCase();
    const slot = isFiniteNum(b.color_slot) ? b.color_slot : idx;
    const colorHex =
      typeof b.color_hex === "string" && b.color_hex.trim()
        ? b.color_hex.trim()
        : palette[slot % palette.length];
    const tr = b.training && typeof b.training === "object" ? b.training : {};
    const extracted = extractTrainingPoints(tr, fallbackMetric);

    const jobState =
      b.active_job && b.active_job.state ? String(b.active_job.state).toUpperCase() : "";
    const isPruned = state === "pruned";
    const isActive = !isPruned && Boolean(tr.is_active || jobState === "RUNNING" || state === "active");
    const isFocused = focusBranchId !== null && branchId === focusBranchId;
    const isDimmed = focusBranchId !== null ? branchId !== focusBranchId : isPruned;

    const lossPts = showLoss ? extracted.lossPts : [];
    const metricPts = showMetric ? extracted.metricPts : [];

    for (const lp of lossPts) {
      allXs.push(lp.x);
      allLossVals.push(lp.loss);
    }
    for (const mp of metricPts) {
      allXs.push(mp.x);
      allMetricVals.push(mp.val);
    }

    series.push({
      branchId,
      displayName,
      family,
      state,
      colorHex,
      isActive,
      isPruned,
      isFocused,
      isDimmed,
      lossPts,
      metricPts,
      xUnit: extracted.xUnit,
      xLabel: extracted.xLabel,
    });
  });

  const refSeries =
    series.find((s) => s.isFocused && (s.lossPts.length > 0 || s.metricPts.length > 0)) ||
    series.find((s) => s.lossPts.length > 0 || s.metricPts.length > 0) ||
    series[0] ||
    null;
  const xUnit = refSeries ? refSeries.xUnit : "epoch";
  const xLabel = refSeries ? refSeries.xLabel : "Epoch";

  const minXRaw = allXs.length > 0 ? Math.min(...allXs) : 0;
  const maxXRaw = allXs.length > 0 ? Math.max(...allXs) : 2;
  const spanX = Math.max(0, maxXRaw - minXRaw);
  const isEpochLike =
    xUnit === "epoch" || xUnit === "phase" || xUnit === "fold" || xUnit === "trial";
  let xMin;
  if (minXRaw < 0) {
    xMin = minXRaw;
  } else if (spanX > 0 && minXRaw > spanX * 2.5) {
    xMin = Math.max(0, minXRaw - (isEpochLike ? 0.25 : spanX * 0.08));
  } else {
    xMin = 0;
  }
  const xPad = isEpochLike ? 0.25 : Math.max(1, (maxXRaw - xMin) * 0.08);
  const xMax = Math.max(xMin + (isEpochLike ? 2.15 : 10), maxXRaw + xPad);

  const lossBounds = allLossVals.length > 0 ? niceBounds(allLossVals, 0.14) : null;
  const metricBounds = allMetricVals.length > 0 ? niceBounds(allMetricVals, 0.22) : null;

  return {
    metricMode,
    selectedBranchId,
    focusBranchId,
    xUnit,
    xLabel,
    xMin,
    xMax,
    lossBounds,
    metricBounds,
    hasLoss: allLossVals.length > 0,
    hasMetric: allMetricVals.length > 0,
    series,
  };
}

export function buildPortfolioEvalSeries(ledger, live, options = {}) {
  const led = ledger && typeof ledger === "object" ? ledger : null;
  const lv = live && typeof live === "object" ? live : null;
  const pf = lv && lv.portfolio && typeof lv.portfolio === "object" ? lv.portfolio : null;
  const palette =
    pf && Array.isArray(pf.palette) && pf.palette.length > 0 ? pf.palette : PORTFOLIO_PALETTE;

  const selectedBranchId =
    options && typeof options.selectedBranchId === "string" && options.selectedBranchId.trim()
      ? options.selectedBranchId.trim()
      : null;
  const hoveredBranchId =
    options && typeof options.hoveredBranchId === "string" && options.hoveredBranchId.trim()
      ? options.hoveredBranchId.trim()
      : null;
  const focusBranchId = hoveredBranchId || selectedBranchId || null;

  const rawEvals = led && Array.isArray(led.evals) ? led.evals : [];
  const rawDecisions = led && Array.isArray(led.decisions) ? led.decisions : [];
  const decisionByEvalId = indexDecisionsByEvalId(rawDecisions);

  let higherIsBetter = true;
  if (options && typeof options.higherIsBetter === "boolean") {
    higherIsBetter = options.higherIsBetter;
  } else if (lv && lv.training && typeof lv.training.higher_is_better === "boolean") {
    higherIsBetter = lv.training.higher_is_better;
  } else if (rawEvals.length > 0 && typeof rawEvals[0].higher_is_better === "boolean") {
    higherIsBetter = rawEvals[0].higher_is_better;
  }

  const branchMeta = new Map();
  const liveBranches = pf && Array.isArray(pf.branches) ? pf.branches : [];
  const ledgerBranches = led && Array.isArray(led.branches) ? led.branches : [];

  function registerBranchMeta(b, fallbackSlot) {
    if (!b || !b.branch_id) return;
    const bid = String(b.branch_id);
    const existing = branchMeta.get(bid);
    const slot = isFiniteNum(b.color_slot)
      ? b.color_slot
      : existing && isFiniteNum(existing.colorSlot)
        ? existing.colorSlot
        : fallbackSlot;
    branchMeta.set(bid, {
      branchId: bid,
      displayName: String(b.display_name || (existing && existing.displayName) || bid),
      family: String(b.architecture_family || (existing && existing.family) || ""),
      state: String(b.state || (existing && existing.state) || "active").toLowerCase(),
      colorSlot: slot,
      colorHex:
        (typeof b.color_hex === "string" && b.color_hex.trim()) ||
        (existing && existing.colorHex) ||
        palette[slot % palette.length],
    });
  }

  ledgerBranches.forEach((b, i) => registerBranchMeta(b, i));
  liveBranches.forEach((b, i) => registerBranchMeta(b, i));

  const grouped = new Map();
  const allPoints = [];
  let globalBestEvalId = null;
  let globalBestScore = null;
  let nextFallbackSlot = branchMeta.size;

  for (const ev of rawEvals) {
    if (!ev || ev.redacted || !isFiniteNum(ev.primary_score)) continue;
    const eid = isFiniteNum(ev.eval_id) ? ev.eval_id : allPoints.length + 1;
    const dec = decisionByEvalId.get(eid) || null;
    const score = ev.primary_score;

    if (
      globalBestScore === null ||
      (higherIsBetter ? score > globalBestScore : score < globalBestScore)
    ) {
      globalBestScore = score;
      globalBestEvalId = eid;
    }

    const rawBid = typeof ev.branch_id === "string" && ev.branch_id.trim() ? ev.branch_id.trim() : null;
    const groupKey = rawBid || "__shared__";
    if (rawBid && !branchMeta.has(rawBid)) {
      const slot = nextFallbackSlot++;
      branchMeta.set(rawBid, {
        branchId: rawBid,
        displayName:
          (typeof ev.branch_name === "string" && ev.branch_name.trim()) || rawBid,
        family:
          (typeof ev.architecture_family === "string" && ev.architecture_family.trim()) || "",
        state:
          (typeof ev.branch_state === "string" && ev.branch_state.trim().toLowerCase()) || "active",
        colorSlot: slot,
        colorHex:
          (typeof ev.branch_color_hex === "string" && ev.branch_color_hex.trim()) ||
          palette[slot % palette.length],
      });
    }

    const meta = rawBid
      ? branchMeta.get(rawBid)
      : {
          branchId: "__shared__",
          displayName: "Shared",
          family: "",
          state: "completed",
          colorSlot: -1,
          colorHex: "#8AA3B8",
        };

    const pt = {
      x: eid,
      evalId: eid,
      val: score,
      oof: isFiniteNum(ev.oof_score) ? ev.oof_score : null,
      sbs: isFiniteNum(ev.sbs_score) ? ev.sbs_score : null,
      delta:
        ev.bootstrap_ci && isFiniteNum(ev.bootstrap_ci.delta)
          ? ev.bootstrap_ci.delta
          : null,
      phase: ev.phase || "research",
      roundId: isFiniteNum(ev.round_id) ? ev.round_id : null,
      branchId: rawBid,
      branchName: meta.displayName,
      family: meta.family,
      colorHex: meta.colorHex,
      action: dec && dec.action ? String(dec.action).toLowerCase() : null,
      promoted: Boolean(dec && dec.promoted),
      commit: ev.git_commit ? String(ev.git_commit).slice(0, 7) : null,
      metricName: ev.primary_metric || (lv && lv.training && lv.training.primary_metric) || "val metric",
      secondary_metrics:
        ev.secondary_metrics && typeof ev.secondary_metrics === "object"
          ? ev.secondary_metrics
          : null,
      audit_flags: Array.isArray(ev.audit_flags)
        ? ev.audit_flags.filter((f) => typeof f === "string" && f.trim())
        : [],
    };
    allPoints.push(pt);
    if (!grouped.has(groupKey)) {
      grouped.set(groupKey, { meta, points: [] });
    }
    grouped.get(groupKey).points.push(pt);
  }

  allPoints.sort((a, b) => a.x - b.x);
  const series = Array.from(grouped.values())
    .sort((a, b) => {
      if (a.meta.colorSlot !== b.meta.colorSlot) return a.meta.colorSlot - b.meta.colorSlot;
      return a.meta.branchId.localeCompare(b.meta.branchId);
    })
    .map(({ meta, points }) => {
      points.sort((a, b) => a.x - b.x);
      const isPruned = meta.state === "pruned";
      const isFocused = focusBranchId !== null && meta.branchId === focusBranchId;
      const isDimmed = focusBranchId !== null ? meta.branchId !== focusBranchId : isPruned;
      return {
        branchId: meta.branchId,
        displayName: meta.displayName,
        family: meta.family,
        state: meta.state,
        colorHex: meta.colorHex,
        isPruned,
        isFocused,
        isDimmed,
        points,
      };
    });

  const maxEvalX = allPoints.length > 0 ? Math.max(...allPoints.map((p) => p.x)) : 2;
  const xMax = Math.max(2.25, maxEvalX + 0.35);
  const yBounds = allPoints.length > 0 ? niceBounds(allPoints.map((p) => p.val), 0.22) : null;

  return {
    series,
    allPoints,
    globalBestEvalId,
    globalBestScore,
    xMin: 0,
    xMax,
    yBounds,
  };
}

export function computePortfolioProgressBars(live, summary, ledger, selectedBranchId = null) {
  const lv = live && typeof live === "object" ? live : null;
  const sm = summary && typeof summary === "object" ? summary : null;
  const pf = lv && lv.portfolio && typeof lv.portfolio === "object" ? lv.portfolio : null;
  const smPf = sm && sm.portfolio && typeof sm.portfolio === "object" ? sm.portfolio : null;

  const branches =
    pf && Array.isArray(pf.branches)
      ? pf.branches
      : smPf && Array.isArray(smPf.branches)
        ? smPf.branches
        : [];
  const selectedId =
    typeof selectedBranchId === "string" && selectedBranchId.trim()
      ? selectedBranchId.trim()
      : null;
  const selectedBranch = selectedId
    ? branches.find((b) => b && String(b.branch_id) === selectedId) || null
    : null;

  const globalEvalBar = computeEvaluationsProgressState(summary, live, ledger);

  if (selectedBranch) {
    const topBars = computeTrainingProgressBars(selectedBranch.training, selectedBranch.active_job);
    let evalBar = globalEvalBar;
    const cap = isFiniteNum(selectedBranch.round_eval_cap) && selectedBranch.round_eval_cap > 0
      ? selectedBranch.round_eval_cap
      : null;
    const used = isFiniteNum(selectedBranch.round_evals_used)
      ? selectedBranch.round_evals_used
      : isFiniteNum(selectedBranch.evals_used)
        ? selectedBranch.evals_used
        : null;
    if (cap !== null && used !== null) {
      evalBar = {
        labelText: `${shortBranchName(selectedBranch.display_name, 14)} Evals (${fmtProgressCount(used)}/${fmtProgressCount(cap)})`,
        value: Math.min(cap, Math.max(0, used)),
        max: cap,
        indeterminate: false,
      };
    }
    return { topBars, evalBar };
  }

  const currentRound = isFiniteNum(pf && pf.current_round)
    ? pf.current_round
    : isFiniteNum(smPf && smPf.current_round)
      ? smPf.current_round
      : 1;
  const totalBranches =
    branches.length > 0
      ? branches.length
      : isFiniteNum(pf && pf.target_branches)
        ? pf.target_branches
        : 0;
  const activeStateCount = branches.filter(
    (b) => b && String(b.state || "").toLowerCase() === "active"
  ).length;
  const runningBranches = branches.filter(
    (b) => b && b.active_job && String(b.active_job.state || "").toUpperCase() === "RUNNING"
  );
  const activeCount = activeStateCount > 0 ? activeStateCount : runningBranches.length;

  if (pf && pf.coordinator_active) {
    return {
      topBars: [
        {
          labelText: `Round ${fmtProgressCount(currentRound)} \u00b7 Coordinator`,
          value: null,
          max: 1,
          indeterminate: true,
          tone: "primary",
        },
      ],
      evalBar: globalEvalBar,
    };
  }

  const pctList = runningBranches
    .map((b) => (b && b.training && isFiniteNum(b.training.overall_progress_pct) ? b.training.overall_progress_pct : null))
    .filter((v) => v !== null);
  const roundLabel = `Round ${fmtProgressCount(currentRound)} \u00b7 ${fmtProgressCount(activeCount)}/${fmtProgressCount(totalBranches)} Active`;
  let roundBar;
  if (pctList.length > 0) {
    const avgPct = Math.round((pctList.reduce((a, b) => a + b, 0) / pctList.length) * 10) / 10;
    roundBar = {
      labelText: roundLabel,
      value: Math.min(100, Math.max(0, avgPct)),
      max: 100,
      indeterminate: false,
      tone: "primary",
    };
  } else if (totalBranches > 0) {
    roundBar = {
      labelText: roundLabel,
      value: Math.min(totalBranches, Math.max(0, activeCount)),
      max: totalBranches,
      indeterminate: false,
      tone: "primary",
    };
  } else {
    roundBar = {
      labelText: roundLabel,
      value: 0,
      max: 1,
      indeterminate: false,
      tone: "primary",
    };
  }

  return {
    topBars: [roundBar],
    evalBar: globalEvalBar,
  };
}

function fmtAxisTicks(ticks, span) {
  if (!Array.isArray(ticks) || ticks.length === 0) return [];
  const maxAbs = Math.max(...ticks.map((t) => (isFiniteNum(t) ? Math.abs(t) : 0)), 0);
  const tickStep =
    ticks.length > 1 && isFiniteNum(ticks[1]) && isFiniteNum(ticks[0])
      ? Math.abs(ticks[1] - ticks[0])
      : isFiniteNum(span) && span > 0
        ? span
        : maxAbs || 1;

  if (maxAbs === 0) {
    return ticks.map(() => "0");
  }

  if (maxAbs < 1e-3 || maxAbs >= 1e7) {
    const exp = Math.floor(Math.log10(maxAbs));
    const stepNorm = tickStep / Math.pow(10, exp);
    const dec = Math.min(4, Math.max(1, Math.ceil(-Math.log10(Math.max(stepNorm, 1e-6)) - 1e-9)));
    return ticks.map((v) => {
      if (!isFiniteNum(v)) return "--";
      if (Math.abs(v) < tickStep * 1e-6) return "0";
      return v.toExponential(dec);
    });
  }

  if (maxAbs >= 1e4 && tickStep >= 10) {
    const useM = maxAbs >= 1e6 && tickStep >= 1e3;
    const div = useM ? 1e6 : 1e3;
    const suffix = useM ? "M" : "k";
    const scaledStep = tickStep / div;
    let dec;
    if (scaledStep >= 10) dec = 0;
    else if (scaledStep >= 1) dec = 1;
    else if (scaledStep >= 0.1) dec = 2;
    else dec = 3;
    return ticks.map((v) => {
      if (!isFiniteNum(v)) return "--";
      if (Math.abs(v) < tickStep * 1e-6) return "0";
      return `${(v / div).toFixed(dec)}${suffix}`;
    });
  }

  let dec;
  if (tickStep >= 10) {
    dec = 0;
  } else if (tickStep >= 1) {
    dec = Math.abs(tickStep - Math.round(tickStep)) > 0.08 ? 1 : 0;
  } else {
    const base = Math.max(1, Math.ceil(-Math.log10(Math.max(tickStep, 1e-9)) - 1e-9));
    const scaled = tickStep * Math.pow(10, base);
    const needsExtra = scaled < 2 || Math.abs(scaled - Math.round(scaled)) > 0.08;
    dec = Math.min(5, base + (needsExtra ? 1 : 0));
  }

  return ticks.map((v) => {
    if (!isFiniteNum(v)) return "--";
    if (Math.abs(v) < tickStep * 1e-6) return "0";
    const s = v.toFixed(dec);
    return /^-0(?:\.0+)?$/.test(s) ? s.slice(1) : s;
  });
}

function fmtSmartReadout(v) {
  if (!isFiniteNum(v)) return "--";
  const absV = Math.abs(v);
  if (absV === 0) return "0";
  if (absV >= 1e5 || (absV > 0 && absV < 1e-3)) return v.toExponential(3);
  if (absV >= 1000) return v.toLocaleString(undefined, { maximumFractionDigits: 1 });
  if (absV >= 100) return v.toFixed(2);
  if (absV >= 10) return v.toFixed(3);
  if (absV >= 1) return v.toFixed(4);
  return v.toFixed(5).replace(/0+$/, "").replace(/\.$/, ".0") || v.toFixed(4);
}

function fmtSignedReadout(v) {
  if (!isFiniteNum(v)) return "--";
  return `${v >= 0 ? "+" : ""}${fmtSmartReadout(v)}`;
}

function fmtDurationShort(sec) {
  if (!isFiniteNum(sec) || sec < 0) return "";
  if (sec < 60) return `${Math.round(sec)}s`;
  return `${Math.round(sec / 60)}m`;
}

function computeNiceXTicks(xMin, xMax, unit) {
  const span = Math.max(1e-6, xMax - xMin);
  if (
    (unit === "epoch" ||
      unit === "phase" ||
      unit === "fold" ||
      unit === "trial" ||
      unit === "eval") &&
    xMin === 0 &&
    xMax <= 12
  ) {
    const out = [];
    const hi = Math.max(2, Math.floor(xMax));
    const step = hi > 8 ? 2 : 1;
    for (let v = 0; v <= hi; v += step) out.push(v);
    return out;
  }
  const targetCount = 5;
  const rawStep = span / targetCount;
  const mag = Math.pow(10, Math.floor(Math.log10(rawStep)));
  const norm = rawStep / mag;
  let niceStep;
  if (norm <= 1.2) niceStep = 1 * mag;
  else if (norm <= 2.5) niceStep = 2 * mag;
  else if (norm <= 5.5) niceStep = 5 * mag;
  else niceStep = 10 * mag;
  niceStep = Math.max(1, Math.round(niceStep));

  const out = [];
  const start = Math.ceil(xMin / niceStep) * niceStep;
  for (let v = start; v <= xMax + 1e-9; v += niceStep) {
    out.push(v);
  }
  if (xMin === 0 && (out.length === 0 || out[0] > 0)) {
    out.unshift(0);
  }
  return out;
}

function fmtXTick(v, unit) {
  if (v === 0) return "0";
  if (unit === "epoch") return `E${fmtCompactInt(v)}`;
  if (unit === "phase") return `P${fmtCompactInt(v)}`;
  if (unit === "fold") return `F${fmtCompactInt(v)}`;
  if (unit === "trial") return `T${fmtCompactInt(v)}`;
  if (unit === "eval") return `#${fmtCompactInt(v)}`;
  if (unit === "round") return `R${fmtCompactInt(v)}`;
  return fmtCompactInt(v);
}

function formatTrainPointHeading(pt, xLabel) {
  if (pt.epoch !== null) {
    const base = pt.phaseLabel
      ? `${xLabel} ${pt.epoch} (${pt.phaseLabel})`
      : `${xLabel} ${pt.epoch}`;
    if (pt.step !== null && pt.totalSteps) {
      return `${base} · Step ${pt.step.toLocaleString()}/${pt.totalSteps.toLocaleString()}`;
    }
    if (pt.step !== null) {
      return `${base} · Step ${pt.step.toLocaleString()}`;
    }
    return base;
  }
  if (pt.step !== null) {
    return `${xLabel} ${pt.step.toLocaleString()}`;
  }
  return `${xLabel} ${Math.round(pt.x)}`;
}

export function shortMetricLabel(rawLabel) {
  const trimmed = String(rawLabel ?? "").trim();
  if (!trimmed) return "METRIC";
  let cleaned = trimmed.replace(/^[A-Za-z_][A-Za-z0-9_.-]*\.(?=[A-Za-z0-9_])/, "");
  cleaned = cleaned.replace(/[_/-]+/g, " ").replace(/\s+/g, " ").trim();
  if (!cleaned) return "METRIC";
  if (cleaned.length > 16) {
    cleaned = cleaned
      .replace(/\bpearson\s+r\b/gi, "r")
      .replace(/\bpearson\b/gi, "r")
      .replace(/\bspearman\s+r\b/gi, "rho")
      .replace(/\bspearman\b/gi, "rho")
      .replace(/\bmacro\s+geometric\s+mean\b/gi, "macro geom mean")
      .replace(/\bgeometric\s+mean\b/gi, "geom mean")
      .replace(/\baccuracy\b/gi, "acc")
      .replace(/\bdirectionality\b/gi, "dir")
      .replace(/\bdirection\b/gi, "dir")
      .replace(/\bequivariance\b/gi, "equiv")
      .replace(/\bconsistency\b/gi, "consist")
      .replace(/\bpoisson\b/gi, "pois")
      .replace(/\bdominant\b/gi, "dom")
      .replace(/\bprofile\b/gi, "prof")
      .replace(/\s+/g, " ")
      .trim();
  }
  if (cleaned.length > 16) {
    cleaned = cleaned.slice(0, 15).trimEnd();
  }
  return cleaned.toUpperCase();
}

export function extractEvalSubMetrics(ev) {
  if (!ev || typeof ev !== "object") return [];
  const sec =
    (ev.secondary_metrics && typeof ev.secondary_metrics === "object" && ev.secondary_metrics) ||
    (ev.secondaryMetrics && typeof ev.secondaryMetrics === "object" && ev.secondaryMetrics) ||
    null;
  const primary = String(ev.primary_metric || ev.metricName || "").toLowerCase();
  const flagsRaw = Array.isArray(ev.audit_flags)
    ? ev.audit_flags
    : Array.isArray(ev.auditFlags)
      ? ev.auditFlags
      : [];
  const flags = flagsRaw.filter((f) => typeof f === "string" && f.trim()).map((f) => f.trim());

  const items = [];
  if (sec) {
    const epic = sec.epic && typeof sec.epic === "object" ? sec.epic : null;
    const profile = sec.profile && typeof sec.profile === "object" ? sec.profile : null;
    const active = sec.active && typeof sec.active === "object" ? sec.active : null;
    const diag = sec.diagnostics && typeof sec.diagnostics === "object" ? sec.diagnostics : null;

    if (!primary.endsWith(".prauc") && primary !== "prauc") {
      const praucVal =
        (epic && isFiniteNum(epic.prauc) ? epic.prauc : null) ??
        (epic && isFiniteNum(epic.macro_prauc) ? epic.macro_prauc : null) ??
        (profile && isFiniteNum(profile.prauc) ? profile.prauc : null) ??
        (isFiniteNum(sec.prauc) ? sec.prauc : null);
      if (isFiniteNum(praucVal)) {
        items.push({ label: "PRAUC", value: fmtSmartReadout(praucVal), tone: "" });
      }
    }

    if (!primary.includes("spearman")) {
      const spVal =
        (epic && isFiniteNum(epic.spearman) ? epic.spearman : null) ??
        (epic && isFiniteNum(epic.macro_spearman) ? epic.macro_spearman : null) ??
        (profile && isFiniteNum(profile.spearman_dense) ? profile.spearman_dense : null) ??
        (profile && isFiniteNum(profile.spearman_avg) ? profile.spearman_avg : null) ??
        (isFiniteNum(sec.spearman) ? sec.spearman : null);
      if (isFiniteNum(spVal)) {
        items.push({ label: "Spearman", value: fmtSmartReadout(spVal), tone: "" });
      }
    }

    if (primary !== "active.jsd" && primary !== "active_jsd") {
      const jsdVal =
        (active && isFiniteNum(active.jsd) ? active.jsd : null) ??
        (isFiniteNum(sec.active_jsd) ? sec.active_jsd : null);
      if (isFiniteNum(jsdVal)) {
        items.push({ label: "Active JSD", value: fmtSmartReadout(jsdVal), tone: "" });
      }
    }

    if (diag && diag.q_gap !== undefined && diag.q_gap !== null) {
      const qg = diag.q_gap;
      if (isFiniteNum(qg)) {
        items.push({ label: "Q-gap", value: fmtSmartReadout(qg), tone: "" });
      } else if (typeof qg === "object") {
        const qVal = isFiniteNum(qg.quantization_spearman_loss)
          ? qg.quantization_spearman_loss
          : isFiniteNum(qg.quantization_prauc_loss)
            ? qg.quantization_prauc_loss
            : null;
        if (isFiniteNum(qVal)) {
          items.push({ label: "Q-gap", value: fmtSmartReadout(qVal), tone: "" });
        }
      }
    }
  }

  const result = items.slice(0, 3);
  if (flags.length > 0) {
    result.push({ label: "Flags", value: flags.join(", "), tone: "is-loss" });
  }
  return result;
}

function shouldIncludeReference(values, refScore, higherIsBetter) {
  if (!isFiniteNum(refScore) || values.length === 0) return false;
  const loObs = Math.min(...values);
  const hiObs = Math.max(...values);
  const spanObs = hiObs - loObs;
  const bestObs = higherIsBetter ? hiObs : loObs;
  const relScale = Math.max(Math.abs(bestObs), Math.abs(refScore), spanObs * 4, 1e-6);
  const relMult = values.length === 1 ? 0.45 : 0.25;
  return Math.abs(refScore - bestObs) <= Math.max(spanObs * 3.5, relScale * relMult);
}

/**
 * Compute monotonic, non-kinking cubic Bezier control points linking an emblem exit strand
 * into a plot curve's entry point across both desktop (side-by-side) and compact (stacked) layouts.
 */
function buildRibbonControlPoints(exit, targetX, targetY, incomingSlope, geom) {
  const { compact, position, plotLeft, plotRight, plotTop, plotBottom } = geom;
  const p0 = {
    x: exit.exitX - exit.dirX * 2.5,
    y: exit.exitY - exit.dirY * 2.5,
  };
  const p3 = { x: targetX, y: targetY };
  const dist = Math.hypot(p3.x - p0.x, p3.y - p0.y);

  let p1;
  let p2;
  if (compact) {
    if (position === "top") {
      const gapY = Math.max(28, p0.y - plotBottom);
      const lead = Math.min(62, gapY * 0.58);
      p1 = {
        x: Math.min(plotRight - 14, p0.x + exit.dirX * lead),
        y: p0.y + exit.dirY * lead,
      };
      const entryPull = p3.x - plotLeft >= 34 ? Math.min(48, (p3.x - plotLeft) * 0.7) : 0;
      p2 = {
        x: Math.max(plotLeft + 8, p3.x - entryPull),
        y: Math.min(p0.y - 12, Math.max(p3.y + 30, plotBottom + 16)),
      };
    } else {
      // Compact bottom plot sits below the centered emblem; clear the lower-right hex corner cleanly
      const gapY = Math.max(28, plotTop - p0.y);
      const lead = Math.min(68, gapY * 0.62);
      const clearX = isFiniteNum(geom.emblemRightX) ? geom.emblemRightX + 16 : p0.x + exit.dirX * lead;
      p1 = {
        x: Math.min(plotRight - 14, Math.max(clearX, p0.x + exit.dirX * lead)),
        y: p0.y + exit.dirY * lead + 18,
      };
      const entryPull = p3.x - plotLeft >= 34 ? Math.min(48, (p3.x - plotLeft) * 0.7) : 0;
      p2 = {
        x: Math.max(plotLeft + 8, p3.x - entryPull),
        y: Math.max(p0.y + 12, Math.min(p3.y - 30, plotTop - 16)),
      };
    }
  } else {
    const dxSpan = Math.max(36, p3.x - p0.x);
    const leadCap = p3.x - plotLeft < 24 ? dxSpan * 0.38 : dxSpan * 0.44;
    const lead = Math.min(148, leadCap, Math.max(44, dist * 0.36));
    p1 = {
      x: p0.x + exit.dirX * lead,
      y: p0.y + exit.dirY * lead,
    };
    const remX = Math.max(16, p3.x - p1.x);
    const entryPull = Math.min(108, dxSpan * 0.32, Math.max(20, remX * 0.65));
    const p2x = Math.min(p3.x - 10, Math.max(p1.x + 4, p3.x - entryPull));

    const minY = plotTop + 8;
    const maxY = plotBottom - 14;
    const desiredDy = -entryPull * incomingSlope * 0.65;
    let clampedDy = desiredDy;
    if (desiredDy < 0) {
      clampedDy = Math.max(desiredDy, -Math.max(0, p3.y - minY));
    } else if (desiredDy > 0) {
      clampedDy = Math.min(desiredDy, Math.max(0, maxY - p3.y));
    }
    p2 = {
      x: p2x,
      y: p3.y + clampedDy,
    };
  }

  return { p0, p1, p2, p3 };
}

function appendLAxes(svg, { plotLeft, plotRight, plotTop, plotBottom }) {
  svg.appendChild(
    svgEl("line", {
      x1: plotLeft.toFixed(1),
      y1: plotTop.toFixed(1),
      x2: plotLeft.toFixed(1),
      y2: plotBottom.toFixed(1),
      stroke: AXIS_BAR_COLOR,
      "stroke-width": "2.2",
      "stroke-linecap": "square",
    })
  );
  svg.appendChild(
    svgEl("line", {
      x1: plotLeft.toFixed(1),
      y1: plotBottom.toFixed(1),
      x2: plotRight.toFixed(1),
      y2: plotBottom.toFixed(1),
      stroke: AXIS_BAR_COLOR,
      "stroke-width": "2.2",
      "stroke-linecap": "square",
    })
  );
}

function appendRefLine(svg, { plotLeft, plotRight, plotTop, plotBottom, ry, refScore }) {
  if (ry < plotTop - 2 || ry > plotBottom + 2) return;
  svg.appendChild(
    svgEl("line", {
      x1: plotLeft.toFixed(1),
      y1: ry.toFixed(1),
      x2: plotRight.toFixed(1),
      y2: ry.toFixed(1),
      stroke: REF_COLOR,
      "stroke-width": "1",
      "stroke-dasharray": "4 4",
    })
  );
  const refLblY = ry < plotTop + 14 ? ry + 12 : ry - 5;
  const refLbl = svgEl("text", {
    x: (plotRight - 2).toFixed(1),
    y: refLblY.toFixed(1),
    "text-anchor": "end",
    class: "ref-label",
  });
  refLbl.textContent = `REF ${fmtSmartReadout(refScore)}`;
  svg.appendChild(refLbl);
}

function updateBranchPillElement(pill, branch, { doc, selectedBranchId, leaderBranchId }) {
  const isPruned = Boolean(branch.isPruned);
  const isActive = Boolean(branch.isActive && !isPruned);
  const isLeader = Boolean(leaderBranchId && branch.branchId === leaderBranchId);
  const classes = ["branch-pill"];
  if (isPruned) classes.push("is-pruned");
  if (isActive) classes.push("is-active");
  if (isLeader) classes.push("is-leader");
  const nextClassName = classes.join(" ");
  if (pill.className !== nextClassName) {
    pill.className = nextClassName;
  }

  const pressed = selectedBranchId === branch.branchId ? "true" : "false";
  if (pill.getAttribute("aria-pressed") !== pressed) {
    pill.setAttribute("aria-pressed", pressed);
  }

  const statusLabel = isPruned ? "pruned" : isActive ? "live" : branch.state || "";
  const baseName = branch.displayName || branch.branchId || "";
  const nextTitle = statusLabel ? `${baseName} (${statusLabel})` : baseName;
  if (pill.title !== nextTitle) {
    pill.title = nextTitle;
  }

  if (branch.colorHex) {
    pill.style.setProperty("--branch-color", branch.colorHex);
  }
  const dotEl = pill.querySelector(".branch-pill-dot");
  if (dotEl && branch.colorHex && dotEl.style.backgroundColor !== branch.colorHex) {
    dotEl.style.backgroundColor = branch.colorHex;
  }

  const nameEl = pill.querySelector(".branch-pill-name");
  const shortName = shortBranchName(branch.displayName, 16);
  if (nameEl && nameEl.textContent !== shortName) {
    nameEl.textContent = shortName;
  }

  let statusEl = pill.querySelector(".branch-pill-status");
  const statusText = isPruned ? "PRUNED" : isActive ? "LIVE" : "";
  if (statusText) {
    if (!statusEl) {
      statusEl = doc.createElement("span");
      statusEl.setAttribute("aria-hidden", "true");
      pill.appendChild(statusEl);
    }
    const nextStatusClass = isPruned
      ? "branch-pill-status is-pruned"
      : "branch-pill-status is-live";
    if (statusEl.className !== nextStatusClass) {
      statusEl.className = nextStatusClass;
    }
    if (statusEl.textContent !== statusText) {
      statusEl.textContent = statusText;
    }
  } else if (statusEl) {
    statusEl.remove();
  }
}

export function reconcileBranchPillsDOM({
  doc = typeof document !== "undefined" ? document : null,
  containerEl,
  toolbarEl = null,
  branches = [],
  selectedBranchId = null,
  leaderBranchId = null,
  supportsFocusGroup = false,
  syncToolbarRovingTabindex = null,
  bindPillEvents = null,
  onRestoreFocusStart = null,
  onRestoreFocusEnd = null,
}) {
  if (!doc || !containerEl) return { rebuilt: false, restoredBranchId: null };
  const existingPills = Array.from(containerEl.querySelectorAll(".branch-pill"));
  const sameOrder =
    existingPills.length === branches.length &&
    existingPills.every((el, idx) => (el.dataset.branchId || "") === branches[idx].branchId);

  if (sameOrder) {
    for (let i = 0; i < branches.length; i += 1) {
      updateBranchPillElement(existingPills[i], branches[i], {
        doc,
        selectedBranchId,
        leaderBranchId,
      });
    }
    return { rebuilt: false, restoredBranchId: null };
  }

  const activeEl = doc.activeElement;
  const activeInsidePills = Boolean(
    activeEl &&
      (typeof containerEl.contains === "function"
        ? containerEl.contains(activeEl)
        : existingPills.includes(activeEl))
  );
  const focusedBranchId =
    activeInsidePills && activeEl && activeEl.dataset && activeEl.dataset.branchId
      ? activeEl.dataset.branchId
      : null;

  containerEl.replaceChildren();
  let restoredPill = null;

  for (const b of branches) {
    const pill = doc.createElement("button");
    pill.type = "button";
    pill.className = "branch-pill";
    pill.dataset.branchId = b.branchId;
    if (!supportsFocusGroup) {
      pill.tabIndex = -1;
    }

    const dot = doc.createElement("span");
    dot.className = "branch-pill-dot";
    dot.setAttribute("aria-hidden", "true");

    const nameEl = doc.createElement("span");
    nameEl.className = "branch-pill-name";

    pill.append(dot, nameEl);
    updateBranchPillElement(pill, b, {
      doc,
      selectedBranchId,
      leaderBranchId,
    });

    if (typeof bindPillEvents === "function") {
      bindPillEvents(pill, b.branchId);
    }
    containerEl.appendChild(pill);
    if (focusedBranchId && b.branchId === focusedBranchId) {
      restoredPill = pill;
    }
  }

  if (restoredPill) {
    if (!supportsFocusGroup) {
      const scopeEl = toolbarEl || containerEl;
      for (const btn of Array.from(scopeEl.querySelectorAll("button"))) {
        btn.tabIndex = btn === restoredPill ? 0 : -1;
      }
    }
    if (typeof onRestoreFocusStart === "function") onRestoreFocusStart();
    try {
      restoredPill.focus({ preventScroll: true });
    } finally {
      if (typeof onRestoreFocusEnd === "function") onRestoreFocusEnd();
    }
  }

  if (typeof syncToolbarRovingTabindex === "function") {
    syncToolbarRovingTabindex();
  }

  return {
    rebuilt: true,
    restoredBranchId: restoredPill ? focusedBranchId : null,
  };
}

export function computePortfolioDiversityState(live, summary) {
  const lv = live && typeof live === "object" ? live : null;
  const sm = summary && typeof summary === "object" ? summary : null;
  const pf =
    (lv && lv.portfolio && typeof lv.portfolio === "object" && lv.portfolio) ||
    (sm && sm.portfolio && typeof sm.portfolio === "object" && sm.portfolio) ||
    null;

  if (!pf || !pf.enabled) {
    return {
      visible: false,
      redacted: false,
      branches: [],
      matrix: null,
      bestPair: null,
    };
  }

  const rawDiv =
    (lv &&
      lv.portfolio &&
      lv.portfolio.diversity &&
      typeof lv.portfolio.diversity === "object" &&
      lv.portfolio.diversity) ||
    (sm &&
      sm.portfolio &&
      sm.portfolio.diversity &&
      typeof sm.portfolio.diversity === "object" &&
      sm.portfolio.diversity) ||
    null;

  if (!rawDiv) {
    return {
      visible: false,
      redacted: false,
      branches: [],
      matrix: null,
      bestPair: null,
    };
  }

  if (rawDiv.redacted === true) {
    return {
      visible: true,
      redacted: true,
      branches: [],
      matrix: null,
      bestPair: null,
    };
  }

  const rawBranchIds = Array.isArray(rawDiv.branch_ids)
    ? rawDiv.branch_ids.filter((b) => typeof b === "string" && b.trim()).map((b) => b.trim())
    : [];
  const rawMatrix = Array.isArray(rawDiv.error_correlation_matrix)
    ? rawDiv.error_correlation_matrix
    : Array.isArray(pf.error_correlation_matrix)
      ? pf.error_correlation_matrix
      : null;

  if (
    !rawMatrix ||
    rawBranchIds.length < 2 ||
    rawMatrix.length < 2 ||
    rawMatrix.length !== rawBranchIds.length
  ) {
    return {
      visible: false,
      redacted: false,
      branches: [],
      matrix: null,
      bestPair: null,
    };
  }

  const rawBranches = [
    ...(sm && sm.portfolio && Array.isArray(sm.portfolio.branches) ? sm.portfolio.branches : []),
    ...(lv && lv.portfolio && Array.isArray(lv.portfolio.branches) ? lv.portfolio.branches : []),
  ];
  const palette =
    Array.isArray(pf.palette) && pf.palette.length > 0 ? pf.palette : PORTFOLIO_PALETTE;
  const branchMeta = new Map();
  rawBranches.forEach((b, idx) => {
    if (!b || typeof b.branch_id !== "string" || !b.branch_id.trim()) return;
    const bid = b.branch_id.trim();
    const prev = branchMeta.get(bid);
    const slot = isFiniteNum(b.color_slot)
      ? b.color_slot
      : prev && isFiniteNum(prev.colorSlot)
        ? prev.colorSlot
        : idx;
    branchMeta.set(bid, {
      branchId: bid,
      displayName:
        (typeof b.display_name === "string" && b.display_name.trim()) ||
        (prev && prev.displayName) ||
        bid,
      colorHex:
        (typeof b.color_hex === "string" && b.color_hex.trim()) ||
        (prev && prev.colorHex) ||
        palette[slot % palette.length],
      colorSlot: slot,
    });
  });

  const evalIdsMap =
    rawDiv.eval_ids && typeof rawDiv.eval_ids === "object" ? rawDiv.eval_ids : {};
  const branches = rawBranchIds.map((bid, idx) => {
    const meta = branchMeta.get(bid);
    const eid = evalIdsMap[bid];
    return {
      branchId: bid,
      displayName: meta ? meta.displayName : bid,
      colorHex: meta ? meta.colorHex : palette[idx % palette.length],
      evalId: isFiniteNum(eid) ? eid : null,
    };
  });

  const matrix = rawMatrix.map((row) =>
    Array.isArray(row) ? row.map((v) => (isFiniteNum(v) ? v : null)) : []
  );

  const rawBest =
    (rawDiv.best_pair_blend_gain &&
      typeof rawDiv.best_pair_blend_gain === "object" &&
      rawDiv.best_pair_blend_gain) ||
    (pf.best_pair_blend_gain &&
      typeof pf.best_pair_blend_gain === "object" &&
      pf.best_pair_blend_gain) ||
    null;

  let bestPair = null;
  if (
    rawBest &&
    typeof rawBest.branch_a === "string" &&
    typeof rawBest.branch_b === "string" &&
    isFiniteNum(rawBest.blend_gain)
  ) {
    const metaA = branchMeta.get(rawBest.branch_a);
    const metaB = branchMeta.get(rawBest.branch_b);
    bestPair = {
      branchA: rawBest.branch_a,
      branchB: rawBest.branch_b,
      displayNameA: metaA ? metaA.displayName : rawBest.branch_a,
      displayNameB: metaB ? metaB.displayName : rawBest.branch_b,
      evalA: isFiniteNum(rawBest.eval_a) ? rawBest.eval_a : null,
      evalB: isFiniteNum(rawBest.eval_b) ? rawBest.eval_b : null,
      blendScore: isFiniteNum(rawBest.blend_score) ? rawBest.blend_score : null,
      bestSingleScore: isFiniteNum(rawBest.best_single_score)
        ? rawBest.best_single_score
        : null,
      blendGain: rawBest.blend_gain,
      metric: typeof rawBest.metric === "string" ? rawBest.metric : "",
    };
  }

  return {
    visible: true,
    redacted: false,
    branches,
    matrix,
    bestPair,
  };
}

function fmtCorrCell(val) {
  if (!isFiniteNum(val)) return "-";
  const rounded = Math.abs(val) < 0.005 ? 0 : val;
  return rounded.toFixed(2);
}

export function renderPortfolioDiversityPanel(
  panelEl,
  diversityState,
  { doc = typeof document !== "undefined" ? document : null } = {}
) {
  if (!panelEl || !doc) return;
  if (!diversityState || !diversityState.visible) {
    panelEl.hidden = true;
    panelEl.replaceChildren();
    return;
  }

  panelEl.hidden = false;
  panelEl.replaceChildren();

  const header = doc.createElement("div");
  header.className = "diversity-panel-header";

  const title = doc.createElement("span");
  title.className = "diversity-panel-title";
  title.textContent = "Error Correlation";
  header.appendChild(title);

  if (diversityState.redacted) {
    const badge = doc.createElement("span");
    badge.className = "diversity-redacted-badge";
    badge.textContent = "REDACTED (ladder/thresholdout)";
    panelEl.append(header, badge);
    return;
  }

  const branches = Array.isArray(diversityState.branches) ? diversityState.branches : [];
  const matrix = Array.isArray(diversityState.matrix) ? diversityState.matrix : [];
  if (branches.length < 2 || matrix.length < 2) {
    panelEl.hidden = true;
    panelEl.replaceChildren();
    return;
  }

  const tableWrap = doc.createElement("div");
  tableWrap.className = "diversity-table-wrap";
  tableWrap.tabIndex = 0;
  tableWrap.setAttribute("role", "region");
  tableWrap.setAttribute("aria-label", "Cross-branch error correlation matrix");

  const table = doc.createElement("table");
  table.className = "diversity-matrix-table";

  const thead = doc.createElement("thead");
  const headRow = doc.createElement("tr");
  const cornerTh = doc.createElement("th");
  cornerTh.setAttribute("scope", "col");
  cornerTh.className = "diversity-corner-th";
  cornerTh.textContent = "r";
  headRow.appendChild(cornerTh);

  for (const br of branches) {
    const th = doc.createElement("th");
    th.setAttribute("scope", "col");
    th.className = "diversity-col-th";
    th.title = br.displayName;
    const dot = doc.createElement("span");
    dot.className = "diversity-branch-dot";
    dot.setAttribute("aria-hidden", "true");
    dot.style.backgroundColor = br.colorHex;
    const lbl = doc.createElement("span");
    lbl.textContent = shortBranchName(br.displayName, 9);
    th.append(dot, lbl);
    headRow.appendChild(th);
  }
  thead.appendChild(headRow);

  const tbody = doc.createElement("tbody");
  for (let i = 0; i < branches.length; i += 1) {
    const rowBranch = branches[i];
    const rowVals = Array.isArray(matrix[i]) ? matrix[i] : [];
    const tr = doc.createElement("tr");

    const rowTh = doc.createElement("th");
    rowTh.setAttribute("scope", "row");
    rowTh.className = "diversity-row-th";
    rowTh.title = rowBranch.displayName;
    const dot = doc.createElement("span");
    dot.className = "diversity-branch-dot";
    dot.setAttribute("aria-hidden", "true");
    dot.style.backgroundColor = rowBranch.colorHex;
    const lbl = doc.createElement("span");
    lbl.textContent = shortBranchName(rowBranch.displayName, 12);
    rowTh.append(dot, lbl);
    tr.appendChild(rowTh);

    for (let j = 0; j < branches.length; j += 1) {
      const val = i < matrix.length && j < rowVals.length ? rowVals[j] : null;
      const td = doc.createElement("td");
      td.className = "diversity-cell";
      if (!isFiniteNum(val)) {
        td.classList.add("is-null");
        td.textContent = "-";
      } else {
        td.textContent = fmtCorrCell(val);
        if (i === j) {
          td.classList.add("is-diag");
        } else if (val <= 0.35) {
          td.classList.add("is-low");
        } else if (val <= 0.7) {
          td.classList.add("is-mid");
        } else {
          td.classList.add("is-high");
        }
      }
      tr.appendChild(td);
    }
    tbody.appendChild(tr);
  }

  table.append(thead, tbody);
  tableWrap.appendChild(table);
  panelEl.append(header, tableWrap);

  if (diversityState.bestPair) {
    const bp = diversityState.bestPair;
    const gainSign = bp.blendGain >= 0 ? "+" : "";
    const gainStr = `${gainSign}${bp.blendGain.toFixed(4)}`;
    const summaryEl = doc.createElement("div");
    summaryEl.className = "diversity-best-blend";
    summaryEl.dataset.role = "best-pair-blend-gain";
    const detailParts = [];
    if (bp.evalA !== null && bp.evalB !== null) {
      detailParts.push(`eval #${bp.evalA} + #${bp.evalB}`);
    }
    if (bp.blendScore !== null) {
      detailParts.push(`blend ${bp.blendScore.toFixed(4)}`);
    }
    if (detailParts.length > 0) {
      summaryEl.title = `${bp.branchA} + ${bp.branchB} (${detailParts.join(", ")})`;
    }

    const bpLabel = doc.createElement("span");
    bpLabel.className = "diversity-best-label";
    bpLabel.textContent = "Best Blend Pair";

    const bpVal = doc.createElement("span");
    bpVal.className = "diversity-best-value";
    if (bp.blendGain > 0) {
      bpVal.classList.add("is-positive");
    }
    bpVal.textContent = `${bp.displayNameA} + ${bp.displayNameB}: ${gainStr}`;

    summaryEl.append(bpLabel, bpVal);
    panelEl.appendChild(summaryEl);
  }
}

export function computePortfolioScorecardState(live, summary) {
  const livePf = live && live.portfolio && typeof live.portfolio === "object" ? live.portfolio : null;
  const sumPf =
    summary && summary.portfolio && typeof summary.portfolio === "object" ? summary.portfolio : null;
  const pf =
    (livePf && livePf.scorecard ? livePf : null) ||
    (sumPf && sumPf.scorecard ? sumPf : null) ||
    livePf ||
    sumPf;
  if (!pf || !pf.enabled) {
    return { visible: false, redacted: false, scorecard: null, pareto: null, paretoBranches: [] };
  }
  const scorecard = pf.scorecard && typeof pf.scorecard === "object" ? pf.scorecard : null;
  const pareto =
    (livePf && livePf.pareto_frontier && typeof livePf.pareto_frontier === "object"
      ? livePf.pareto_frontier
      : null) ||
    (sumPf && sumPf.pareto_frontier && typeof sumPf.pareto_frontier === "object"
      ? sumPf.pareto_frontier
      : null);

  if (!scorecard && !pareto) {
    return { visible: false, redacted: false, scorecard: null, pareto: null, paretoBranches: [] };
  }

  const redacted = Boolean(
    (scorecard && scorecard.score_metrics_redacted) || (pareto && pareto.redacted)
  );
  const paretoBranchIds =
    pareto && !pareto.redacted && Array.isArray(pareto.pareto_branch_ids)
      ? pareto.pareto_branch_ids.filter((b) => typeof b === "string" && b.trim())
      : [];

  return {
    visible: true,
    redacted,
    scorecard,
    pareto,
    paretoBranches: paretoBranchIds,
  };
}

function fmtScorecardNum(val, digits = 4) {
  if (!isFiniteNum(val)) return "-";
  const rounded = Math.abs(val) < 1e-9 ? 0 : val;
  return Number(rounded.toFixed(digits)).toString();
}

export function renderPortfolioScorecardPanel(
  panelEl,
  scorecardState,
  { doc = typeof document !== "undefined" ? document : null } = {}
) {
  if (!panelEl || !doc) return;
  if (!scorecardState || !scorecardState.visible || !scorecardState.scorecard) {
    panelEl.hidden = true;
    panelEl.replaceChildren();
    return;
  }

  const sc = scorecardState.scorecard;
  const summ = sc.summary && typeof sc.summary === "object" ? sc.summary : {};
  const coord = sc.coordinator && typeof sc.coordinator === "object" ? sc.coordinator : {};
  const branches = Array.isArray(sc.branches) ? sc.branches : [];
  const paretoSet = new Set(
    Array.isArray(scorecardState.paretoBranches) ? scorecardState.paretoBranches : []
  );
  const unit = typeof sc.budget_unit === "string" && sc.budget_unit.trim() ? sc.budget_unit : "ccu";

  panelEl.hidden = false;
  panelEl.replaceChildren();

  const header = doc.createElement("div");
  header.className = "diversity-panel-header";

  const title = doc.createElement("span");
  title.className = "diversity-panel-title";
  title.textContent = "Portfolio Efficiency Scorecard";
  header.appendChild(title);

  if (sc.portfolio_schedule === "async") {
    const schedBadge = doc.createElement("span");
    schedBadge.className = "schedule-async-badge";
    schedBadge.textContent = "ASYNC";
    schedBadge.title = "Continuous slot-filling async portfolio scheduler";
    header.appendChild(schedBadge);
  }

  if (scorecardState.redacted) {
    const badge = doc.createElement("span");
    badge.className = "diversity-redacted-badge";
    badge.textContent = "REDACTED (ladder/thresholdout)";
    header.appendChild(badge);
  }
  panelEl.appendChild(header);

  const kpiStrip = doc.createElement("div");
  kpiStrip.className = "scorecard-kpi-strip";
  const kpiItems = [
    ["Evals", `${summ.total_evals ?? 0} (${summ.valid_evals ?? 0} valid)`],
    ["Cost", `${fmtScorecardNum(summ.total_cost, 3)} ${unit}`],
    [
      "Keep Rate",
      isFiniteNum(summ.keep_rate) ? `${(summ.keep_rate * 100).toFixed(0)}%` : "-",
    ],
    ["Limit Viols", String(summ.limit_violation_evals ?? 0)],
    ["Pruned / Forked", `${coord.pruned_branches ?? 0} / ${coord.forked_branches ?? 0}`],
    ["Steering", `${coord.steering_notes_injected ?? 0}/${coord.steering_notes_total ?? 0}`],
  ];
  if (!scorecardState.redacted) {
    kpiItems.unshift(
      ["Gain", fmtScorecardNum(summ.gain_over_anchor, 4)],
      [`Gain/${unit}`, fmtScorecardNum(summ.gain_per_cost, 4)]
    );
  }
  for (const [k, v] of kpiItems) {
    const chip = doc.createElement("div");
    chip.className = "scorecard-kpi-chip";
    if (k === "Steering") {
      chip.title =
        "Coordinator-injected / total notes (all notes mirrored to /lab/records/steering_notes.md)";
    }
    const kEl = doc.createElement("span");
    kEl.className = "scorecard-kpi-label";
    kEl.textContent = k;
    const vEl = doc.createElement("span");
    vEl.className = "scorecard-kpi-value";
    vEl.textContent = v;
    chip.append(kEl, vEl);
    kpiStrip.appendChild(chip);
  }
  panelEl.appendChild(kpiStrip);

  if (!scorecardState.redacted && paretoSet.size > 0) {
    const paretoLine = doc.createElement("div");
    paretoLine.className = "scorecard-pareto-line";
    paretoLine.dataset.role = "portfolio-pareto-summary";
    const pLabel = doc.createElement("span");
    pLabel.className = "diversity-best-label";
    pLabel.textContent = "Pareto Frontier";
    const pVal = doc.createElement("span");
    pVal.className = "diversity-best-value is-positive";
    pVal.textContent = Array.from(paretoSet).join(", ");
    paretoLine.append(pLabel, pVal);
    panelEl.appendChild(paretoLine);
  }

  if (branches.length === 0) {
    return;
  }

  const tableWrap = doc.createElement("div");
  tableWrap.className = "scorecard-table-wrap";
  tableWrap.tabIndex = 0;
  tableWrap.setAttribute("role", "region");
  tableWrap.setAttribute("aria-label", "Portfolio branch efficiency scorecard");

  const table = doc.createElement("table");
  table.className = "scorecard-table";

  const thead = doc.createElement("thead");
  const headRow = doc.createElement("tr");
  const cols = scorecardState.redacted
    ? ["Branch", "State", "Evals", `Cost (${unit})`, "K/P/D", "Limits"]
    : ["Branch", "State", "Best", "Gain", `Gain/${unit}`, "K/P/D", "Limits", "Pareto"];
  for (const colLabel of cols) {
    const th = doc.createElement("th");
    th.setAttribute("scope", "col");
    th.textContent = colLabel;
    headRow.appendChild(th);
  }
  thead.appendChild(headRow);

  const tbody = doc.createElement("tbody");
  for (const row of branches) {
    const tr = doc.createElement("tr");
    const rowTh = doc.createElement("th");
    rowTh.setAttribute("scope", "row");
    rowTh.className = "scorecard-row-th";
    const label = row.display_name || row.branch_id || "-";
    const secParents = Array.isArray(row.secondary_parent_ids)
      ? row.secondary_parent_ids.filter(Boolean)
      : [];
    if (secParents.length > 0) {
      const parentChain = [row.parent_branch_id, ...secParents].filter(Boolean).join(" + ");
      rowTh.title = `${label} (crossover: ${parentChain})`;
      rowTh.textContent = shortBranchName(label, 12);
      const xBadge = doc.createElement("span");
      xBadge.className = "crossover-badge";
      xBadge.textContent = `×${secParents.length + (row.parent_branch_id ? 1 : 0)}`;
      rowTh.appendChild(xBadge);
    } else {
      rowTh.title = label;
      rowTh.textContent = shortBranchName(label, 14);
    }
    tr.appendChild(rowTh);

    const kpd = `${row.keep_count ?? 0}/${row.pivot_count ?? 0}/${row.discard_count ?? 0}`;
    const cellVals = scorecardState.redacted
      ? [
          String(row.state || "-"),
          String(row.evals_used ?? 0),
          fmtScorecardNum(row.cumulative_cost, 3),
          kpd,
          String(row.limit_violation_count ?? 0),
        ]
      : [
          String(row.state || "-"),
          fmtScorecardNum(row.best_score, 4),
          fmtScorecardNum(row.gain_over_anchor, 4),
          fmtScorecardNum(row.gain_per_cost, 4),
          kpd,
          String(row.limit_violation_count ?? 0),
          paretoSet.has(row.branch_id) ? "yes" : "-",
        ];

    for (let i = 0; i < cellVals.length; i += 1) {
      const td = doc.createElement("td");
      if (!scorecardState.redacted && i === cellVals.length - 1 && cellVals[i] === "yes") {
        const pBadge = doc.createElement("span");
        pBadge.className = "pareto-badge";
        pBadge.textContent = "Pareto";
        td.appendChild(pBadge);
      } else {
        td.textContent = cellVals[i];
      }
      tr.appendChild(td);
    }
    tbody.appendChild(tr);
  }

  table.append(thead, tbody);
  tableWrap.appendChild(table);
  panelEl.appendChild(tableWrap);
}

export function computeBreadthPanelState(live, summary) {
  const ensembles =
    live && Array.isArray(live.ensembles) && live.ensembles.length > 0
      ? live.ensembles
      : summary && Array.isArray(summary.ensembles)
        ? summary.ensembles
        : [];
  const teacherManifest =
    live && live.teacher_manifest && typeof live.teacher_manifest === "object"
      ? live.teacher_manifest
      : summary && summary.teacher_manifest && typeof summary.teacher_manifest === "object"
        ? summary.teacher_manifest
        : null;
  const catalogPriors =
    live && Array.isArray(live.catalog_priors) && live.catalog_priors.length > 0
      ? live.catalog_priors
      : summary && Array.isArray(summary.catalog_priors)
        ? summary.catalog_priors
        : [];
  const visible = ensembles.length > 0 || teacherManifest !== null || catalogPriors.length > 0;
  return { visible, ensembles, teacherManifest, catalogPriors };
}

export function renderBreadthPanel(
  panelEl,
  breadthState,
  { doc = typeof document !== "undefined" ? document : null } = {}
) {
  if (!panelEl || !doc) return;
  if (!breadthState || !breadthState.visible) {
    panelEl.hidden = true;
    panelEl.replaceChildren();
    return;
  }

  const ensembles = Array.isArray(breadthState.ensembles) ? breadthState.ensembles : [];
  const tm = breadthState.teacherManifest;
  const priors = Array.isArray(breadthState.catalogPriors) ? breadthState.catalogPriors : [];

  panelEl.hidden = false;
  panelEl.replaceChildren();

  const header = doc.createElement("div");
  header.className = "diversity-panel-header";
  const title = doc.createElement("span");
  title.className = "diversity-panel-title";
  title.textContent = "Ensembles, Distillation & Priors";
  header.appendChild(title);
  panelEl.appendChild(header);

  if (tm || priors.length > 0) {
    const strip = doc.createElement("div");
    strip.className = "scorecard-kpi-strip";
    if (tm) {
      const chip = doc.createElement("div");
      chip.className = "scorecard-kpi-chip";
      const kEl = doc.createElement("span");
      kEl.className = "scorecard-kpi-label";
      kEl.textContent = "Stage 2 Teachers";
      const vEl = doc.createElement("span");
      vEl.className = "scorecard-kpi-value";
      vEl.textContent = `${tm.n_teachers ?? 0} from ${tm.source_lab_id || "-"} (${tm.n_rows ?? 0} train rows)`;
      chip.append(kEl, vEl);
      strip.appendChild(chip);
    }
    if (priors.length > 0) {
      const chip = doc.createElement("div");
      chip.className = "scorecard-kpi-chip";
      const kEl = doc.createElement("span");
      kEl.className = "scorecard-kpi-label";
      kEl.textContent = "Catalog Priors";
      const vEl = doc.createElement("span");
      vEl.className = "scorecard-kpi-value";
      const ids = priors.map((p) => p && p.entry_id).filter(Boolean);
      vEl.textContent = ids.length > 0 ? ids.join(", ") : `${priors.length} staged`;
      chip.append(kEl, vEl);
      strip.appendChild(chip);
    }
    panelEl.appendChild(strip);
  }

  if (ensembles.length > 0) {
    const tableWrap = doc.createElement("div");
    tableWrap.className = "scorecard-table-wrap";
    tableWrap.tabIndex = 0;
    tableWrap.setAttribute("role", "region");
    tableWrap.setAttribute("aria-label", "Saved diversity ensembles");

    const table = doc.createElement("table");
    table.className = "scorecard-table";

    const thead = doc.createElement("thead");
    const headRow = doc.createElement("tr");
    for (const col of ["Ensemble", "Method", "Members", "OOF-CV", "Gain", "Corr", "Infer (s)"]) {
      const th = doc.createElement("th");
      th.setAttribute("scope", "col");
      th.textContent = col;
      headRow.appendChild(th);
    }
    thead.appendChild(headRow);

    const tbody = doc.createElement("tbody");
    for (const ens of ensembles) {
      const tr = doc.createElement("tr");
      const rowTh = doc.createElement("th");
      rowTh.setAttribute("scope", "row");
      rowTh.className = "scorecard-row-th";
      const ensId = String(ens.ensemble_id || "-");
      rowTh.title = ensId;
      rowTh.textContent = ens.is_latest ? `${shortBranchName(ensId, 16)} ★` : shortBranchName(ensId, 18);
      tr.appendChild(rowTh);

      const members = Array.isArray(ens.members) ? ens.members : [];
      const memberStr = members.map((m) => `#${m.eval_id}`).join(", ") || "-";
      const redacted = Boolean(ens.redacted);
      const gainStr = redacted
        ? "REDACTED"
        : isFiniteNum(ens.val_gain_over_best_single)
          ? `${ens.val_gain_over_best_single >= 0 ? "+" : ""}${fmtScorecardNum(ens.val_gain_over_best_single, 4)}`
          : "-";
      const vals = [
        String(ens.method || "-"),
        memberStr,
        redacted ? "REDACTED" : fmtScorecardNum(ens.val_cv_score, 5),
        gainStr,
        redacted ? "REDACTED" : fmtScorecardNum(ens.mean_pairwise_error_corr, 3),
        fmtScorecardNum(ens.total_infer_s, 3),
      ];
      for (const val of vals) {
        const td = doc.createElement("td");
        td.textContent = val;
        tr.appendChild(td);
      }
      tbody.appendChild(tr);
    }
    table.append(thead, tbody);
    tableWrap.appendChild(table);
    panelEl.appendChild(tableWrap);
  }
}

export function createTrainingView(hostEl) {
  if (!hostEl) {
    return { update() {}, render() {}, destroy() {} };
  }

  const icon = buildExactWeaveIcon();

  const stage = document.createElement("div");
  stage.className = "training-canvas-stage";

  const canvas = document.createElement("canvas");
  canvas.className = "training-unwind-canvas";
  canvas.setAttribute("aria-hidden", "true");

  const svg = svgEl("svg", {
    class: "training-plot-svg",
    role: "img",
    "aria-label": "Current training curve and sealed evaluation trajectory",
  });

  const progressStack = document.createElement("div");
  progressStack.className = "emblem-progress-stack";

  const primaryProgItem = document.createElement("div");
  primaryProgItem.className = "emblem-progress-item";

  const primaryProgLabel = document.createElement("label");
  primaryProgLabel.className = "emblem-progress-label";
  primaryProgLabel.setAttribute("for", "training-progress-primary");
  primaryProgLabel.textContent = "Epoch (--/--)";

  const primaryProgBar = document.createElement("progress");
  primaryProgBar.className = "emblem-progress-bar";
  primaryProgBar.id = "training-progress-primary";
  primaryProgBar.max = 1;
  primaryProgBar.value = 0;

  primaryProgItem.append(primaryProgLabel, primaryProgBar);

  const secondaryProgItem = document.createElement("div");
  secondaryProgItem.className = "emblem-progress-item";
  secondaryProgItem.hidden = true;

  const secondaryProgLabel = document.createElement("label");
  secondaryProgLabel.className = "emblem-progress-label";
  secondaryProgLabel.setAttribute("for", "training-progress-secondary");
  secondaryProgLabel.textContent = "Step (--/--)";

  const secondaryProgBar = document.createElement("progress");
  secondaryProgBar.className = "emblem-progress-bar is-secondary";
  secondaryProgBar.id = "training-progress-secondary";
  secondaryProgBar.max = 1;
  secondaryProgBar.value = 0;

  secondaryProgItem.append(secondaryProgLabel, secondaryProgBar);
  progressStack.append(primaryProgItem, secondaryProgItem);

  const bottomProgressStack = document.createElement("div");
  bottomProgressStack.className = "emblem-progress-stack";

  const evalProgItem = document.createElement("div");
  evalProgItem.className = "emblem-progress-item";

  const evalProgLabel = document.createElement("label");
  evalProgLabel.className = "emblem-progress-label";
  evalProgLabel.setAttribute("for", "training-progress-evals");
  evalProgLabel.textContent = "Evaluations (--/--)";

  const evalProgBar = document.createElement("progress");
  evalProgBar.className = "emblem-progress-bar";
  evalProgBar.id = "training-progress-evals";
  evalProgBar.max = 1;
  evalProgBar.value = 0;

  evalProgItem.append(evalProgLabel, evalProgBar);
  bottomProgressStack.append(evalProgItem);

  const portfolioControls = document.createElement("div");
  portfolioControls.className = "portfolio-controls";
  portfolioControls.setAttribute("role", "toolbar");
  portfolioControls.setAttribute("focusgroup", "toolbar wrap");
  portfolioControls.setAttribute("aria-label", "Portfolio branch and metric controls");
  portfolioControls.hidden = true;

  const branchPillsEl = document.createElement("div");
  branchPillsEl.className = "portfolio-branch-pills";
  branchPillsEl.setAttribute("role", "group");
  branchPillsEl.setAttribute("aria-label", "Portfolio branches");

  const modeToggleEl = document.createElement("div");
  modeToggleEl.className = "mode-toggle";
  modeToggleEl.setAttribute("role", "group");
  modeToggleEl.setAttribute("aria-label", "Training plot series");

  const modeButtons = [];
  for (const [modeKey, label] of [
    ["both", "Both"],
    ["metric", "Metric"],
    ["loss", "Loss"],
  ]) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "mode-toggle-btn";
    btn.dataset.mode = modeKey;
    btn.setAttribute("aria-pressed", modeKey === "both" ? "true" : "false");
    btn.textContent = label;
    modeToggleEl.appendChild(btn);
    modeButtons.push(btn);
  }

  portfolioControls.append(branchPillsEl, modeToggleEl);

  const tooltip = document.createElement("div");
  tooltip.className = "plot-tooltip";
  tooltip.setAttribute("role", "tooltip");
  tooltip.hidden = true;

  const portfolioPanelsGrid = document.createElement("div");
  portfolioPanelsGrid.className = "portfolio-panels-grid";
  portfolioPanelsGrid.dataset.role = "portfolio-panels-grid";
  portfolioPanelsGrid.hidden = true;

  const diversityPanel = document.createElement("aside");
  diversityPanel.className = "portfolio-diversity-panel";
  diversityPanel.dataset.role = "portfolio-diversity-panel";
  diversityPanel.setAttribute("aria-label", "Portfolio error correlation and blend gain");
  diversityPanel.hidden = true;

  const scorecardPanel = document.createElement("aside");
  scorecardPanel.className = "portfolio-scorecard-panel";
  scorecardPanel.dataset.role = "portfolio-scorecard-panel";
  scorecardPanel.setAttribute("aria-label", "Portfolio efficiency scorecard");
  scorecardPanel.hidden = true;

  const breadthPanel = document.createElement("aside");
  breadthPanel.className = "portfolio-breadth-panel";
  breadthPanel.dataset.role = "portfolio-breadth-panel";
  breadthPanel.setAttribute("aria-label", "Diversity ensembles, distillation and catalog priors");
  breadthPanel.hidden = true;

  portfolioPanelsGrid.append(diversityPanel, scorecardPanel, breadthPanel);
  stage.append(canvas, svg, portfolioControls, progressStack, bottomProgressStack, tooltip);
  hostEl.replaceChildren(stage, portfolioPanelsGrid);

  const ctx = canvas.getContext("2d");
  let latestPayload = null;
  let resizeObserver = null;
  let selectedBranchId = null;
  let hoveredBranchId = null;
  let metricMode = "both";
  let restoringPillFocus = false;

  const supportsFocusGroup =
    typeof HTMLElement !== "undefined" && "focusGroup" in HTMLElement.prototype;

  function syncToolbarRovingTabindex() {
    if (supportsFocusGroup) return;
    const items = Array.from(portfolioControls.querySelectorAll("button"));
    if (items.length === 0) return;
    const activeEl = document.activeElement;
    const activeIdx = items.indexOf(activeEl);
    const zeroIdx = activeIdx >= 0 ? activeIdx : items.findIndex((b) => b.tabIndex === 0);
    const chosenIdx = zeroIdx >= 0 ? zeroIdx : 0;
    items.forEach((b, idx) => {
      b.tabIndex = idx === chosenIdx ? 0 : -1;
    });
  }

  if (!supportsFocusGroup) {
    portfolioControls.addEventListener("focusin", (ev) => {
      const items = Array.from(portfolioControls.querySelectorAll("button"));
      if (items.includes(ev.target)) {
        items.forEach((b) => {
          b.tabIndex = b === ev.target ? 0 : -1;
        });
      }
    });
    portfolioControls.addEventListener("keydown", (ev) => {
      const items = Array.from(portfolioControls.querySelectorAll("button"));
      if (items.length === 0) return;
      const curIdx = items.indexOf(document.activeElement);
      if (curIdx < 0) return;
      const rtl = getComputedStyle(portfolioControls).direction === "rtl";
      let nextIdx = -1;
      if (ev.key === "ArrowRight") {
        nextIdx = (curIdx + (rtl ? -1 : 1) + items.length) % items.length;
      } else if (ev.key === "ArrowLeft") {
        nextIdx = (curIdx + (rtl ? 1 : -1) + items.length) % items.length;
      } else if (ev.key === "Home") {
        nextIdx = 0;
      } else if (ev.key === "End") {
        nextIdx = items.length - 1;
      }
      if (nextIdx >= 0) {
        ev.preventDefault();
        items.forEach((b, i) => {
          b.tabIndex = i === nextIdx ? 0 : -1;
        });
        items[nextIdx].focus();
      }
    });
  }

  for (const btn of modeButtons) {
    btn.addEventListener("click", () => {
      const nextMode = btn.dataset.mode || "both";
      if (nextMode !== metricMode) {
        metricMode = nextMode;
        for (const mBtn of modeButtons) {
          mBtn.setAttribute("aria-pressed", mBtn.dataset.mode === metricMode ? "true" : "false");
        }
        render();
      }
    });
  }

  function showTooltip(lines, px, py, stageW, stageH) {
    tooltip.replaceChildren();
    for (const [k, v, cls, swatchColor] of lines) {
      const row = document.createElement("div");
      row.className = "plot-tooltip-row";
      const kEl = document.createElement("span");
      kEl.className = swatchColor ? "plot-tooltip-key plot-tooltip-key-wrap" : "plot-tooltip-key";
      if (swatchColor) {
        const dot = document.createElement("span");
        dot.className = "plot-tooltip-swatch";
        dot.style.backgroundColor = swatchColor;
        const txt = document.createElement("span");
        txt.textContent = k;
        kEl.append(dot, txt);
      } else {
        kEl.textContent = k;
      }
      const vEl = document.createElement("span");
      vEl.className = `plot-tooltip-val${cls ? ` ${cls}` : ""}`;
      vEl.textContent = v;
      row.append(kEl, vEl);
      tooltip.appendChild(row);
    }
    tooltip.hidden = false;
    const tipW = tooltip.offsetWidth || 170;
    const tipH = tooltip.offsetHeight || 74;
    const left = px + 14 + tipW > stageW - 12 ? Math.max(12, px - tipW - 14) : px + 14;
    const top = Math.max(12, Math.min(stageH - tipH - 12, py - tipH * 0.5));
    tooltip.style.left = `${Math.round(left)}px`;
    tooltip.style.top = `${Math.round(top)}px`;
  }

  function hideTooltip() {
    tooltip.hidden = true;
  }

  function applyProgressBar(labelEl, barEl, barState) {
    labelEl.textContent = barState.labelText;
    barEl.classList.toggle("is-secondary", barState.tone === "secondary");
    barEl.max = barState.max;
    if (barState.indeterminate) {
      barEl.removeAttribute("value");
    } else {
      barEl.value = barState.value;
    }
  }

  function reconcileBranchPills(branches, leaderBranchId) {
    reconcileBranchPillsDOM({
      doc: document,
      containerEl: branchPillsEl,
      toolbarEl: portfolioControls,
      branches,
      selectedBranchId,
      leaderBranchId,
      supportsFocusGroup,
      syncToolbarRovingTabindex,
      onRestoreFocusStart: () => {
        restoringPillFocus = true;
      },
      onRestoreFocusEnd: () => {
        restoringPillFocus = false;
      },
      bindPillEvents: (pill, bid) => {
        pill.addEventListener("click", () => {
          selectedBranchId = selectedBranchId === bid ? null : bid;
          render();
        });
        pill.addEventListener("mouseenter", () => {
          if (hoveredBranchId !== bid) {
            hoveredBranchId = bid;
            render();
          }
        });
        pill.addEventListener("mouseleave", () => {
          if (hoveredBranchId === bid) {
            hoveredBranchId = null;
            render();
          }
        });
        pill.addEventListener("focus", () => {
          if (hoveredBranchId !== bid) {
            hoveredBranchId = bid;
            if (!restoringPillFocus) render();
          }
        });
        pill.addEventListener("blur", () => {
          if (hoveredBranchId === bid) {
            hoveredBranchId = null;
            if (!restoringPillFocus) render();
          }
        });
      },
    });
    for (const mBtn of modeButtons) {
      mBtn.setAttribute("aria-pressed", mBtn.dataset.mode === metricMode ? "true" : "false");
    }
  }

  function renderPortfolio({
    width,
    height,
    compact,
    status,
    live,
    summary,
    ledger,
    higherIsBetter,
    policyMetric,
    fullMetricLabel,
    shortMetric,
    refScore,
  }) {
    const trainData = buildPortfolioTrainingSeries(live, {
      metricMode,
      selectedBranchId,
      hoveredBranchId,
    });
    const evalData = buildPortfolioEvalSeries(ledger, live, {
      selectedBranchId,
      hoveredBranchId,
      higherIsBetter,
    });

    // Combine branch list from live.portfolio.branches or evalData series
    const pillBranches =
      trainData.series.length > 0
        ? trainData.series
        : evalData.series
            .filter((s) => s.branchId !== "__shared__")
            .map((s) => ({
              branchId: s.branchId,
              displayName: s.displayName,
              colorHex: s.colorHex,
              state: s.state,
              isActive: s.state === "active",
              isPruned: s.isPruned,
            }));

    if (selectedBranchId && !pillBranches.some((b) => b.branchId === selectedBranchId)) {
      selectedBranchId = null;
    }

    const bestEvalPt =
      evalData.globalBestEvalId !== null
        ? evalData.allPoints.find((p) => p.evalId === evalData.globalBestEvalId) || null
        : null;
    const leaderBranchId = bestEvalPt && bestEvalPt.branchId ? bestEvalPt.branchId : null;

    reconcileBranchPills(pillBranches, leaderBranchId);
    portfolioControls.hidden = false;

    const diversityState = computePortfolioDiversityState(live, summary);
    renderPortfolioDiversityPanel(diversityPanel, diversityState, { doc: document });
    const scorecardState = computePortfolioScorecardState(live, summary);
    renderPortfolioScorecardPanel(scorecardPanel, scorecardState, { doc: document });
    const breadthState = computeBreadthPanelState(live, summary);
    renderBreadthPanel(breadthPanel, breadthState, { doc: document });
    portfolioPanelsGrid.hidden =
      diversityPanel.hidden && scorecardPanel.hidden && breadthPanel.hidden;

    const gridCount = 4;
    const hasLoss = trainData.hasLoss;
    const hasMetric = trainData.hasMetric;
    const hasTrainData = hasLoss || hasMetric;
    const metricOnLeftOnly = !hasLoss && hasMetric;
    const hasEvalData = evalData.allPoints.length > 0;

    const allMetricVals = trainData.series.flatMap((s) => s.metricPts.map((p) => p.val));
    const includeTrainRef = hasMetric && shouldIncludeReference(allMetricVals, refScore, higherIsBetter);
    const [lossLo, lossHi] = trainData.lossBounds || [0, 1];
    const lossSpan = Math.max(1e-12, lossHi - lossLo);
    const lossTicks = linearTicks(lossLo, lossHi, gridCount);
    const lossTickLabels = fmtAxisTicks(lossTicks, lossSpan);

    const [metLo, metHi] = includeTrainRef
      ? niceBounds([...allMetricVals, refScore], 0.22)
      : trainData.metricBounds || [0, 1];
    const metSpan = Math.max(1e-12, metHi - metLo);
    const metricTicks = linearTicks(metLo, metHi, gridCount);
    const metricTickLabels = fmtAxisTicks(metricTicks, metSpan);

    const evalValues = evalData.allPoints.map((p) => p.val);
    const includeEvalRef = shouldIncludeReference(evalValues, refScore, higherIsBetter);
    const [evalLo, evalHi] = includeEvalRef
      ? niceBounds([...evalValues, refScore], 0.22)
      : evalData.yBounds || [0, 1];
    const evalSpan = Math.max(1e-12, evalHi - evalLo);
    const evalTicks = linearTicks(evalLo, evalHi, gridCount);
    const evalTickLabels = fmtAxisTicks(evalTicks, evalSpan);

    const evalMetricName =
      evalData.allPoints.length > 0
        ? evalData.allPoints[evalData.allPoints.length - 1].metricName
        : policyMetric;
    const shortEvalMetric = shortMetricLabel(evalMetricName);

    const topLeftLabelsForPad = hasLoss
      ? lossTickLabels
      : metricOnLeftOnly
        ? metricTickLabels
        : ["0.0"];
    const topMaxLeftChars = Math.max(3, ...topLeftLabelsForPad.map((s) => s.length));
    const topLeftTickWidth = Math.round(topMaxLeftChars * 6.8);
    const topLeftPad = Math.max(54, topLeftTickWidth + 32);

    const botLeftLabelsForPad = hasEvalData ? evalTickLabels : ["0.0"];
    const botMaxLeftChars = Math.max(3, ...botLeftLabelsForPad.map((s) => s.length));
    const botLeftTickWidth = Math.round(botMaxLeftChars * 6.8);
    const botLeftPad = Math.max(54, botLeftTickWidth + 32);

    const sharedLeftPad = Math.max(topLeftPad, botLeftPad);
    const topMaxRightChars =
      hasMetric && !metricOnLeftOnly ? Math.max(3, ...metricTickLabels.map((s) => s.length)) : 0;
    const topRightTickWidth = Math.round(topMaxRightChars * 6.8);
    const sharedRightPad =
      hasMetric && !metricOnLeftOnly ? Math.max(58, topRightTickWidth + 34) : 18;

    const pfProg = computePortfolioProgressBars(live, summary, ledger, selectedBranchId);
    const progressBars = pfProg.topBars;

    const emblemHeight = compact
      ? Math.round(Math.min(209, width * 0.468, height * 0.243))
      : Math.round(Math.min(275, width * 0.198, height * 0.369));
    const iconScale = emblemHeight / 149.42;
    const emblemHalfW = 62.3 * iconScale;
    const emblemCx = width * 0.5;
    const emblemCy = height * 0.5;

    let areaLeft;
    let areaRight;
    let topAreaTop;
    let topAreaBottom;
    let botAreaTop;
    let botAreaBottom;

    if (compact) {
      areaLeft = 10;
      areaRight = width - 10;
      topAreaTop = 12;
      const topStackClearance = progressBars.length >= 2 ? 88 : 48;
      topAreaBottom = Math.round(emblemCy - emblemHeight * 0.56 - topStackClearance);
      botAreaTop = Math.round(emblemCy + emblemHeight * 0.56 + 48);
      botAreaBottom = height - 18;
    } else {
      const rightMargin = Math.max(20, Math.round(width * 0.02));
      areaLeft = Math.max(emblemCx + emblemHalfW + 18, width * 0.58);
      areaRight = width - rightMargin;
      topAreaTop = 14;
      topAreaBottom = Math.round(height * 0.485);
      botAreaTop = Math.round(height * 0.54);
      botAreaBottom = height - 22;
    }

    const plotLeft = areaLeft + sharedLeftPad;
    const plotRight = areaRight - sharedRightPad;
    const plotW = Math.max(80, plotRight - plotLeft);

    // Position controls cleanly across the top-right plot header without colliding with emblem/axes
    const controlsLeft = Math.max(areaLeft + 8, plotLeft - 4);
    const controlsWidth = Math.max(180, areaRight - controlsLeft);
    portfolioControls.style.left = `${Math.round(controlsLeft)}px`;
    portfolioControls.style.top = `${Math.round(topAreaTop)}px`;
    portfolioControls.style.width = `${Math.round(controlsWidth)}px`;
    const measuredControlsH = Math.max(28, Math.round(portfolioControls.offsetHeight || 30));

    const topPlotTop = topAreaTop + measuredControlsH + 14;
    const topPlotBottom = Math.max(topPlotTop + 110, topAreaBottom - 34);
    const botPlotTop = Math.max(topPlotBottom + 48, botAreaTop + 14);
    const botPlotBottom = Math.max(botPlotTop + 110, botAreaBottom - 36);
    const topPlotH = Math.max(80, topPlotBottom - topPlotTop);
    const botPlotH = Math.max(80, botPlotBottom - botPlotTop);

    // Center emblem progress bars
    const emblemTopY = emblemCy - emblemHeight * 0.5;
    const idealBarW = Math.round(emblemHalfW * 2.16);
    const maxSafeBarW = compact
      ? Math.max(150, width - 32)
      : Math.max(150, Math.floor((areaLeft - emblemCx - 10) * 2));
    const barWidth = Math.min(idealBarW, maxSafeBarW);
    const stackBottomPx = Math.round(height - (emblemTopY - (compact ? 14 : 20)));
    progressStack.style.left = `${Math.round(emblemCx)}px`;
    progressStack.style.bottom = `${Math.max(12, stackBottomPx)}px`;
    progressStack.style.width = `${barWidth}px`;

    applyProgressBar(primaryProgLabel, primaryProgBar, progressBars[0]);
    if (progressBars.length >= 2) {
      secondaryProgItem.hidden = false;
      applyProgressBar(secondaryProgLabel, secondaryProgBar, progressBars[1]);
    } else {
      secondaryProgItem.hidden = true;
    }

    const emblemBottomY = emblemCy + emblemHeight * 0.5;
    const bottomStackTopPx = Math.round(emblemBottomY + (compact ? 14 : 20));
    bottomProgressStack.style.left = `${Math.round(emblemCx)}px`;
    bottomProgressStack.style.top = `${Math.min(height - 36, bottomStackTopPx)}px`;
    bottomProgressStack.style.width = `${barWidth}px`;
    applyProgressBar(evalProgLabel, evalProgBar, pfProg.evalBar);

    // Subtle atmospheric radial glow behind centered emblem
    const glow = ctx.createRadialGradient(
      emblemCx,
      emblemCy,
      emblemHeight * 0.08,
      emblemCx,
      emblemCy,
      emblemHeight * 0.78
    );
    glow.addColorStop(0, "rgba(42, 210, 203, 0.13)");
    glow.addColorStop(0.52, "rgba(15, 28, 45, 0.28)");
    glow.addColorStop(1, "rgba(7, 13, 22, 0)");
    ctx.fillStyle = glow;
    ctx.beginPath();
    ctx.arc(emblemCx, emblemCy, emblemHeight * 0.78, 0, Math.PI * 2);
    ctx.fill();

    const exits = drawUnwindingWeaveEmblem(ctx, icon, {
      cx: emblemCx,
      cy: emblemCy,
      iconScale,
    });

    svg.setAttribute("viewBox", `0 0 ${width} ${height}`);
    svg.replaceChildren();

    // =======================================================================
    // TOP-RIGHT PLOT (MULTI-BRANCH): Solid = Val Metric, Dashed = Train Loss
    // =======================================================================
    const trainXMin = trainData.xMin;
    const trainXMax = trainData.xMax;
    const xUnit = trainData.xUnit;
    const xLabel = trainData.xLabel;
    const trainXToPx = (xv) => plotLeft + ((xv - trainXMin) / (trainXMax - trainXMin)) * plotW;
    const lossToPx = (lv) => topPlotBottom - ((lv - lossLo) / lossSpan) * topPlotH;
    const metricToPx = (mv) => topPlotBottom - ((mv - metLo) / metSpan) * topPlotH;

    appendLAxes(svg, {
      plotLeft,
      plotRight,
      plotTop: topPlotTop,
      plotBottom: topPlotBottom,
    });

    for (let i = 0; i < gridCount; i += 1) {
      const frac = i / (gridCount - 1);
      const y = topPlotBottom - frac * topPlotH;

      svg.appendChild(
        svgEl("line", {
          x1: (plotLeft - 5).toFixed(1),
          y1: y.toFixed(1),
          x2: plotLeft.toFixed(1),
          y2: y.toFixed(1),
          stroke: AXIS_BAR_COLOR,
          "stroke-width": "1.5",
        })
      );

      if (i > 0) {
        svg.appendChild(
          svgEl("line", {
            x1: plotLeft.toFixed(1),
            y1: y.toFixed(1),
            x2: plotRight.toFixed(1),
            y2: y.toFixed(1),
            stroke: "rgba(138, 163, 184, 0.07)",
            "stroke-width": "1",
          })
        );
      }

      if (hasLoss) {
        const lt = svgEl("text", {
          x: (plotLeft - 10).toFixed(1),
          y: (y + 3.5).toFixed(1),
          "text-anchor": "end",
          class: "axis-tick is-neutral",
        });
        lt.textContent = lossTickLabels[i];
        svg.appendChild(lt);
      } else if (metricOnLeftOnly) {
        const mtL = svgEl("text", {
          x: (plotLeft - 10).toFixed(1),
          y: (y + 3.5).toFixed(1),
          "text-anchor": "end",
          class: "axis-tick is-neutral",
        });
        mtL.textContent = metricTickLabels[i];
        svg.appendChild(mtL);
      }

      if (hasMetric && !metricOnLeftOnly) {
        const mt = svgEl("text", {
          x: (plotRight + 10).toFixed(1),
          y: (y + 3.5).toFixed(1),
          "text-anchor": "start",
          class: "axis-tick is-neutral",
        });
        mt.textContent = metricTickLabels[i];
        svg.appendChild(mt);
      }
    }

    const topMidY = (topPlotTop + topPlotBottom) * 0.5;
    const topLeftTitleX = plotLeft - 10 - topLeftTickWidth - 13;
    const topLeftTitle = svgEl("text", {
      x: topLeftTitleX.toFixed(1),
      y: topMidY.toFixed(1),
      "text-anchor": "middle",
      "dominant-baseline": "central",
      transform: `rotate(-90 ${topLeftTitleX.toFixed(1)} ${topMidY.toFixed(1)})`,
      class: "axis-caption is-neutral",
    });
    topLeftTitle.textContent = hasLoss || !hasMetric ? "LOSS" : shortMetric;
    svg.appendChild(topLeftTitle);

    if (hasMetric && !metricOnLeftOnly) {
      const topRightTitleX = plotRight + 10 + topRightTickWidth + 14;
      const topRightTitle = svgEl("text", {
        x: topRightTitleX.toFixed(1),
        y: topMidY.toFixed(1),
        "text-anchor": "middle",
        "dominant-baseline": "central",
        transform: `rotate(90 ${topRightTitleX.toFixed(1)} ${topMidY.toFixed(1)})`,
        class: "axis-caption is-neutral",
      });
      topRightTitle.textContent = shortMetric;
      svg.appendChild(topRightTitle);
    }

    const trainXTicks = computeNiceXTicks(trainXMin, trainXMax, xUnit);
    let lastTrainTickPx = -Infinity;
    for (const xv of trainXTicks) {
      const x = trainXToPx(xv);
      if (x < plotLeft - 1 || x > plotRight + 1) continue;
      if (x - lastTrainTickPx < 34) continue;
      lastTrainTickPx = x;
      svg.appendChild(
        svgEl("line", {
          x1: x.toFixed(1),
          y1: topPlotBottom.toFixed(1),
          x2: x.toFixed(1),
          y2: (topPlotBottom + 5).toFixed(1),
          stroke: AXIS_BAR_COLOR,
          "stroke-width": "1.5",
        })
      );
      const tx = svgEl("text", {
        x: x.toFixed(1),
        y: (topPlotBottom + 19).toFixed(1),
        "text-anchor": "middle",
        class: "axis-tick is-epoch",
      });
      tx.textContent = fmtXTick(xv, xUnit);
      svg.appendChild(tx);
    }

    if (xUnit !== "epoch") {
      const xCap = svgEl("text", {
        x: plotRight.toFixed(1),
        y: (topPlotBottom + 32).toFixed(1),
        "text-anchor": "end",
        class: "axis-caption is-epoch",
      });
      xCap.textContent = xLabel.toUpperCase();
      svg.appendChild(xCap);
    }

    if (includeTrainRef && isFiniteNum(refScore)) {
      appendRefLine(svg, {
        plotLeft,
        plotRight,
        plotTop: topPlotTop,
        plotBottom: topPlotBottom,
        ry: metricToPx(refScore),
        refScore,
      });
    }

    // Draw branches back-to-front: dimmed/pruned first, normal next, focused last
    const orderedTrainSeries = [...trainData.series].sort((a, b) => {
      const rank = (s) => (s.isFocused ? 3 : !s.isDimmed && !s.isPruned ? 2 : 1);
      return rank(a) - rank(b);
    });

    const hasFocus = trainData.focusBranchId !== null;
    for (const s of orderedTrainSeries) {
      const branchOp = hasFocus
        ? s.isFocused
          ? s.isPruned
            ? 0.85
            : 1.0
          : 0.16
        : s.isPruned
          ? 0.28
          : 0.94;

      if (s.lossPts.length >= 2) {
        const lPtsStr = s.lossPts
          .map((p) => `${trainXToPx(p.x).toFixed(1)},${lossToPx(p.loss).toFixed(1)}`)
          .join(" ");
        svg.appendChild(
          svgEl("polyline", {
            points: lPtsStr,
            fill: "none",
            stroke: s.colorHex,
            "stroke-width": s.isFocused ? "2.1" : "1.7",
            "stroke-dasharray": "5 3",
            "stroke-linecap": "round",
            "stroke-linejoin": "round",
            opacity: (branchOp * 0.84).toFixed(2),
          })
        );
      }
      if (s.lossPts.length >= 1) {
        const lastL = s.lossPts[s.lossPts.length - 1];
        svg.appendChild(
          svgEl("circle", {
            cx: trainXToPx(lastL.x).toFixed(1),
            cy: lossToPx(lastL.loss).toFixed(1),
            r: s.isFocused ? "3.6" : "3.1",
            fill: "#070D16",
            stroke: s.colorHex,
            "stroke-width": "1.7",
            opacity: branchOp.toFixed(2),
          })
        );
      }

      if (s.metricPts.length >= 2) {
        const mPtsStr = s.metricPts
          .map((p) => `${trainXToPx(p.x).toFixed(1)},${metricToPx(p.val).toFixed(1)}`)
          .join(" ");
        svg.appendChild(
          svgEl("polyline", {
            points: mPtsStr,
            fill: "none",
            stroke: s.colorHex,
            "stroke-width": s.isFocused ? "2.8" : "2.1",
            "stroke-linecap": "round",
            "stroke-linejoin": "round",
            opacity: branchOp.toFixed(2),
          })
        );
      }
      if (s.metricPts.length >= 1) {
        const lastM = s.metricPts[s.metricPts.length - 1];
        const lmx = trainXToPx(lastM.x);
        const lmy = metricToPx(lastM.val);
        if (s.isActive && !s.isPruned && branchOp >= 0.5) {
          svg.appendChild(
            svgEl("circle", {
              cx: lmx.toFixed(1),
              cy: lmy.toFixed(1),
              r: "7.5",
              fill: hexToRgba(s.colorHex, 0.22),
            })
          );
        }
        svg.appendChild(
          svgEl("circle", {
            cx: lmx.toFixed(1),
            cy: lmy.toFixed(1),
            r: s.isFocused ? "4.5" : "3.9",
            fill: s.colorHex,
            stroke: "#070D16",
            "stroke-width": "1.6",
            opacity: branchOp.toFixed(2),
          })
        );
      }
    }

    // Upper-right unwinding strand -> focused or active/leading branch curve
    const strandTrainBranch =
      trainData.series.find((s) => s.isFocused && (s.metricPts.length > 0 || s.lossPts.length > 0)) ||
      trainData.series.find(
        (s) => s.branchId === leaderBranchId && (s.metricPts.length > 0 || s.lossPts.length > 0)
      ) ||
      trainData.series.find((s) => s.isActive && !s.isPruned && (s.metricPts.length > 0 || s.lossPts.length > 0)) ||
      trainData.series.find((s) => s.metricPts.length > 0 || s.lossPts.length > 0) ||
      null;

    let trainTargetX = plotLeft + 28;
    let trainTargetY = topPlotBottom - topPlotH * 0.35;
    let trainIncomingSlope = -0.22;
    const topRibbonColor = strandTrainBranch ? strandTrainBranch.colorHex : exits.top.color;

    if (strandTrainBranch) {
      if (strandTrainBranch.metricPts.length > 0) {
        const pts = strandTrainBranch.metricPts;
        trainTargetX = trainXToPx(pts[0].x);
        trainTargetY = metricToPx(pts[0].val);
        if (pts.length >= 2) {
          const dxSeg = trainXToPx(pts[1].x) - trainTargetX;
          const dySeg = metricToPx(pts[1].val) - trainTargetY;
          trainIncomingSlope = dxSeg > 1 ? Math.max(-0.85, Math.min(0.85, dySeg / dxSeg)) : -0.22;
        }
      } else if (strandTrainBranch.lossPts.length > 0) {
        const pts = strandTrainBranch.lossPts;
        trainTargetX = trainXToPx(pts[0].x);
        trainTargetY = lossToPx(pts[0].loss);
        if (pts.length >= 2) {
          const dxSeg = trainXToPx(pts[1].x) - trainTargetX;
          const dySeg = lossToPx(pts[1].loss) - trainTargetY;
          trainIncomingSlope = dxSeg > 1 ? Math.max(-0.85, Math.min(0.85, dySeg / dxSeg)) : -0.22;
        }
      }
    }

    const topCtrl = buildRibbonControlPoints(
      exits.top,
      trainTargetX,
      trainTargetY,
      trainIncomingSlope,
      {
        compact,
        position: "top",
        plotLeft,
        plotRight,
        plotTop: topPlotTop,
        plotBottom: topPlotBottom,
      }
    );
    drawTaperedRibbon(ctx, topCtrl.p0, topCtrl.p1, topCtrl.p2, topCtrl.p3, {
      startWidth: exits.top.ribbonWidthPx,
      endWidth: 2.6,
      borderPad: exits.top.borderPadPx,
      startColor: exits.top.startColor,
      color: topRibbonColor,
      glowColor: hexToRgba(topRibbonColor, 0.14),
      borderColor: exits.top.borderColor,
    });

    // Unified vertical crosshair + multi-branch hover tooltip for Top-Right plot
    if (hasTrainData) {
      const crosshair = svgEl("line", {
        x1: "0",
        y1: topPlotTop.toFixed(1),
        x2: "0",
        y2: topPlotBottom.toFixed(1),
        stroke: "rgba(224, 230, 237, 0.24)",
        "stroke-width": "1",
        "stroke-dasharray": "3 3",
        visibility: "hidden",
      });
      svg.appendChild(crosshair);

      const overlay = svgEl("rect", {
        x: plotLeft.toFixed(1),
        y: topPlotTop.toFixed(1),
        width: plotW.toFixed(1),
        height: topPlotH.toFixed(1),
        fill: "transparent",
        class: "plot-hit",
      });
      overlay.addEventListener("mousemove", (ev) => {
        const sRect = svg.getBoundingClientRect();
        const mx = ((ev.clientX - sRect.left) / Math.max(1, sRect.width)) * width;
        const targetXv = trainXMin + ((mx - plotLeft) / plotW) * (trainXMax - trainXMin);

        let anchorX = null;
        let bestDist = Infinity;
        for (const s of trainData.series) {
          for (const p of [...s.metricPts, ...s.lossPts]) {
            const d = Math.abs(p.x - targetXv);
            if (d < bestDist) {
              bestDist = d;
              anchorX = p.x;
            }
          }
        }
        if (anchorX === null) return;

        const cx = trainXToPx(anchorX);
        crosshair.setAttribute("x1", cx.toFixed(1));
        crosshair.setAttribute("x2", cx.toFixed(1));
        crosshair.setAttribute("visibility", "visible");

        const snapTol = Math.max(0.6, (trainXMax - trainXMin) * 0.14);
        const branchReadouts = [];
        for (const s of trainData.series) {
          let nearM = null;
          let nearMD = Infinity;
          for (const mp of s.metricPts) {
            const d = Math.abs(mp.x - anchorX);
            if (d < nearMD) {
              nearMD = d;
              nearM = mp;
            }
          }
          let nearL = null;
          let nearLD = Infinity;
          for (const lp of s.lossPts) {
            const d = Math.abs(lp.x - anchorX);
            if (d < nearLD) {
              nearLD = d;
              nearL = lp;
            }
          }
          const mValid = nearM && nearMD <= snapTol ? nearM : null;
          const lValid = nearL && nearLD <= snapTol ? nearL : null;
          if (!mValid && !lValid) continue;
          branchReadouts.push({
            s,
            metricVal: mValid ? mValid.val : null,
            lossVal: lValid ? lValid.loss : mValid && isFiniteNum(mValid.loss) ? mValid.loss : null,
          });
        }

        branchReadouts.sort((a, b) => {
          if (a.metricVal !== null && b.metricVal !== null) {
            return higherIsBetter ? b.metricVal - a.metricVal : a.metricVal - b.metricVal;
          }
          if (a.metricVal !== null) return -1;
          if (b.metricVal !== null) return 1;
          if (a.lossVal !== null && b.lossVal !== null) return a.lossVal - b.lossVal;
          return 0;
        });

        const headingX =
          xUnit === "epoch" || xUnit === "phase" || xUnit === "fold" || xUnit === "trial"
            ? `${xLabel} ${anchorX.toFixed(anchorX % 1 === 0 ? 0 : 2)}`
            : `${xLabel} ${Math.round(anchorX).toLocaleString()}`;
        const rows = [[headingX, "", "is-head"]];
        for (const br of branchReadouts) {
          const parts = [];
          if (br.metricVal !== null) parts.push(fmtSmartReadout(br.metricVal));
          if (br.lossVal !== null) parts.push(`L ${fmtSmartReadout(br.lossVal)}`);
          const nameTag = br.s.isPruned ? `${br.s.displayName} (pruned)` : br.s.displayName;
          rows.push([nameTag, parts.join(" \u00b7 "), "", br.s.colorHex]);
        }
        showTooltip(rows, cx, topPlotTop + topPlotH * 0.45, width, height);
      });
      overlay.addEventListener("mouseleave", () => {
        crosshair.setAttribute("visibility", "hidden");
        hideTooltip();
      });
      svg.appendChild(overlay);
    } else {
      const emptyTxt = svgEl("text", {
        x: (plotLeft + plotW * 0.5).toFixed(1),
        y: (topPlotTop + topPlotH * 0.5).toFixed(1),
        "text-anchor": "middle",
        class: "plot-empty-text",
      });
      emptyTxt.textContent =
        status === "empty" && !live
          ? "No active laboratory found."
          : status === "error" && !live
            ? "Unable to reach Weave server."
            : "Waiting for live branch telemetry...";
      svg.appendChild(emptyTxt);
    }

    // =======================================================================
    // BOTTOM-RIGHT PLOT (MULTI-BRANCH): Sealed Evaluation Trajectory
    // =======================================================================
    const evalXMin = evalData.xMin;
    const evalXMax = evalData.xMax;
    const evalXToPx = (xv) => plotLeft + ((xv - evalXMin) / (evalXMax - evalXMin)) * plotW;
    const evalToPx = (ev) => botPlotBottom - ((ev - evalLo) / evalSpan) * botPlotH;

    appendLAxes(svg, {
      plotLeft,
      plotRight,
      plotTop: botPlotTop,
      plotBottom: botPlotBottom,
    });

    for (let i = 0; i < gridCount; i += 1) {
      const frac = i / (gridCount - 1);
      const y = botPlotBottom - frac * botPlotH;
      svg.appendChild(
        svgEl("line", {
          x1: (plotLeft - 5).toFixed(1),
          y1: y.toFixed(1),
          x2: plotLeft.toFixed(1),
          y2: y.toFixed(1),
          stroke: AXIS_BAR_COLOR,
          "stroke-width": "1.5",
        })
      );
      if (i > 0) {
        svg.appendChild(
          svgEl("line", {
            x1: plotLeft.toFixed(1),
            y1: y.toFixed(1),
            x2: plotRight.toFixed(1),
            y2: y.toFixed(1),
            stroke: "rgba(138, 163, 184, 0.07)",
            "stroke-width": "1",
          })
        );
      }
      if (hasEvalData) {
        const et = svgEl("text", {
          x: (plotLeft - 10).toFixed(1),
          y: (y + 3.5).toFixed(1),
          "text-anchor": "end",
          class: "axis-tick is-neutral",
        });
        et.textContent = evalTickLabels[i];
        svg.appendChild(et);
      }
    }

    const botMidY = (botPlotTop + botPlotBottom) * 0.5;
    const botLeftTitleX = plotLeft - 10 - botLeftTickWidth - 13;
    const botLeftTitle = svgEl("text", {
      x: botLeftTitleX.toFixed(1),
      y: botMidY.toFixed(1),
      "text-anchor": "middle",
      "dominant-baseline": "central",
      transform: `rotate(-90 ${botLeftTitleX.toFixed(1)} ${botMidY.toFixed(1)})`,
      class: "axis-caption is-neutral",
    });
    botLeftTitle.textContent = shortEvalMetric;
    svg.appendChild(botLeftTitle);

    const evalXTicks = computeNiceXTicks(evalXMin, evalXMax, "eval");
    let lastEvalTickPx = -Infinity;
    for (const xv of evalXTicks) {
      const x = evalXToPx(xv);
      if (x < plotLeft - 1 || x > plotRight + 1) continue;
      if (x - lastEvalTickPx < 34) continue;
      lastEvalTickPx = x;
      svg.appendChild(
        svgEl("line", {
          x1: x.toFixed(1),
          y1: botPlotBottom.toFixed(1),
          x2: x.toFixed(1),
          y2: (botPlotBottom + 5).toFixed(1),
          stroke: AXIS_BAR_COLOR,
          "stroke-width": "1.5",
        })
      );
      const tx = svgEl("text", {
        x: x.toFixed(1),
        y: (botPlotBottom + 19).toFixed(1),
        "text-anchor": "middle",
        class: "axis-tick is-epoch",
      });
      tx.textContent = fmtXTick(xv, "eval");
      svg.appendChild(tx);
    }

    const evalXCap = svgEl("text", {
      x: plotRight.toFixed(1),
      y: (botPlotBottom + 32).toFixed(1),
      "text-anchor": "end",
      class: "axis-caption is-epoch",
    });
    evalXCap.textContent = "EVAL";
    svg.appendChild(evalXCap);

    if (includeEvalRef && isFiniteNum(refScore)) {
      appendRefLine(svg, {
        plotLeft,
        plotRight,
        plotTop: botPlotTop,
        plotBottom: botPlotBottom,
        ry: evalToPx(refScore),
        refScore,
      });
    }

    const orderedEvalSeries = [...evalData.series].sort((a, b) => {
      const rank = (s) => (s.isFocused ? 3 : !s.isDimmed && !s.isPruned ? 2 : 1);
      return rank(a) - rank(b);
    });

    for (const s of orderedEvalSeries) {
      const branchOp = hasFocus
        ? s.isFocused
          ? s.isPruned
            ? 0.85
            : 1.0
          : 0.16
        : s.isPruned
          ? 0.28
          : 0.94;

      if (s.points.length >= 2) {
        const ePtsStr = s.points
          .map((p) => `${evalXToPx(p.x).toFixed(1)},${evalToPx(p.val).toFixed(1)}`)
          .join(" ");
        svg.appendChild(
          svgEl("polyline", {
            points: ePtsStr,
            fill: "none",
            stroke: s.colorHex,
            "stroke-width": s.isFocused ? "2.8" : "2.2",
            "stroke-linecap": "round",
            "stroke-linejoin": "round",
            opacity: branchOp.toFixed(2),
          })
        );
      }

      for (const ep of s.points) {
        const cx = evalXToPx(ep.x);
        const cy = evalToPx(ep.val);
        const isGlobalBest =
          evalData.globalBestEvalId !== null && ep.evalId === evalData.globalBestEvalId;

        if (isGlobalBest) {
          svg.appendChild(
            svgEl("circle", {
              cx: cx.toFixed(1),
              cy: cy.toFixed(1),
              r: "7.8",
              fill: "none",
              stroke: s.colorHex,
              "stroke-width": "1.5",
              opacity: Math.max(0.45, branchOp).toFixed(2),
            })
          );
        }

        svg.appendChild(
          svgEl("circle", {
            cx: cx.toFixed(1),
            cy: cy.toFixed(1),
            r: isGlobalBest ? "4.4" : "3.9",
            fill: s.colorHex,
            stroke: "#070D16",
            "stroke-width": "1.6",
            opacity: branchOp.toFixed(2),
          })
        );

        const hit = svgEl("circle", {
          cx: cx.toFixed(1),
          cy: cy.toFixed(1),
          r: "12",
          fill: "transparent",
          class: "plot-hit",
        });
        hit.addEventListener("mouseenter", () => {
          const actSuffix = ep.action
            ? ` \u00b7 ${ep.action.toUpperCase()}`
            : ep.phase === "baseline"
              ? " \u00b7 BASELINE"
              : "";
          const rows = [[`Eval #${ep.evalId}${actSuffix}`, "", "is-head"]];
          const branchLabel = ep.family ? `${ep.branchName} (${ep.family})` : ep.branchName;
          rows.push(["Branch", branchLabel, "", ep.colorHex]);
          if (ep.roundId !== null) {
            rows.push(["Round", `R${ep.roundId}`, ""]);
          }
          rows.push([shortMetricLabel(ep.metricName), fmtSmartReadout(ep.val), "is-metric"]);
          if (isGlobalBest) {
            rows.push(["Rank", "GLOBAL BEST", "is-metric"]);
          } else if (isFiniteNum(evalData.globalBestScore)) {
            rows.push(["vs Best", fmtSignedReadout(ep.val - evalData.globalBestScore), ""]);
          }
          if (isFiniteNum(ep.oof)) rows.push(["Local OOF", fmtSmartReadout(ep.oof), ""]);
          for (const sub of extractEvalSubMetrics(ep)) {
            rows.push([sub.label, sub.value, sub.tone || ""]);
          }
          if (ep.commit) rows.push(["Commit", ep.commit, ""]);
          showTooltip(rows, cx, cy, width, height);
        });
        hit.addEventListener("mouseleave", hideTooltip);
        svg.appendChild(hit);
      }
    }

    // Lower-right unwinding strand -> focused branch first eval or earliest eval
    const strandEvalSeries =
      evalData.series.find((s) => s.isFocused && s.points.length > 0) ||
      evalData.series.find((s) => s.branchId === leaderBranchId && s.points.length > 0) ||
      evalData.series.find((s) => s.points.length > 0) ||
      null;
    let evalTargetX = plotLeft + 28;
    let evalTargetY = botPlotBottom - botPlotH * 0.35;
    let evalIncomingSlope = -0.18;
    const botRibbonColor = strandEvalSeries ? strandEvalSeries.colorHex : METRIC_COLOR;
    if (strandEvalSeries && strandEvalSeries.points.length > 0) {
      const pts = strandEvalSeries.points;
      evalTargetX = evalXToPx(pts[0].x);
      evalTargetY = evalToPx(pts[0].val);
      if (pts.length >= 2) {
        const dxSeg = evalXToPx(pts[1].x) - evalTargetX;
        const dySeg = evalToPx(pts[1].val) - evalTargetY;
        evalIncomingSlope = dxSeg > 1 ? Math.max(-0.85, Math.min(0.85, dySeg / dxSeg)) : -0.18;
      }
    }

    const botCtrl = buildRibbonControlPoints(
      exits.bottom,
      evalTargetX,
      evalTargetY,
      evalIncomingSlope,
      {
        compact,
        position: "bottom",
        emblemRightX: emblemCx + emblemHalfW,
        plotLeft,
        plotRight,
        plotTop: botPlotTop,
        plotBottom: botPlotBottom,
      }
    );
    drawTaperedRibbon(ctx, botCtrl.p0, botCtrl.p1, botCtrl.p2, botCtrl.p3, {
      startWidth: exits.bottom.ribbonWidthPx,
      endWidth: 2.6,
      borderPad: exits.bottom.borderPadPx,
      startColor: exits.bottom.startColor,
      color: botRibbonColor,
      glowColor: hexToRgba(botRibbonColor, 0.14),
      borderColor: exits.bottom.borderColor,
    });

    if (!hasEvalData) {
      const emptyEvalTxt = svgEl("text", {
        x: (plotLeft + plotW * 0.5).toFixed(1),
        y: (botPlotTop + botPlotH * 0.5).toFixed(1),
        "text-anchor": "middle",
        class: "plot-empty-text",
      });
      emptyEvalTxt.textContent =
        status === "empty" && !live
          ? "No active laboratory found."
          : status === "error" && !live
            ? "Unable to reach Weave server."
            : "Waiting for sealed evaluations...";
      svg.appendChild(emptyEvalTxt);
    }
  }

  function render() {
    if (!ctx) return;
    hideTooltip();

    const rawW = stage.clientWidth;
    const rawH = stage.clientHeight;
    if (rawW <= 0 || rawH <= 0) return;

    const width = Math.max(320, Math.round(rawW));
    const compact = width < 920;
    const height = Math.max(compact ? 920 : 620, Math.round(rawH));

    const dpr = Math.min(2.5, window.devicePixelRatio || 1);
    const targetW = Math.round(width * dpr);
    const targetH = Math.round(height * dpr);
    if (canvas.width !== targetW || canvas.height !== targetH) {
      canvas.width = targetW;
      canvas.height = targetH;
    }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, width, height);

    // -----------------------------------------------------------------------
    // 1. Extract live training telemetry (Top-Right) & sealed evals (Bottom-Right)
    // -----------------------------------------------------------------------
    const status = latestPayload && latestPayload.status ? latestPayload.status : "loading";
    const live = latestPayload && latestPayload.live ? latestPayload.live : null;
    const summary = latestPayload && latestPayload.summary ? latestPayload.summary : null;
    const ledger = latestPayload && latestPayload.ledger ? latestPayload.ledger : null;
    const training = live && live.training ? live.training : {};
    const activeJob = live && live.active_job ? live.active_job : null;

    const xUnit = String(training.x_axis_unit || "epoch").toLowerCase();
    const xLabel = String(training.x_axis_label || (xUnit === "epoch" ? "Epoch" : "Step"));
    const higherIsBetter =
      typeof training.higher_is_better === "boolean"
        ? training.higher_is_better
        : !(summary && summary.policy && summary.policy.higher_is_better === false);

    const policyMetric =
      training.primary_metric ||
      (summary && summary.policy && summary.policy.primary_metric) ||
      "val metric";
    const fullMetricLabel = training.latest_val_label || policyMetric;
    const shortMetric = shortMetricLabel(fullMetricLabel);

    const refScore = isFiniteNum(training.reference_score)
      ? training.reference_score
      : summary && summary.anchors && summary.anchors.reference && isFiniteNum(summary.anchors.reference.primary_score)
        ? summary.anchors.reference.primary_score
        : summary && summary.policy && isFiniteNum(summary.policy.reference_score)
          ? summary.policy.reference_score
          : null;

    if (isPortfolioMode(live, ledger)) {
      renderPortfolio({
        width,
        height,
        compact,
        status,
        live,
        summary,
        ledger,
        higherIsBetter,
        policyMetric,
        fullMetricLabel,
        shortMetric,
        refScore,
      });
      return;
    }

    portfolioControls.hidden = true;
    selectedBranchId = null;
    hoveredBranchId = null;
    branchPillsEl.replaceChildren();
    renderPortfolioDiversityPanel(diversityPanel, { visible: false }, { doc: document });
    renderPortfolioScorecardPanel(scorecardPanel, { visible: false }, { doc: document });
    const breadthState = computeBreadthPanelState(live, summary);
    renderBreadthPanel(breadthPanel, breadthState, { doc: document });
    portfolioPanelsGrid.hidden = breadthPanel.hidden;

    // Training loss & local metric series
    const stepPoints = Array.isArray(training.step_points) ? training.step_points : [];
    const epochPoints = Array.isArray(training.epoch_points) ? training.epoch_points : [];
    const rawValPoints = Array.isArray(training.val_points) ? training.val_points : [];

    const lossSeries = [];
    const epochsWithStepLoss = new Set();
    let minStepLossX = Infinity;
    let maxStepLossX = -Infinity;
    for (const sp of stepPoints) {
      if (isFiniteNum(sp.progress_x) && isFiniteNum(sp.loss)) {
        minStepLossX = Math.min(minStepLossX, sp.progress_x);
        maxStepLossX = Math.max(maxStepLossX, sp.progress_x);
        if (isFiniteNum(sp.epoch)) {
          epochsWithStepLoss.add(sp.epoch);
        }
        lossSeries.push({
          x: sp.progress_x,
          loss: sp.loss,
          epoch: isFiniteNum(sp.epoch) ? sp.epoch : null,
          phaseLabel: sp.phase_label || null,
          step: isFiniteNum(sp.step) ? sp.step : null,
          totalSteps: isFiniteNum(sp.total_steps) ? sp.total_steps : null,
          lr: isFiniteNum(sp.lr) ? sp.lr : null,
          rate: sp.rate || null,
          isSummary: false,
        });
      }
    }
    const epochLossPts = [];
    for (const ep of epochPoints) {
      const epX = isFiniteNum(ep.progress_x) ? ep.progress_x : ep.epoch;
      if (isFiniteNum(epX) && isFiniteNum(ep.loss)) {
        const pt = {
          x: epX,
          loss: ep.loss,
          epoch: isFiniteNum(ep.epoch) ? ep.epoch : null,
          phaseLabel: ep.phase_label || null,
          step: null,
          totalSteps: null,
          lr: null,
          rate: null,
          isSummary: true,
        };
        epochLossPts.push(pt);
        // Merge both earlier (resumed-mirror) and newer (ahead-of-log-mirror) epoch summaries
        // whenever stepPoints do not already cover that epoch.
        if (
          lossSeries.length > 0 &&
          ((pt.epoch !== null && !epochsWithStepLoss.has(pt.epoch)) ||
            epX < minStepLossX - 0.05 ||
            epX > maxStepLossX + 0.05)
        ) {
          lossSeries.push(pt);
        }
      }
    }
    if (lossSeries.length > 1) {
      lossSeries.sort((a, b) => a.x - b.x);
    }
    const activeLossLine = lossSeries.length > 0 ? lossSeries : epochLossPts;

    const metricPts = [];
    if (rawValPoints.length > 0) {
      for (const vp of rawValPoints) {
        if (isFiniteNum(vp.x) && isFiniteNum(vp.val_score)) {
          metricPts.push({
            x: vp.x,
            val: vp.val_score,
            loss: isFiniteNum(vp.loss) ? vp.loss : null,
            epoch: isFiniteNum(vp.epoch) ? vp.epoch : null,
            phaseLabel: vp.phase_label || null,
            step: isFiniteNum(vp.step) ? vp.step : null,
            totalSteps: null,
            trS: isFiniteNum(vp.tr_s) ? vp.tr_s : null,
            valLabel: vp.val_label || fullMetricLabel,
          });
        }
      }
    } else {
      for (const ep of epochPoints) {
        const epX = isFiniteNum(ep.progress_x) ? ep.progress_x : ep.epoch;
        if (isFiniteNum(epX) && isFiniteNum(ep.val_score)) {
          metricPts.push({
            x: epX,
            val: ep.val_score,
            loss: isFiniteNum(ep.loss) ? ep.loss : null,
            epoch: isFiniteNum(ep.epoch) ? ep.epoch : null,
            phaseLabel: ep.phase_label || null,
            step: null,
            totalSteps: null,
            trS: isFiniteNum(ep.tr_s) ? ep.tr_s : null,
            valLabel: ep.val_label || fullMetricLabel,
          });
        }
      }
    }

    // Sealed Evaluation Trajectory series (from /api/labs/{id}/ledger)
    const rawEvals = ledger && Array.isArray(ledger.evals) ? ledger.evals : [];
    const rawDecisions = ledger && Array.isArray(ledger.decisions) ? ledger.decisions : [];
    const decisionByEvalId = new Map();
    for (const dec of rawDecisions) {
      if (!dec || !Number.isInteger(dec.eval_id)) continue;
      const eid = dec.eval_id;
      const prev = decisionByEvalId.get(eid);
      if (!prev) {
        decisionByEvalId.set(eid, dec);
        continue;
      }
      const prevPromoted = Boolean(prev.promoted);
      const currPromoted = Boolean(dec.promoted);
      const prevAction = prev.action ? String(prev.action).toLowerCase() : "";
      const currAction = dec.action ? String(dec.action).toLowerCase() : "";
      if (currPromoted && !prevPromoted) {
        decisionByEvalId.set(eid, dec);
      } else if (
        (prevPromoted && !currPromoted) ||
        (prevAction !== "stop" && currAction === "stop")
      ) {
        continue;
      } else {
        decisionByEvalId.set(eid, dec);
      }
    }

    const evalPts = [];
    let bestEvalScore = null;
    for (const ev of rawEvals) {
      if (!ev || ev.redacted || !isFiniteNum(ev.primary_score)) continue;
      const eid = isFiniteNum(ev.eval_id) ? ev.eval_id : evalPts.length + 1;
      const dec = decisionByEvalId.get(eid) || null;
      const score = ev.primary_score;
      if (
        bestEvalScore === null ||
        (higherIsBetter ? score > bestEvalScore : score < bestEvalScore)
      ) {
        bestEvalScore = score;
      }
      evalPts.push({
        x: eid,
        evalId: eid,
        val: score,
        oof: isFiniteNum(ev.oof_score) ? ev.oof_score : null,
        sbs: isFiniteNum(ev.sbs_score) ? ev.sbs_score : null,
        delta:
          ev.bootstrap_ci && isFiniteNum(ev.bootstrap_ci.delta)
            ? ev.bootstrap_ci.delta
            : null,
        phase: ev.phase || "research",
        action: dec && dec.action ? String(dec.action).toLowerCase() : null,
        promoted: Boolean(dec && dec.promoted),
        commit: ev.git_commit ? String(ev.git_commit).slice(0, 7) : null,
        metricName: ev.primary_metric || policyMetric,
        secondary_metrics:
          ev.secondary_metrics && typeof ev.secondary_metrics === "object"
            ? ev.secondary_metrics
            : null,
        audit_flags: Array.isArray(ev.audit_flags)
          ? ev.audit_flags.filter((f) => typeof f === "string" && f.trim())
          : [],
      });
    }
    evalPts.sort((a, b) => a.x - b.x);
    const evalMetricName =
      evalPts.length > 0 ? evalPts[evalPts.length - 1].metricName : policyMetric;
    const shortEvalMetric = shortMetricLabel(evalMetricName);

    const hasLoss = activeLossLine.length > 0;
    const hasMetric = metricPts.length > 0;
    const hasTrainData = hasLoss || hasMetric;
    const metricOnLeftOnly = !hasLoss && hasMetric;
    const hasEvalData = evalPts.length > 0;

    // -----------------------------------------------------------------------
    // 2. Precompute Y domains & tick widths so both plots share collinear L-axes
    // -----------------------------------------------------------------------
    const gridCount = 4;

    const lossValues = activeLossLine.map((p) => p.loss);
    const [lossLo, lossHi] = niceBounds(lossValues, 0.14);
    const lossSpan = Math.max(1e-12, lossHi - lossLo);
    const lossTicks = linearTicks(lossLo, lossHi, gridCount);
    const lossTickLabels = fmtAxisTicks(lossTicks, lossSpan);

    const metricValues = metricPts.map((p) => p.val);
    const includeTrainRef = shouldIncludeReference(metricValues, refScore, higherIsBetter);
    const [metLo, metHi] = niceBounds(
      includeTrainRef ? [...metricValues, refScore] : metricValues,
      0.22
    );
    const metSpan = Math.max(1e-12, metHi - metLo);
    const metricTicks = linearTicks(metLo, metHi, gridCount);
    const metricTickLabels = fmtAxisTicks(metricTicks, metSpan);

    const evalValues = evalPts.map((p) => p.val);
    const includeEvalRef = shouldIncludeReference(evalValues, refScore, higherIsBetter);
    const [evalLo, evalHi] = niceBounds(
      includeEvalRef ? [...evalValues, refScore] : evalValues,
      0.22
    );
    const evalSpan = Math.max(1e-12, evalHi - evalLo);
    const evalTicks = linearTicks(evalLo, evalHi, gridCount);
    const evalTickLabels = fmtAxisTicks(evalTicks, evalSpan);

    const topLeftLabelsForPad = hasLoss
      ? lossTickLabels
      : metricOnLeftOnly
        ? metricTickLabels
        : ["0.0"];
    const topMaxLeftChars = Math.max(3, ...topLeftLabelsForPad.map((s) => s.length));
    const topLeftTickWidth = Math.round(topMaxLeftChars * 6.8);
    const topLeftPad = Math.max(54, topLeftTickWidth + 32);

    const botLeftLabelsForPad = hasEvalData ? evalTickLabels : ["0.0"];
    const botMaxLeftChars = Math.max(3, ...botLeftLabelsForPad.map((s) => s.length));
    const botLeftTickWidth = Math.round(botMaxLeftChars * 6.8);
    const botLeftPad = Math.max(54, botLeftTickWidth + 32);

    const sharedLeftPad = Math.max(topLeftPad, botLeftPad);

    const topMaxRightChars =
      hasMetric && !metricOnLeftOnly
        ? Math.max(3, ...metricTickLabels.map((s) => s.length))
        : 0;
    const topRightTickWidth = Math.round(topMaxRightChars * 6.8);
    const sharedRightPad =
      hasMetric && !metricOnLeftOnly ? Math.max(58, topRightTickWidth + 34) : 18;

    // -----------------------------------------------------------------------
    // 3. Layout geometry (centered emblem + symmetrical stacked right plots)
    // -----------------------------------------------------------------------
    const progressBars = computeTrainingProgressBars(training, activeJob);

    const emblemHeight = compact
      ? Math.round(Math.min(209, width * 0.468, height * 0.243))
      : Math.round(Math.min(275, width * 0.198, height * 0.369));
    const iconScale = emblemHeight / 149.42;
    const emblemHalfW = 62.3 * iconScale;
    const emblemCx = width * 0.5;
    const emblemCy = height * 0.5;

    let areaLeft;
    let areaRight;
    let topPlotTop;
    let topPlotBottom;
    let botPlotTop;
    let botPlotBottom;

    if (compact) {
      areaLeft = 10;
      areaRight = width - 10;
      const topAreaTop = 18;
      const topStackClearance = progressBars.length >= 2 ? 88 : 48;
      const topAreaBottom = Math.round(emblemCy - emblemHeight * 0.56 - topStackClearance);
      topPlotTop = topAreaTop + 26;
      topPlotBottom = Math.max(topPlotTop + 120, topAreaBottom - 34);

      const botAreaTop = Math.round(emblemCy + emblemHeight * 0.56 + 48);
      const botAreaBottom = height - 18;
      botPlotTop = botAreaTop + 14;
      botPlotBottom = Math.max(botPlotTop + 120, botAreaBottom - 36);
    } else {
      const rightMargin = Math.max(20, Math.round(width * 0.02));
      areaLeft = Math.max(emblemCx + emblemHalfW + 18, width * 0.58);
      areaRight = width - rightMargin;

      const topAreaTop = 22;
      const topAreaBottom = Math.round(height * 0.475);
      topPlotTop = topAreaTop + 26;
      topPlotBottom = Math.max(topPlotTop + 132, topAreaBottom - 34);

      const botAreaTop = Math.max(topPlotBottom + 48, Math.round(height * 0.535));
      const botAreaBottom = height - 22;
      botPlotTop = botAreaTop + 14;
      botPlotBottom = Math.max(botPlotTop + 132, botAreaBottom - 36);
    }

    const plotLeft = areaLeft + sharedLeftPad;
    const plotRight = areaRight - sharedRightPad;
    const plotW = Math.max(80, plotRight - plotLeft);
    const topPlotH = Math.max(80, topPlotBottom - topPlotTop);
    const botPlotH = Math.max(80, botPlotBottom - botPlotTop);

    // Position and update semantic progress bar stack directly above the centered emblem
    const emblemTopY = emblemCy - emblemHeight * 0.5;
    const idealBarW = Math.round(emblemHalfW * 2.16);
    const maxSafeBarW = compact
      ? Math.max(150, width - 32)
      : Math.max(150, Math.floor((areaLeft - emblemCx - 10) * 2));
    const barWidth = Math.min(idealBarW, maxSafeBarW);
    const stackBottomPx = Math.round(height - (emblemTopY - (compact ? 14 : 20)));
    progressStack.style.left = `${Math.round(emblemCx)}px`;
    progressStack.style.bottom = `${Math.max(12, stackBottomPx)}px`;
    progressStack.style.width = `${barWidth}px`;

    applyProgressBar(primaryProgLabel, primaryProgBar, progressBars[0]);
    if (progressBars.length >= 2) {
      secondaryProgItem.hidden = false;
      applyProgressBar(secondaryProgLabel, secondaryProgBar, progressBars[1]);
    } else {
      secondaryProgItem.hidden = true;
    }

    // Position and update Evaluations progress bar stack directly below the centered emblem
    const emblemBottomY = emblemCy + emblemHeight * 0.5;
    const bottomStackTopPx = Math.round(emblemBottomY + (compact ? 14 : 20));
    bottomProgressStack.style.left = `${Math.round(emblemCx)}px`;
    bottomProgressStack.style.top = `${Math.min(height - 36, bottomStackTopPx)}px`;
    bottomProgressStack.style.width = `${barWidth}px`;

    const evalProg = computeEvaluationsProgressState(summary, live, ledger);
    applyProgressBar(evalProgLabel, evalProgBar, evalProg);

    // Subtle atmospheric radial glow behind the centered static Weave emblem
    const glow = ctx.createRadialGradient(
      emblemCx,
      emblemCy,
      emblemHeight * 0.08,
      emblemCx,
      emblemCy,
      emblemHeight * 0.78
    );
    glow.addColorStop(0, "rgba(42, 210, 203, 0.13)");
    glow.addColorStop(0.52, "rgba(15, 28, 45, 0.28)");
    glow.addColorStop(1, "rgba(7, 13, 22, 0)");
    ctx.fillStyle = glow;
    ctx.beginPath();
    ctx.arc(emblemCx, emblemCy, emblemHeight * 0.78, 0, Math.PI * 2);
    ctx.fill();

    // Draw centered static Weave emblem with BOTH upper-right and lower-right strands unwound
    const exits = drawUnwindingWeaveEmblem(ctx, icon, {
      cx: emblemCx,
      cy: emblemCy,
      iconScale,
    });

    // Shared SVG layer for both plots
    svg.setAttribute("viewBox", `0 0 ${width} ${height}`);
    svg.replaceChildren();

    const defs = svgEl("defs");
    for (const [id, color, topOp] of [
      ["weave-metric-area", METRIC_COLOR, "0.20"],
      ["weave-loss-area", LOSS_COLOR, "0.13"],
      ["weave-eval-area", METRIC_COLOR, "0.19"],
    ]) {
      const grad = svgEl("linearGradient", { id, x1: "0", y1: "0", x2: "0", y2: "1" });
      grad.appendChild(svgEl("stop", { offset: "0%", "stop-color": color, "stop-opacity": topOp }));
      grad.appendChild(svgEl("stop", { offset: "100%", "stop-color": color, "stop-opacity": "0.0" }));
      defs.appendChild(grad);
    }
    svg.appendChild(defs);

    // =======================================================================
    // 4. TOP-RIGHT PLOT: Live Training Curve (Loss + Primary Local Metric)
    // =======================================================================
    const allTrainXs = [
      ...activeLossLine.map((p) => p.x),
      ...metricPts.map((p) => p.x),
    ];
    const minTrainX = allTrainXs.length > 0 ? Math.min(...allTrainXs) : 0;
    const maxTrainX = allTrainXs.length > 0 ? Math.max(...allTrainXs) : 2;
    const trainSpanX = Math.max(0, maxTrainX - minTrainX);
    const isEpochLike =
      xUnit === "epoch" || xUnit === "phase" || xUnit === "fold" || xUnit === "trial";
    let trainXMin;
    if (minTrainX < 0) {
      trainXMin = minTrainX;
    } else if (trainSpanX > 0 && minTrainX > trainSpanX * 2.5) {
      trainXMin = Math.max(0, minTrainX - (isEpochLike ? 0.25 : trainSpanX * 0.08));
    } else {
      trainXMin = 0;
    }
    const trainXPad = isEpochLike ? 0.25 : Math.max(1, (maxTrainX - trainXMin) * 0.08);
    const trainXMax = Math.max(trainXMin + (isEpochLike ? 2.15 : 10), maxTrainX + trainXPad);
    const trainXToPx = (xv) => plotLeft + ((xv - trainXMin) / (trainXMax - trainXMin)) * plotW;
    const lossToPx = (lv) => topPlotBottom - ((lv - lossLo) / lossSpan) * topPlotH;
    const metricToPx = (mv) => topPlotBottom - ((mv - metLo) / metSpan) * topPlotH;

    appendLAxes(svg, {
      plotLeft,
      plotRight,
      plotTop: topPlotTop,
      plotBottom: topPlotBottom,
    });

    const modelTitle = svgEl("text", {
      x: ((plotLeft + plotRight) * 0.5).toFixed(1),
      y: (topPlotTop - 16).toFixed(1),
      "text-anchor": "middle",
      class: "plot-model-title",
    });
    modelTitle.textContent = computeActiveModelLabel(live);
    svg.appendChild(modelTitle);

    for (let i = 0; i < gridCount; i += 1) {
      const frac = i / (gridCount - 1);
      const y = topPlotBottom - frac * topPlotH;

      svg.appendChild(
        svgEl("line", {
          x1: (plotLeft - 5).toFixed(1),
          y1: y.toFixed(1),
          x2: plotLeft.toFixed(1),
          y2: y.toFixed(1),
          stroke: AXIS_BAR_COLOR,
          "stroke-width": "1.5",
        })
      );

      if (i > 0) {
        svg.appendChild(
          svgEl("line", {
            x1: plotLeft.toFixed(1),
            y1: y.toFixed(1),
            x2: plotRight.toFixed(1),
            y2: y.toFixed(1),
            stroke: "rgba(138, 163, 184, 0.07)",
            "stroke-width": "1",
          })
        );
      }

      if (hasLoss) {
        const lt = svgEl("text", {
          x: (plotLeft - 10).toFixed(1),
          y: (y + 3.5).toFixed(1),
          "text-anchor": "end",
          class: "axis-tick is-loss",
        });
        lt.textContent = lossTickLabels[i];
        svg.appendChild(lt);
      } else if (metricOnLeftOnly) {
        const mtL = svgEl("text", {
          x: (plotLeft - 10).toFixed(1),
          y: (y + 3.5).toFixed(1),
          "text-anchor": "end",
          class: "axis-tick is-metric",
        });
        mtL.textContent = metricTickLabels[i];
        svg.appendChild(mtL);
      }

      if (hasMetric && !metricOnLeftOnly) {
        const mt = svgEl("text", {
          x: (plotRight + 10).toFixed(1),
          y: (y + 3.5).toFixed(1),
          "text-anchor": "start",
          class: "axis-tick is-metric",
        });
        mt.textContent = metricTickLabels[i];
        svg.appendChild(mt);
      }
    }

    const topMidY = (topPlotTop + topPlotBottom) * 0.5;
    const topLeftTitleX = plotLeft - 10 - topLeftTickWidth - 13;
    const topLeftTitle = svgEl("text", {
      x: topLeftTitleX.toFixed(1),
      y: topMidY.toFixed(1),
      "text-anchor": "middle",
      "dominant-baseline": "central",
      transform: `rotate(-90 ${topLeftTitleX.toFixed(1)} ${topMidY.toFixed(1)})`,
      class: hasLoss || !hasMetric ? "axis-caption is-loss" : "axis-caption is-metric",
    });
    topLeftTitle.textContent = hasLoss || !hasMetric ? "LOSS" : shortMetric;
    svg.appendChild(topLeftTitle);

    if (hasMetric && !metricOnLeftOnly) {
      const topRightTitleX = plotRight + 10 + topRightTickWidth + 14;
      const topRightTitle = svgEl("text", {
        x: topRightTitleX.toFixed(1),
        y: topMidY.toFixed(1),
        "text-anchor": "middle",
        "dominant-baseline": "central",
        transform: `rotate(90 ${topRightTitleX.toFixed(1)} ${topMidY.toFixed(1)})`,
        class: "axis-caption is-metric",
      });
      topRightTitle.textContent = shortMetric;
      svg.appendChild(topRightTitle);
    }

    const trainXTicks = computeNiceXTicks(trainXMin, trainXMax, xUnit);
    let lastTrainTickPx = -Infinity;
    for (const xv of trainXTicks) {
      const x = trainXToPx(xv);
      if (x < plotLeft - 1 || x > plotRight + 1) continue;
      if (x - lastTrainTickPx < 34) continue;
      lastTrainTickPx = x;
      svg.appendChild(
        svgEl("line", {
          x1: x.toFixed(1),
          y1: topPlotBottom.toFixed(1),
          x2: x.toFixed(1),
          y2: (topPlotBottom + 5).toFixed(1),
          stroke: AXIS_BAR_COLOR,
          "stroke-width": "1.5",
        })
      );
      const tx = svgEl("text", {
        x: x.toFixed(1),
        y: (topPlotBottom + 19).toFixed(1),
        "text-anchor": "middle",
        class: "axis-tick is-epoch",
      });
      tx.textContent = fmtXTick(xv, xUnit);
      svg.appendChild(tx);
    }

    if (xUnit !== "epoch") {
      const xCap = svgEl("text", {
        x: plotRight.toFixed(1),
        y: (topPlotBottom + 32).toFixed(1),
        "text-anchor": "end",
        class: "axis-caption is-epoch",
      });
      xCap.textContent = xLabel.toUpperCase();
      svg.appendChild(xCap);
    }

    if (includeTrainRef && isFiniteNum(refScore)) {
      appendRefLine(svg, {
        plotLeft,
        plotRight,
        plotTop: topPlotTop,
        plotBottom: topPlotBottom,
        ry: metricToPx(refScore),
        refScore,
      });
    }

    if (activeLossLine.length >= 2) {
      const ptsStr = activeLossLine
        .map((p) => `${trainXToPx(p.x).toFixed(1)},${lossToPx(p.loss).toFixed(1)}`)
        .join(" ");
      const firstX = trainXToPx(activeLossLine[0].x).toFixed(1);
      const lastX = trainXToPx(activeLossLine[activeLossLine.length - 1].x).toFixed(1);
      svg.appendChild(
        svgEl("polygon", {
          points: `${firstX},${topPlotBottom.toFixed(1)} ${ptsStr} ${lastX},${topPlotBottom.toFixed(1)}`,
          fill: "url(#weave-loss-area)",
        })
      );
      svg.appendChild(
        svgEl("polyline", {
          points: ptsStr,
          fill: "none",
          stroke: LOSS_COLOR,
          "stroke-width": "2.1",
          "stroke-linecap": "round",
          "stroke-linejoin": "round",
          opacity: "0.92",
        })
      );
    }

    if (metricPts.length >= 2) {
      const mPtsStr = metricPts
        .map((p) => `${trainXToPx(p.x).toFixed(1)},${metricToPx(p.val).toFixed(1)}`)
        .join(" ");
      const mFirstX = trainXToPx(metricPts[0].x).toFixed(1);
      const mLastX = trainXToPx(metricPts[metricPts.length - 1].x).toFixed(1);
      svg.appendChild(
        svgEl("polygon", {
          points: `${mFirstX},${topPlotBottom.toFixed(1)} ${mPtsStr} ${mLastX},${topPlotBottom.toFixed(1)}`,
          fill: "url(#weave-metric-area)",
        })
      );
      svg.appendChild(
        svgEl("polyline", {
          points: mPtsStr,
          fill: "none",
          stroke: METRIC_COLOR,
          "stroke-width": "2.6",
          "stroke-linecap": "round",
          "stroke-linejoin": "round",
        })
      );
    }

    // Upper-right unwinding strand -> Top-Right primary metric curve (poised in blue until available)
    let trainTargetX;
    let trainTargetY;
    let trainIncomingSlope = -0.22;

    if (hasMetric) {
      trainTargetX = trainXToPx(metricPts[0].x);
      trainTargetY = metricToPx(metricPts[0].val);
      if (metricPts.length >= 2) {
        const dxSeg = trainXToPx(metricPts[1].x) - trainTargetX;
        const dySeg = metricToPx(metricPts[1].val) - trainTargetY;
        trainIncomingSlope = dxSeg > 1 ? Math.max(-0.85, Math.min(0.85, dySeg / dxSeg)) : -0.22;
      }
    } else {
      trainTargetX = plotLeft + 28;
      trainTargetY = topPlotBottom - topPlotH * 0.35;
    }

    const topCtrl = buildRibbonControlPoints(
      exits.top,
      trainTargetX,
      trainTargetY,
      trainIncomingSlope,
      {
        compact,
        position: "top",
        plotLeft,
        plotRight,
        plotTop: topPlotTop,
        plotBottom: topPlotBottom,
      }
    );
    drawTaperedRibbon(ctx, topCtrl.p0, topCtrl.p1, topCtrl.p2, topCtrl.p3, {
      startWidth: exits.top.ribbonWidthPx,
      endWidth: 2.6,
      borderPad: exits.top.borderPadPx,
      startColor: exits.top.startColor,
      color: exits.top.color,
      glowColor: "rgba(42, 210, 203, 0.13)",
      borderColor: exits.top.borderColor,
    });

    const showAllLossDots = activeLossLine.length <= 24;
    const showAllMetricDots = metricPts.length <= 24;

    if ((!showAllLossDots || !showAllMetricDots) && hasTrainData) {
      const crosshair = svgEl("line", {
        x1: "0",
        y1: topPlotTop.toFixed(1),
        x2: "0",
        y2: topPlotBottom.toFixed(1),
        stroke: "rgba(224, 230, 237, 0.22)",
        "stroke-width": "1",
        "stroke-dasharray": "3 3",
        visibility: "hidden",
      });
      svg.appendChild(crosshair);

      const overlay = svgEl("rect", {
        x: plotLeft.toFixed(1),
        y: topPlotTop.toFixed(1),
        width: plotW.toFixed(1),
        height: topPlotH.toFixed(1),
        fill: "transparent",
        class: "plot-hit",
      });
      const pairTolX = (trainXMax - trainXMin) * 0.08;
      overlay.addEventListener("mousemove", (ev) => {
        const sRect = svg.getBoundingClientRect();
        const mx = ((ev.clientX - sRect.left) / Math.max(1, sRect.width)) * width;
        const targetXv = trainXMin + ((mx - plotLeft) / plotW) * (trainXMax - trainXMin);

        let nearestM = null;
        let bestMDist = Infinity;
        for (const mp of metricPts) {
          const d = Math.abs(mp.x - targetXv);
          if (d < bestMDist) {
            bestMDist = d;
            nearestM = mp;
          }
        }
        let nearestL = null;
        let bestLDist = Infinity;
        for (const lp of activeLossLine) {
          const d = Math.abs(lp.x - targetXv);
          if (d < bestLDist) {
            bestLDist = d;
            nearestL = lp;
          }
        }
        const anchorIsMetric = Boolean(nearestM && (!nearestL || bestMDist <= bestLDist));
        const anchor = anchorIsMetric ? nearestM : nearestL;
        if (!anchor) return;

        const cx = trainXToPx(anchor.x);
        const cy = anchorIsMetric ? metricToPx(nearestM.val) : lossToPx(nearestL.loss);
        crosshair.setAttribute("x1", cx.toFixed(1));
        crosshair.setAttribute("x2", cx.toFixed(1));
        crosshair.setAttribute("visibility", "visible");

        const heading = formatTrainPointHeading(anchor, xLabel);

        const rows = [[heading, "", "is-head"]];
        if (anchorIsMetric) {
          rows.push([nearestM.valLabel || fullMetricLabel, fmtSmartReadout(nearestM.val), "is-metric"]);
          if (isFiniteNum(nearestM.loss)) {
            rows.push(["Train loss", fmtSmartReadout(nearestM.loss), "is-loss"]);
          } else if (nearestL && Math.abs(nearestL.x - anchor.x) <= pairTolX) {
            rows.push(["Train loss", fmtSmartReadout(nearestL.loss), "is-loss"]);
          }
          if (isFiniteNum(nearestM.trS)) {
            rows.push(["Train time", fmtDurationShort(nearestM.trS), ""]);
          }
        } else {
          rows.push(["Train loss", fmtSmartReadout(nearestL.loss), "is-loss"]);
          if (nearestM && Math.abs(nearestM.x - anchor.x) <= pairTolX) {
            rows.push([nearestM.valLabel || fullMetricLabel, fmtSmartReadout(nearestM.val), "is-metric"]);
          }
          if (isFiniteNum(nearestL.lr)) rows.push(["LR", nearestL.lr.toExponential(2), ""]);
          if (nearestL.rate) rows.push(["Throughput", String(nearestL.rate), ""]);
        }
        showTooltip(rows, cx, cy, width, height);
      });
      overlay.addEventListener("mouseleave", () => {
        crosshair.setAttribute("visibility", "hidden");
        hideTooltip();
      });
      svg.appendChild(overlay);
    }

    activeLossLine.forEach((sp, idx) => {
      const isLast = idx === activeLossLine.length - 1;
      const cx = trainXToPx(sp.x);
      const cy = lossToPx(sp.loss);
      if (showAllLossDots || sp.isSummary || isLast) {
        svg.appendChild(
          svgEl("circle", {
            cx: cx.toFixed(1),
            cy: cy.toFixed(1),
            r: sp.isSummary || isLast ? "3.4" : "2.4",
            fill: "#070D16",
            stroke: LOSS_COLOR,
            "stroke-width": "1.8",
          })
        );
        const hit = svgEl("circle", {
          cx: cx.toFixed(1),
          cy: cy.toFixed(1),
          r: "10",
          fill: "transparent",
          class: "plot-hit",
        });
        hit.addEventListener("mouseenter", () => {
          const heading = formatTrainPointHeading(sp, xLabel);
          const rows = [
            [heading, "", "is-head"],
            ["Train loss", fmtSmartReadout(sp.loss), "is-loss"],
          ];
          if (isFiniteNum(sp.lr)) rows.push(["LR", sp.lr.toExponential(2), ""]);
          if (sp.rate) rows.push(["Throughput", String(sp.rate), ""]);
          showTooltip(rows, cx, cy, width, height);
        });
        hit.addEventListener("mouseleave", hideTooltip);
        svg.appendChild(hit);
      }
    });

    metricPts.forEach((mp, idx) => {
      const cx = trainXToPx(mp.x);
      const cy = metricToPx(mp.val);
      const isLast = idx === metricPts.length - 1;
      if (isLast) {
        svg.appendChild(
          svgEl("circle", {
            cx: cx.toFixed(1),
            cy: cy.toFixed(1),
            r: "7.5",
            fill: "rgba(42, 210, 203, 0.18)",
          })
        );
      }
      if (showAllMetricDots || idx === 0 || isLast) {
        svg.appendChild(
          svgEl("circle", {
            cx: cx.toFixed(1),
            cy: cy.toFixed(1),
            r: isLast ? "4.3" : "3.7",
            fill: METRIC_COLOR,
            stroke: "#070D16",
            "stroke-width": "1.6",
          })
        );
        const hit = svgEl("circle", {
          cx: cx.toFixed(1),
          cy: cy.toFixed(1),
          r: "12",
          fill: "transparent",
          class: "plot-hit",
        });
        hit.addEventListener("mouseenter", () => {
          const heading = formatTrainPointHeading(mp, xLabel);
          const rows = [
            [heading, "", "is-head"],
            [mp.valLabel || fullMetricLabel, fmtSmartReadout(mp.val), "is-metric"],
          ];
          if (isFiniteNum(mp.loss)) rows.push(["Train loss", fmtSmartReadout(mp.loss), "is-loss"]);
          if (isFiniteNum(mp.trS)) rows.push(["Train time", fmtDurationShort(mp.trS), ""]);
          showTooltip(rows, cx, cy, width, height);
        });
        hit.addEventListener("mouseleave", hideTooltip);
        svg.appendChild(hit);
      }
    });

    if (!hasTrainData) {
      const emptyTxt = svgEl("text", {
        x: (plotLeft + plotW * 0.5).toFixed(1),
        y: (topPlotTop + topPlotH * 0.5).toFixed(1),
        "text-anchor": "middle",
        class: "plot-empty-text",
      });
      emptyTxt.textContent =
        status === "empty" && !live
          ? "No active laboratory found."
          : status === "error" && !live
            ? "Unable to reach Weave server."
            : "Waiting for live training telemetry...";
      svg.appendChild(emptyTxt);
    }

    // =======================================================================
    // 5. BOTTOM-RIGHT PLOT: Sealed Evaluation Trajectory
    // =======================================================================
    const maxEvalX = evalPts.length > 0 ? Math.max(...evalPts.map((p) => p.x)) : 2;
    const evalXMin = 0;
    const evalXMax = Math.max(2.25, maxEvalX + 0.35);
    const evalXToPx = (xv) => plotLeft + ((xv - evalXMin) / (evalXMax - evalXMin)) * plotW;
    const evalToPx = (ev) => botPlotBottom - ((ev - evalLo) / evalSpan) * botPlotH;

    appendLAxes(svg, {
      plotLeft,
      plotRight,
      plotTop: botPlotTop,
      plotBottom: botPlotBottom,
    });

    for (let i = 0; i < gridCount; i += 1) {
      const frac = i / (gridCount - 1);
      const y = botPlotBottom - frac * botPlotH;

      svg.appendChild(
        svgEl("line", {
          x1: (plotLeft - 5).toFixed(1),
          y1: y.toFixed(1),
          x2: plotLeft.toFixed(1),
          y2: y.toFixed(1),
          stroke: AXIS_BAR_COLOR,
          "stroke-width": "1.5",
        })
      );

      if (i > 0) {
        svg.appendChild(
          svgEl("line", {
            x1: plotLeft.toFixed(1),
            y1: y.toFixed(1),
            x2: plotRight.toFixed(1),
            y2: y.toFixed(1),
            stroke: "rgba(138, 163, 184, 0.07)",
            "stroke-width": "1",
          })
        );
      }

      if (hasEvalData) {
        const et = svgEl("text", {
          x: (plotLeft - 10).toFixed(1),
          y: (y + 3.5).toFixed(1),
          "text-anchor": "end",
          class: "axis-tick is-metric",
        });
        et.textContent = evalTickLabels[i];
        svg.appendChild(et);
      }
    }

    const botMidY = (botPlotTop + botPlotBottom) * 0.5;
    const botLeftTitleX = plotLeft - 10 - botLeftTickWidth - 13;
    const botLeftTitle = svgEl("text", {
      x: botLeftTitleX.toFixed(1),
      y: botMidY.toFixed(1),
      "text-anchor": "middle",
      "dominant-baseline": "central",
      transform: `rotate(-90 ${botLeftTitleX.toFixed(1)} ${botMidY.toFixed(1)})`,
      class: "axis-caption is-metric",
    });
    botLeftTitle.textContent = shortEvalMetric;
    svg.appendChild(botLeftTitle);

    const evalXTicks = computeNiceXTicks(evalXMin, evalXMax, "eval");
    let lastEvalTickPx = -Infinity;
    for (const xv of evalXTicks) {
      const x = evalXToPx(xv);
      if (x < plotLeft - 1 || x > plotRight + 1) continue;
      if (x - lastEvalTickPx < 34) continue;
      lastEvalTickPx = x;
      svg.appendChild(
        svgEl("line", {
          x1: x.toFixed(1),
          y1: botPlotBottom.toFixed(1),
          x2: x.toFixed(1),
          y2: (botPlotBottom + 5).toFixed(1),
          stroke: AXIS_BAR_COLOR,
          "stroke-width": "1.5",
        })
      );
      const tx = svgEl("text", {
        x: x.toFixed(1),
        y: (botPlotBottom + 19).toFixed(1),
        "text-anchor": "middle",
        class: "axis-tick is-epoch",
      });
      tx.textContent = fmtXTick(xv, "eval");
      svg.appendChild(tx);
    }

    const evalXCap = svgEl("text", {
      x: plotRight.toFixed(1),
      y: (botPlotBottom + 32).toFixed(1),
      "text-anchor": "end",
      class: "axis-caption is-epoch",
    });
    evalXCap.textContent = "EVAL";
    svg.appendChild(evalXCap);

    if (includeEvalRef && isFiniteNum(refScore)) {
      appendRefLine(svg, {
        plotLeft,
        plotRight,
        plotTop: botPlotTop,
        plotBottom: botPlotBottom,
        ry: evalToPx(refScore),
        refScore,
      });
    }

    if (evalPts.length >= 2) {
      const ePtsStr = evalPts
        .map((p) => `${evalXToPx(p.x).toFixed(1)},${evalToPx(p.val).toFixed(1)}`)
        .join(" ");
      const eFirstX = evalXToPx(evalPts[0].x).toFixed(1);
      const eLastX = evalXToPx(evalPts[evalPts.length - 1].x).toFixed(1);
      svg.appendChild(
        svgEl("polygon", {
          points: `${eFirstX},${botPlotBottom.toFixed(1)} ${ePtsStr} ${eLastX},${botPlotBottom.toFixed(1)}`,
          fill: "url(#weave-eval-area)",
        })
      );
      svg.appendChild(
        svgEl("polyline", {
          points: ePtsStr,
          fill: "none",
          stroke: METRIC_COLOR,
          "stroke-width": "2.6",
          "stroke-linecap": "round",
          "stroke-linejoin": "round",
        })
      );
    }

    // Lower-right unwinding strand -> Bottom-Right Evaluation Trajectory curve
    let evalTargetX;
    let evalTargetY;
    let evalIncomingSlope = -0.18;
    if (hasEvalData) {
      evalTargetX = evalXToPx(evalPts[0].x);
      evalTargetY = evalToPx(evalPts[0].val);
      if (evalPts.length >= 2) {
        const dxSeg = evalXToPx(evalPts[1].x) - evalTargetX;
        const dySeg = evalToPx(evalPts[1].val) - evalTargetY;
        evalIncomingSlope = dxSeg > 1 ? Math.max(-0.85, Math.min(0.85, dySeg / dxSeg)) : -0.18;
      }
    } else {
      evalTargetX = plotLeft + 28;
      evalTargetY = botPlotBottom - botPlotH * 0.35;
    }

    const botCtrl = buildRibbonControlPoints(
      exits.bottom,
      evalTargetX,
      evalTargetY,
      evalIncomingSlope,
      {
        compact,
        position: "bottom",
        emblemRightX: emblemCx + emblemHalfW,
        plotLeft,
        plotRight,
        plotTop: botPlotTop,
        plotBottom: botPlotBottom,
      }
    );
    drawTaperedRibbon(ctx, botCtrl.p0, botCtrl.p1, botCtrl.p2, botCtrl.p3, {
      startWidth: exits.bottom.ribbonWidthPx,
      endWidth: 2.6,
      borderPad: exits.bottom.borderPadPx,
      startColor: exits.bottom.startColor,
      color: METRIC_COLOR,
      glowColor: "rgba(42, 210, 203, 0.13)",
      borderColor: exits.bottom.borderColor,
    });

    const showAllEvalDots = evalPts.length <= 24;

    if (!showAllEvalDots && hasEvalData) {
      const eCrosshair = svgEl("line", {
        x1: "0",
        y1: botPlotTop.toFixed(1),
        x2: "0",
        y2: botPlotBottom.toFixed(1),
        stroke: "rgba(224, 230, 237, 0.22)",
        "stroke-width": "1",
        "stroke-dasharray": "3 3",
        visibility: "hidden",
      });
      svg.appendChild(eCrosshair);

      const eOverlay = svgEl("rect", {
        x: plotLeft.toFixed(1),
        y: botPlotTop.toFixed(1),
        width: plotW.toFixed(1),
        height: botPlotH.toFixed(1),
        fill: "transparent",
        class: "plot-hit",
      });
      eOverlay.addEventListener("mousemove", (ev) => {
        const sRect = svg.getBoundingClientRect();
        const mx = ((ev.clientX - sRect.left) / Math.max(1, sRect.width)) * width;
        const targetXv = evalXMin + ((mx - plotLeft) / plotW) * (evalXMax - evalXMin);

        let nearest = null;
        let bestDist = Infinity;
        for (const ep of evalPts) {
          const d = Math.abs(ep.x - targetXv);
          if (d < bestDist) {
            bestDist = d;
            nearest = ep;
          }
        }
        if (!nearest) return;
        const cx = evalXToPx(nearest.x);
        const cy = evalToPx(nearest.val);
        eCrosshair.setAttribute("x1", cx.toFixed(1));
        eCrosshair.setAttribute("x2", cx.toFixed(1));
        eCrosshair.setAttribute("visibility", "visible");

        const actSuffix = nearest.action ? ` · ${nearest.action.toUpperCase()}` : "";
        const rows = [
          [`Eval #${nearest.evalId}${actSuffix}`, "", "is-head"],
          [shortMetricLabel(nearest.metricName), fmtSmartReadout(nearest.val), "is-metric"],
        ];
        if (isFiniteNum(nearest.oof)) rows.push(["Local OOF", fmtSmartReadout(nearest.oof), ""]);
        if (isFiniteNum(nearest.delta)) rows.push(["Delta", fmtSignedReadout(nearest.delta), ""]);
        if (isFiniteNum(nearest.sbs)) rows.push(["SBS", fmtSmartReadout(nearest.sbs), ""]);
        for (const sub of extractEvalSubMetrics(nearest)) {
          rows.push([sub.label, sub.value, sub.tone || ""]);
        }
        if (nearest.commit) rows.push(["Commit", nearest.commit, ""]);
        showTooltip(rows, cx, cy, width, height);
      });
      eOverlay.addEventListener("mouseleave", () => {
        eCrosshair.setAttribute("visibility", "hidden");
        hideTooltip();
      });
      svg.appendChild(eOverlay);
    }

    evalPts.forEach((ep, idx) => {
      const cx = evalXToPx(ep.x);
      const cy = evalToPx(ep.val);
      const isLast = idx === evalPts.length - 1;
      const isBest = bestEvalScore !== null && Math.abs(ep.val - bestEvalScore) < 1e-12;

      if (isLast) {
        svg.appendChild(
          svgEl("circle", {
            cx: cx.toFixed(1),
            cy: cy.toFixed(1),
            r: "7.5",
            fill: "rgba(42, 210, 203, 0.18)",
          })
        );
      }

      if (showAllEvalDots || idx === 0 || isLast || isBest) {
        svg.appendChild(
          svgEl("circle", {
            cx: cx.toFixed(1),
            cy: cy.toFixed(1),
            r: isLast ? "4.3" : "3.7",
            fill: METRIC_COLOR,
            stroke: "#070D16",
            "stroke-width": "1.6",
          })
        );
        const hit = svgEl("circle", {
          cx: cx.toFixed(1),
          cy: cy.toFixed(1),
          r: "12",
          fill: "transparent",
          class: "plot-hit",
        });
        hit.addEventListener("mouseenter", () => {
          const actSuffix = ep.action
            ? ` · ${ep.action.toUpperCase()}`
            : ep.phase === "baseline"
              ? " · BASELINE"
              : "";
          const rows = [
            [`Eval #${ep.evalId}${actSuffix}`, "", "is-head"],
            [shortMetricLabel(ep.metricName), fmtSmartReadout(ep.val), "is-metric"],
          ];
          if (isFiniteNum(ep.oof)) rows.push(["Local OOF", fmtSmartReadout(ep.oof), ""]);
          if (isFiniteNum(ep.delta)) rows.push(["Delta", fmtSignedReadout(ep.delta), ""]);
          if (isFiniteNum(ep.sbs)) rows.push(["SBS", fmtSmartReadout(ep.sbs), ""]);
          for (const sub of extractEvalSubMetrics(ep)) {
            rows.push([sub.label, sub.value, sub.tone || ""]);
          }
          if (ep.commit) rows.push(["Commit", ep.commit, ""]);
          showTooltip(rows, cx, cy, width, height);
        });
        hit.addEventListener("mouseleave", hideTooltip);
        svg.appendChild(hit);
      }
    });

    if (!hasEvalData) {
      const emptyEvalTxt = svgEl("text", {
        x: (plotLeft + plotW * 0.5).toFixed(1),
        y: (botPlotTop + botPlotH * 0.5).toFixed(1),
        "text-anchor": "middle",
        class: "plot-empty-text",
      });
      emptyEvalTxt.textContent =
        status === "empty" && !live
          ? "No active laboratory found."
          : status === "error" && !live
            ? "Unable to reach Weave server."
            : "Waiting for sealed evaluations...";
      svg.appendChild(emptyEvalTxt);
    }
  }

  function update(payload) {
    latestPayload = payload;
    if (stage.clientWidth > 0 && stage.clientHeight > 0) {
      render();
    }
  }

  function onKeyDown(ev) {
    if (ev.key === "Escape") {
      hideTooltip();
      if (hoveredBranchId !== null) {
        hoveredBranchId = null;
        render();
      }
    }
  }

  if (typeof ResizeObserver === "function") {
    resizeObserver = new ResizeObserver(() => render());
    resizeObserver.observe(stage);
  }
  window.addEventListener("resize", render);
  window.addEventListener("keydown", onKeyDown);

  render();

  return {
    update,
    render,
    destroy() {
      if (resizeObserver) resizeObserver.disconnect();
      window.removeEventListener("resize", render);
      window.removeEventListener("keydown", onKeyDown);
    },
  };
}
