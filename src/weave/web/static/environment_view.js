/**
 * Environment section view:
 * - Same centered static 2D Weave emblem (~275px) as Training, anchored in the exact center
 * - Upper-left strand (`outer-se-bot`) unwinds into a CAD-white (#E0E6ED) London-pattern anvil
 *   in the top-left quadrant with the Task/Module being optimized below
 * - Upper-right strand (`teal-sw-lower`) unwinds into a CAD-white (#E0E6ED) 19" server/network
 *   rack in the top-right quadrant with the active compute cluster (COLAB/LOCAL/SSH/etc.) below
 * - Lower-right strand (`outer-se-top`) unwinds into a CAD-white (#E0E6ED) GPU accelerator card
 *   in the bottom-right quadrant with the active accelerator (L4/A100/T4/CPU/etc.) below
 */

import {
  buildExactWeaveIcon,
  drawTaperedRibbon,
  drawUnwindingWeaveEmblem,
} from "./core_visual.js?v=rebuild37";

const SVG_NS = "http://www.w3.org/2000/svg";
const CAD_WHITE = "#E0E6ED";
const CAD_SUB = "rgba(224, 230, 237, 0.72)";
const CAD_FINE = "rgba(224, 230, 237, 0.42)";
const CAD_FAINT = "rgba(224, 230, 237, 0.24)";
const CAD_FILL = "rgba(224, 230, 237, 0.025)";
const ACCENT_TEAL = "#2AD2CB";
const ACCENT_AMBER = "#E99F2D";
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

const RUNNING_JOB_STATES = new Set(["RUNNING"]);
const PROVISIONING_JOB_STATES = new Set(["PENDING", "STARTING", "PROVISIONING"]);
const ACTIVE_JOB_STATES = new Set(["RUNNING", "PENDING", "STARTING", "PROVISIONING"]);
const ACTIVE_LEASE_STATES = new Set(["ACTIVE"]);
const PROVISIONING_LEASE_STATES = new Set(["PROVISIONING", "STARTING"]);
const IDLE_LEASE_STATES = new Set(["IDLE"]);

const ANVIL_W = 248;
const ANVIL_H = 152;
const ANVIL_PORT_Y = 45;

const RACK_W = 196;
const RACK_H = 228;
const RACK_PORT_Y = 114;

const GPU_W = 248;
const GPU_H = 148;
const GPU_PORT_Y = 72;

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

function formatWaitDuration(seconds) {
  if (!isFiniteNum(seconds) || seconds < 0) return "0s";
  const total = Math.round(seconds);
  if (total < 60) return `${total}s`;
  if (total < 3600) {
    const m = Math.floor(total / 60);
    const s = total % 60;
    return `${m}m${String(s).padStart(2, "0")}s`;
  }
  const h = Math.floor(total / 3600);
  const m = Math.floor((total % 3600) / 60);
  const s = total % 60;
  return `${h}h${String(m).padStart(2, "0")}m${String(s).padStart(2, "0")}s`;
}

export function formatClusterName(rawBackend) {
  if (!rawBackend || typeof rawBackend !== "string") return "";
  const cleaned = rawBackend.trim();
  if (!cleaned) return "";
  const low = cleaned.toLowerCase();
  if (low === "colab" || low === "google_colab" || low === "google-colab") return "COLAB";
  if (low === "local" || low === "localhost") return "LOCAL";
  if (low === "ssh") return "SSH";
  if (low === "slurm") return "SLURM";
  if (low === "modal") return "MODAL";
  if (low === "runpod") return "RUNPOD";
  if (low === "gcp" || low === "vertex" || low === "vertex_ai") {
    return low.toUpperCase().replace(/_/g, " ");
  }
  return cleaned.toUpperCase().replace(/[_-]+/g, " ");
}

export function formatAcceleratorName(rawName) {
  if (!rawName || typeof rawName !== "string") return "";
  let s = rawName.trim();
  if (!s) return "";

  const low = s.toLowerCase();
  if (low === "cpu" || low === "none" || low === "null") return "CPU";

  // TPU shapes like v5e1 / v6e1
  if (/^v\d+[a-z]*\d*$/i.test(s)) {
    return `TPU ${s.toUpperCase()}`;
  }

  // Strip Colab high-memory suffix (+HM) for clean hardware label
  s = s.replace(/\+HM$/i, "").trim();

  // Strip common vendor prefixes
  s = s
    .replace(/^(?:NVIDIA|TESLA|GEFORCE|QUADRO|AMD|RADEON|INSTINCT|INTEL)\s+/i, "")
    .replace(/^(?:TESLA|GEFORCE|QUADRO|INSTINCT)\s+/i, "")
    .trim();

  // Normalize data-center model codes with bus/memory suffixes (e.g. A100-SXM4-40GB, H100 80GB HBM3)
  const dcMatch = s.match(
    /^([ABHVLPT]\d{1,3}[A-Z0-9]*|MI\d{2,3}[A-Z]*)(?:[\s_-]+(?:SXM\d*|PCIE|NVL|HBM\d*|\d+GB).*)$/i
  );
  if (dcMatch) {
    return dcMatch[1].toUpperCase();
  }

  // Normalize consumer/workstation RTX / GTX names (e.g. RTX 4090, RTX A6000)
  const rtxMatch = s.match(/^((?:RTX|GTX)\s+[A-Z]?\d{3,4}(?:\s+(?:TI|SUPER|ADA))?)\b/i);
  if (rtxMatch) {
    return rtxMatch[1].toUpperCase().replace(/\s+/g, " ");
  }

  return s.toUpperCase().replace(/\s+/g, " ");
}

function partitionLeases(ls) {
  const allLeases = ls && Array.isArray(ls.leases) ? ls.leases : [];
  const rawLive = ls && Array.isArray(ls.active_leases) ? ls.active_leases : allLeases;
  const activeLeases = rawLive.filter(
    (rec) => rec && ACTIVE_LEASE_STATES.has(String(rec.state || "").toUpperCase())
  );
  const provisioningLeases = rawLive.filter(
    (rec) => rec && PROVISIONING_LEASE_STATES.has(String(rec.state || "").toUpperCase())
  );
  const idleLeases = rawLive.filter(
    (rec) => rec && IDLE_LEASE_STATES.has(String(rec.state || "").toUpperCase())
  );
  return { allLeases, rawLive, activeLeases, provisioningLeases, idleLeases };
}

function pickPreferredLease(list) {
  return (
    list.find((rec) => rec && rec.backend && String(rec.backend).toLowerCase() !== "local") ||
    list.find((rec) => rec && rec.backend) ||
    null
  );
}

function pickPreferredGpuLease(list) {
  return (
    list.find(
      (rec) =>
        rec && rec.gpu_shape && String(rec.gpu_shape).trim().toLowerCase() !== "cpu"
    ) ||
    list[0] ||
    null
  );
}

export function computeClusterInfo(live, summary, leases) {
  const lv = live && typeof live === "object" ? live : null;
  const sm = summary && typeof summary === "object" ? summary : null;
  const ls = leases && typeof leases === "object" ? leases : null;

  const job = lv && lv.active_job && typeof lv.active_job === "object" ? lv.active_job : null;
  const jobState = job && job.state ? String(job.state).toUpperCase() : "";
  const jobBackend = job && job.backend ? String(job.backend).trim() : "";
  const jobIsRunning = Boolean(job && RUNNING_JOB_STATES.has(jobState));

  const cw = lv && lv.capacity_wait && typeof lv.capacity_wait === "object" ? lv.capacity_wait : null;
  const cwWaiting = Boolean(cw && String(cw.state || "").toUpperCase() === "WAITING_FOR_CAPACITY");

  const { allLeases, rawLive, activeLeases, provisioningLeases, idleLeases } = partitionLeases(ls);
  const preferredActiveLease = pickPreferredLease(activeLeases);
  const preferredProvisioningLease = pickPreferredLease(provisioningLeases);
  const preferredIdleLease = pickPreferredLease(idleLeases);
  const hasWarmLease = idleLeases.length > 0;
  const isWaitingForCapacity = Boolean(cwWaiting && !jobIsRunning && activeLeases.length === 0);
  const waitPool =
    isWaitingForCapacity && Array.isArray(cw.pool)
      ? cw.pool.filter((g) => typeof g === "string" && g.trim()).map((g) => g.trim())
      : [];
  const elapsedWaitS =
    isWaitingForCapacity && isFiniteNum(cw.elapsed_wait_s) ? Math.max(0.0, cw.elapsed_wait_s) : null;

  let backend = "";
  let isActive = false;
  let isProvisioning = false;
  let status = "IDLE";

  if (jobBackend && RUNNING_JOB_STATES.has(jobState)) {
    backend = jobBackend;
    isActive = true;
    status = "ACTIVE";
  } else if (preferredActiveLease && preferredActiveLease.backend) {
    backend = String(preferredActiveLease.backend).trim();
    isActive = true;
    status = "ACTIVE";
  } else if (isWaitingForCapacity) {
    backend =
      (cw.backend ? String(cw.backend).trim() : "") ||
      (preferredProvisioningLease && preferredProvisioningLease.backend
        ? String(preferredProvisioningLease.backend).trim()
        : "") ||
      (preferredIdleLease && preferredIdleLease.backend
        ? String(preferredIdleLease.backend).trim()
        : "") ||
      jobBackend;
    status = "WAITING_FOR_CAPACITY";
  } else if (jobBackend && PROVISIONING_JOB_STATES.has(jobState)) {
    backend = jobBackend;
    isProvisioning = true;
    status = "PROVISIONING";
  } else if (preferredProvisioningLease && preferredProvisioningLease.backend) {
    backend = String(preferredProvisioningLease.backend).trim();
    isProvisioning = true;
    status = "PROVISIONING";
  } else if (preferredIdleLease && preferredIdleLease.backend) {
    backend = String(preferredIdleLease.backend).trim();
    status = "IDLE";
  } else if (jobBackend) {
    backend = jobBackend;
    status = "IDLE";
  } else if (allLeases.length > 0) {
    for (let i = allLeases.length - 1; i >= 0; i -= 1) {
      if (allLeases[i] && allLeases[i].backend) {
        backend = String(allLeases[i].backend).trim();
        break;
      }
    }
  } else if (sm && sm.policy && Array.isArray(sm.policy.allowed_backends)) {
    const allowed = sm.policy.allowed_backends.filter((b) => typeof b === "string" && b.trim());
    if (allowed.length === 1) {
      backend = allowed[0].trim();
    } else if (allowed.length > 1) {
      return {
        label: "IDLE",
        backend: null,
        isActive: false,
        isProvisioning: false,
        isWaitingForCapacity: false,
        hasWarmLease: false,
        status: "IDLE",
        waitPool: [],
        elapsedWaitS: null,
        ccuCost: null,
        gpuName: null,
        gpuUtilPct: null,
        vramUsedMb: null,
        vramTotalMb: null,
        burnRatePerHr: null,
        activeLeaseCount: 0,
      };
    }
  }

  const label = formatClusterName(backend) || "--";
  const jobMatchingLease =
    job && job.lease_id
      ? rawLive.find((rec) => rec && rec.lease_id === job.lease_id) ||
        allLeases.find((rec) => rec && rec.lease_id === job.lease_id) ||
        null
      : null;
  const focusLease =
    jobMatchingLease || preferredActiveLease || preferredProvisioningLease || preferredIdleLease;
  const billableLease =
    (jobMatchingLease &&
    (ACTIVE_LEASE_STATES.has(String(jobMatchingLease.state || "").toUpperCase()) ||
      IDLE_LEASE_STATES.has(String(jobMatchingLease.state || "").toUpperCase()))
      ? jobMatchingLease
      : null) ||
    preferredActiveLease ||
    preferredIdleLease;

  const gpuName = isWaitingForCapacity
    ? waitPool.length > 0
      ? waitPool.join(", ")
      : null
    : (job && job.gpu_name ? String(job.gpu_name) : null) ||
      (focusLease && focusLease.gpu_shape ? String(focusLease.gpu_shape) : null);

  return {
    label,
    backend: backend ? backend.toLowerCase() : null,
    isActive,
    isProvisioning,
    isWaitingForCapacity,
    hasWarmLease,
    status,
    waitPool,
    elapsedWaitS,
    ccuCost: isWaitingForCapacity ? 0.0 : null,
    gpuName,
    gpuUtilPct: job && isFiniteNum(job.gpu_util_pct) ? job.gpu_util_pct : null,
    vramUsedMb: job && isFiniteNum(job.vram_used_mb) ? job.vram_used_mb : null,
    vramTotalMb: job && isFiniteNum(job.vram_total_mb) ? job.vram_total_mb : null,
    burnRatePerHr: isWaitingForCapacity
      ? 0.0
      : billableLease && isFiniteNum(billableLease.burn_rate_per_hr)
        ? billableLease.burn_rate_per_hr
        : (isActive || hasWarmLease) && ls && isFiniteNum(ls.active_burn_rate_per_hr)
          ? ls.active_burn_rate_per_hr
          : null,
    activeLeaseCount: isWaitingForCapacity ? 0 : activeLeases.length,
  };
}

export function computeAcceleratorInfo(live, summary, leases) {
  const lv = live && typeof live === "object" ? live : null;
  const sm = summary && typeof summary === "object" ? summary : null;
  const ls = leases && typeof leases === "object" ? leases : null;

  const job = lv && lv.active_job && typeof lv.active_job === "object" ? lv.active_job : null;
  const jobState = job && job.state ? String(job.state).toUpperCase() : "";
  const jobIsRunning = Boolean(job && RUNNING_JOB_STATES.has(jobState));
  const jobIsProvisioning = Boolean(job && PROVISIONING_JOB_STATES.has(jobState));

  const cw = lv && lv.capacity_wait && typeof lv.capacity_wait === "object" ? lv.capacity_wait : null;
  const cwWaiting = Boolean(cw && String(cw.state || "").toUpperCase() === "WAITING_FOR_CAPACITY");

  const { allLeases, rawLive, activeLeases, provisioningLeases, idleLeases } = partitionLeases(ls);

  const matchingLease =
    job && job.lease_id
      ? rawLive.find((rec) => rec && rec.lease_id === job.lease_id) ||
        allLeases.find((rec) => rec && rec.lease_id === job.lease_id) ||
        null
      : null;

  const activeGpuLease = pickPreferredGpuLease(activeLeases);
  const provisioningGpuLease = pickPreferredGpuLease(provisioningLeases);
  const idleGpuLease = pickPreferredGpuLease(idleLeases);
  const hasWarmLease = idleLeases.length > 0;
  const latestLease = allLeases.length > 0 ? allLeases[allLeases.length - 1] : null;
  const isWaitingForCapacity = Boolean(cwWaiting && !jobIsRunning && activeLeases.length === 0);
  const waitPool =
    isWaitingForCapacity && Array.isArray(cw.pool)
      ? cw.pool.filter((g) => typeof g === "string" && g.trim()).map((g) => g.trim())
      : [];
  const elapsedWaitS =
    isWaitingForCapacity && isFiniteNum(cw.elapsed_wait_s) ? Math.max(0.0, cw.elapsed_wait_s) : null;

  let rawName = "";
  let isActive = false;
  let isProvisioning = false;
  let status = "IDLE";

  if (jobIsRunning) {
    isActive = true;
    status = "ACTIVE";
    rawName =
      (job && job.gpu_name ? String(job.gpu_name).trim() : "") ||
      (matchingLease && matchingLease.gpu_shape ? String(matchingLease.gpu_shape).trim() : "") ||
      (activeGpuLease && activeGpuLease.gpu_shape ? String(activeGpuLease.gpu_shape).trim() : "");
    if (!rawName) rawName = "CPU";
  } else if (activeGpuLease) {
    isActive = true;
    status = "ACTIVE";
    rawName = activeGpuLease.gpu_shape ? String(activeGpuLease.gpu_shape).trim() : "CPU";
  } else if (isWaitingForCapacity) {
    status = "WAITING_FOR_CAPACITY";
    rawName = waitPool.length > 0 ? waitPool.join(", ") : "";
  } else if (jobIsProvisioning) {
    isProvisioning = true;
    status = "PROVISIONING";
    rawName =
      (job && job.gpu_name ? String(job.gpu_name).trim() : "") ||
      (matchingLease && matchingLease.gpu_shape ? String(matchingLease.gpu_shape).trim() : "") ||
      (provisioningGpuLease && provisioningGpuLease.gpu_shape
        ? String(provisioningGpuLease.gpu_shape).trim()
        : "");
    if (!rawName) rawName = "CPU";
  } else if (provisioningGpuLease) {
    isProvisioning = true;
    status = "PROVISIONING";
    rawName = provisioningGpuLease.gpu_shape
      ? String(provisioningGpuLease.gpu_shape).trim()
      : "CPU";
  } else if (idleGpuLease) {
    status = "IDLE";
    rawName = idleGpuLease.gpu_shape ? String(idleGpuLease.gpu_shape).trim() : "CPU";
  } else if (job) {
    rawName =
      (job.gpu_name ? String(job.gpu_name).trim() : "") ||
      (matchingLease && matchingLease.gpu_shape ? String(matchingLease.gpu_shape).trim() : "");
    if (!rawName) rawName = "CPU";
  } else if (latestLease) {
    rawName = latestLease.gpu_shape ? String(latestLease.gpu_shape).trim() : "CPU";
  } else if (sm && sm.policy) {
    const allowedGpus = Array.isArray(sm.policy.allowed_gpus)
      ? sm.policy.allowed_gpus.filter((g) => typeof g === "string" && g.trim())
      : [];
    const allowedBackends = Array.isArray(sm.policy.allowed_backends)
      ? sm.policy.allowed_backends.filter((b) => typeof b === "string" && b.trim())
      : [];
    if (allowedGpus.length === 0 && allowedBackends.length > 0) {
      rawName = "CPU";
    }
  }

  let label = "--";
  if (isWaitingForCapacity) {
    if (waitPool.length === 1) {
      label = formatAcceleratorName(waitPool[0]) || "--";
    } else if (waitPool.length > 1) {
      const formatted = [...new Set(waitPool.map(formatAcceleratorName).filter(Boolean))];
      label = formatted.length > 0 ? formatted.join(" / ") : "--";
    }
  } else {
    label = formatAcceleratorName(rawName) || "--";
  }
  const isCpu = label === "CPU";
  const billableLease =
    (matchingLease &&
    (ACTIVE_LEASE_STATES.has(String(matchingLease.state || "").toUpperCase()) ||
      IDLE_LEASE_STATES.has(String(matchingLease.state || "").toUpperCase()))
      ? matchingLease
      : null) ||
    activeGpuLease ||
    idleGpuLease;

  return {
    label,
    rawName: rawName || null,
    isActive,
    isProvisioning,
    isWaitingForCapacity,
    hasWarmLease,
    status,
    waitPool,
    elapsedWaitS,
    ccuCost: isWaitingForCapacity ? 0.0 : null,
    isCpu,
    gpuUtilPct: job && isFiniteNum(job.gpu_util_pct) ? job.gpu_util_pct : null,
    vramUsedMb: job && isFiniteNum(job.vram_used_mb) ? job.vram_used_mb : null,
    vramTotalMb: job && isFiniteNum(job.vram_total_mb) ? job.vram_total_mb : null,
    burnRatePerHr: isWaitingForCapacity
      ? 0.0
      : billableLease && isFiniteNum(billableLease.burn_rate_per_hr)
        ? billableLease.burn_rate_per_hr
        : null,
  };
}

export function formatTaskModuleName(rawName) {
  if (!rawName || typeof rawName !== "string") return "";
  const cleaned = rawName.trim();
  if (!cleaned) return "";
  return cleaned.toUpperCase().replace(/[_-]+/g, " ").replace(/\s+/g, " ");
}

export function computeTaskInfo(live, summary) {
  const lv = live && typeof live === "object" ? live : null;
  const sm = summary && typeof summary === "object" ? summary : null;
  const pol = sm && sm.policy && typeof sm.policy === "object" ? sm.policy : null;
  const ds = sm && sm.dataset && typeof sm.dataset === "object" ? sm.dataset : null;
  const tc = pol && pol.task_config && typeof pol.task_config === "object" ? pol.task_config : null;

  const rawTask =
    (pol && typeof pol.task_name === "string" && pol.task_name.trim()) ||
    (lv && typeof lv.task_name === "string" && lv.task_name.trim()) ||
    "";

  const label = formatTaskModuleName(rawTask) || "--";
  const primaryMetric =
    (pol && typeof pol.primary_metric === "string" && pol.primary_metric.trim()) ||
    (lv && lv.training && typeof lv.training.primary_metric === "string"
      ? lv.training.primary_metric.trim()
      : "") ||
    null;

  const higherIsBetter =
    pol && typeof pol.higher_is_better === "boolean" ? pol.higher_is_better : null;

  const policyTargetCols =
    tc && Array.isArray(tc.target_cols)
      ? tc.target_cols.filter((c) => typeof c === "string" && c.trim()).map((c) => c.trim())
      : [];
  const datasetTargetCols =
    ds && Array.isArray(ds.target_columns)
      ? ds.target_columns.filter((c) => typeof c === "string" && c.trim()).map((c) => c.trim())
      : [];
  const targetCols = policyTargetCols.length > 0 ? policyTargetCols : datasetTargetCols;

  const targetKind =
    (ds && typeof ds.target_kind === "string" && ds.target_kind.trim()) ||
    (pol && typeof pol.target_kind === "string" && pol.target_kind.trim()) ||
    null;

  const preset = tc && typeof tc.preset === "string" && tc.preset.trim() ? tc.preset.trim() : null;

  const geometry =
    (ds && typeof ds.geometry === "string" && ds.geometry.trim()) ||
    (tc && typeof tc.geometry === "string" && tc.geometry.trim()) ||
    null;

  const rawSpecies = (ds && ds.species !== undefined ? ds.species : null) || (tc && tc.species) || null;
  let species = [];
  if (Array.isArray(rawSpecies)) {
    species = rawSpecies.filter((s) => typeof s === "string" && s.trim()).map((s) => s.trim());
  } else if (typeof rawSpecies === "string" && rawSpecies.trim()) {
    species = [rawSpecies.trim()];
  }

  const labId =
    (sm && typeof sm.lab_id === "string" && sm.lab_id.trim()) ||
    (pol && typeof pol.lab_id === "string" && pol.lab_id.trim()) ||
    null;

  const jobState =
    lv && lv.active_job && lv.active_job.state ? String(lv.active_job.state).toUpperCase() : "";
  const isActive = Boolean((sm && sm.active) || ACTIVE_JOB_STATES.has(jobState));

  return {
    label,
    rawTask: rawTask || null,
    primaryMetric,
    higherIsBetter,
    targets: targetCols,
    targetKind,
    preset,
    geometry,
    species,
    labId,
    isActive,
  };
}

function formatBackendPrefix(items) {
  const backends = [];
  for (const item of items) {
    if (item.backend && item.backend !== "--" && !backends.includes(item.backend)) {
      backends.push(item.backend);
    }
  }
  return backends.length > 0 ? backends.join(" / ") : "CLUSTER";
}

function formatGpuBadgeText(items) {
  if (!items || items.length === 0) return null;
  if (items.length === 1) return items[0].gpuShape;
  const gpuCounts = new Map();
  for (const item of items) {
    gpuCounts.set(item.gpuShape, (gpuCounts.get(item.gpuShape) || 0) + 1);
  }
  const parts = [];
  for (const [shape, count] of gpuCounts.entries()) {
    parts.push(count > 1 ? `${count}x ${shape}` : shape);
  }
  return parts.join(" / ");
}

export function computePortfolioEnvironmentInfo(live, leases) {
  const lv = live && typeof live === "object" ? live : null;
  const ls = leases && typeof leases === "object" ? leases : null;
  const portfolio = lv && lv.portfolio && typeof lv.portfolio === "object" ? lv.portfolio : null;
  const branches = portfolio && Array.isArray(portfolio.branches) ? portfolio.branches : [];
  const palette =
    portfolio && Array.isArray(portfolio.palette) && portfolio.palette.length > 0
      ? portfolio.palette
      : PORTFOLIO_PALETTE;
  const enabled = Boolean(portfolio && portfolio.enabled && branches.length > 0);

  if (!enabled) {
    return {
      enabled: false,
      activeBranchLeases: [],
      provisioningBranchLeases: [],
      idleBranchLeases: [],
      displayBranchLeases: [],
      totalActiveCount: 0,
      totalProvisioningCount: 0,
      totalIdleCount: 0,
      isActive: false,
      isProvisioning: false,
      hasWarmLease: false,
      status: "IDLE",
      clusterBadgeText: null,
      gpuBadgeText: null,
    };
  }

  const branchOrder = new Map();
  const branchMeta = new Map();
  branches.forEach((b, idx) => {
    if (!b || !b.branch_id) return;
    const bid = String(b.branch_id);
    const slot = isFiniteNum(b.color_slot) ? b.color_slot : idx;
    branchOrder.set(bid, [slot, idx]);
    branchMeta.set(bid, {
      branchId: bid,
      displayName: String(b.display_name || bid),
      colorHex:
        typeof b.color_hex === "string" && b.color_hex.trim()
          ? b.color_hex.trim()
          : palette[slot % palette.length],
    });
  });

  const { rawLive } = partitionLeases(ls);

  const byKey = new Map();
  let fallbackIdx = 0;

  function addLeaseRecord(rec, explicitBranchId) {
    if (!rec || typeof rec !== "object") return;
    const st = String(rec.state || "").toUpperCase();
    if (
      !ACTIVE_LEASE_STATES.has(st) &&
      !PROVISIONING_LEASE_STATES.has(st) &&
      !IDLE_LEASE_STATES.has(st)
    ) {
      return;
    }
    const bid =
      (explicitBranchId && String(explicitBranchId).trim()) ||
      (typeof rec.branch_id === "string" && rec.branch_id.trim()) ||
      "";
    if (!bid) return;
    const key = rec.lease_id ? String(rec.lease_id) : `branch:${bid}`;
    if (byKey.has(key)) return;
    const meta = branchMeta.get(bid);
    const displayName =
      (meta && meta.displayName) ||
      (typeof rec.branch_name === "string" && rec.branch_name.trim()) ||
      bid;
    const colorHex =
      (meta && meta.colorHex) ||
      (typeof rec.branch_color_hex === "string" && rec.branch_color_hex.trim()) ||
      palette[fallbackIdx++ % palette.length];
    const backend = formatClusterName(rec.backend) || "--";
    const gpuShape = formatAcceleratorName(rec.gpu_shape) || "CPU";
    byKey.set(key, {
      branchId: bid,
      displayName,
      colorHex,
      backend,
      gpuShape,
      state: st,
    });
  }

  for (const rec of rawLive) {
    addLeaseRecord(rec, null);
  }
  const seenBranches = new Set(Array.from(byKey.values(), (x) => x.branchId));
  for (const b of branches) {
    if (!b || !b.branch_id || !b.lease) continue;
    const bid = String(b.branch_id);
    if (seenBranches.has(bid)) continue;
    addLeaseRecord(b.lease, bid);
  }

  // Include active/provisioning branch jobs that do not hold a DB lease (e.g., ephemeral local CPU).
  const activeOrProvBranches = new Set(
    Array.from(byKey.values())
      .filter((x) => ACTIVE_LEASE_STATES.has(x.state) || PROVISIONING_LEASE_STATES.has(x.state))
      .map((x) => x.branchId)
  );
  for (const b of branches) {
    if (!b || !b.branch_id || !b.active_job || typeof b.active_job !== "object") continue;
    const bid = String(b.branch_id);
    if (activeOrProvBranches.has(bid)) continue;
    const jobState = String(b.active_job.state || "").toUpperCase();
    let mappedState = "";
    if (RUNNING_JOB_STATES.has(jobState)) {
      mappedState = "ACTIVE";
    } else if (PROVISIONING_JOB_STATES.has(jobState)) {
      mappedState = "PROVISIONING";
    } else {
      continue;
    }
    const key = b.active_job.job_id ? `job:${String(b.active_job.job_id)}` : `branch-job:${bid}`;
    if (byKey.has(key)) continue;
    const meta = branchMeta.get(bid);
    const displayName = (meta && meta.displayName) || bid;
    const colorHex =
      (meta && meta.colorHex) || palette[fallbackIdx++ % palette.length];
    const backend = formatClusterName(b.active_job.backend) || "LOCAL";
    const gpuShape = formatAcceleratorName(b.active_job.gpu_name) || "CPU";
    byKey.set(key, {
      branchId: bid,
      displayName,
      colorHex,
      backend,
      gpuShape,
      state: mappedState,
      isJobOnly: true,
    });
    activeOrProvBranches.add(bid);
  }

  const orderedLeases = Array.from(byKey.values()).sort((a, b) => {
    const oa = branchOrder.get(a.branchId) || [999, 999];
    const ob = branchOrder.get(b.branchId) || [999, 999];
    if (oa[0] !== ob[0]) return oa[0] - ob[0];
    if (oa[1] !== ob[1]) return oa[1] - ob[1];
    return a.branchId.localeCompare(b.branchId);
  });

  const activeBranchLeases = orderedLeases.filter((it) => ACTIVE_LEASE_STATES.has(it.state));
  const provisioningBranchLeases = orderedLeases.filter((it) =>
    PROVISIONING_LEASE_STATES.has(it.state)
  );
  const idleBranchLeases = orderedLeases.filter((it) => IDLE_LEASE_STATES.has(it.state));

  const totalActiveCount = activeBranchLeases.length;
  const totalProvisioningCount = provisioningBranchLeases.length;
  const totalIdleCount = idleBranchLeases.length;
  const isActive = totalActiveCount > 0;
  const isProvisioning = !isActive && totalProvisioningCount > 0;
  const hasWarmLease = totalIdleCount > 0;
  const status = isActive ? "ACTIVE" : isProvisioning ? "PROVISIONING" : "IDLE";

  let clusterBadgeText = null;
  let gpuBadgeText = null;
  let displayBranchLeases = [];

  if (isActive) {
    const backendPrefix = formatBackendPrefix(activeBranchLeases);
    clusterBadgeText = `${backendPrefix} \u00b7 ${totalActiveCount} ACTIVE`;
    gpuBadgeText = formatGpuBadgeText(activeBranchLeases);
    displayBranchLeases = activeBranchLeases;
  } else if (isProvisioning) {
    const backendPrefix = formatBackendPrefix(provisioningBranchLeases);
    clusterBadgeText = `${backendPrefix} \u00b7 ${totalProvisioningCount} PROVISIONING`;
    gpuBadgeText = formatGpuBadgeText(provisioningBranchLeases);
    displayBranchLeases = provisioningBranchLeases;
  }

  return {
    enabled: true,
    activeBranchLeases,
    provisioningBranchLeases,
    idleBranchLeases,
    displayBranchLeases,
    totalActiveCount,
    totalProvisioningCount,
    totalIdleCount,
    isActive,
    isProvisioning,
    hasWarmLease,
    status,
    clusterBadgeText,
    gpuBadgeText,
  };
}

function buildLeftNodeRibbonControlPoints(exit, targetX, targetY, { compact }) {
  const p0 = {
    x: exit.exitX - exit.dirX * 2.5,
    y: exit.exitY - exit.dirY * 2.5,
  };
  const p3 = { x: targetX, y: targetY };
  const dist = Math.hypot(p3.x - p0.x, p3.y - p0.y);

  if (compact) {
    const gapY = Math.max(30, p0.y - p3.y);
    const lead = Math.min(58, gapY * 0.5);
    return {
      p0,
      p1: { x: p0.x + exit.dirX * lead, y: p0.y + exit.dirY * lead },
      p2: { x: p3.x + 36, y: p3.y },
      p3,
    };
  }

  const dxSpan = Math.max(44, p0.x - p3.x);
  const lead = Math.min(132, dxSpan * 0.42, Math.max(46, dist * 0.34));
  const p1 = {
    x: p0.x + exit.dirX * lead,
    y: p0.y + exit.dirY * lead,
  };
  const entryPull = Math.min(112, dxSpan * 0.36, Math.max(36, (p1.x - p3.x) * 0.65));
  const p2 = {
    x: Math.max(p3.x + 18, Math.min(p1.x - 8, p3.x + entryPull)),
    y: p3.y,
  };
  return { p0, p1, p2, p3 };
}

function buildNodeRibbonControlPoints(exit, targetX, targetY, { compact, position, emblemRightX }) {
  const p0 = {
    x: exit.exitX - exit.dirX * 2.5,
    y: exit.exitY - exit.dirY * 2.5,
  };
  const p3 = { x: targetX, y: targetY };
  const dist = Math.hypot(p3.x - p0.x, p3.y - p0.y);

  if (compact) {
    if (position === "top") {
      const gapY = Math.max(30, p0.y - p3.y);
      const lead = Math.min(62, gapY * 0.52);
      return {
        p0,
        p1: { x: p0.x + exit.dirX * lead, y: p0.y + exit.dirY * lead },
        p2: { x: Math.max(14, p3.x - 42), y: p3.y },
        p3,
      };
    }
    const gapY = Math.max(30, p3.y - p0.y);
    const lead = Math.min(64, gapY * 0.54);
    const clearX = isFiniteNum(emblemRightX) ? emblemRightX + 16 : p0.x + exit.dirX * lead;
    return {
      p0,
      p1: { x: Math.max(clearX, p0.x + exit.dirX * lead), y: p0.y + exit.dirY * lead + 14 },
      p2: { x: Math.max(14, p3.x - 42), y: p3.y },
      p3,
    };
  }

  const dxSpan = Math.max(44, p3.x - p0.x);
  const lead = Math.min(132, dxSpan * 0.42, Math.max(46, dist * 0.34));
  const p1 = {
    x: p0.x + exit.dirX * lead,
    y: p0.y + exit.dirY * lead,
  };
  const entryPull = Math.min(112, dxSpan * 0.36, Math.max(36, (p3.x - p1.x) * 0.65));
  const p2 = {
    x: Math.min(p3.x - 18, Math.max(p1.x + 8, p3.x - entryPull)),
    y: p3.y,
  };
  return { p0, p1, p2, p3 };
}

function appendCornerRegistrationTicks(parentGroup, width, height) {
  const ticks = [
    "M -8,0 L -8,-8 L 0,-8",
    `M ${width},-8 L ${width + 8},-8 L ${width + 8},0`,
    `M -8,${height - 8} L -8,${height} L 0,${height}`,
    `M ${width},${height} L ${width + 8},${height} L ${width + 8},${height - 8}`,
  ];
  for (const d of ticks) {
    parentGroup.appendChild(
      svgEl("path", {
        d,
        fill: "none",
        stroke: CAD_FAINT,
        "stroke-width": "1",
        "stroke-linecap": "square",
      })
    );
  }
}

function appendLeftInputPort(parentGroup, portY, wallX, { isActive, isProvisioning = false }) {
  parentGroup.appendChild(
    svgEl("line", {
      x1: "3.5",
      y1: String(portY),
      x2: String(wallX),
      y2: String(portY),
      stroke: CAD_WHITE,
      "stroke-width": "1.7",
    })
  );
  parentGroup.appendChild(
    svgEl("rect", {
      x: String(wallX - 4),
      y: String(portY - 5.5),
      width: "4",
      height: "11",
      fill: "#070D16",
      stroke: CAD_WHITE,
      "stroke-width": "1.2",
    })
  );
  parentGroup.appendChild(
    svgEl("circle", {
      cx: "0",
      cy: String(portY),
      r: "3.6",
      fill: "#070D16",
      stroke: CAD_WHITE,
      "stroke-width": "1.5",
    })
  );
  if (isActive || isProvisioning) {
    parentGroup.appendChild(
      svgEl("circle", {
        cx: "0",
        cy: String(portY),
        r: "1.5",
        fill: isActive ? ACCENT_TEAL : ACCENT_AMBER,
      })
    );
  }
}

function appendRightInputPort(parentGroup, portY, wallX, totalW, { isActive }) {
  parentGroup.appendChild(
    svgEl("line", {
      x1: String(wallX),
      y1: String(portY),
      x2: String(totalW - 3.5),
      y2: String(portY),
      stroke: CAD_WHITE,
      "stroke-width": "1.7",
    })
  );
  parentGroup.appendChild(
    svgEl("rect", {
      x: String(wallX),
      y: String(portY - 5.5),
      width: "4",
      height: "11",
      fill: "#070D16",
      stroke: CAD_WHITE,
      "stroke-width": "1.2",
    })
  );
  parentGroup.appendChild(
    svgEl("circle", {
      cx: String(totalW),
      cy: String(portY),
      r: "3.6",
      fill: "#070D16",
      stroke: CAD_WHITE,
      "stroke-width": "1.5",
    })
  );
  if (isActive) {
    parentGroup.appendChild(
      svgEl("circle", {
        cx: String(totalW),
        cy: String(portY),
        r: "1.5",
        fill: ACCENT_TEAL,
      })
    );
  }
}

/**
 * Append precision CAD-white (#E0E6ED) linework for a London-pattern forge anvil
 * inside logical coordinates [0..248] x [0..152], with right heel input port at (248, 45).
 */
function appendCadAnvil(parentGroup, { isActive }) {
  appendCornerRegistrationTicks(parentGroup, ANVIL_W, ANVIL_H);

  // Subtle vertical axis-of-symmetry datum centerline through waist & arch apex
  parentGroup.appendChild(
    svgEl("line", {
      x1: "148",
      y1: "14",
      x2: "148",
      y2: "144",
      stroke: CAD_FAINT,
      "stroke-width": "0.85",
      "stroke-dasharray": "4 3",
    })
  );

  // Minimal orthographic top-face dimension callout line (no numeric clutter)
  parentGroup.appendChild(
    svgEl("line", {
      x1: "104",
      y1: "20",
      x2: "232",
      y2: "20",
      stroke: CAD_FAINT,
      "stroke-width": "0.85",
    })
  );
  for (const tx of [104, 232]) {
    parentGroup.appendChild(
      svgEl("line", {
        x1: String(tx),
        y1: "17",
        x2: String(tx),
        y2: "23",
        stroke: CAD_FINE,
        "stroke-width": "0.9",
      })
    );
  }

  // Right-side input bus port flush on the machined vertical heel face (x=232, y=45)
  appendRightInputPort(parentGroup, ANVIL_PORT_Y, 232, ANVIL_W, { isActive });

  // Primary London-pattern anvil outer silhouette
  parentGroup.appendChild(
    svgEl("path", {
      d: [
        "M 104,32",
        "L 232,32",
        "L 232,58",
        "Q 212,62 192,78",
        "C 178,92 178,105 212,120",
        "L 218,124 L 218,138 L 172,138",
        "Q 148,121 124,138",
        "L 78,138 L 78,124 L 84,120",
        "C 114,105 114,90 92,76",
        "Q 58,69 22,58",
        "Q 17,55 22,52",
        "Q 50,43 82,42",
        "L 104,42 L 104,32 Z",
      ].join(" "),
      fill: CAD_FILL,
      stroke: CAD_WHITE,
      "stroke-width": "1.85",
      "stroke-linejoin": "miter",
    })
  );

  // Welded hardened tool-steel faceplate seam line across top working face
  parentGroup.appendChild(
    svgEl("line", {
      x1: "104",
      y1: "39",
      x2: "232",
      y2: "39",
      stroke: CAD_SUB,
      "stroke-width": "1.05",
    })
  );

  // Subtle cutting-table step inner shoulder extension
  parentGroup.appendChild(
    svgEl("line", {
      x1: "82",
      y1: "42",
      x2: "82",
      y2: "73.5",
      stroke: CAD_FAINT,
      "stroke-width": "0.85",
      "stroke-dasharray": "3 3",
    })
  );

  // Hidden-line CAD projections for square Hardy hole (200..210) & round Pritchel hole (217..221)
  for (const bx of [200, 210, 217, 221]) {
    parentGroup.appendChild(
      svgEl("line", {
        x1: String(bx),
        y1: "32",
        x2: String(bx),
        y2: "58",
        stroke: CAD_FINE,
        "stroke-width": "0.9",
        "stroke-dasharray": "2.5 2",
      })
    );
  }
  // Top-edge chamfer markers for hardy & pritchel bores
  parentGroup.appendChild(
    svgEl("line", {
      x1: "199",
      y1: "32",
      x2: "211",
      y2: "32",
      stroke: CAD_WHITE,
      "stroke-width": "2.2",
    })
  );

  // Conical horn 3D radius contour cross-section arcs
  parentGroup.appendChild(
    svgEl("path", {
      d: "M 46,45.8 Q 50,55.5 46,64",
      fill: "none",
      stroke: CAD_FINE,
      "stroke-width": "0.95",
    })
  );
  parentGroup.appendChild(
    svgEl("path", {
      d: "M 68,42.6 Q 73,56.5 68,70",
      fill: "none",
      stroke: CAD_FINE,
      "stroke-width": "0.95",
    })
  );
  // Subtle horn medial axis line
  parentGroup.appendChild(
    svgEl("line", {
      x1: "22",
      y1: "55",
      x2: "82",
      y2: "56.5",
      stroke: CAD_FAINT,
      "stroke-width": "0.85",
      "stroke-dasharray": "3 3",
    })
  );

  // Inner waist structural fillet contours echoing left & right body curves
  parentGroup.appendChild(
    svgEl("path", {
      d: "M 102,76 C 122,90 122,105 94,119",
      fill: "none",
      stroke: CAD_FINE,
      "stroke-width": "0.9",
    })
  );
  parentGroup.appendChild(
    svgEl("path", {
      d: "M 184,78 C 170,92 170,105 202,119",
      fill: "none",
      stroke: CAD_FINE,
      "stroke-width": "0.9",
    })
  );

  // Stepped base bevel ledge across feet
  parentGroup.appendChild(
    svgEl("line", {
      x1: "78",
      y1: "124",
      x2: "218",
      y2: "124",
      stroke: CAD_SUB,
      "stroke-width": "1.0",
    })
  );
  // Inner arch highlight fillet
  parentGroup.appendChild(
    svgEl("path", {
      d: "M 121,134 Q 148,117 175,134",
      fill: "none",
      stroke: CAD_FAINT,
      "stroke-width": "0.85",
    })
  );

  // Central waist forge handling socket (porter hole) + active indicator core
  parentGroup.appendChild(
    svgEl("rect", {
      x: "141",
      y: "91",
      width: "14",
      height: "14",
      rx: "1",
      fill: "none",
      stroke: CAD_SUB,
      "stroke-width": "1.05",
    })
  );
  parentGroup.appendChild(
    svgEl("rect", {
      x: "144.5",
      y: "94.5",
      width: "7",
      height: "7",
      fill: "#070D16",
      stroke: CAD_FINE,
      "stroke-width": "0.85",
    })
  );
  parentGroup.appendChild(
    svgEl("circle", {
      cx: "148",
      cy: "98",
      r: "1.7",
      fill: isActive ? ACCENT_TEAL : "none",
      stroke: isActive ? ACCENT_TEAL : CAD_SUB,
      "stroke-width": "0.9",
    })
  );

  // Datum floor baseline matching Server Rack & GPU card
  parentGroup.appendChild(
    svgEl("line", {
      x1: "14",
      y1: "144",
      x2: String(ANVIL_W - 12),
      y2: "144",
      stroke: CAD_FAINT,
      "stroke-width": "0.9",
      "stroke-dasharray": "4 4",
    })
  );
}

/**
 * Append precision CAD-white (#E0E6ED) linework for a 19" server/network rack cabinet
 * inside logical coordinates [0..196] x [0..228], with left input bus port at (0, 114).
 */
function appendCadServerRack(parentGroup, { isActive, isProvisioning = false }) {
  appendCornerRegistrationTicks(parentGroup, RACK_W, RACK_H);

  // Top cable gland / exhaust hood
  parentGroup.appendChild(
    svgEl("rect", {
      x: "40",
      y: "2",
      width: "116",
      height: "8",
      rx: "1",
      fill: CAD_FILL,
      stroke: CAD_SUB,
      "stroke-width": "1.2",
    })
  );
  for (let vx = 52; vx <= 144; vx += 11.5) {
    parentGroup.appendChild(
      svgEl("line", {
        x1: vx.toFixed(1),
        y1: "4.5",
        x2: vx.toFixed(1),
        y2: "7.5",
        stroke: CAD_FINE,
        "stroke-width": "1",
      })
    );
  }

  // Bottom leveling feet & subtle datum floor line
  for (const fx of [24, 154]) {
    parentGroup.appendChild(
      svgEl("rect", {
        x: String(fx),
        y: "218",
        width: "18",
        height: "6",
        fill: "none",
        stroke: CAD_SUB,
        "stroke-width": "1.25",
      })
    );
    parentGroup.appendChild(
      svgEl("line", {
        x1: String(fx - 2),
        y1: "225.5",
        x2: String(fx + 20),
        y2: "225.5",
        stroke: CAD_WHITE,
        "stroke-width": "1.4",
      })
    );
  }
  parentGroup.appendChild(
    svgEl("line", {
      x1: "8",
      y1: "226",
      x2: String(RACK_W - 8),
      y2: "226",
      stroke: CAD_FAINT,
      "stroke-width": "0.9",
      "stroke-dasharray": "4 4",
    })
  );

  // Outer & inner structural cabinet walls
  parentGroup.appendChild(
    svgEl("rect", {
      x: "14",
      y: "10",
      width: "168",
      height: "208",
      rx: "2",
      fill: CAD_FILL,
      stroke: CAD_WHITE,
      "stroke-width": "1.85",
    })
  );
  parentGroup.appendChild(
    svgEl("rect", {
      x: "20",
      y: "16",
      width: "156",
      height: "196",
      rx: "1",
      fill: "none",
      stroke: CAD_FINE,
      "stroke-width": "0.95",
    })
  );

  // Left & right vertical mounting rails with square U-hole perforations
  for (const rx of [30, 166]) {
    parentGroup.appendChild(
      svgEl("line", {
        x1: String(rx),
        y1: "16",
        x2: String(rx),
        y2: "212",
        stroke: CAD_FINE,
        "stroke-width": "0.9",
      })
    );
  }
  for (let hy = 23; hy <= 203; hy += 10) {
    for (const hx of [23.8, 169.8]) {
      parentGroup.appendChild(
        svgEl("rect", {
          x: String(hx),
          y: String(hy),
          width: "2.4",
          height: "2.4",
          fill: "none",
          stroke: CAD_FINE,
          "stroke-width": "0.8",
        })
      );
    }
  }

  appendLeftInputPort(parentGroup, RACK_PORT_Y, 14, { isActive, isProvisioning });

  function appendChassisFrame(y, h) {
    parentGroup.appendChild(
      svgEl("rect", {
        x: "33",
        y: String(y),
        width: "130",
        height: String(h),
        rx: "1",
        fill: CAD_FILL,
        stroke: CAD_WHITE,
        "stroke-width": "1.35",
      })
    );
    for (const hx of [36.5, 156.5]) {
      parentGroup.appendChild(
        svgEl("rect", {
          x: String(hx),
          y: String(y + 4),
          width: "3",
          height: String(h - 8),
          rx: "0.6",
          fill: "none",
          stroke: CAD_SUB,
          "stroke-width": "0.9",
        })
      );
    }
  }

  // Unit 1 (1U Network Switch / Patch Panel)
  appendChassisFrame(21, 26);
  for (let i = 0; i < 8; i += 1) {
    const bankGap = i >= 4 ? 5 : 0;
    const px = 44 + i * 9 + bankGap;
    parentGroup.appendChild(
      svgEl("rect", {
        x: String(px),
        y: "27",
        width: "6.4",
        height: "6.5",
        fill: "none",
        stroke: CAD_SUB,
        "stroke-width": "0.95",
      })
    );
    parentGroup.appendChild(
      svgEl("line", {
        x1: String(px + 1.4),
        y1: "36.5",
        x2: String(px + 5.0),
        y2: "36.5",
        stroke: CAD_FINE,
        "stroke-width": "0.9",
      })
    );
  }
  for (const sx of [126, 138]) {
    parentGroup.appendChild(
      svgEl("rect", {
        x: String(sx),
        y: "26.5",
        width: "8.5",
        height: "14.5",
        fill: "none",
        stroke: CAD_WHITE,
        "stroke-width": "1.05",
      })
    );
    parentGroup.appendChild(
      svgEl("line", {
        x1: String(sx + 2),
        y1: "33.75",
        x2: String(sx + 6.5),
        y2: "33.75",
        stroke: CAD_FINE,
        "stroke-width": "0.85",
      })
    );
  }
  const rackStatusColor = isActive ? ACCENT_TEAL : isProvisioning ? ACCENT_AMBER : "none";
  const rackStatusStroke = isActive ? ACCENT_TEAL : isProvisioning ? ACCENT_AMBER : CAD_SUB;
  parentGroup.appendChild(
    svgEl("circle", {
      cx: "151.5",
      cy: "30",
      r: "1.6",
      fill: rackStatusColor,
      stroke: rackStatusStroke,
      "stroke-width": "0.9",
    })
  );
  parentGroup.appendChild(
    svgEl("circle", {
      cx: "151.5",
      cy: "37.5",
      r: "1.4",
      fill: "none",
      stroke: CAD_FINE,
      "stroke-width": "0.9",
    })
  );

  // Units 2, 3, 4 (Three 2U Compute Blades)
  for (const [idx, by] of [52, 95, 138].entries()) {
    appendChassisFrame(by, 38);
    parentGroup.appendChild(
      svgEl("rect", {
        x: "43.5",
        y: String(by + 5.5),
        width: "34",
        height: "27",
        fill: "none",
        stroke: CAD_FINE,
        "stroke-width": "0.9",
      })
    );
    for (let ly = by + 9.5; ly <= by + 29; ly += 4.6) {
      parentGroup.appendChild(
        svgEl("line", {
          x1: "46.5",
          y1: ly.toFixed(1),
          x2: "74.5",
          y2: ly.toFixed(1),
          stroke: CAD_SUB,
          "stroke-width": "1",
        })
      );
    }
    for (let bay = 0; bay < 4; bay += 1) {
      const bx = 82.5 + bay * 15.8;
      parentGroup.appendChild(
        svgEl("rect", {
          x: bx.toFixed(1),
          y: String(by + 5.5),
          width: "13.2",
          height: "27",
          fill: "none",
          stroke: CAD_SUB,
          "stroke-width": "1",
        })
      );
      parentGroup.appendChild(
        svgEl("line", {
          x1: (bx + 2.4).toFixed(1),
          y1: String(by + 10.2),
          x2: (bx + 10.8).toFixed(1),
          y2: String(by + 10.2),
          stroke: CAD_WHITE,
          "stroke-width": "1",
        })
      );
      parentGroup.appendChild(
        svgEl("line", {
          x1: (bx + 3.6).toFixed(1),
          y1: String(by + 27.5),
          x2: (bx + 9.6).toFixed(1),
          y2: String(by + 27.5),
          stroke: CAD_FINE,
          "stroke-width": "0.9",
        })
      );
    }
    const bladeActive = isActive && idx === 1;
    const bladeProv = !isActive && isProvisioning && idx === 1;
    parentGroup.appendChild(
      svgEl("circle", {
        cx: "151.5",
        cy: String(by + 12),
        r: "1.6",
        fill: bladeActive
          ? ACCENT_TEAL
          : bladeProv
            ? ACCENT_AMBER
            : isActive
              ? CAD_WHITE
              : "none",
        stroke: bladeActive ? ACCENT_TEAL : bladeProv ? ACCENT_AMBER : CAD_SUB,
        "stroke-width": "0.9",
      })
    );
    parentGroup.appendChild(
      svgEl("rect", {
        x: "150",
        y: String(by + 19),
        width: "3",
        height: "10",
        fill: "none",
        stroke: CAD_FINE,
        "stroke-width": "0.85",
      })
    );
  }

  // Unit 5 (1U Redundant PDU & Telemetry Bus)
  appendChassisFrame(181, 26);
  for (const gx of [44, 68]) {
    parentGroup.appendChild(
      svgEl("rect", {
        x: String(gx),
        y: "186",
        width: "19",
        height: "16",
        fill: "none",
        stroke: CAD_SUB,
        "stroke-width": "0.95",
      })
    );
    for (let lx = gx + 4; lx <= gx + 15; lx += 3.6) {
      parentGroup.appendChild(
        svgEl("line", {
          x1: lx.toFixed(1),
          y1: "188.5",
          x2: lx.toFixed(1),
          y2: "199.5",
          stroke: CAD_FINE,
          "stroke-width": "0.85",
        })
      );
    }
  }
  parentGroup.appendChild(
    svgEl("line", {
      x1: "93",
      y1: "194",
      x2: "110",
      y2: "194",
      stroke: CAD_FINE,
      "stroke-width": "1",
    })
  );
  for (let b = 0; b < 4; b += 1) {
    const bx = 113 + b * 9.5;
    parentGroup.appendChild(
      svgEl("rect", {
        x: bx.toFixed(1),
        y: "188",
        width: "6.5",
        height: "12",
        fill: "none",
        stroke: CAD_SUB,
        "stroke-width": "0.95",
      })
    );
  }
}

/**
 * Append precision CAD-white (#E0E6ED) linework for a PCIe GPU accelerator card
 * inside logical coordinates [0..248] x [0..148], with left input bus port at (0, 72).
 */
function appendCadGpuCard(parentGroup, { isActive, isProvisioning = false }) {
  appendCornerRegistrationTicks(parentGroup, GPU_W, GPU_H);

  // Left PCIe I/O mounting bracket with angled top flange tab
  parentGroup.appendChild(
    svgEl("path", {
      d: "M 14,12 L 26,12 L 26,18 L 22,18 L 22,138 L 16,138 L 16,18 L 14,18 Z",
      fill: CAD_FILL,
      stroke: CAD_WHITE,
      "stroke-width": "1.6",
      "stroke-linejoin": "miter",
    })
  );
  // I/O bracket exhaust slots
  for (let sy = 30; sy <= 102; sy += 12) {
    parentGroup.appendChild(
      svgEl("line", {
        x1: "19",
        y1: String(sy),
        x2: "19",
        y2: String(sy + 6),
        stroke: CAD_FINE,
        "stroke-width": "1.1",
      })
    );
  }

  // Left-side input connector port on the I/O bracket spine
  appendLeftInputPort(parentGroup, GPU_PORT_Y, 16, { isActive, isProvisioning });

  // Top-right 12VHPWR / auxiliary power connector header
  parentGroup.appendChild(
    svgEl("rect", {
      x: "190",
      y: "14",
      width: "28",
      height: "8",
      fill: CAD_FILL,
      stroke: CAD_SUB,
      "stroke-width": "1.2",
    })
  );
  for (let px = 195; px <= 213; px += 4.5) {
    parentGroup.appendChild(
      svgEl("line", {
        x1: px.toFixed(1),
        y1: "16.5",
        x2: px.toFixed(1),
        y2: "19.5",
        stroke: CAD_FINE,
        "stroke-width": "1",
      })
    );
  }

  // Main chamfered dual-slot GPU shroud body (x=22..238, y=22..120)
  parentGroup.appendChild(
    svgEl("path", {
      d: "M 22,22 L 231,22 L 238,29 L 238,113 L 231,120 L 22,120 Z",
      fill: CAD_FILL,
      stroke: CAD_WHITE,
      "stroke-width": "1.85",
      "stroke-linejoin": "miter",
    })
  );
  // Inner recessed CAD shroud bezel
  parentGroup.appendChild(
    svgEl("path", {
      d: "M 28,28 L 228,28 L 232,32 L 232,110 L 228,114 L 28,114 Z",
      fill: "none",
      stroke: CAD_FINE,
      "stroke-width": "0.95",
    })
  );

  // Subtle horizontal shroud accent ribs across top/bottom edges
  parentGroup.appendChild(
    svgEl("line", {
      x1: "36",
      y1: "25",
      x2: "184",
      y2: "25",
      stroke: CAD_FAINT,
      "stroke-width": "0.9",
    })
  );
  parentGroup.appendChild(
    svgEl("line", {
      x1: "160",
      y1: "117",
      x2: "224",
      y2: "117",
      stroke: CAD_FAINT,
      "stroke-width": "0.9",
    })
  );

  // Left Zone: GPU Silicon Die Package + Retention X-Bracket Window (x=36..106, y=36..106)
  parentGroup.appendChild(
    svgEl("rect", {
      x: "36",
      y: "36",
      width: "70",
      height: "70",
      rx: "1.5",
      fill: CAD_FILL,
      stroke: CAD_SUB,
      "stroke-width": "1.2",
    })
  );
  // 4 corner spring-mount retention screws with cross-slots
  for (const [sx, sy] of [
    [44, 44],
    [98, 44],
    [44, 98],
    [98, 98],
  ]) {
    parentGroup.appendChild(
      svgEl("circle", {
        cx: String(sx),
        cy: String(sy),
        r: "3.1",
        fill: "none",
        stroke: CAD_SUB,
        "stroke-width": "0.95",
      })
    );
    parentGroup.appendChild(
      svgEl("line", {
        x1: String(sx - 1.7),
        y1: String(sy),
        x2: String(sx + 1.7),
        y2: String(sy),
        stroke: CAD_FINE,
        "stroke-width": "0.8",
      })
    );
    parentGroup.appendChild(
      svgEl("line", {
        x1: String(sx),
        y1: String(sy - 1.7),
        x2: String(sx),
        y2: String(sy + 1.7),
        stroke: CAD_FINE,
        "stroke-width": "0.8",
      })
    );
  }

  // Central GPU Substrate + Silicon Die + HBM Stacks
  parentGroup.appendChild(
    svgEl("rect", {
      x: "52",
      y: "52",
      width: "38",
      height: "38",
      rx: "1",
      fill: "none",
      stroke: CAD_WHITE,
      "stroke-width": "1.3",
    })
  );
  // Inner silicon compute die
  parentGroup.appendChild(
    svgEl("rect", {
      x: "61",
      y: "60",
      width: "20",
      height: "22",
      fill: CAD_FILL,
      stroke: CAD_WHITE,
      "stroke-width": "1.1",
    })
  );
  // Flanking HBM memory stacks inside package
  for (const hx of [55, 83.5]) {
    for (const hy of [57, 68, 79]) {
      parentGroup.appendChild(
        svgEl("rect", {
          x: String(hx),
          y: String(hy),
          width: "3.5",
          height: "6.5",
          fill: "none",
          stroke: CAD_FINE,
          "stroke-width": "0.85",
        })
      );
    }
  }
  // Micro-traces radiating from package to bracket perimeter
  for (let i = 0; i < 5; i += 1) {
    const offset = 57 + i * 7;
    parentGroup.appendChild(
      svgEl("line", {
        x1: String(offset),
        y1: "45",
        x2: String(offset),
        y2: "52",
        stroke: CAD_FAINT,
        "stroke-width": "0.85",
      })
    );
    parentGroup.appendChild(
      svgEl("line", {
        x1: String(offset),
        y1: "90",
        x2: String(offset),
        y2: "97",
        stroke: CAD_FAINT,
        "stroke-width": "0.85",
      })
    );
    parentGroup.appendChild(
      svgEl("line", {
        x1: "45",
        y1: String(offset),
        x2: "52",
        y2: String(offset),
        stroke: CAD_FAINT,
        "stroke-width": "0.85",
      })
    );
    parentGroup.appendChild(
      svgEl("line", {
        x1: "90",
        y1: String(offset),
        x2: "97",
        y2: String(offset),
        stroke: CAD_FAINT,
        "stroke-width": "0.85",
      })
    );
  }
  // Pin-1 orientation marker + active compute core indicator dot
  parentGroup.appendChild(
    svgEl("path", {
      d: "M 54,54 L 58,54 L 54,58 Z",
      fill: CAD_SUB,
    })
  );
  const gpuStatusColor = isActive ? ACCENT_TEAL : isProvisioning ? ACCENT_AMBER : "none";
  const gpuStatusStroke = isActive ? ACCENT_TEAL : isProvisioning ? ACCENT_AMBER : CAD_SUB;
  parentGroup.appendChild(
    svgEl("circle", {
      cx: "71",
      cy: "71",
      r: "2.1",
      fill: gpuStatusColor,
      stroke: gpuStatusStroke,
      "stroke-width": "0.95",
    })
  );

  // Mid-Card Cooling Fin Array Bridge (x=112..126, y=36..106)
  for (let fy = 38; fy <= 104; fy += 5.5) {
    parentGroup.appendChild(
      svgEl("line", {
        x1: "112",
        y1: fy.toFixed(1),
        x2: "125",
        y2: fy.toFixed(1),
        stroke: CAD_FINE,
        "stroke-width": "0.95",
      })
    );
  }

  // Right Zone: Precision 9-Blade Axial / Blower Fan Turbine (cx=170, cy=71, r=36)
  const fanCx = 170;
  const fanCy = 71;
  const fanR = 35;
  const hubR = 10.5;

  parentGroup.appendChild(
    svgEl("circle", {
      cx: String(fanCx),
      cy: String(fanCy),
      r: String(fanR),
      fill: CAD_FILL,
      stroke: CAD_WHITE,
      "stroke-width": "1.45",
    })
  );
  parentGroup.appendChild(
    svgEl("circle", {
      cx: String(fanCx),
      cy: String(fanCy),
      r: String(fanR - 3.5),
      fill: "none",
      stroke: CAD_FAINT,
      "stroke-width": "0.8",
      "stroke-dasharray": "3 3",
    })
  );

  // 9 curved CAD turbine blades
  const bladeCount = 9;
  for (let i = 0; i < bladeCount; i += 1) {
    const a0 = (i * 2 * Math.PI) / bladeCount;
    const aMid = a0 + 0.36;
    const aTip = a0 + 0.52;
    const x0 = fanCx + Math.cos(a0) * hubR;
    const y0 = fanCy + Math.sin(a0) * hubR;
    const xm = fanCx + Math.cos(aMid) * ((hubR + fanR) * 0.52);
    const ym = fanCy + Math.sin(aMid) * ((hubR + fanR) * 0.52);
    const x1 = fanCx + Math.cos(aTip) * (fanR - 1.5);
    const y1 = fanCy + Math.sin(aTip) * (fanR - 1.5);
    parentGroup.appendChild(
      svgEl("path", {
        d: `M ${x0.toFixed(1)},${y0.toFixed(1)} Q ${xm.toFixed(1)},${ym.toFixed(1)} ${x1.toFixed(1)},${y1.toFixed(1)}`,
        fill: "none",
        stroke: CAD_SUB,
        "stroke-width": "1.1",
        "stroke-linecap": "round",
      })
    );
  }

  // Turbine center hub rings
  parentGroup.appendChild(
    svgEl("circle", {
      cx: String(fanCx),
      cy: String(fanCy),
      r: String(hubR),
      fill: "#070D16",
      stroke: CAD_WHITE,
      "stroke-width": "1.25",
    })
  );
  parentGroup.appendChild(
    svgEl("circle", {
      cx: String(fanCx),
      cy: String(fanCy),
      r: "3.8",
      fill: "none",
      stroke: CAD_FINE,
      "stroke-width": "0.9",
    })
  );

  // Right exhaust heatsink fins (x=211..226, y=38..104)
  for (let fy = 38; fy <= 104; fy += 5.5) {
    parentGroup.appendChild(
      svgEl("line", {
        x1: "212",
        y1: fy.toFixed(1),
        x2: "225",
        y2: fy.toFixed(1),
        stroke: CAD_FINE,
        "stroke-width": "0.95",
      })
    );
  }

  // Bottom PCIe x16 Gold-Finger Edge Connector with key notch & retention hook
  parentGroup.appendChild(
    svgEl("path", {
      d: "M 42,120 L 42,135 L 55,135 L 55,127 L 61,127 L 61,135 L 146,135 L 146,120",
      fill: CAD_FILL,
      stroke: CAD_WHITE,
      "stroke-width": "1.45",
      "stroke-linejoin": "miter",
    })
  );
  // Retention latch hook tab to the right of PCIe x16 fingers
  parentGroup.appendChild(
    svgEl("path", {
      d: "M 149,120 L 149,131 L 159,131 L 159,125 L 155,125 L 155,120",
      fill: "none",
      stroke: CAD_SUB,
      "stroke-width": "1.1",
      "stroke-linejoin": "miter",
    })
  );
  // PCIe contact pins
  for (let px = 45.5; px <= 52.5; px += 3.2) {
    parentGroup.appendChild(
      svgEl("line", {
        x1: px.toFixed(1),
        y1: "126",
        x2: px.toFixed(1),
        y2: "134",
        stroke: CAD_FINE,
        "stroke-width": "1",
      })
    );
  }
  for (let px = 64.5; px <= 142.5; px += 3.4) {
    parentGroup.appendChild(
      svgEl("line", {
        x1: px.toFixed(1),
        y1: "126",
        x2: px.toFixed(1),
        y2: "134",
        stroke: CAD_FINE,
        "stroke-width": "1",
      })
    );
  }

  // Subtle datum baseline below PCIe edge
  parentGroup.appendChild(
    svgEl("line", {
      x1: "14",
      y1: "144",
      x2: String(GPU_W - 10),
      y2: "144",
      stroke: CAD_FAINT,
      "stroke-width": "0.9",
      "stroke-dasharray": "4 4",
    })
  );
}

export function createEnvironmentView(hostEl) {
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
    "aria-label": "Compute cluster and accelerator environment schematic",
  });

  const tooltip = document.createElement("div");
  tooltip.className = "plot-tooltip";
  tooltip.setAttribute("role", "tooltip");
  tooltip.hidden = true;

  stage.append(canvas, svg, tooltip);
  hostEl.replaceChildren(stage);

  const ctx = canvas.getContext("2d");
  let latestPayload = null;
  let resizeObserver = null;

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
    const tipW = tooltip.offsetWidth || 176;
    const tipH = tooltip.offsetHeight || 74;
    const left = px + 16 + tipW > stageW - 12 ? Math.max(12, px - tipW - 16) : px + 16;
    const top = Math.max(12, Math.min(stageH - tipH - 12, py - tipH * 0.5));
    tooltip.style.left = `${Math.round(left)}px`;
    tooltip.style.top = `${Math.round(top)}px`;
  }

  function hideTooltip() {
    tooltip.hidden = true;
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

    const live = latestPayload && latestPayload.live ? latestPayload.live : null;
    const summary = latestPayload && latestPayload.summary ? latestPayload.summary : null;
    const leases = latestPayload && latestPayload.leases ? latestPayload.leases : null;
    const taskInfo = computeTaskInfo(live, summary);
    const cluster = computeClusterInfo(live, summary, leases);
    const accel = computeAcceleratorInfo(live, summary, leases);
    const portfolioEnv = computePortfolioEnvironmentInfo(live, leases);
    const hasPortfolioActive = portfolioEnv.enabled && portfolioEnv.totalActiveCount > 0;
    const hasPortfolioProvisioning =
      portfolioEnv.enabled && !hasPortfolioActive && portfolioEnv.totalProvisioningCount > 0;
    const showPortfolioEnv = hasPortfolioActive || hasPortfolioProvisioning;
    const rackIsActive = cluster.isActive || hasPortfolioActive;
    const rackIsWaiting = !rackIsActive && Boolean(cluster.isWaitingForCapacity);
    const rackIsProvisioning =
      !rackIsActive && !rackIsWaiting && (cluster.isProvisioning || hasPortfolioProvisioning);
    const rackHasWarmLease = cluster.hasWarmLease || portfolioEnv.hasWarmLease;
    const gpuIsActive = accel.isActive || hasPortfolioActive;
    const gpuIsWaiting = !gpuIsActive && Boolean(accel.isWaitingForCapacity);
    const gpuIsProvisioning =
      !gpuIsActive && !gpuIsWaiting && (accel.isProvisioning || hasPortfolioProvisioning);
    const gpuHasWarmLease = accel.hasWarmLease || portfolioEnv.hasWarmLease;
    const showGpuSub = gpuIsWaiting || gpuIsProvisioning || (gpuHasWarmLease && !gpuIsActive);
    const portfolioBadges = showPortfolioEnv ? portfolioEnv.displayBranchLeases.slice(0, 6) : [];
    const portfolioBadgeRows = portfolioBadges.length > 0 ? Math.ceil(portfolioBadges.length / 2) : 0;
    const portfolioBadgeSpace =
      portfolioBadgeRows > 0 ? portfolioBadgeRows * 26 + (showGpuSub ? 22 : 10) : 0;

    // Exact same centered emblem size and position as Training
    const emblemHeight = compact
      ? Math.round(Math.min(209, width * 0.468, height * 0.243))
      : Math.round(Math.min(275, width * 0.198, height * 0.369));
    const iconScale = emblemHeight / 149.42;
    const emblemHalfW = 62.3 * iconScale;
    const emblemCx = width * 0.5;
    const emblemCy = height * 0.5;

    // Layout: Top-Left CAD Anvil + Top-Right CAD Server Rack + Bottom-Right CAD GPU Card
    let anvilScale;
    let anvilCx;
    let anvilTop;
    let rackScale;
    let rackCx;
    let rackTop;
    let gpuScale;
    let gpuCx;
    let gpuTop;

    if (compact) {
      const topAvailH = Math.max(145, emblemCy - emblemHeight * 0.54 - 46);
      const halfW = Math.max(130, width * 0.5 - 24);
      anvilScale = Math.min(0.84, topAvailH / ANVIL_H, halfW / ANVIL_W);
      rackScale = Math.min(0.84, topAvailH / RACK_H, halfW / RACK_W);
      anvilCx = width * 0.27;
      rackCx = width * 0.73;
      rackTop = Math.max(18, (emblemCy - emblemHeight * 0.54 - 34 - RACK_H * rackScale) * 0.55);
      anvilTop = Math.max(
        18,
        Math.round(rackTop + (RACK_H * rackScale - ANVIL_H * anvilScale) * 0.55)
      );

      const botStartY = Math.round(emblemCy + emblemHeight * 0.54 + 22);
      const botAvailH = Math.max(130, height - botStartY - 40 - portfolioBadgeSpace);
      gpuScale = Math.min(1.06, botAvailH / GPU_H, (width - 48) / GPU_W);
      gpuCx = width * 0.5;
      gpuTop = botStartY + Math.max(6, (botAvailH - GPU_H * gpuScale) * 0.35);
    } else {
      const sideMargin = Math.max(24, Math.round(width * 0.03));
      const areaLeft = Math.max(emblemCx + emblemHalfW + 52, width * 0.59);
      const areaRight = width - sideMargin;
      const areaW = Math.max(200, areaRight - areaLeft);
      const colCx = areaLeft + areaW * 0.5;

      const leftAreaLeft = sideMargin;
      const leftAreaRight = Math.min(emblemCx - emblemHalfW - 52, width * 0.41);
      const leftAreaW = Math.max(200, leftAreaRight - leftAreaLeft);
      const leftColCx = leftAreaLeft + leftAreaW * 0.5;

      const labelSpace = 34;
      const gapBetween = Math.round(Math.max(28, Math.min(48, height * 0.048)));
      const colAvailH = Math.max(460, height - 44);
      const maxFigH = Math.max(280, colAvailH - labelSpace * 2 - gapBetween - portfolioBadgeSpace);

      rackScale = Math.min(1.24, (maxFigH * 0.58) / RACK_H, (areaW - 24) / RACK_W);
      gpuScale = Math.min(1.3, (maxFigH * 0.42) / GPU_H, (areaW - 16) / GPU_W);
      anvilScale = Math.min(1.26, (maxFigH * 0.46) / ANVIL_H, (leftAreaW - 16) / ANVIL_W);

      const totalColH =
        RACK_H * rackScale + labelSpace + gapBetween + GPU_H * gpuScale + labelSpace + portfolioBadgeSpace;
      rackCx = colCx;
      rackTop = Math.max(22, Math.round((height - totalColH) * 0.5));
      gpuCx = colCx;
      gpuTop = Math.round(rackTop + RACK_H * rackScale + labelSpace + gapBetween);

      anvilCx = leftColCx;
      anvilTop = Math.max(
        22,
        Math.round(rackTop + (RACK_H * rackScale - ANVIL_H * anvilScale) * 0.55)
      );
    }

    const anvilDrawW = ANVIL_W * anvilScale;
    const anvilDrawH = ANVIL_H * anvilScale;
    const anvilLeft = anvilCx - anvilDrawW * 0.5;
    const anvilBottom = anvilTop + anvilDrawH;
    const anvilPortX = anvilLeft + anvilDrawW;
    const anvilPortY = anvilTop + ANVIL_PORT_Y * anvilScale;

    const rackDrawW = RACK_W * rackScale;
    const rackDrawH = RACK_H * rackScale;
    const rackLeft = rackCx - rackDrawW * 0.5;
    const rackBottom = rackTop + rackDrawH;
    const rackPortX = rackLeft;
    const rackPortY = rackTop + RACK_PORT_Y * rackScale;

    const gpuDrawW = GPU_W * gpuScale;
    const gpuDrawH = GPU_H * gpuScale;
    const gpuLeft = gpuCx - gpuDrawW * 0.5;
    const gpuBottom = gpuTop + gpuDrawH;
    const gpuPortX = gpuLeft;
    const gpuPortY = gpuTop + GPU_PORT_Y * gpuScale;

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

    // Draw centered static Weave emblem with upper-left, upper-right, and lower-right strands unwound
    const exits = drawUnwindingWeaveEmblem(ctx, icon, {
      cx: emblemCx,
      cy: emblemCy,
      iconScale,
      unwindTop: true,
      unwindBottom: true,
      unwindTopLeft: true,
    });

    // Upper-left unwinding strand -> Top-Left CAD Anvil
    const topLeftCtrl = buildLeftNodeRibbonControlPoints(exits.topLeft, anvilPortX, anvilPortY, {
      compact,
    });
    drawTaperedRibbon(ctx, topLeftCtrl.p0, topLeftCtrl.p1, topLeftCtrl.p2, topLeftCtrl.p3, {
      startWidth: exits.topLeft.ribbonWidthPx,
      endWidth: 2.3,
      borderPad: exits.topLeft.borderPadPx,
      startColor: exits.topLeft.startColor,
      midColor: exits.topLeft.color,
      endColor: CAD_WHITE,
      color: exits.topLeft.color,
      glowColor: "rgba(42, 210, 203, 0.11)",
      borderColor: exits.topLeft.borderColor,
    });

    // Upper-right unwinding strand -> Top-Right CAD Server Rack
    const topCtrl = buildNodeRibbonControlPoints(exits.top, rackPortX, rackPortY, {
      compact,
      position: "top",
      emblemRightX: emblemCx + emblemHalfW,
    });
    drawTaperedRibbon(ctx, topCtrl.p0, topCtrl.p1, topCtrl.p2, topCtrl.p3, {
      startWidth: exits.top.ribbonWidthPx,
      endWidth: 2.3,
      borderPad: exits.top.borderPadPx,
      startColor: exits.top.startColor,
      midColor: exits.top.color,
      endColor: CAD_WHITE,
      color: exits.top.color,
      glowColor: "rgba(42, 210, 203, 0.11)",
      borderColor: exits.top.borderColor,
    });

    // Lower-right unwinding strand -> Bottom-Right CAD GPU Card
    const botCtrl = buildNodeRibbonControlPoints(exits.bottom, gpuPortX, gpuPortY, {
      compact,
      position: "bottom",
      emblemRightX: emblemCx + emblemHalfW,
    });
    drawTaperedRibbon(ctx, botCtrl.p0, botCtrl.p1, botCtrl.p2, botCtrl.p3, {
      startWidth: exits.bottom.ribbonWidthPx,
      endWidth: 2.3,
      borderPad: exits.bottom.borderPadPx,
      startColor: exits.bottom.startColor,
      midColor: exits.bottom.color,
      endColor: CAD_WHITE,
      color: exits.bottom.color,
      glowColor: "rgba(42, 210, 203, 0.11)",
      borderColor: exits.bottom.borderColor,
    });

    // Render CAD-white illustrations and white uppercase labels in SVG
    svg.setAttribute("viewBox", `0 0 ${width} ${height}`);
    svg.replaceChildren();

    const anvilGroup = svgEl("g", {
      transform: `translate(${anvilLeft.toFixed(1)} ${anvilTop.toFixed(1)}) scale(${anvilScale.toFixed(4)})`,
      class: "env-cad-anvil",
    });
    appendCadAnvil(anvilGroup, { isActive: taskInfo.isActive });
    svg.appendChild(anvilGroup);

    const taskLabel = svgEl("text", {
      x: anvilCx.toFixed(1),
      y: (anvilBottom + 24).toFixed(1),
      "text-anchor": "middle",
      class: "env-cluster-label",
    });
    taskLabel.textContent = taskInfo.label;
    svg.appendChild(taskLabel);

    const anvilHit = svgEl("rect", {
      x: (anvilLeft - 10).toFixed(1),
      y: (anvilTop - 10).toFixed(1),
      width: (anvilDrawW + 20).toFixed(1),
      height: (anvilDrawH + 42).toFixed(1),
      fill: "transparent",
      class: "plot-hit",
    });
    anvilHit.addEventListener("mouseenter", () => {
      const rows = [[taskInfo.label, "", "is-head"]];
      if (taskInfo.rawTask) rows.push(["TaskModule", taskInfo.rawTask, ""]);
      if (taskInfo.targetKind) rows.push(["TargetKind", taskInfo.targetKind.toUpperCase(), ""]);
      if (taskInfo.preset) rows.push(["Preset", taskInfo.preset, ""]);
      if (taskInfo.geometry) rows.push(["Geometry", taskInfo.geometry, ""]);
      if (taskInfo.species.length > 0) {
        rows.push(["Species", taskInfo.species.join(", "), ""]);
      }
      if (taskInfo.primaryMetric) rows.push(["Metric", taskInfo.primaryMetric, "is-metric"]);
      if (taskInfo.higherIsBetter !== null) {
        rows.push(["Objective", taskInfo.higherIsBetter ? "Maximize" : "Minimize", ""]);
      }
      if (taskInfo.targets.length > 0) {
        rows.push(["Target", taskInfo.targets.join(", "), ""]);
      }
      if (taskInfo.labId) rows.push(["Lab", taskInfo.labId, ""]);
      showTooltip(rows, anvilLeft + anvilDrawW * 0.5, anvilTop + anvilDrawH * 0.45, width, height);
    });
    anvilHit.addEventListener("mouseleave", hideTooltip);
    svg.appendChild(anvilHit);

    const rackGroup = svgEl("g", {
      transform: `translate(${rackLeft.toFixed(1)} ${rackTop.toFixed(1)}) scale(${rackScale.toFixed(4)})`,
      class: "env-cad-rack",
    });
    appendCadServerRack(rackGroup, {
      isActive: rackIsActive,
      isProvisioning: rackIsProvisioning || rackIsWaiting,
    });
    svg.appendChild(rackGroup);

    const clusterDisplayLabel =
      showPortfolioEnv && portfolioEnv.clusterBadgeText
        ? portfolioEnv.clusterBadgeText
        : cluster.label;

    const clusterLabel = svgEl("text", {
      x: rackCx.toFixed(1),
      y: (rackBottom + 24).toFixed(1),
      "text-anchor": "middle",
      class: "env-cluster-label",
    });
    clusterLabel.textContent = clusterDisplayLabel;
    svg.appendChild(clusterLabel);

    const clusterLabelHasProv =
      showPortfolioEnv &&
      typeof portfolioEnv.clusterBadgeText === "string" &&
      portfolioEnv.clusterBadgeText.includes("PROVISIONING");
    if (
      rackIsWaiting ||
      (rackIsProvisioning && !clusterLabelHasProv) ||
      (rackHasWarmLease && !rackIsActive && !rackIsProvisioning)
    ) {
      const clusterSub = svgEl("text", {
        x: rackCx.toFixed(1),
        y: (rackBottom + 38).toFixed(1),
        "text-anchor": "middle",
        fill: rackIsWaiting || rackIsProvisioning ? ACCENT_AMBER : CAD_FINE,
        "font-size": "9.5",
        "font-weight": "600",
        "letter-spacing": "0.14em",
      });
      clusterSub.textContent = rackIsWaiting
        ? "WAITING FOR CAPACITY"
        : rackIsProvisioning
          ? "PROVISIONING"
          : "WARM IDLE";
      svg.appendChild(clusterSub);
    }

    const rackHit = svgEl("rect", {
      x: (rackLeft - 10).toFixed(1),
      y: (rackTop - 10).toFixed(1),
      width: (rackDrawW + 20).toFixed(1),
      height: (rackDrawH + 46).toFixed(1),
      fill: "transparent",
      class: "plot-hit",
    });
    rackHit.addEventListener("mouseenter", () => {
      const statusText = rackIsActive
        ? "ACTIVE"
        : rackIsWaiting
          ? "WAITING FOR CAPACITY"
          : rackIsProvisioning
            ? "PROVISIONING"
            : rackHasWarmLease
              ? "IDLE (WARM)"
              : "IDLE";
      const statusTone = rackIsActive
        ? "is-metric"
        : rackIsWaiting || rackIsProvisioning
          ? "is-loss"
          : "";
      const rows = [
        [clusterDisplayLabel, "", "is-head"],
        ["Status", statusText, statusTone],
      ];
      if (cluster.isWaitingForCapacity) {
        if (cluster.waitPool && cluster.waitPool.length > 0) {
          rows.push(["Pool", cluster.waitPool.join(", "), ""]);
        }
        rows.push(["Elapsed wait", formatWaitDuration(cluster.elapsedWaitS ?? 0), ""]);
        const costVal = isFiniteNum(cluster.ccuCost) ? cluster.ccuCost : 0.0;
        rows.push(["Cost", `${costVal.toFixed(2)} CCU`, ""]);
      }
      if (hasPortfolioActive) {
        const allJobOnly = portfolioEnv.activeBranchLeases.every((bl) => Boolean(bl.isJobOnly));
        rows.push([
          allJobOnly ? "Active branch jobs" : "Active branch leases",
          String(portfolioEnv.totalActiveCount),
          "",
        ]);
        for (const bl of portfolioEnv.activeBranchLeases) {
          rows.push([bl.displayName, `${bl.backend} \u00b7 ${bl.gpuShape}`, "", bl.colorHex]);
        }
        if (portfolioEnv.totalProvisioningCount > 0) {
          rows.push(["Provisioning leases", String(portfolioEnv.totalProvisioningCount), ""]);
          for (const bl of portfolioEnv.provisioningBranchLeases) {
            rows.push([bl.displayName, `${bl.backend} \u00b7 ${bl.gpuShape} (PROVISIONING)`, "", bl.colorHex]);
          }
        }
      } else if (hasPortfolioProvisioning) {
        rows.push(["Provisioning leases", String(portfolioEnv.totalProvisioningCount), ""]);
        for (const bl of portfolioEnv.provisioningBranchLeases) {
          rows.push([bl.displayName, `${bl.backend} \u00b7 ${bl.gpuShape}`, "", bl.colorHex]);
        }
      } else if (portfolioEnv.enabled && portfolioEnv.totalIdleCount > 0) {
        rows.push(["Warm idle leases", String(portfolioEnv.totalIdleCount), ""]);
        for (const bl of portfolioEnv.idleBranchLeases) {
          rows.push([bl.displayName, `${bl.backend} \u00b7 ${bl.gpuShape} (IDLE)`, "", bl.colorHex]);
        }
      } else if (cluster.activeLeaseCount > 0) {
        rows.push(["Active leases", String(cluster.activeLeaseCount), ""]);
      }
      if (isFiniteNum(cluster.burnRatePerHr) && cluster.burnRatePerHr > 0) {
        rows.push(["Burn rate", `${cluster.burnRatePerHr.toFixed(2)} CCU/hr`, ""]);
      }
      showTooltip(rows, rackLeft + rackDrawW * 0.5, rackTop + rackDrawH * 0.45, width, height);
    });
    rackHit.addEventListener("mouseleave", hideTooltip);
    svg.appendChild(rackHit);

    const gpuGroup = svgEl("g", {
      transform: `translate(${gpuLeft.toFixed(1)} ${gpuTop.toFixed(1)}) scale(${gpuScale.toFixed(4)})`,
      class: "env-cad-gpu",
    });
    appendCadGpuCard(gpuGroup, {
      isActive: gpuIsActive,
      isProvisioning: gpuIsProvisioning || gpuIsWaiting,
    });
    svg.appendChild(gpuGroup);

    const accelDisplayLabel =
      showPortfolioEnv && portfolioEnv.gpuBadgeText ? portfolioEnv.gpuBadgeText : accel.label;

    const accelLabel = svgEl("text", {
      x: gpuCx.toFixed(1),
      y: (gpuBottom + 24).toFixed(1),
      "text-anchor": "middle",
      class: "env-cluster-label",
    });
    accelLabel.textContent = accelDisplayLabel;
    svg.appendChild(accelLabel);

    if (showGpuSub) {
      const accelSub = svgEl("text", {
        x: gpuCx.toFixed(1),
        y: (gpuBottom + 38).toFixed(1),
        "text-anchor": "middle",
        fill: gpuIsWaiting || gpuIsProvisioning ? ACCENT_AMBER : CAD_FINE,
        "font-size": "9.5",
        "font-weight": "600",
        "letter-spacing": "0.14em",
      });
      accelSub.textContent = gpuIsWaiting
        ? "WAITING FOR CAPACITY"
        : gpuIsProvisioning
          ? "PROVISIONING"
          : "WARM IDLE";
      svg.appendChild(accelSub);
    }

    if (portfolioBadges.length > 0) {
      const badgesGroup = svgEl("g", { class: "env-branch-badges" });
      const badgeH = 20;
      const badgeGapX = 8;
      const badgeGapY = 6;
      const perRow = portfolioBadges.length === 1 ? 1 : 2;
      const baseTopY = gpuBottom + (showGpuSub ? 48 : 36);

      for (let r = 0; r < portfolioBadges.length; r += perRow) {
        const rowItems = portfolioBadges.slice(r, r + perRow).map((bl) => {
          const shortName =
            bl.displayName.length > 14 ? `${bl.displayName.slice(0, 13)}.` : bl.displayName;
          const text = `${shortName} \u00b7 ${bl.gpuShape}`;
          const badgeW = Math.max(88, Math.round(text.length * 6.5 + 26));
          return { bl, text, badgeW };
        });
        const totalRowW =
          rowItems.reduce((sum, it) => sum + it.badgeW, 0) +
          badgeGapX * Math.max(0, rowItems.length - 1);
        let curX = gpuCx - totalRowW * 0.5;
        const rowY = baseTopY + Math.floor(r / perRow) * (badgeH + badgeGapY);

        for (const item of rowItems) {
          badgesGroup.appendChild(
            svgEl("rect", {
              x: curX.toFixed(1),
              y: rowY.toFixed(1),
              width: item.badgeW.toFixed(1),
              height: String(badgeH),
              rx: "4",
              fill: "rgba(11, 20, 33, 0.88)",
              stroke: item.bl.colorHex,
              "stroke-opacity": "0.52",
              "stroke-width": "1",
            })
          );
          badgesGroup.appendChild(
            svgEl("circle", {
              cx: (curX + 10).toFixed(1),
              cy: (rowY + badgeH * 0.5).toFixed(1),
              r: "3.2",
              fill: item.bl.colorHex,
            })
          );
          const lbl = svgEl("text", {
            x: (curX + 18).toFixed(1),
            y: (rowY + badgeH * 0.5 + 3.5).toFixed(1),
            "text-anchor": "start",
            class: "env-branch-badge-text",
          });
          lbl.textContent = item.text;
          badgesGroup.appendChild(lbl);
          curX += item.badgeW + badgeGapX;
        }
      }
      svg.appendChild(badgesGroup);
    }

    const gpuHit = svgEl("rect", {
      x: (gpuLeft - 10).toFixed(1),
      y: (gpuTop - 10).toFixed(1),
      width: (gpuDrawW + 20).toFixed(1),
      height: (gpuDrawH + 46 + portfolioBadgeSpace).toFixed(1),
      fill: "transparent",
      class: "plot-hit",
    });
    gpuHit.addEventListener("mouseenter", () => {
      const statusText = gpuIsActive
        ? "ACTIVE"
        : gpuIsWaiting
          ? "WAITING FOR CAPACITY"
          : gpuIsProvisioning
            ? "PROVISIONING"
            : gpuHasWarmLease
              ? "IDLE (WARM)"
              : "IDLE";
      const statusTone = gpuIsActive
        ? "is-metric"
        : gpuIsWaiting || gpuIsProvisioning
          ? "is-loss"
          : "";
      const rows = [
        [accelDisplayLabel, "", "is-head"],
        ["Status", statusText, statusTone],
      ];
      if (accel.isWaitingForCapacity) {
        if (accel.waitPool && accel.waitPool.length > 0) {
          rows.push(["Pool", accel.waitPool.join(", "), ""]);
        }
        rows.push(["Elapsed wait", formatWaitDuration(accel.elapsedWaitS ?? 0), ""]);
        const costVal = isFiniteNum(accel.ccuCost) ? accel.ccuCost : 0.0;
        rows.push(["Cost", `${costVal.toFixed(2)} CCU`, ""]);
      }
      if (hasPortfolioActive) {
        for (const bl of portfolioEnv.activeBranchLeases) {
          rows.push([bl.displayName, `${bl.gpuShape} (${bl.state})`, "", bl.colorHex]);
        }
        for (const bl of portfolioEnv.provisioningBranchLeases) {
          rows.push([bl.displayName, `${bl.gpuShape} (${bl.state})`, "", bl.colorHex]);
        }
      } else if (hasPortfolioProvisioning) {
        for (const bl of portfolioEnv.provisioningBranchLeases) {
          rows.push([bl.displayName, `${bl.gpuShape} (${bl.state})`, "", bl.colorHex]);
        }
      } else if (portfolioEnv.enabled && portfolioEnv.totalIdleCount > 0) {
        for (const bl of portfolioEnv.idleBranchLeases) {
          rows.push([bl.displayName, `${bl.gpuShape} (${bl.state})`, "", bl.colorHex]);
        }
      } else if (!accel.isWaitingForCapacity) {
        if (accel.rawName && accel.rawName.toUpperCase() !== accel.label) {
          rows.push(["Hardware", accel.rawName, ""]);
        }
        if (isFiniteNum(accel.gpuUtilPct)) {
          rows.push(["Utilization", `${Math.round(accel.gpuUtilPct)}%`, ""]);
        }
        if (isFiniteNum(accel.vramUsedMb) && isFiniteNum(accel.vramTotalMb) && accel.vramTotalMb > 0) {
          rows.push([
            "VRAM",
            `${(accel.vramUsedMb / 1024).toFixed(1)} / ${(accel.vramTotalMb / 1024).toFixed(1)} GB`,
            "",
          ]);
        }
      }
      if (isFiniteNum(accel.burnRatePerHr) && accel.burnRatePerHr > 0) {
        rows.push(["Burn rate", `${accel.burnRatePerHr.toFixed(2)} CCU/hr`, ""]);
      }
      showTooltip(rows, gpuLeft + gpuDrawW * 0.5, gpuTop + gpuDrawH * 0.45, width, height);
    });
    gpuHit.addEventListener("mouseleave", hideTooltip);
    svg.appendChild(gpuHit);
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
