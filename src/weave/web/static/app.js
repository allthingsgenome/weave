/**
 * Weave Web bootstrap (dark mode only, rebuilt incrementally from the ground up).
 */

import { createWeaveEmblem } from "./core_visual.js?v=rebuild37";
import { createTrainingView } from "./training_view.js?v=rebuild37";
import { createLedgerView } from "./ledger_view.js?v=rebuild37";
import { createEnvironmentView } from "./environment_view.js?v=rebuild37";

const VALID_SECTIONS = new Set(["home", "training", "ledger", "environment"]);
const SSE_REFRESH_EVENTS = [
  "job_telemetry",
  "capacity_wait",
  "step_update",
  "checkpoint_mirror",
  "eval",
  "decision",
  "status",
  "lease",
  "user",
  "assistant",
  "result",
  "item.completed",
  "turn.completed",
  "tool_result",
  "cli_output",
  "turn_update",
  "session_started",
  "session_completed",
  "session_interrupted",
  "session_error",
  "session_max_turns",
  "portfolio_branch_created",
  "portfolio_branch_pruned",
  "portfolio_round_started",
  "portfolio_round_completed",
  "portfolio_shared_findings_updated",
  "steering_note",
  "budget_amended",
];

const state = {
  activeLabId: null,
  csrfToken: null,
  sessionExpired: false,
  status: "loading",
  live: null,
  summary: null,
  ledger: null,
  leases: null,
  steering: null,
};

let eventSource = null;
let pollTimer = null;
let refreshDebounce = null;
let fetchSeq = 0;

function stripTokenFromUrl() {
  try {
    const url = new URL(window.location.href);
    if (url.searchParams.has("token")) {
      url.searchParams.delete("token");
      window.history.replaceState({}, "", `${url.pathname}${url.search}${url.hash}`);
    }
  } catch {
    // Ignore history API restrictions.
  }
}

function labParamFromUrl() {
  try {
    return new URL(window.location.href).searchParams.get("lab") || null;
  } catch {
    return null;
  }
}

function sectionFromHash() {
  const raw = (window.location.hash || "").replace(/^#/, "").trim().toLowerCase();
  return VALID_SECTIONS.has(raw) ? raw : "home";
}

async function apiGet(url) {
  try {
    const res = await fetch(url, {
      method: "GET",
      credentials: "same-origin",
      headers: { Accept: "application/json" },
    });
    if (!res.ok) {
      return { ok: false, status: res.status, data: null };
    }
    const data = await res.json();
    return { ok: true, status: res.status, data };
  } catch {
    return { ok: false, status: 0, data: null };
  }
}

async function ensureCsrfToken(forceRefresh = false) {
  if (!forceRefresh && state.csrfToken) {
    return state.csrfToken;
  }
  const sessRes = await apiGet("/api/session");
  if (sessRes.ok && sessRes.data && typeof sessRes.data.csrf_token === "string") {
    state.csrfToken = sessRes.data.csrf_token;
    return state.csrfToken;
  }
  return "";
}

async function submitSteer(payload) {
  if (!state.activeLabId) {
    return { ok: false, error: "No active laboratory selected." };
  }
  const encoded = encodeURIComponent(state.activeLabId);
  let csrf = await ensureCsrfToken(false);
  const doPost = async (token) =>
    fetch(`/api/labs/${encoded}/steer`, {
      method: "POST",
      credentials: "same-origin",
      headers: {
        "Content-Type": "application/json",
        Accept: "application/json",
        "X-Weave-CSRF": token,
      },
      body: JSON.stringify(payload),
    });

  try {
    let res = await doPost(csrf);
    if (res.status === 403) {
      csrf = await ensureCsrfToken(true);
      res = await doPost(csrf);
    }
    let data = null;
    try {
      data = await res.json();
    } catch {
      data = null;
    }
    if (!res.ok) {
      if (res.status === 401) {
        markDaemonOfflineOnError(401);
        syncViews();
      }
      return {
        ok: false,
        status: res.status,
        error:
          (data && (data.detail || data.error)) ||
          `Request failed with status ${res.status}`,
      };
    }
    return { ok: true, data };
  } catch {
    return { ok: false, status: 0, error: "Network error reaching Weave server." };
  }
}

async function refreshSteering() {
  if (!state.activeLabId) return;
  const encoded = encodeURIComponent(state.activeLabId);
  const steerRes = await apiGet(`/api/labs/${encoded}/steering`);
  if (steerRes.ok && steerRes.data) {
    state.steering = steerRes.data;
    syncViews();
  }
  await refreshActiveLab();
}

stripTokenFromUrl();

const emblemHost = document.getElementById("weave-emblem-host");
const emblem = createWeaveEmblem(emblemHost);

const trainingHeroHost = document.getElementById("training-hero-host");
const trainingView = createTrainingView(trainingHeroHost);

const ledgerHost = document.getElementById("ledger-host") || document.getElementById("view-ledger");
const ledgerView = createLedgerView(ledgerHost, {
  onSteer: submitSteer,
  onRefreshSteering: refreshSteering,
});

const environmentHeroHost = document.getElementById("environment-hero-host");
const environmentView = createEnvironmentView(environmentHeroHost);

const sectionViews = {
  home: document.getElementById("view-home"),
  training: document.getElementById("view-training"),
  ledger: document.getElementById("view-ledger"),
  environment: document.getElementById("view-environment"),
};

const navLinks = Array.from(document.querySelectorAll(".nav-link[data-section]"));
const brandLink = document.querySelector(".brand-link[data-section]");

function activateSection(section) {
  const target = VALID_SECTIONS.has(section) ? section : "home";
  document.body.dataset.section = target;

  for (const [name, viewEl] of Object.entries(sectionViews)) {
    if (viewEl) {
      viewEl.hidden = name !== target;
    }
  }

  for (const link of navLinks) {
    if (link.dataset.section === target) {
      link.setAttribute("aria-current", "page");
    } else {
      link.removeAttribute("aria-current");
    }
  }

  if (brandLink) {
    if (target === "home") {
      brandLink.setAttribute("aria-current", "page");
    } else {
      brandLink.removeAttribute("aria-current");
    }
  }

  emblem.setVisible(target === "home");
  if (target === "training") {
    trainingView.render();
  } else if (target === "ledger") {
    ledgerView.render();
  } else if (target === "environment") {
    environmentView.render();
  }
}

for (const link of [...navLinks, ...(brandLink ? [brandLink] : [])]) {
  link.addEventListener("click", (ev) => {
    ev.preventDefault();
    const target = link.dataset.section || "home";
    const nextHash = target === "home" ? "#home" : `#${target}`;
    if (window.location.hash !== nextHash) {
      window.history.pushState({}, "", nextHash);
    }
    activateSection(target);
  });
}

function closeLiveStream() {
  if (eventSource) {
    eventSource.close();
    eventSource = null;
  }
}

function stopPolling() {
  if (pollTimer) {
    window.clearInterval(pollTimer);
    pollTimer = null;
  }
  if (refreshDebounce) {
    window.clearTimeout(refreshDebounce);
    refreshDebounce = null;
  }
}

function markDaemonOfflineOnError(httpStatus) {
  if (httpStatus === 401) {
    state.sessionExpired = true;
    state.csrfToken = null;
    closeLiveStream();
    stopPolling();
  }
  if (state.live && state.live.active) {
    state.live = { ...state.live, active: false };
  }
  if (state.summary && state.summary.active) {
    state.summary = { ...state.summary, active: false };
  }
  if (state.steering && state.steering.active) {
    state.steering = { ...state.steering, active: false };
  }
  if (httpStatus === 401 || !state.live) {
    state.status = httpStatus === 404 ? "empty" : "error";
  }
}

window.addEventListener("hashchange", () => activateSection(sectionFromHash()));
window.addEventListener("popstate", () => {
  activateSection(sectionFromHash());
  if (state.sessionExpired) return;
  const nextLab = labParamFromUrl();
  if (nextLab && nextLab !== state.activeLabId) {
    switchToLab(nextLab);
  } else if (!nextLab) {
    initTelemetry();
  }
});
window.addEventListener("pagehide", closeLiveStream);
window.addEventListener("pageshow", (ev) => {
  if (ev.persisted && state.activeLabId && !state.sessionExpired) {
    connectLiveStream(state.activeLabId);
    scheduleRefresh();
  }
});

activateSection(sectionFromHash());

function syncViews() {
  const payload = {
    status: state.status,
    live: state.live,
    summary: state.summary,
    ledger: state.ledger,
    leases: state.leases,
    steering: state.steering,
  };
  trainingView.update(payload);
  ledgerView.update(payload);
  environmentView.update(payload);
}

function switchToLab(labId) {
  state.activeLabId = labId;
  state.status = "loading";
  state.live = null;
  state.summary = null;
  state.ledger = null;
  state.leases = null;
  state.steering = null;
  syncViews();
  refreshActiveLab();
  connectLiveStream(labId);
}

async function refreshActiveLab() {
  if (!state.activeLabId || state.sessionExpired) return;
  const mySeq = ++fetchSeq;
  const encoded = encodeURIComponent(state.activeLabId);
  const [liveRes, summaryRes, ledgerRes, leasesRes, steeringRes] = await Promise.all([
    apiGet(`/api/labs/${encoded}/live`),
    apiGet(`/api/labs/${encoded}/summary`),
    apiGet(`/api/labs/${encoded}/ledger`),
    apiGet(`/api/labs/${encoded}/leases`),
    apiGet(`/api/labs/${encoded}/steering`),
  ]);
  if (mySeq !== fetchSeq) return;

  if (liveRes.ok && liveRes.data) {
    state.live = liveRes.data;
    state.status = "ready";
  } else {
    markDaemonOfflineOnError(liveRes.status);
  }

  if (summaryRes.ok && summaryRes.data) {
    state.summary = summaryRes.data;
  } else if (summaryRes.status === 401 || summaryRes.status === 0 || summaryRes.status >= 500) {
    markDaemonOfflineOnError(summaryRes.status);
  }

  if (ledgerRes.ok && ledgerRes.data) {
    state.ledger = ledgerRes.data;
  }
  if (leasesRes.ok && leasesRes.data) {
    state.leases = leasesRes.data;
  }

  if (steeringRes.ok && steeringRes.data) {
    state.steering = steeringRes.data;
  } else if (steeringRes.status === 401 || steeringRes.status === 0 || steeringRes.status >= 500) {
    markDaemonOfflineOnError(steeringRes.status);
  }

  syncViews();
}

function scheduleRefresh() {
  if (state.sessionExpired) return;
  if (refreshDebounce) window.clearTimeout(refreshDebounce);
  refreshDebounce = window.setTimeout(() => {
    refreshDebounce = null;
    refreshActiveLab();
  }, 500);
}

function connectLiveStream(labId) {
  closeLiveStream();
  if (!labId || state.sessionExpired || typeof EventSource !== "function") return;

  const encoded = encodeURIComponent(labId);
  const es = new EventSource(`/api/labs/${encoded}/events`);
  eventSource = es;

  let hadError = false;
  for (const evt of SSE_REFRESH_EVENTS) {
    es.addEventListener(evt, scheduleRefresh);
  }
  es.addEventListener("open", () => {
    if (hadError) {
      hadError = false;
      scheduleRefresh();
    }
  });
  es.addEventListener("error", () => {
    hadError = true;
    if (!state.live && state.status === "loading") {
      state.status = "error";
      syncViews();
    } else if (
      (state.live && state.live.active) ||
      (state.steering && state.steering.active)
    ) {
      scheduleRefresh();
    }
  });
}

async function initTelemetry() {
  if (state.sessionExpired) return;
  const requestedLab = labParamFromUrl();
  const [labsRes] = await Promise.all([apiGet("/api/labs"), ensureCsrfToken(false)]);
  if (!labsRes.ok) {
    if (labsRes.status === 401) {
      markDaemonOfflineOnError(401);
      syncViews();
      return;
    }
    if (requestedLab) {
      state.activeLabId = requestedLab;
      await refreshActiveLab();
      if (!state.sessionExpired) {
        connectLiveStream(requestedLab);
      }
    } else {
      state.status = "error";
      syncViews();
    }
    return;
  }

  const labs = labsRes.data && Array.isArray(labsRes.data.labs) ? labsRes.data.labs : [];

  let chosen = null;
  const matchedRequested = requestedLab
    ? labs.find((l) => l.lab_id === requestedLab || l.dir_name === requestedLab)
    : null;
  if (matchedRequested) {
    chosen = matchedRequested.lab_id;
  } else {
    const active = labs.find((l) => l.active);
    chosen = active ? active.lab_id : labs[0] ? labs[0].lab_id : requestedLab;
  }

  if (!chosen) {
    state.status = "empty";
    syncViews();
    return;
  }

  state.activeLabId = chosen;
  await refreshActiveLab();
  if (state.sessionExpired) return;

  connectLiveStream(chosen);

  if (pollTimer) window.clearInterval(pollTimer);
  pollTimer = window.setInterval(() => {
    if (document.visibilityState !== "hidden" && !state.sessionExpired) {
      refreshActiveLab();
    }
  }, 20000);
}

document.addEventListener("visibilitychange", () => {
  if (
    document.visibilityState === "visible" &&
    state.activeLabId &&
    !state.sessionExpired
  ) {
    scheduleRefresh();
  }
});

initTelemetry();
