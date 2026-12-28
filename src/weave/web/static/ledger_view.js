/**
 * Ledger & Operator Steering Inbox view (?v=rebuild37):
 * - Displays campaign integrity status (policy + hash-chained ledger verification)
 * - Provides Operator Steering Inbox inside `#view-ledger`:
 *   1. Human Steering Note form (with optional portfolio target branch selector)
 *   2. Monotonic Live Budget & Eval Ceiling Top-Up form (via X-Weave-CSRF -> POST /steer)
 *   3. Steering notes history (read-only audit log with branch badges & injection state)
 *   4. Hash-chained ledger entries audit table
 */

function isFiniteNum(v) {
  return typeof v === "number" && Number.isFinite(v);
}

function fmtUtcShort(rawIso) {
  if (!rawIso || typeof rawIso !== "string") return "--";
  const d = new Date(rawIso);
  if (Number.isNaN(d.getTime())) return rawIso;
  return d.toISOString().replace("T", " ").replace(/\.\d+Z$/, "Z");
}

function fmtBudgetNum(val, unit) {
  if (!isFiniteNum(val)) return `-- ${unit || "ccu"}`;
  return `${val.toFixed(2)} ${unit || "ccu"}`;
}

export function buildSteerNotePayload({ note, targetBranch = "", portfolioEnabled = false }) {
  if (typeof note !== "string") {
    return { ok: false, error: "Steering note must be a string." };
  }
  if (note.includes("\x00")) {
    return { ok: false, error: "Steering note cannot contain NUL bytes." };
  }
  const trimmed = note.trim();
  if (!trimmed) {
    return { ok: false, error: "Enter a steering note before submitting." };
  }
  const payload = { note: trimmed };
  if (portfolioEnabled && typeof targetBranch === "string" && targetBranch.trim()) {
    payload.target_branch = targetBranch.trim();
  }
  return { ok: true, payload };
}

export function buildSteerTopUpPayload({
  mode = "add",
  budgetRaw = "",
  evalsRaw = "",
  reason = "",
  currentBudget = 0,
  currentEvals = 0,
}) {
  const normMode = String(mode || "add").toLowerCase() === "set" ? "set" : "add";
  const bStr = String(budgetRaw ?? "").trim();
  const eStr = String(evalsRaw ?? "").trim();
  const rStr = String(reason ?? "").trim();

  if (!bStr && !eStr) {
    return { ok: false, error: "Provide a budget amount and/or validation eval count." };
  }
  if (rStr.includes("\x00")) {
    return { ok: false, error: "Reason cannot contain NUL bytes." };
  }

  const payload = {};
  if (bStr) {
    const bVal = Number(bStr);
    if (!Number.isFinite(bVal) || bVal <= 0) {
      return { ok: false, error: "Budget value must be a finite number greater than 0." };
    }
    if (normMode === "set") {
      if (isFiniteNum(currentBudget) && bVal < currentBudget) {
        return {
          ok: false,
          error: `New budget ceiling (${bVal}) must be >= current ceiling (${currentBudget}).`,
        };
      }
      payload.max_compute_budget = bVal;
    } else {
      payload.add_budget = bVal;
    }
  }

  if (eStr) {
    const eVal = Number(eStr);
    if (!Number.isInteger(eVal) || eVal < 1) {
      return { ok: false, error: "Validation evals must be a whole integer >= 1." };
    }
    if (normMode === "set") {
      if (isFiniteNum(currentEvals) && eVal < currentEvals) {
        return {
          ok: false,
          error: `New eval ceiling (${eVal}) must be >= current ceiling (${currentEvals}).`,
        };
      }
      payload.max_val_evals = eVal;
    } else {
      payload.add_evals = eVal;
    }
  }

  if (rStr) {
    payload.reason = rStr;
  }
  return { ok: true, payload };
}

export function computeSteeringNotesState(steering, summary, live) {
  const st = steering && typeof steering === "object" ? steering : null;
  const sm = summary && typeof summary === "object" ? summary : null;
  const lv = live && typeof live === "object" ? live : null;

  const rawNotes =
    (st && Array.isArray(st.notes) && st.notes) ||
    (lv && Array.isArray(lv.steering_notes) && lv.steering_notes) ||
    (sm && Array.isArray(sm.steering_notes) && sm.steering_notes) ||
    [];

  const maxBudget =
    st && isFiniteNum(st.max_compute_budget)
      ? st.max_compute_budget
      : lv && lv.compute && isFiniteNum(lv.compute.max_budget)
        ? lv.compute.max_budget
        : sm && isFiniteNum(sm.max_compute_budget)
          ? sm.max_compute_budget
          : 0;

  const maxEvals =
    st && isFiniteNum(st.max_val_evals)
      ? st.max_val_evals
      : sm && isFiniteNum(sm.max_val_evals)
        ? sm.max_val_evals
        : 0;

  const budgetUnit =
    (st && typeof st.budget_unit === "string" && st.budget_unit) ||
    (lv && lv.compute && typeof lv.compute.unit === "string" && lv.compute.unit) ||
    (sm && typeof sm.budget_unit === "string" && sm.budget_unit) ||
    "ccu";

  const active =
    st && typeof st.active === "boolean"
      ? st.active
      : lv && typeof lv.active === "boolean"
        ? lv.active
        : Boolean(sm && sm.active);

  const pfBranches = [];
  const seenIds = new Set();
  const rawBranchLists = [
    lv && lv.portfolio && Array.isArray(lv.portfolio.branches) ? lv.portfolio.branches : [],
    sm && sm.portfolio && Array.isArray(sm.portfolio.branches) ? sm.portfolio.branches : [],
  ];
  for (const list of rawBranchLists) {
    for (const b of list) {
      if (!b || typeof b.branch_id !== "string" || !b.branch_id.trim()) continue;
      const bid = b.branch_id.trim();
      if (seenIds.has(bid)) continue;
      seenIds.add(bid);
      pfBranches.push({
        branchId: bid,
        displayName:
          (typeof b.display_name === "string" && b.display_name.trim()) || bid,
        colorHex:
          typeof b.color_hex === "string" && b.color_hex.trim() ? b.color_hex.trim() : "#2AD2CB",
        state: typeof b.state === "string" ? b.state : "active",
      });
    }
  }

  const portfolioEnabled = Boolean(
    (lv && lv.portfolio && lv.portfolio.enabled) ||
      (sm && sm.portfolio && sm.portfolio.enabled) ||
      pfBranches.length > 0
  );

  return {
    active,
    maxBudget,
    maxEvals,
    budgetUnit,
    portfolioEnabled,
    branches: pfBranches,
    notes: [...rawNotes].sort((a, b) => (b.note_id || 0) - (a.note_id || 0)),
  };
}

export function formatLedgerEntrySummary(entry) {
  if (!entry || typeof entry !== "object") return "--";
  const kind = String(entry.kind || "unknown");
  const p = entry.payload && typeof entry.payload === "object" ? entry.payload : {};

  if (kind === "eval") {
    const eid = p.eval_id !== undefined ? `#${p.eval_id}` : "";
    const phase = p.phase ? ` (${p.phase})` : "";
    const branch = p.branch_id ? ` [${p.branch_id}]` : "";
    const metric = p.primary_metric ? `${p.primary_metric}=` : "";
    const score = p.redacted
      ? "REDACTED"
      : isFiniteNum(p.primary_score)
        ? p.primary_score.toFixed(4)
        : "N/A";
    return `Eval ${eid}${phase}${branch}: ${metric}${score}`;
  }

  if (kind === "decision") {
    const action = p.action ? String(p.action).toUpperCase() : "DECIDE";
    const eid = p.eval_id !== undefined ? ` eval #${p.eval_id}` : "";
    const branch = p.branch_id ? ` [${p.branch_id}]` : "";
    const rat = p.rationale ? `: ${String(p.rationale)}` : "";
    return `${action}${eid}${branch}${rat}`;
  }

  if (kind === "event") {
    const evt = String(p.event || p.event_type || "event");
    if (evt === "steering_note") {
      const target = p.target_branch ? ` -> ${p.target_branch}` : "";
      const nid = p.note_id !== undefined ? ` #${p.note_id}` : "";
      const msg = p.message ? `: ${String(p.message)}` : "";
      return `steering_note${nid}${target}${msg}`;
    }
    if (evt === "budget_amended") {
      const parts = [];
      if (isFiniteNum(p.new_max_compute_budget)) {
        parts.push(`budget=${p.new_max_compute_budget.toFixed(2)}`);
      }
      if (isFiniteNum(p.new_max_val_evals)) {
        parts.push(`evals=${p.new_max_val_evals}`);
      }
      const detail = parts.length > 0 ? ` (${parts.join(", ")})` : "";
      const reason = p.reason ? `: ${String(p.reason)}` : "";
      return `budget_amended${detail}${reason}`;
    }
    const branch = p.branch_id ? ` [${p.branch_id}]` : "";
    return `${evt}${branch}`;
  }

  if (kind === "anchor") {
    const anchorName = p.anchor ? String(p.anchor) : "anchor";
    const score = isFiniteNum(p.primary_score) ? `=${p.primary_score.toFixed(4)}` : "";
    return `${anchorName}${score}`;
  }

  if (kind === "crash") {
    return p.reason ? `crash: ${String(p.reason)}` : "crash";
  }

  return kind;
}

export function createLedgerView(hostEl, handlers = {}) {
  if (!hostEl) {
    return { update() {}, render() {}, destroy() {} };
  }

  const submitSteerFn =
    typeof handlers.onSteer === "function" ? handlers.onSteer : null;
  const refreshFn =
    typeof handlers.onRefreshSteering === "function" ? handlers.onRefreshSteering : null;

  let latestPayload = null;
  let lastBranchSignature = "";

  const shell = document.createElement("div");
  shell.className = "ledger-shell";

  // 1. Header strip
  const headerCard = document.createElement("header");
  headerCard.className = "ledger-panel ledger-header-card";

  const headerTitleWrap = document.createElement("div");
  headerTitleWrap.className = "ledger-header-titles";
  const pageTitle = document.createElement("h1");
  pageTitle.className = "ledger-page-title";
  pageTitle.textContent = "Ledger & Steering";
  const labMetaLine = document.createElement("p");
  labMetaLine.className = "ledger-lab-meta";
  labMetaLine.textContent = "Loading laboratory state...";
  headerTitleWrap.append(pageTitle, labMetaLine);

  const badgesWrap = document.createElement("div");
  badgesWrap.className = "ledger-badges";
  const daemonBadge = document.createElement("span");
  daemonBadge.className = "ledger-badge";
  daemonBadge.textContent = "OFFLINE";
  const chainBadge = document.createElement("span");
  chainBadge.className = "ledger-badge";
  chainBadge.textContent = "CHAIN --";
  const ceilingBadge = document.createElement("span");
  ceilingBadge.className = "ledger-badge is-mono";
  ceilingBadge.textContent = "CEILINGS --";
  badgesWrap.append(daemonBadge, chainBadge, ceilingBadge);

  headerCard.append(headerTitleWrap, badgesWrap);

  // 2. Operator Steering Inbox
  const inboxSection = document.createElement("section");
  inboxSection.className = "ledger-panel steering-inbox-panel";
  inboxSection.dataset.role = "steering-inbox";
  inboxSection.setAttribute("aria-labelledby", "steering-inbox-heading");

  const inboxHead = document.createElement("div");
  inboxHead.className = "ledger-section-head";
  const inboxHeading = document.createElement("h2");
  inboxHeading.id = "steering-inbox-heading";
  inboxHeading.className = "ledger-section-title";
  inboxHeading.textContent = "Operator Steering Inbox";
  const inboxSubtitle = document.createElement("span");
  inboxSubtitle.className = "ledger-section-sub";
  inboxSubtitle.textContent = "Non-blocking human notes & monotonic ceiling top-ups";
  inboxHead.append(inboxHeading, inboxSubtitle);

  const offlineHint = document.createElement("p");
  offlineHint.className = "steering-offline-hint";
  offlineHint.hidden = true;
  offlineHint.textContent =
    "Lab daemon is offline. Live steering commands require an active LabDaemon.";

  const formsGrid = document.createElement("div");
  formsGrid.className = "steering-forms-grid";

  // 2a. Note Form
  const noteForm = document.createElement("form");
  noteForm.className = "steering-form-card";
  noteForm.method = "POST";
  noteForm.dataset.role = "steering-note-form";
  noteForm.setAttribute("aria-labelledby", "steering-note-heading");

  const noteFormTitle = document.createElement("h3");
  noteFormTitle.id = "steering-note-heading";
  noteFormTitle.className = "steering-card-title";
  noteFormTitle.textContent = "Send Operator Note";

  const noteField = document.createElement("div");
  noteField.className = "steering-field";
  const noteLabel = document.createElement("label");
  noteLabel.className = "steering-label";
  noteLabel.setAttribute("for", "steering-note-message");
  noteLabel.textContent = "Message";
  const noteTextarea = document.createElement("textarea");
  noteTextarea.id = "steering-note-message";
  noteTextarea.name = "note";
  noteTextarea.className = "steering-textarea";
  noteTextarea.rows = 3;
  noteTextarea.maxLength = 16384;
  noteTextarea.required = true;
  noteTextarea.placeholder =
    "Guidance for the next agent turn or Coordinator review barrier...";
  noteTextarea.setAttribute("aria-describedby", "steering-note-help");
  const noteHelp = document.createElement("span");
  noteHelp.id = "steering-note-help";
  noteHelp.className = "steering-hint";
  noteHelp.textContent =
    "Logged to the hash-chained ledger and exposed read-only at /lab/records/steering_notes.md.";
  noteField.append(noteLabel, noteTextarea, noteHelp);

  const branchField = document.createElement("div");
  branchField.className = "steering-field";
  branchField.hidden = true;
  const branchLabel = document.createElement("label");
  branchLabel.className = "steering-label";
  branchLabel.setAttribute("for", "steering-note-branch");
  branchLabel.textContent = "Target Branch (optional)";
  const branchSelect = document.createElement("select");
  branchSelect.id = "steering-note-branch";
  branchSelect.name = "target_branch";
  branchSelect.className = "steering-select";
  const defaultOpt = document.createElement("option");
  defaultOpt.value = "";
  defaultOpt.textContent = "All branches / Coordinator";
  branchSelect.appendChild(defaultOpt);
  branchField.append(branchLabel, branchSelect);

  const noteActions = document.createElement("div");
  noteActions.className = "steering-actions";
  const noteSubmitBtn = document.createElement("button");
  noteSubmitBtn.type = "submit";
  noteSubmitBtn.className = "steering-btn-primary";
  noteSubmitBtn.textContent = "Send Note";
  const noteStatus = document.createElement("div");
  noteStatus.className = "steering-form-status";
  noteStatus.dataset.role = "note-form-status";
  noteStatus.setAttribute("role", "status");
  noteStatus.setAttribute("aria-live", "polite");
  noteActions.append(noteSubmitBtn, noteStatus);

  noteForm.append(noteFormTitle, noteField, branchField, noteActions);

  // 2b. Budget & Eval Ceiling Top-Up Form
  const budgetForm = document.createElement("form");
  budgetForm.className = "steering-form-card";
  budgetForm.method = "POST";
  budgetForm.dataset.role = "steering-budget-form";
  budgetForm.setAttribute("aria-labelledby", "steering-budget-heading");

  const budgetFormTitle = document.createElement("h3");
  budgetFormTitle.id = "steering-budget-heading";
  budgetFormTitle.className = "steering-card-title";
  budgetFormTitle.textContent = "Top Up Budget & Eval Ceilings";

  const modeField = document.createElement("div");
  modeField.className = "steering-field";
  const modeLabel = document.createElement("label");
  modeLabel.className = "steering-label";
  modeLabel.setAttribute("for", "steering-topup-mode");
  modeLabel.textContent = "Adjustment Mode";
  const modeSelect = document.createElement("select");
  modeSelect.id = "steering-topup-mode";
  modeSelect.name = "mode";
  modeSelect.className = "steering-select";
  for (const [val, text] of [
    ["add", "Add to current ceiling (+)"],
    ["set", "Set new monotonic ceiling (=)"],
  ]) {
    const opt = document.createElement("option");
    opt.value = val;
    opt.textContent = text;
    modeSelect.appendChild(opt);
  }
  modeField.append(modeLabel, modeSelect);

  const numsRow = document.createElement("div");
  numsRow.className = "steering-inputs-row";

  const budgetField = document.createElement("div");
  budgetField.className = "steering-field";
  const budgetLabel = document.createElement("label");
  budgetLabel.className = "steering-label";
  budgetLabel.setAttribute("for", "steering-budget-amount");
  budgetLabel.textContent = "Compute Budget";
  const budgetInput = document.createElement("input");
  budgetInput.id = "steering-budget-amount";
  budgetInput.name = "budget_amount";
  budgetInput.type = "text";
  budgetInput.inputMode = "decimal";
  budgetInput.className = "steering-input";
  budgetInput.placeholder = "e.g. 5.0";
  budgetInput.autocomplete = "off";
  budgetField.append(budgetLabel, budgetInput);

  const evalsField = document.createElement("div");
  evalsField.className = "steering-field";
  const evalsLabel = document.createElement("label");
  evalsLabel.className = "steering-label";
  evalsLabel.setAttribute("for", "steering-evals-amount");
  evalsLabel.textContent = "Validation Evals";
  const evalsInput = document.createElement("input");
  evalsInput.id = "steering-evals-amount";
  evalsInput.name = "evals_amount";
  evalsInput.type = "text";
  evalsInput.inputMode = "numeric";
  evalsInput.className = "steering-input";
  evalsInput.placeholder = "e.g. 4";
  evalsInput.autocomplete = "off";
  evalsField.append(evalsLabel, evalsInput);

  numsRow.append(budgetField, evalsField);

  const reasonField = document.createElement("div");
  reasonField.className = "steering-field";
  const reasonLabel = document.createElement("label");
  reasonLabel.className = "steering-label";
  reasonLabel.setAttribute("for", "steering-topup-reason");
  reasonLabel.textContent = "Reason (optional)";
  const reasonInput = document.createElement("input");
  reasonInput.id = "steering-topup-reason";
  reasonInput.name = "reason";
  reasonInput.type = "text";
  reasonInput.maxLength = 256;
  reasonInput.className = "steering-input";
  reasonInput.placeholder = "e.g. extend promising portfolio branch";
  reasonInput.autocomplete = "off";
  reasonField.append(reasonLabel, reasonInput);

  const budgetActions = document.createElement("div");
  budgetActions.className = "steering-actions";
  const budgetSubmitBtn = document.createElement("button");
  budgetSubmitBtn.type = "submit";
  budgetSubmitBtn.className = "steering-btn-primary";
  budgetSubmitBtn.textContent = "Apply Top-Up";
  const budgetStatus = document.createElement("div");
  budgetStatus.className = "steering-form-status";
  budgetStatus.dataset.role = "budget-form-status";
  budgetStatus.setAttribute("role", "status");
  budgetStatus.setAttribute("aria-live", "polite");
  budgetActions.append(budgetSubmitBtn, budgetStatus);

  budgetForm.append(
    budgetFormTitle,
    modeField,
    numsRow,
    reasonField,
    budgetActions
  );

  formsGrid.append(noteForm, budgetForm);

  // 2c. Steering Notes List
  const notesWrap = document.createElement("div");
  notesWrap.className = "steering-notes-wrap";
  const notesSubhead = document.createElement("h3");
  notesSubhead.className = "steering-card-title";
  notesSubhead.textContent = "Recorded Steering Notes";
  const notesList = document.createElement("div");
  notesList.className = "steering-notes-list";
  notesList.dataset.role = "steering-notes-list";
  notesWrap.append(notesSubhead, notesList);

  inboxSection.append(inboxHead, offlineHint, formsGrid, notesWrap);

  // 3. Hash-chained Ledger Audit Table
  const ledgerSection = document.createElement("section");
  ledgerSection.className = "ledger-panel ledger-audit-panel";
  ledgerSection.dataset.role = "ledger-audit-panel";
  ledgerSection.setAttribute("aria-labelledby", "ledger-audit-heading");

  const ledgerHead = document.createElement("div");
  ledgerHead.className = "ledger-section-head";
  const ledgerHeading = document.createElement("h2");
  ledgerHeading.id = "ledger-audit-heading";
  ledgerHeading.className = "ledger-section-title";
  ledgerHeading.textContent = "Hash-Chained Ledger Entries";
  const ledgerCountEl = document.createElement("span");
  ledgerCountEl.className = "ledger-section-sub";
  ledgerCountEl.textContent = "0 entries";
  ledgerHead.append(ledgerHeading, ledgerCountEl);

  const tableWrap = document.createElement("div");
  tableWrap.className = "table-wrapper ledger-table-wrap";
  tableWrap.tabIndex = 0;
  tableWrap.setAttribute("role", "region");
  tableWrap.setAttribute("aria-label", "Hash-chained ledger audit log");

  const table = document.createElement("table");
  table.className = "ledger-audit-table";

  const thead = document.createElement("thead");
  const headRow = document.createElement("tr");
  for (const colTitle of ["Seq", "Kind", "Summary", "Timestamp", "Entry Hash"]) {
    const th = document.createElement("th");
    th.setAttribute("scope", "col");
    th.textContent = colTitle;
    headRow.appendChild(th);
  }
  thead.appendChild(headRow);

  const tbody = document.createElement("tbody");
  tbody.dataset.role = "ledger-audit-tbody";

  table.append(thead, tbody);
  tableWrap.appendChild(table);
  ledgerSection.append(ledgerHead, tableWrap);

  shell.append(headerCard, inboxSection, ledgerSection);
  hostEl.replaceChildren(shell);

  function setStatus(el, text, tone = "") {
    el.textContent = text || "";
    el.classList.toggle("is-error", tone === "error");
    el.classList.toggle("is-ok", tone === "ok");
  }

  noteTextarea.addEventListener("input", () => {
    noteTextarea.removeAttribute("aria-invalid");
    if (noteStatus.classList.contains("is-error")) {
      setStatus(noteStatus, "");
    }
  });

  budgetInput.addEventListener("input", () => {
    budgetInput.removeAttribute("aria-invalid");
    if (budgetStatus.classList.contains("is-error")) {
      setStatus(budgetStatus, "");
    }
  });

  evalsInput.addEventListener("input", () => {
    evalsInput.removeAttribute("aria-invalid");
    if (budgetStatus.classList.contains("is-error")) {
      setStatus(budgetStatus, "");
    }
  });

  noteForm.addEventListener("submit", async (ev) => {
    ev.preventDefault();
    const stState = computeSteeringNotesState(
      latestPayload && latestPayload.steering,
      latestPayload && latestPayload.summary,
      latestPayload && latestPayload.live
    );
    const parsed = buildSteerNotePayload({
      note: noteTextarea.value,
      targetBranch: branchSelect.value,
      portfolioEnabled: stState.portfolioEnabled,
    });
    if (!parsed.ok) {
      noteTextarea.setAttribute("aria-invalid", "true");
      setStatus(noteStatus, parsed.error, "error");
      noteTextarea.focus();
      return;
    }

    if (!submitSteerFn) {
      setStatus(noteStatus, "Steering client handler unavailable.", "error");
      return;
    }

    noteSubmitBtn.disabled = true;
    setStatus(noteStatus, "Sending note...");
    try {
      const res = await submitSteerFn(parsed.payload);
      if (res && res.ok) {
        noteTextarea.value = "";
        noteTextarea.removeAttribute("aria-invalid");
        setStatus(noteStatus, "Operator steering note recorded.", "ok");
        if (refreshFn) {
          await refreshFn();
        }
      } else {
        setStatus(
          noteStatus,
          (res && res.error) || "Failed to record steering note.",
          "error"
        );
      }
    } catch {
      setStatus(noteStatus, "Network error submitting steering note.", "error");
    } finally {
      noteSubmitBtn.disabled = false;
    }
  });

  budgetForm.addEventListener("submit", async (ev) => {
    ev.preventDefault();
    const stState = computeSteeringNotesState(
      latestPayload && latestPayload.steering,
      latestPayload && latestPayload.summary,
      latestPayload && latestPayload.live
    );
    const parsed = buildSteerTopUpPayload({
      mode: modeSelect.value,
      budgetRaw: budgetInput.value,
      evalsRaw: evalsInput.value,
      reason: reasonInput.value,
      currentBudget: stState.maxBudget,
      currentEvals: stState.maxEvals,
    });
    if (!parsed.ok) {
      setStatus(budgetStatus, parsed.error, "error");
      if (!budgetInput.value.trim() && !evalsInput.value.trim()) {
        budgetInput.setAttribute("aria-invalid", "true");
        budgetInput.focus();
      } else if (parsed.error.toLowerCase().includes("eval")) {
        evalsInput.setAttribute("aria-invalid", "true");
        evalsInput.focus();
      } else {
        budgetInput.setAttribute("aria-invalid", "true");
        budgetInput.focus();
      }
      return;
    }

    if (!submitSteerFn) {
      setStatus(budgetStatus, "Steering client handler unavailable.", "error");
      return;
    }

    budgetSubmitBtn.disabled = true;
    setStatus(budgetStatus, "Applying ceiling update...");
    try {
      const res = await submitSteerFn(parsed.payload);
      if (res && res.ok) {
        budgetInput.value = "";
        evalsInput.value = "";
        reasonInput.value = "";
        budgetInput.removeAttribute("aria-invalid");
        evalsInput.removeAttribute("aria-invalid");
        if (res.data && res.data.amended === false) {
          setStatus(
            budgetStatus,
            "No ceiling change needed (already at or above target).",
            "ok"
          );
        } else {
          setStatus(budgetStatus, "Budget and eval ceilings updated.", "ok");
        }
        if (refreshFn) {
          await refreshFn();
        }
      } else {
        setStatus(
          budgetStatus,
          (res && res.error) || "Failed to update ceilings.",
          "error"
        );
      }
    } catch {
      setStatus(budgetStatus, "Network error applying ceiling top-up.", "error");
    } finally {
      budgetSubmitBtn.disabled = false;
    }
  });

  function render() {
    const status = latestPayload && latestPayload.status ? latestPayload.status : "loading";
    const live = latestPayload && latestPayload.live ? latestPayload.live : null;
    const summary = latestPayload && latestPayload.summary ? latestPayload.summary : null;
    const ledger = latestPayload && latestPayload.ledger ? latestPayload.ledger : null;
    const steering = latestPayload && latestPayload.steering ? latestPayload.steering : null;

    const labId =
      (summary && summary.lab_id) ||
      (live && live.lab_id) ||
      (ledger && ledger.lab_id) ||
      (steering && steering.lab_id) ||
      "--";
    const taskName =
      (summary && summary.policy && summary.policy.task_name) || "--";
    const feedbackMode =
      (summary && summary.policy && summary.policy.feedback_mode) || "full";

    if (status === "empty" && !live && !summary) {
      labMetaLine.textContent = "No active laboratory found.";
    } else if (status === "error" && !live && !summary) {
      labMetaLine.textContent = "Unable to reach Weave server.";
    } else {
      labMetaLine.textContent = `Lab: ${labId} | Task: ${taskName} | Feedback: ${feedbackMode}`;
    }

    const stState = computeSteeringNotesState(steering, summary, live);

    daemonBadge.textContent = stState.active ? "LIVE DAEMON" : "OFFLINE";
    daemonBadge.classList.toggle("is-live", stState.active);
    daemonBadge.classList.toggle("is-offline", !stState.active);
    offlineHint.hidden = stState.active || (!live && !summary);

    const chainOk = ledger ? Boolean(ledger.chain_ok) : null;
    const policyOk = ledger ? Boolean(ledger.policy_ok) : null;
    if (chainOk === null) {
      chainBadge.textContent = "CHAIN --";
      chainBadge.classList.remove("is-live", "is-error");
    } else if (chainOk && policyOk !== false) {
      chainBadge.textContent = "CHAIN VERIFIED";
      chainBadge.classList.add("is-live");
      chainBadge.classList.remove("is-error");
    } else {
      chainBadge.textContent = "CHAIN ALERT";
      chainBadge.classList.add("is-error");
      chainBadge.classList.remove("is-live");
    }

    ceilingBadge.textContent = `Max ${fmtBudgetNum(stState.maxBudget, stState.budgetUnit)} | ${stState.maxEvals} evals`;
    budgetLabel.textContent = `Compute Budget (${stState.budgetUnit})`;

    // Update portfolio target branch selector only when branch list changes, preserving selection
    if (stState.portfolioEnabled && stState.branches.length > 0) {
      branchField.hidden = false;
      const sig = stState.branches.map((b) => `${b.branchId}:${b.displayName}`).join("|");
      if (sig !== lastBranchSignature) {
        const prevSelected = branchSelect.value;
        lastBranchSignature = sig;
        branchSelect.replaceChildren();
        const allOpt = document.createElement("option");
        allOpt.value = "";
        allOpt.textContent = "All branches / Coordinator";
        branchSelect.appendChild(allOpt);
        for (const br of stState.branches) {
          const opt = document.createElement("option");
          opt.value = br.branchId;
          opt.textContent = `${br.displayName} (${br.branchId})`;
          branchSelect.appendChild(opt);
        }
        if (prevSelected && stState.branches.some((b) => b.branchId === prevSelected)) {
          branchSelect.value = prevSelected;
        }
      }
    } else {
      branchField.hidden = true;
      lastBranchSignature = "";
    }

    // Render Steering Notes List
    notesList.replaceChildren();
    if (stState.notes.length === 0) {
      const emptyNote = document.createElement("p");
      emptyNote.className = "ledger-empty-note";
      emptyNote.textContent = "No operator steering notes recorded yet.";
      notesList.appendChild(emptyNote);
    } else {
      const branchById = new Map(stState.branches.map((b) => [b.branchId, b]));
      for (const note of stState.notes) {
        const card = document.createElement("article");
        card.className = "steering-note-card";

        const metaRow = document.createElement("div");
        metaRow.className = "steering-note-meta";

        const idEl = document.createElement("span");
        idEl.className = "steering-note-id";
        idEl.textContent = `Note #${note.note_id ?? "?"}`;
        metaRow.appendChild(idEl);

        if (note.target_branch) {
          const brMeta = branchById.get(note.target_branch);
          const brBadge = document.createElement("span");
          brBadge.className = "steering-note-branch";
          const dot = document.createElement("span");
          dot.className = "steering-note-branch-dot";
          dot.setAttribute("aria-hidden", "true");
          dot.style.backgroundColor = brMeta ? brMeta.colorHex : "#2AD2CB";
          const brTxt = document.createElement("span");
          brTxt.textContent = brMeta ? brMeta.displayName : note.target_branch;
          brBadge.append(dot, brTxt);
          metaRow.appendChild(brBadge);
        }

        const injBadge = document.createElement("span");
        injBadge.className = "steering-note-state";
        if (isFiniteNum(note.injected_round)) {
          injBadge.textContent = `Injected R${note.injected_round}`;
          injBadge.classList.add("is-injected");
        } else {
          injBadge.textContent = stState.portfolioEnabled ? "Pending barrier" : "Active";
        }
        metaRow.appendChild(injBadge);

        const timeEl = document.createElement("time");
        timeEl.className = "steering-note-time";
        if (note.created_at) {
          timeEl.setAttribute("datetime", note.created_at);
        }
        timeEl.textContent = `${note.author || "operator"} @ ${fmtUtcShort(note.created_at)}`;
        metaRow.appendChild(timeEl);

        const msgEl = document.createElement("p");
        msgEl.className = "steering-note-body";
        msgEl.textContent = String(note.message || "");

        card.append(metaRow, msgEl);
        notesList.appendChild(card);
      }
    }

    // Render Ledger Audit Table (newest first)
    const rawEntries = ledger && Array.isArray(ledger.entries) ? ledger.entries : [];
    ledgerCountEl.textContent = `${rawEntries.length} ${rawEntries.length === 1 ? "entry" : "entries"}`;
    tbody.replaceChildren();

    if (rawEntries.length === 0) {
      const tr = document.createElement("tr");
      const td = document.createElement("td");
      td.colSpan = 5;
      td.className = "ledger-table-empty";
      td.textContent = "No ledger entries recorded yet.";
      tr.appendChild(td);
      tbody.appendChild(tr);
      return;
    }

    const displayEntries = [...rawEntries].reverse().slice(0, 120);
    for (const entry of displayEntries) {
      const tr = document.createElement("tr");

      const seqTh = document.createElement("th");
      seqTh.setAttribute("scope", "row");
      seqTh.className = "ledger-col-seq";
      seqTh.textContent = entry && entry.seq !== undefined ? String(entry.seq) : "--";

      const kindTd = document.createElement("td");
      kindTd.className = "ledger-col-kind";
      const kindPill = document.createElement("span");
      const kindVal = entry && entry.kind ? String(entry.kind) : "unknown";
      kindPill.className = `ledger-kind-pill is-${kindVal.replace(/[^a-z0-9_-]/gi, "")}`;
      kindPill.textContent = kindVal;
      kindTd.appendChild(kindPill);

      const summaryTd = document.createElement("td");
      summaryTd.className = "ledger-col-summary";
      summaryTd.textContent = formatLedgerEntrySummary(entry);

      const timeTd = document.createElement("td");
      timeTd.className = "ledger-col-time";
      timeTd.textContent = fmtUtcShort(entry && entry.timestamp);

      const hashTd = document.createElement("td");
      hashTd.className = "ledger-col-hash";
      const fullHash = entry && typeof entry.entry_hash === "string" ? entry.entry_hash : "";
      hashTd.textContent = fullHash ? fullHash.slice(0, 12) : "--";
      if (fullHash) {
        hashTd.title = fullHash;
      }

      tr.append(seqTh, kindTd, summaryTd, timeTd, hashTd);
      tbody.appendChild(tr);
    }
  }

  function update(payload) {
    latestPayload = payload;
    render();
  }

  render();

  return {
    update,
    render,
    destroy() {
      hostEl.replaceChildren();
    },
  };
}
