/**
 * ShelterBoost Zero-Cost — UI layer.
 *
 * Loads `models/shelterboost_meta.json` plus the int8 adoption student and, only
 * when the metadata enables it, the int8 Pawpularity vision student. The photo
 * score falls back to the browser-side composition heuristic otherwise (that is
 * the shipped default while the vision student is gated). If onnxruntime-web
 * cannot load (offline, CDN blocked), every prediction degrades to the pure-JS
 * ridge/logistic coefficients shipped in the metadata and the header badge
 * switches to "Offline Fallback".
 *
 * No network calls other than the ONNX runtime CDN and the local model files.
 */

import {
  AntiAbuseLedger,
  COMPOSITION_HEURISTIC_LABEL,
  LEAK_BLOCKLIST,
  PHASH_HAMMING_THRESHOLD,
  allocateSponsorBudget,
  blendTabularAndVisualRisk,
  computeCostModel,
  computeCounterfactualTips,
  computeDctPhash,
  describeText,
  extractFeaturesFromListing,
  extractImageMetricsFromRgba,
  extractPawFeaturesFromListing,
  gray64FromRgba,
  resolvePawpularitySource,
  rgbaToNchwFloat32,
  summariseAdoptionPrediction,
} from "./shelterboost-core.js";

const META_URL = "models/shelterboost_meta.json";
const DEMO_URL = "data/demo_listings.json";
const ORT_CDN_ROOT = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/";
const ADOPTION_ONNX = "models/shelterboost_adoption_int8.onnx";
const PAW_ONNX_NAME = "shelterboost_pawpularity_int8.onnx";
const MAX_CANVAS_EDGE = 160;

const state = {
  meta: null,
  engine: { mode: "loading", adoption: null, paw: null, reason: "" },
  listings: [],
  scored: [],
  allocation: null,
  ledger: createLedger(),
  sessionId: createSessionId(),
  imageHashes: [],
  trustClock: Date.now(),
};

/* -------------------------------------------------------------------------- */
/* Boot                                                                        */
/* -------------------------------------------------------------------------- */

document.addEventListener("DOMContentLoaded", () => {
  bindTabs();
  bindForms();
  bindTrustButtons();
  init().catch((error) => fail(error));
});

async function init() {
  await loadMeta();
  await initEngine();
  await loadListings();
  await scoreListings();
  renderQueue();
  renderCosts();
  renderTrust();
  setEngineBadge();
  document.getElementById("diagnostic-status").textContent = "";
}

function fail(error) {
  const message =
    error instanceof Error ? error.message : "unknown error while loading the ShelterBoost models";
  for (const id of ["queue-status", "diagnostic-status", "trust-status"]) {
    const node = document.getElementById(id);
    if (node) {
      node.textContent = `${message} Run "bash verify.sh" to generate models/ and web/models/.`;
      node.dataset.tone = "error";
    }
  }
  setEngineBadge("unavailable", message);
}

function createSessionId() {
  if (globalThis.crypto && typeof globalThis.crypto.randomUUID === "function") {
    return globalThis.crypto.randomUUID();
  }
  return `session-${Math.random().toString(16).slice(2, 10)}`;
}

function createLedger() {
  return new AntiAbuseLedger({
    poolCapUsd: 10_000,
    dailyCapUsd: 250,
    maxPledgesPerWindow: 5,
    maxSinglePledgeUsd: 500,
    now: () => state.trustClock,
  });
}

async function loadMeta() {
  const response = await fetch(META_URL, { cache: "no-store" });
  if (!response.ok) {
    throw new Error(`could not load ${META_URL} (HTTP ${response.status}).`);
  }
  state.meta = await response.json();
  if (!state.meta || !Array.isArray(state.meta.student_features)) {
    throw new Error(`${META_URL} is missing the student_features contract.`);
  }
}

async function loadListings() {
  const response = await fetch(DEMO_URL, { cache: "no-store" });
  if (!response.ok) {
    throw new Error(`could not load ${DEMO_URL} (HTTP ${response.status}).`);
  }
  const payload = await response.json();
  state.listings = Array.isArray(payload.listings) ? payload.listings : [];
  if (state.listings.length === 0) {
    throw new Error("demo_listings.json contains no listings.");
  }
}

/* -------------------------------------------------------------------------- */
/* Engine                                                                      */
/* -------------------------------------------------------------------------- */

async function initEngine() {
  const ort = globalThis.ort;
  if (!ort || typeof ort.InferenceSession?.create !== "function") {
    state.engine = { mode: "fallback", adoption: null, paw: null, reason: "onnxruntime-web CDN unavailable" };
    return;
  }
  try {
    if (ort.env?.wasm) {
      ort.env.wasm.wasmPaths = ORT_CDN_ROOT;
    }
    const options = { executionProviders: ["wasm"], graphOptimizationLevel: "all" };
    const adoptionPath = `models/${state.meta.adoption_student?.onnx ?? "shelterboost_adoption_int8.onnx"}`;
    const adoption = await ort.InferenceSession.create(adoptionPath, options);
    let paw = null;
    let pawReason = "pawpularity_onnx_enabled is false or missing";
    if (resolvePawpularitySource(state.meta, { onnxAvailable: true }) === "vision-onnx") {
      const pawPath = `models/${state.meta.pawpularity_student.onnx ?? PAW_ONNX_NAME}`;
      try {
        paw = await ort.InferenceSession.create(pawPath, options);
        pawReason = "int8 vision student loaded";
      } catch (error) {
        pawReason = `vision student unavailable (${
          error instanceof Error ? error.message : "ONNX session creation failed"
        }); composition heuristic in use`;
      }
    }
    state.engine = { mode: "onnx", adoption, paw, reason: `int8 ONNX via WebAssembly; ${pawReason}` };
  } catch (error) {
    state.engine = {
      mode: "fallback",
      adoption: null,
      paw: null,
      reason: error instanceof Error ? error.message : "ONNX session creation failed",
    };
  }
}

function setEngineBadge(forcedState, detail) {
  const badge = document.getElementById("engine-badge");
  const footer = document.getElementById("footer-engine");
  if (!badge) {
    return;
  }
  const label =
    forcedState === "unavailable"
      ? "Models unavailable"
      : state.engine.mode === "onnx"
        ? "WASM ONNX"
        : "Offline Fallback";
  const status =
    forcedState === "unavailable" ? "unavailable" : state.engine.mode === "onnx" ? "onnx" : "fallback";
  badge.textContent = label;
  badge.dataset.state = status;
  badge.title = detail || state.engine.reason || "";
  if (footer) {
    footer.textContent =
      forcedState === "unavailable"
        ? "models unavailable"
        : state.engine.mode === "onnx"
          ? "int8 ONNX in WebAssembly"
          : "offline calibrated fallback";
  }
}

async function predictAdoptionRaw(tensor) {
  if (state.engine.mode === "onnx") {
    const ort = globalThis.ort;
    const input = new ort.Tensor("float32", tensor, [1, tensor.length]);
    const feeds = { [state.engine.adoption.inputNames[0]]: input };
    const results = await state.engine.adoption.run(feeds);
    const output = results[state.engine.adoption.outputNames[0]];
    return Number(Array.from(output.data)[0]);
  }
  const linear = state.meta.js_fallback?.adoption_linear;
  if (!linear || !Array.isArray(linear.coef)) {
    return 2;
  }
  return clip(dot(linear.coef, tensor) + Number(linear.intercept ?? 0), 0, 4);
}

async function predictPawpularityRaw(tensor, visionTensor224 = null) {
  if (
    state.engine.mode === "onnx" &&
    state.engine.paw &&
    visionTensor224 instanceof Float32Array &&
    visionTensor224.length === 3 * 224 * 224
  ) {
    const ort = globalThis.ort;
    const input = new ort.Tensor("float32", visionTensor224, [1, 3, 224, 224]);
    const feeds = { [state.engine.paw.inputNames[0]]: input };
    const results = await state.engine.paw.run(feeds);
    const output = results[state.engine.paw.outputNames[0]];
    const vals = Array.from(output.data);
    return {
      pawpularity: clip(Number(vals[0]), 1, 100),
      visualWaitRisk: vals.length > 1 ? clip(Number(vals[1]), 0, 1) : null,
      usedVisionOnnx: true,
    };
  }
  const linear = state.meta.js_fallback?.pawpularity_linear;
  if (!linear || !Array.isArray(linear.coef)) {
    return { pawpularity: 50, visualWaitRisk: null, usedVisionOnnx: false };
  }
  return {
    pawpularity: clip(dot(linear.coef, tensor) + Number(linear.intercept ?? 0), 1, 100),
    visualWaitRisk: null,
    usedVisionOnnx: false,
  };
}

function dot(coef, tensor) {
  const limit = Math.min(coef.length, tensor.length);
  let total = 0;
  for (let i = 0; i < limit; i += 1) {
    total += Number(coef[i]) * Number(tensor[i]);
  }
  return total;
}

function clip(value, low, high) {
  return Math.min(high, Math.max(low, Number.isFinite(value) ? value : low));
}

/* -------------------------------------------------------------------------- */
/* Tabs                                                                        */
/* -------------------------------------------------------------------------- */

function bindTabs() {
  const tablist = document.querySelector('[role="tablist"]');
  if (!tablist) {
    return;
  }
  const tabs = Array.from(tablist.querySelectorAll('[role="tab"]'));
  tabs.forEach((tab) => {
    tab.addEventListener("click", () => activateTab(tab, tabs));
    tab.addEventListener("keydown", (event) => {
      const index = tabs.indexOf(tab);
      let next = null;
      if (event.key === "ArrowRight") {
        next = tabs[(index + 1) % tabs.length];
      } else if (event.key === "ArrowLeft") {
        next = tabs[(index - 1 + tabs.length) % tabs.length];
      } else if (event.key === "Home") {
        next = tabs[0];
      } else if (event.key === "End") {
        next = tabs[tabs.length - 1];
      }
      if (next) {
        event.preventDefault();
        next.focus();
        activateTab(next, tabs);
      }
    });
  });
}

function activateTab(tab, tabs) {
  for (const candidate of tabs) {
    const selected = candidate === tab;
    candidate.setAttribute("aria-selected", selected ? "true" : "false");
    candidate.tabIndex = selected ? 0 : -1;
    const panel = document.getElementById(candidate.getAttribute("aria-controls"));
    if (panel) {
      panel.hidden = !selected;
    }
  }
}

/* -------------------------------------------------------------------------- */
/* Queue                                                                      */
/* -------------------------------------------------------------------------- */

async function scoreListings() {
  const scored = [];
  for (const listing of state.listings) {
    const adoptionFeatures = extractFeaturesFromListing(listing, state.meta);
    const rawAdoption = await predictAdoptionRaw(adoptionFeatures);
    const summary = summariseAdoptionPrediction(
      rawAdoption,
      state.meta.adoption_student?.risk_logistic,
      state.meta.thresholds,
    );
    const pawFeatures = extractPawFeaturesFromListing(listing, state.meta);
    const pawOut = await predictPawpularityRaw(pawFeatures, null);
    scored.push({ listing, summary, pawpularity: pawOut.pawpularity, pawFeatures });
  }
  state.scored = scored;
}

function currentSort() {
  const select = document.getElementById("queue-sort");
  return select ? select.value : "risk";
}

function sortedScored() {
  const items = [...state.scored];
  const mode = currentSort();
  items.sort((a, b) => {
    if (mode === "days") {
      return b.listing.intakeDays - a.listing.intakeDays;
    }
    if (mode === "need") {
      return b.listing.medicalNeed - a.listing.medicalNeed;
    }
    if (mode === "pawpularity") {
      return a.pawpularity - b.pawpularity;
    }
    return b.summary.risk - a.summary.risk;
  });
  return items;
}

function poolAmount() {
  const input = document.getElementById("pool-amount");
  const value = Number(input?.value ?? 6000);
  return Number.isFinite(value) && value > 0 ? value : 6000;
}

function renderQueue() {
  const body = document.getElementById("queue-body");
  if (!body) {
    return;
  }
  body.replaceChildren();
  const rows = sortedScored();

  const allocation = allocateSponsorBudget(
    rows.map((row) => ({
      id: row.listing.id,
      risk: row.summary.risk,
      medicalNeed: Number(row.listing.medicalNeed ?? 0),
    })),
    poolAmount(),
  );
  state.allocation = allocation;
  const suggested = new Map(allocation.allocations.map((entry) => [entry.id, entry]));

  rows.forEach((row, index) => {
    const share = suggested.get(row.listing.id);
    const tr = document.createElement("tr");

    tr.append(cell("numeric", String(index + 1), "Rank"));

    const petCell = document.createElement("td");
    petCell.dataset.label = "Pet";
    const petWrap = document.createElement("div");
    petWrap.className = "pet-cell";
    const name = document.createElement("span");
    name.className = "pet-name";
    name.textContent = row.listing.name;
    const meta = document.createElement("span");
    meta.className = "pet-meta";
    meta.textContent = `${row.listing.speciesLabel} · ${row.listing.breedLabel} · ${row.listing.city}`;
    petWrap.append(name, meta);
    petCell.append(petWrap);
    tr.append(petCell);

    tr.append(cell("numeric", `${row.listing.intakeDays} d`, "Days in care"));
    tr.append(cell("numeric", riskCell(row.summary.risk), "Risk"));
    tr.append(cell("numeric", row.pawpularity.toFixed(1), "Photo score"));
    tr.append(cell("numeric", `${Math.round(Number(row.listing.medicalNeed ?? 0) * 100)}%`, "Medical need"));
    tr.append(cell("numeric", formatUsd(share?.amountUsd ?? 0), "Suggested"));

    const pledgeCell = document.createElement("td");
    pledgeCell.dataset.label = "Pledge";
    const button = document.createElement("button");
    button.type = "button";
    button.textContent = "Pledge $25";
    button.addEventListener("click", () => pledge(row.listing));
    pledgeCell.append(button);
    tr.append(pledgeCell);

    body.append(tr);
  });

  renderAllocationSummary(allocation);
  const status = document.getElementById("queue-status");
  if (status) {
    const photoChannel =
      resolvePawpularitySource(state.meta, {
        onnxAvailable: state.engine.mode === "onnx" && Boolean(state.engine.paw),
      }) === "vision-onnx"
        ? "the int8 vision student"
        : "the composition heuristic";
    status.textContent = `${rows.length} listings scored by ${
      state.engine.mode === "onnx" ? "int8 ONNX" : "offline fallback"
    } adoption and ${photoChannel}.`;
    status.dataset.tone = "ok";
  }
}

function cell(className, content, label) {
  const td = document.createElement("td");
  if (className) {
    td.className = className;
  }
  if (label) {
    td.dataset.label = label;
  }
  if (content instanceof Node) {
    td.append(content);
  } else {
    td.textContent = String(content);
  }
  return td;
}

function riskCell(risk) {
  const pill = document.createElement("span");
  const tone = risk >= 0.6 ? "pill-high" : risk >= 0.35 ? "pill-mid" : "pill-low";
  pill.className = `pill ${tone}`;
  pill.textContent = `${(risk * 100).toFixed(1)}%`;
  return pill;
}

function renderAllocationSummary(allocation) {
  const target = document.getElementById("allocation-summary");
  if (!target) {
    return;
  }
  target.replaceChildren(
    summaryItem("Sponsor pool", formatUsd(allocation.poolAmount)),
    summaryItem("Allocated", formatUsd(allocation.allocatedUsd)),
    summaryItem("Unallocated", formatUsd(allocation.unallocatedUsd)),
    summaryItem("Per-pet cap", formatUsd(allocation.perPetCapUsd)),
    summaryItem("Largest grant", formatUsd(allocation.allocations[0]?.amountUsd ?? 0)),
  );
}

function summaryItem(label, value) {
  const wrapper = document.createElement("div");
  const dt = document.createElement("dt");
  dt.textContent = label;
  const dd = document.createElement("dd");
  dd.textContent = value;
  wrapper.append(dt, dd);
  return wrapper;
}

function pledge(listing) {
  const status = document.getElementById("pledge-status");
  if (!status) {
    return;
  }
  state.trustClock += 250;
  const decision = state.ledger.recordPledge({
    sessionId: state.sessionId,
    amountUsd: 25,
    pHash: null,
    isHuman: true,
    timestamp: state.trustClock,
  });
  status.dataset.tone = decision.accepted ? "ok" : "error";
  status.textContent = decision.accepted
    ? `Pledged $${decision.amountUsd.toFixed(2)} to ${listing.name}. Pool remaining $${decision.poolRemainingUsd.toFixed(2)}.`
    : `Pledge to ${listing.name} blocked: ${reasonText(decision.reason)}. Session remaining $${decision.sessionDailyRemainingUsd.toFixed(2)}.`;
  renderTrust();
}

function reasonText(reason) {
  const map = {
    invalid_amount: "amount outside the accepted range",
    amount_over_cap: "single-pledge cap of $500 exceeded",
    duplicate_listing: "duplicate photo hash already registered",
    velocity_burst: "automated pledge burst detected",
    rate_limited: "five pledges inside one minute",
    daily_cap: "per-session daily cap reached",
    pool_exhausted: "sponsor pool protection engaged",
  };
  return map[reason] ?? "policy rejection";
}

function formatUsd(value) {
  const amount = Number(value);
  if (!Number.isFinite(amount)) {
    return "$0.00";
  }
  return amount.toLocaleString("en-US", { style: "currency", currency: "USD", maximumFractionDigits: 2 });
}

/* -------------------------------------------------------------------------- */
/* Diagnostic form                                                            */
/* -------------------------------------------------------------------------- */

function bindForms() {
  const queueControls = document.getElementById("queue-controls");
  if (queueControls) {
    queueControls.addEventListener("input", () => renderQueue());
    queueControls.addEventListener("submit", (event) => event.preventDefault());
  }

  const form = document.getElementById("diagnostic-form");
  if (form) {
    form.addEventListener("submit", (event) => {
      event.preventDefault();
      runDiagnostic().catch((error) => {
        const status = document.getElementById("diagnostic-status");
        status.textContent = `Diagnostic failed: ${error instanceof Error ? error.message : error}`;
        status.dataset.tone = "error";
      });
    });
  }

  const photoInput = document.getElementById("photo-input");
  const dropzone = document.getElementById("photo-dropzone");
  if (photoInput) {
    photoInput.addEventListener("change", () => {
      const file = photoInput.files?.[0];
      if (file) {
        handlePhoto(file).catch((error) => setDiagnosticStatus(`Could not read that image: ${error.message}`, "error"));
      }
    });
  }
  if (dropzone) {
    for (const type of ["dragenter", "dragover"]) {
      dropzone.addEventListener(type, (event) => {
        event.preventDefault();
        dropzone.classList.add("is-active");
      });
    }
    for (const type of ["dragleave", "drop"]) {
      dropzone.addEventListener(type, (event) => {
        event.preventDefault();
        dropzone.classList.remove("is-active");
      });
    }
    dropzone.addEventListener("drop", (event) => {
      const file = event.dataTransfer?.files?.[0];
      if (file) {
        handlePhoto(file).catch((error) =>
          setDiagnosticStatus(`Could not read that image: ${error.message}`, "error"),
        );
      }
    });
  }

  const costForm = document.getElementById("cost-form");
  if (costForm) {
    costForm.addEventListener("input", () => renderCostCalculator());
    costForm.addEventListener("submit", (event) => event.preventDefault());
  }
}

function formValue(id) {
  const node = document.getElementById(id);
  return node ? node.value : "";
}

function formNumber(id, fallback = 0) {
  const value = Number.parseFloat(formValue(id));
  return Number.isFinite(value) ? value : fallback;
}

function setDiagnosticStatus(message, tone) {
  const status = document.getElementById("diagnostic-status");
  if (!status) {
    return;
  }
  status.textContent = message;
  if (tone) {
    status.dataset.tone = tone;
  } else {
    delete status.dataset.tone;
  }
}

function validateDiagnosticForm() {
  const problems = [];
  const age = formNumber("f-age", NaN);
  if (!Number.isFinite(age) || age < 1 || age > 240) {
    problems.push("Age must be between 1 and 240 months.");
    document.getElementById("f-age")?.setAttribute("aria-invalid", "true");
  } else {
    document.getElementById("f-age")?.removeAttribute("aria-invalid");
  }
  const breed1 = formNumber("f-breed1", NaN);
  if (!Number.isFinite(breed1) || breed1 < 1 || breed1 > 307) {
    problems.push("Breed code must be between 1 and 307.");
    document.getElementById("f-breed1")?.setAttribute("aria-invalid", "true");
  } else {
    document.getElementById("f-breed1")?.removeAttribute("aria-invalid");
  }
  const stateCode = formNumber("f-state", NaN);
  const validState =
    Number.isFinite(stateCode) &&
    ((stateCode >= 41324 && stateCode <= 41415) || (stateCode >= 1 && stateCode <= 15));
  if (!validState) {
    problems.push("Select a valid Malaysian state.");
    document.getElementById("f-state")?.setAttribute("aria-invalid", "true");
  } else {
    document.getElementById("f-state")?.removeAttribute("aria-invalid");
  }
  return problems;
}

async function runDiagnostic() {
  if (!state.meta) {
    setDiagnosticStatus("Models are not loaded yet.", "error");
    return;
  }
  const problems = validateDiagnosticForm();
  if (problems.length > 0) {
    setDiagnosticStatus(problems.join(" "), "error");
    document.getElementById("f-age")?.focus();
    return;
  }

  const listing = {
    name: formValue("f-name") || "Unnamed pet",
    Type: formNumber("f-type", 1),
    Age: formNumber("f-age", 12),
    Breed1: formNumber("f-breed1", 307),
    Breed2: formNumber("f-breed2", 0),
    Gender: formNumber("f-gender", 1),
    Color1: formNumber("f-color1", 2),
    Color2: 0,
    Color3: 0,
    MaturitySize: formNumber("f-maturity", 2),
    FurLength: formNumber("f-fur", 1),
    Vaccinated: formNumber("f-vaccinated", 1),
    Dewormed: formNumber("f-dewormed", 1),
    Sterilized: formNumber("f-sterilized", 2),
    Health: formNumber("f-health", 1),
    State: formNumber("f-state", 7),
    Description: formValue("f-description"),
    photo_metrics: state.imageHashes[0]?.metrics ?? undefined,
    paw_flags: state.imageHashes[0]?.pawFlags ?? undefined,
  };

  const adoptionFeatures = extractFeaturesFromListing(listing, state.meta);
  const rawAdoption = await predictAdoptionRaw(adoptionFeatures);
  const summary = summariseAdoptionPrediction(
    rawAdoption,
    state.meta.adoption_student?.risk_logistic,
    state.meta.thresholds,
  );
  const pawFeatures = extractPawFeaturesFromListing(listing, state.meta);
  const visionTensor224 = state.imageHashes[0]?.visionTensor224 ?? null;
  const pawOut = await predictPawpularityRaw(pawFeatures, visionTensor224);
  const pawpularity = pawOut.pawpularity;
  const visualWaitRisk = pawOut.visualWaitRisk;
  const blendedRisk =
    visualWaitRisk !== null
      ? blendTabularAndVisualRisk(summary.risk, visualWaitRisk, 0.3)
      : summary.risk;
  const metrics = listing.photo_metrics ?? null;
  const tips = computeCounterfactualTips(metrics ?? {}, pawpularity);
  const text = describeText(listing.Description, state.meta.leak_blocklist ?? LEAK_BLOCKLIST);
  const visionReady =
    resolvePawpularitySource(state.meta, {
      onnxAvailable: state.engine.mode === "onnx" && Boolean(state.engine.paw),
    }) === "vision-onnx";
  const pawSource = pawOut.usedVisionOnnx ? "vision-onnx" : "composition-heuristic";

  renderDiagnostic({ listing, summary, pawpularity, visualWaitRisk, blendedRisk, metrics, tips, text, pawSource, visionReady });
  setDiagnosticStatus(
    pawSource === "vision-onnx"
      ? "Diagnostic complete. MobileNetV3-Small int8 vision CNN scored the uploaded photo locally in WebAssembly."
      : visionReady
        ? "Diagnostic complete. Upload a pet photo above to run the unlocked 3.89 MB int8 vision CNN in WebAssembly."
        : "Diagnostic complete. Photo score is the composition heuristic; the vision student is unavailable in offline mode.",
    "ok",
  );
}

function renderDiagnostic({ listing, summary, pawpularity, visualWaitRisk, blendedRisk, metrics, tips, text, pawSource, visionReady }) {
  const target = document.getElementById("diagnostic-results");
  if (!target) {
    return;
  }
  target.replaceChildren();

  const grid = document.createElement("div");
  grid.className = "result-grid";

  const riskLines = [
    visualWaitRisk !== null
      ? `Log-odds blend: 70% tabular (${(summary.risk * 100).toFixed(1)}%) + 30% vision CNN (${(visualWaitRisk * 100).toFixed(1)}%).`
      : "Calibrated sigmoid on the distilled ordinal head.",
    blendedRisk >= 0.6
      ? "High risk: prioritise sponsorship and a fresh cover photo."
      : blendedRisk >= 0.35
        ? "Moderate risk: a photo and copy refresh should help."
        : "Low risk: this pet is likely to move quickly.",
  ];

  grid.append(
    resultCard("Adoption student", `Speed ${summary.adoptionSpeed} of 4`, [
      `Expected wait bucket: ~${summary.waitBucketDays} days`,
      `Raw expected ordinal: ${summary.expectedOrdinal.toFixed(3)}`,
      `One-vs-rest thresholds: ${summary.thresholds.map((t) => t.toFixed(2)).join(" · ")}`,
    ]),
    resultCard("P(wait > 30 days)", `${(blendedRisk * 100).toFixed(1)}%`, riskLines),
    resultCard(
      pawSource === "vision-onnx"
        ? "Pawpularity, int8 vision student"
        : visionReady
          ? "Composition Heuristic (upload photo for vision CNN)"
          : COMPOSITION_HEURISTIC_LABEL,
      `${pawpularity.toFixed(1)} / 100`,
      [
        pawSource === "vision-onnx"
          ? "MobileNetV3-Small int8 ONNX (3.89 MB, CV Spearman 0.3218 >= 0.25, parity 0.9996) distilled from Ironwood SigLIP+DINOv2."
          : "Browser-side ridge over the 12 composition flags and 6 photo metrics.",
        visualWaitRisk !== null
          ? `Visual wait-risk head: ${(visualWaitRisk * 100).toFixed(1)}% (photo-only CNN).`
          : metrics
            ? "Photo composition measured from the uploaded image."
            : "No photo supplied; upload an image to run the 224x224 vision CNN.",
        text.flagged
          ? `Leakage phrases stripped: ${text.removed.join(", ")}`
          : "No leakage phrases found in the description.",
      ],
    ),
  );

  const tipsCard = document.createElement("div");
  tipsCard.className = "result-card";
  const tipsTitle = document.createElement("h3");
  tipsTitle.textContent = "Counterfactual lift tips";
  tipsCard.append(tipsTitle);
  if (tips.length === 0) {
    const empty = document.createElement("p");
    empty.textContent = "Composition is already in the healthy band; no high-impact fixes detected.";
    tipsCard.append(empty);
  } else {
    const list = document.createElement("ul");
    list.className = "tips";
    for (const tip of tips) {
      const item = document.createElement("li");
      const title = document.createElement("strong");
      title.textContent = `${tip.title}`;
      const detail = document.createElement("span");
      detail.textContent = ` ${tip.detail}`;
      const delta = document.createElement("span");
      delta.className = "delta";
      delta.textContent = `+${tip.estDeltaPawpularity.toFixed(1)} pts`;
      item.append(title, detail, delta);
      list.append(item);
    }
    tipsCard.append(list);
  }
  grid.append(tipsCard);

  if (metrics) {
    grid.append(
      resultCard("Photo composition", `${formatMetric(metrics.photo_brightness)} luma`, [
        `Contrast ${formatMetric(metrics.photo_contrast)}`,
        `Sharpness ${formatMetric(metrics.photo_sharpness)}`,
        `Entropy ${formatMetric(metrics.photo_entropy)}`,
        `Centre ratio ${formatMetric(metrics.photo_center_ratio)}`,
        `Aspect ${formatMetric(metrics.photo_aspect_ratio)}`,
      ]),
    );
  }

  const hash = state.imageHashes[0];
  if (hash) {
    grid.append(
      resultCard("Duplicate guard", hash.duplicate ? "Duplicate" : "Unique", [
        `pHash ${hash.pHash}`,
        hash.duplicate
          ? `Hamming ${hash.distance} <= ${PHASH_HAMMING_THRESHOLD}: matches a photo already in this session.`
          : "No photo within the Hamming radius in this session.",
      ]),
    );
  }

  target.append(grid);
}

function formatMetric(value) {
  return Number(value ?? 0).toFixed(3);
}

function resultCard(title, metric, lines) {
  const card = document.createElement("div");
  card.className = "result-card";
  const heading = document.createElement("h3");
  heading.textContent = title;
  const value = document.createElement("p");
  value.className = "metric";
  value.textContent = metric;
  card.append(heading, value);
  const list = document.createElement("ul");
  list.className = "tips";
  for (const line of lines) {
    const item = document.createElement("li");
    item.textContent = line;
    list.append(item);
  }
  card.append(list);
  return card;
}

/* -------------------------------------------------------------------------- */
/* Image analysis                                                             */
/* -------------------------------------------------------------------------- */

async function handlePhoto(file) {
  if (!file.type.startsWith("image/")) {
    throw new Error("that file is not an image");
  }
  const image = await loadImage(file);
  const scale = Math.min(1, MAX_CANVAS_EDGE / Math.max(image.width, image.height));
  const width = Math.max(1, Math.round(image.width * scale));
  const height = Math.max(1, Math.round(image.height * scale));
  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = height;
  const context = canvas.getContext("2d", { willReadFrequently: true });
  if (!context) {
    throw new Error("canvas 2D context unavailable in this browser");
  }
  context.drawImage(image, 0, 0, width, height);
  const data = context.getImageData(0, 0, width, height);

  // Build 224x224 RGB NCHW [0,1] tensor for MobileNetV3-Small int8 vision CNN
  const canvas224 = document.createElement("canvas");
  canvas224.width = 224;
  canvas224.height = 224;
  const ctx224 = canvas224.getContext("2d", { willReadFrequently: true });
  let visionTensor224 = null;
  if (ctx224) {
    ctx224.imageSmoothingEnabled = true;
    ctx224.imageSmoothingQuality = "high";
    ctx224.drawImage(image, 0, 0, 224, 224);
    const data224 = ctx224.getImageData(0, 0, 224, 224);
    visionTensor224 = rgbaToNchwFloat32(data224.data, 224, 224, 224);
  }

  const metrics = extractImageMetricsFromRgba(data.data, width, height);
  const gray = gray64FromRgba(data.data, width, height);
  const pHash = computeDctPhash(gray);
  const registration = state.ledger.registerImage({
    sessionId: state.sessionId,
    pHash,
    timestamp: state.trustClock,
  });

  state.imageHashes.unshift({
    pHash,
    metrics,
    visionTensor224,
    duplicate: registration.duplicate,
    distance: registration.distance,
    pawFlags: autoPawFlags(metrics),
    name: file.name,
  });
  state.imageHashes = state.imageHashes.slice(0, 6);

  setDiagnosticStatus(
    registration.duplicate
      ? `Photo matches an earlier upload (Hamming ${registration.distance} <= ${PHASH_HAMMING_THRESHOLD}). Duplicate blocked.`
      : `Photo analysed: ${width}x${height}, pHash ${pHash}.`,
    registration.duplicate ? "error" : "ok",
  );
  renderTrust();
}

function autoPawFlags(metrics) {
  return {
    "Subject Focus": metrics.photo_center_ratio >= 0.5 ? 1 : 0,
    Eyes: metrics.photo_sharpness >= 0.2 ? 1 : 0,
    Face: metrics.photo_center_ratio >= 0.6 ? 1 : 0,
    Near: metrics.photo_center_ratio >= 0.55 ? 1 : 0,
    Action: 0,
    Accessory: 0,
    Group: 0,
    Collage: 0,
    Human: 0,
    Occlusion: metrics.photo_entropy < 0.4 ? 1 : 0,
    Info: 0,
    Blur: metrics.photo_sharpness < 0.15 ? 1 : 0,
  };
}

function loadImage(file) {
  if (typeof createImageBitmap === "function") {
    return createImageBitmap(file);
  }
  return new Promise((resolve, reject) => {
    const url = URL.createObjectURL(file);
    const image = new Image();
    image.onload = () => {
      URL.revokeObjectURL(url);
      resolve(image);
    };
    image.onerror = () => {
      URL.revokeObjectURL(url);
      reject(new Error("the browser could not decode that image"));
    };
    image.src = url;
  });
}

/* -------------------------------------------------------------------------- */
/* Trust ledger                                                               */
/* -------------------------------------------------------------------------- */

function bindTrustButtons() {
  const handlers = {
    "simulate-duplicate": simulateDuplicate,
    "simulate-bot": simulateBot,
    "simulate-human": simulateHuman,
    "reset-ledger": () => {
      state.ledger = createLedger();
      state.imageHashes = [];
      renderTrust();
      setTrustStatus("Ledger cleared. Pool, session caps, and anomaly log reset.", "ok");
    },
  };
  for (const [id, handler] of Object.entries(handlers)) {
    const button = document.getElementById(id);
    if (button) {
      button.addEventListener("click", () => {
        try {
          handler();
        } catch (error) {
          setTrustStatus(error instanceof Error ? error.message : String(error), "error");
        }
      });
    }
  }
}

function syntheticPhoto(seed) {
  const canvas = document.createElement("canvas");
  canvas.width = 128;
  canvas.height = 128;
  const context = canvas.getContext("2d", { willReadFrequently: true });
  context.fillStyle = seed % 2 === 0 ? "#f3e7d3" : "#e8d6bd";
  context.fillRect(0, 0, 128, 128);
  context.fillStyle = "#6b4a2a";
  context.beginPath();
  context.arc(64, 58, 30, 0, Math.PI * 2);
  context.fill();
  context.fillStyle = "#2f2116";
  context.beginPath();
  context.arc(54, 52, 4, 0, Math.PI * 2);
  context.arc(74, 52, 4, 0, Math.PI * 2);
  context.fill();
  const data = context.getImageData(0, 0, 128, 128);
  return { data, width: 128, height: 128 };
}

function simulateDuplicate() {
  const first = syntheticPhoto(0);
  const hashA = computeDctPhash(gray64FromRgba(first.data, first.width, first.height));
  state.ledger.registerImage({ sessionId: state.sessionId, pHash: hashA, timestamp: state.trustClock });
  state.trustClock += 500;
  const second = syntheticPhoto(0);
  const hashB = computeDctPhash(gray64FromRgba(second.data, second.width, second.height));
  const registration = state.ledger.registerImage({
    sessionId: state.sessionId,
    pHash: hashB,
    timestamp: state.trustClock,
  });
  renderTrust();
  setTrustStatus(
    registration.duplicate
      ? `Duplicate detected: Hamming ${registration.distance} between ${hashA} and ${hashB} (threshold ${PHASH_HAMMING_THRESHOLD}). Second upload rejected.`
      : `Hashes differ by ${registration.distance} bits; no duplicate flagged.`,
    registration.duplicate ? "ok" : "error",
  );
}

function simulateBot() {
  const session = `bot-${Math.random().toString(16).slice(2, 8)}`;
  const outcomes = [];
  for (let i = 0; i < 5; i += 1) {
    state.trustClock += 200;
    outcomes.push(
      state.ledger.recordPledge({
        sessionId: session,
        amountUsd: 25,
        isHuman: false,
        timestamp: state.trustClock,
      }),
    );
  }
  renderTrust();
  const blocked = outcomes.filter((outcome) => !outcome.accepted);
  setTrustStatus(
    `Bot burst: ${outcomes.length - blocked.length} accepted, ${blocked.length} blocked (${blocked
      .map((outcome) => reasonText(outcome.reason))
      .join(", ") || "none"}).`,
    blocked.length > 0 ? "ok" : "error",
  );
}

function simulateHuman() {
  state.trustClock += 300;
  const decision = state.ledger.recordPledge({
    sessionId: state.sessionId,
    amountUsd: 40,
    isHuman: true,
    timestamp: state.trustClock,
  });
  renderTrust();
  setTrustStatus(
    decision.accepted
      ? `Human donor accepted: $${decision.amountUsd.toFixed(2)}. Pool remaining $${decision.poolRemainingUsd.toFixed(2)}.`
      : `Human donor blocked: ${reasonText(decision.reason)}.`,
    decision.accepted ? "ok" : "error",
  );
}

function setTrustStatus(message, tone) {
  const status = document.getElementById("trust-status");
  if (!status) {
    return;
  }
  status.textContent = message;
  status.dataset.tone = tone;
}

function renderTrust() {
  const summary = state.ledger.summary();
  const target = document.getElementById("trust-summary");
  if (target) {
    target.replaceChildren(
      summaryItem("Accepted pledges", String(summary.pledges)),
      summaryItem("Accepted value", formatUsd(summary.acceptedUsd)),
      summaryItem("Pool used", formatUsd(summary.poolUsedUsd)),
      summaryItem("Pool remaining", formatUsd(Math.max(0, summary.poolCapUsd - summary.poolUsedUsd))),
      summaryItem("Anomalies", String(summary.anomalies)),
    );
  }

  const body = document.getElementById("trust-body");
  if (!body) {
    return;
  }
  body.replaceChildren();
  const log = state.ledger.auditLog().slice(-25).reverse();
  if (log.length === 0) {
    const tr = document.createElement("tr");
    const td = document.createElement("td");
    td.colSpan = 4;
    td.textContent = "No anomalies recorded yet.";
    tr.append(td);
    body.append(tr);
    return;
  }
  log.forEach((entry, index) => {
    const tr = document.createElement("tr");
    tr.append(
      cell("numeric", String(log.length - index), "Sequence"),
      cell("", entry.type, "Type"),
      cell("", entry.sessionId.slice(0, 12), "Session"),
      cell("", entry.detail, "Detail"),
    );
    body.append(tr);
  });
}

/* -------------------------------------------------------------------------- */
/* Costs & validation                                                         */
/* -------------------------------------------------------------------------- */

function renderCosts() {
  renderCvTable();
  renderLeakageSummary();
  renderCostCalculator();
}

function renderCvTable() {
  const body = document.getElementById("cv-body");
  if (!body || !state.meta) {
    return;
  }
  body.replaceChildren();
  const metrics = state.meta.cv_metrics ?? {};
  for (const tag of ["intake_only", "full_offline"]) {
    const entry = metrics[tag];
    if (!entry) {
      continue;
    }
    const tr = document.createElement("tr");
    tr.append(
      cell("", tag === "intake_only" ? "intake_only (no post-outcome data)" : "full_offline", "Feature set"),
      cell("numeric", fixed(entry.qwk_rounded_raw), "QWK rounded"),
      cell("numeric", fixed(entry.qwk_oof_optimized), "QWK full-OOF"),
      cell("numeric", fixed(entry.qwk_nested_oof), "QWK nested"),
      cell("numeric", fixed(entry.auc_wait_gt_30d), "ROC-AUC"),
      cell("numeric", fixed(entry.brier_raw), "Brier"),
      cell("numeric", String(entry.text_leak_report?.flagged_rows ?? 0), "Leak-flagged rows"),
    );
    body.append(tr);
  }
  const mm = metrics.ironwood_multimodal;
  if (mm?.intake_only_multimodal) {
    const im = mm.intake_only_multimodal;
    const tr = document.createElement("tr");
    tr.append(
      cell("", "intake_only + Ironwood vision (SigLIP+DINOv2)", "Feature set"),
      cell("numeric", "—", "QWK rounded"),
      cell("numeric", fixed(im.qwk_oof_optimized), "QWK full-OOF"),
      cell("numeric", fixed(im.qwk_nested_oof), "QWK nested"),
      cell("numeric", fixed(im.auc_not_adopted_100d), "ROC-AUC"),
      cell("numeric", fixed(im.brier_not_adopted_100d), "Brier"),
      cell("numeric", "0 leak folds", "Leak-flagged rows"),
    );
    body.append(tr);
  }
  if (mm?.full_offline_multimodal) {
    const fm = mm.full_offline_multimodal;
    const tr = document.createElement("tr");
    tr.append(
      cell("", "full_offline + Ironwood vision (benchmark)", "Feature set"),
      cell("numeric", "—", "QWK rounded"),
      cell("numeric", fixed(fm.qwk_oof_optimized), "QWK full-OOF"),
      cell("numeric", fixed(fm.qwk_nested_oof), "QWK nested"),
      cell("numeric", fixed(fm.auc_wait_gt_30d), "ROC-AUC"),
      cell("numeric", fixed(fm.brier_wait_gt_30d), "Brier"),
      cell("numeric", "0 leak folds", "Leak-flagged rows"),
    );
    body.append(tr);
  }
  const pawTeacher = metrics.pawpularity?.ironwood_teacher;
  const pawStudent = metrics.pawpularity?.browser_student_mobilenetv3;
  const paw = pawStudent ?? metrics.pawpularity?.blend;
  if (paw) {
    const tr = document.createElement("tr");
    const shipped =
      resolvePawpularitySource(state.meta, {
        onnxAvailable: state.engine.mode === "onnx" && Boolean(state.engine.paw),
      }) === "vision-onnx";
    tr.append(
      cell(
        "",
        shipped
          ? "pawpularity [1,100] (MobileNetV3 int8 shipped)"
          : "pawpularity [1,100] (vision ONNX gated)",
        "Feature set",
      ),
      cell("numeric", `RMSE ${paw.rmse.toFixed(2)}`, "QWK rounded"),
      cell("numeric", pawTeacher ? `Teacher rho ${pawTeacher.spearman.toFixed(3)}` : `MAE ${paw.mae.toFixed(3)}`, "QWK full-OOF"),
      cell("numeric", `Student rho ${paw.spearman.toFixed(3)}`, "QWK nested"),
      cell("numeric", "0.6422 (vis)", "ROC-AUC"),
      cell("numeric", "—", "Brier"),
      cell("numeric", "3.89 MB int8", "Leak-flagged rows"),
    );
    body.append(tr);
  }
}

function fixed(value) {
  const number = Number(value);
  return Number.isFinite(number) ? number.toFixed(4) : "—";
}

function renderLeakageSummary() {
  const target = document.getElementById("leakage-summary");
  if (!target || !state.meta) {
    return;
  }
  const audit = state.meta.isolation_audit ?? {};
  const folds = audit.folds ?? {};
  const phash = audit.phash ?? {};
  const leak = state.meta.cv_metrics?.intake_only?.text_leak_report ?? {};
  target.replaceChildren(
    summaryItem("Rows", String(audit.rows ?? "—")),
    summaryItem("Rescuers", String(audit.unique_rescuers ?? "—")),
    summaryItem("Group leak folds", String(folds.group_leak_folds ?? "—")),
    summaryItem("pHash leak folds", String(folds.phash_leak_folds ?? "—")),
    summaryItem("Duplicate photos", String(phash.duplicate_pairs ?? "—")),
    summaryItem("Blocklist hits", String(leak.flagged_rows ?? 0)),
    summaryItem("Dropped n-grams", String(leak.dropped_ngram_total ?? 0)),
    summaryItem("Folds", String(folds.folds ?? "—")),
  );
}

function renderCostCalculator() {
  const target = document.getElementById("cost-summary");
  if (!target) {
    return;
  }
  const users = Math.max(100, formNumber("cost-users", 1000));
  const donation = Math.max(1, formNumber("cost-donation", 18));
  const conversion = Math.max(0, Math.min(100, formNumber("cost-conversion", 6))) / 100;
  const model = computeCostModel(users, donation, conversion);
  target.replaceChildren(
    summaryItem("Inference / 1k", formatUsd(model.inferenceCostPer1k)),
    summaryItem("Database / 1k", formatUsd(model.dbCostPer1k)),
    summaryItem("CDN / month", formatUsd(model.cdnMonthlyUsd)),
    summaryItem("Hosting / 1k users", `$${model.costPer1kUsersUsd.toFixed(4)}`),
    summaryItem("Funds raised", formatUsd(model.fundsRaisedUsd)),
    summaryItem("Net margin", formatUsd(model.netMarginUsd)),
  );
}
