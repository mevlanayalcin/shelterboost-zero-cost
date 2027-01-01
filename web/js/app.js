/**
 * ShelterBoost Zero-Cost — v2.3 UI layer.
 *
 * Tab 1 (Lend Your Spotlight) boots in Fast Mode using precomputed int8 photo
 * scores paired with local tabular coefficients. The dual-head
 * int8 vision ONNX model is lazy-loaded only when the user opens Tab 2,
 * uploads a photo, or presses Run Live Vision ONNX. If onnxruntime-web cannot
 * load (offline, CDN blocked), predictions degrade to the pure-JS coefficients
 * shipped in the metadata and the header badge switches to "Offline Fallback".
 *
 * No network calls other than the ONNX runtime CDN and local static files.
 */

import {
  AntiAbuseLedger,
  BREED_CATALOG,
  COLOR_CATALOG,
  COMPOSITION_HEURISTIC_LABEL,
  LEAK_BLOCKLIST,
  PHASH_HAMMING_THRESHOLD,
  STATE_CATALOG,
  allocateFairSpotlight,
  allocateSponsorBudget,
  buildMonthlyReminderIcs,
  computeBudgetEconomics,
  computeCounterfactualTips,
  computeDctPhash,
  decodeCardHash,
  describeText,
  encodeCardHash,
  evaluateCoverCandidates,
  exportSafeCsv,
  extractFeaturesFromCsvRow,
  extractFeaturesFromListing,
  extractImageMetricsFromRgba,
  extractPawFeaturesFromListing,
  formatRiskPlainLanguage,
  fuseListingRisks,
  gray64FromRgba,
  parseShelterCsv,
  reconcileBankStatementCsv,
  resolvePawpularitySource,
  rgbaToNchwFloat32,
  summariseAdoptionPrediction,
} from "./shelterboost-core.js?v=6";

import {
  applyConservativeAutoEnhance,
  renderKeepsakeCard,
  renderShelterSponsorCard,
  shareOrSaveKeepsake,
} from "./keepsake-canvas.js?v=6";

const META_URL = "models/shelterboost_meta.json?v=6";
const DEMO_URL = "data/demo_listings.json?v=6";
const ORT_CDN_ROOT = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/";
const PAW_ONNX_NAME = "shelterboost_pawpularity_int8.onnx";
const SAMPLE_PET_URL = "assets/demo/sample_personal_pet.webp";
const SAMPLE_DIM_URL = "assets/demo/sample_dim_intake.webp";
const USD_RATE = 4.45;
const MAX_CANVAS_EDGE = 1024;
const COVER_MAX = 3;
const COVER_TIE_THRESHOLD = 1.5;

const state = {
  meta: null,
  currency: "RM",
  engine: {
    mode: "loading",
    ortReady: false,
    adoption: null,
    paw: null,
    pawState: "idle",
    pawPromise: null,
    reason: "",
  },
  listings: [],
  scored: [],
  allocation: null,
  selectedSupport: null,
  supportClicks: 0,
  ledger: createLedger(),
  sessionId: createSessionId(),
  trustClock: Date.now(),
  imageHashes: [],
  keepsake: {
    ownerPhoto: null,
    shelterPet: null,
    shelterImg: null,
    shelterIndex: 0,
    template: "passing-spotlight",
    format: "portrait",
    result: null,
  },
  studio: {
    species: "Dog",
    breed1: 307,
    breed2: 0,
    color1: 2,
    candidates: [],
    winnerIndex: -1,
    enhancedDataUrl: null,
    evaluating: false,
  },
  batch: {
    rows: [],
    warnings: [],
    scored: [],
    spotlight: null,
    pinned: new Set(),
    excluded: new Set(),
    publishId: null,
    rotationOffset: 0,
  },
  bank: {
    result: null,
  },
};

/* -------------------------------------------------------------------------- */
/* Boot                                                                        */
/* -------------------------------------------------------------------------- */

let dataReady;
let engineReady;

document.addEventListener("DOMContentLoaded", () => {
  bindTabs();
  bindCurrency();
  bindKeepsake();
  bindViewToggle();
  bindSupportDialog();
  bindStudio();
  bindBatch();
  bindBank();
  bindTrustButtons();
  bindBudget();
  dataReady = init().catch((error) => fail(error));
  dataReady.then(registerServiceWorker);
});

function registerServiceWorker() {
  if (!("serviceWorker" in navigator)) {
    return;
  }
  const protocol = globalThis.location?.protocol ?? "";
  if (protocol !== "http:" && protocol !== "https:") {
    return;
  }
  try {
    navigator.serviceWorker.register("./sw.js").catch(() => undefined);
  } catch {
    /* service worker registration is a progressive enhancement */
  }
}

async function init() {
  await loadMeta();
  populateCatalogs();
  bindDescriptionAudit();
  await loadListings();
  state.engine.mode = "preview";
  await scoreListings();
  await pairKeepsakeShelter();
  renderGallery();
  renderQueue();
  renderTrust();
  renderCosts();
  renderBudget();
  renderCaptureChart();
  renderThreatDefaults();
  setEngineBadge();
  document.getElementById("diagnostic-status").textContent = "";
  await maybeLoadHashCard();
  globalThis.addEventListener("hashchange", () => {
    maybeLoadHashCard().catch(() => undefined);
  });
}

function fail(error) {
  const message =
    error instanceof Error ? error.message : "unknown error while loading the ShelterBoost models";
  for (const id of ["queue-status", "diagnostic-status", "trust-status", "bank-status"]) {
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
  const response = await fetch(META_URL);
  if (!response.ok) {
    throw new Error(`could not load ${META_URL} (HTTP ${response.status}).`);
  }
  state.meta = await response.json();
  if (!state.meta || !Array.isArray(state.meta.student_features)) {
    throw new Error(`${META_URL} is missing the student_features contract.`);
  }
}

async function loadListings() {
  const response = await fetch(DEMO_URL);
  if (!response.ok) {
    throw new Error(`could not load ${DEMO_URL} (HTTP ${response.status}).`);
  }
  const payload = await response.json();
  if (payload.vision_sha256 !== state.meta.pawpularity_student.sha256) {
    throw new Error("The cached demo scores belong to another model. Refresh the app to update them.");
  }
  state.listings = Array.isArray(payload.listings) ? payload.listings : [];
  if (state.listings.length === 0) {
    throw new Error("demo_listings.json contains no listings.");
  }
}

/* -------------------------------------------------------------------------- */
/* Engine (fast mode -> lazy vision ONNX)                                      */
/* -------------------------------------------------------------------------- */

// Never request the runtime or either ONNX file on the supporter route.
// A fast tab switch and a sample click must share the same in-flight load.
function ensureEngine() {
  engineReady ??= initEngine();
  return engineReady;
}

async function initEngine() {
  await dataReady;
  if (!globalThis.ort) {
    await new Promise((resolve) => {
      const script = document.createElement("script");
      script.src = ORT_CDN_ROOT + "ort.wasm.min.js";
      script.crossOrigin = "anonymous";
      script.onload = script.onerror = resolve;
      document.head.append(script);
    });
  }
  const ort = globalThis.ort;
  if (!ort || typeof ort.InferenceSession?.create !== "function") {
    state.engine = {
      mode: "fallback",
      ortReady: false,
      adoption: null,
      paw: null,
      pawState: "unavailable",
      pawPromise: null,
      reason: "onnxruntime-web CDN unavailable",
    };
    return;
  }
  state.engine.ortReady = true;
  try {
    if (ort.env?.wasm) {
      ort.env.wasm.wasmPaths = ORT_CDN_ROOT;
    }
    const options = { executionProviders: ["wasm"], graphOptimizationLevel: "all" };
    const adoptionPath = `models/${state.meta.adoption_student?.onnx ?? "shelterboost_adoption_int8.onnx"}?v=6`;
    const adoption = await ort.InferenceSession.create(adoptionPath, options);
    state.engine.mode = "onnx";
    state.engine.adoption = adoption;
    state.engine.reason = "int8 adoption ONNX via WebAssembly; vision lazy-loads in Shelter Studio";
  } catch (error) {
    state.engine = {
      mode: "fallback",
      ortReady: true,
      adoption: null,
      paw: null,
      pawState: "idle",
      pawPromise: null,
      reason: error instanceof Error ? error.message : "ONNX session creation failed",
    };
  }
}

async function ensureVisionSession() {
  await ensureEngine();
  if (state.engine.pawState === "ready" && state.engine.paw) {
    return state.engine.paw;
  }
  if (state.engine.pawState === "unavailable") {
    return null;
  }
  if (state.engine.pawPromise) {
    return state.engine.pawPromise;
  }
  state.engine.pawState = "loading";
  state.engine.pawPromise = loadVisionSession();
  try {
    return await state.engine.pawPromise;
  } finally {
    state.engine.pawPromise = null;
  }
}

async function loadVisionSession() {
  const ort = globalThis.ort;
  if (!state.engine.ortReady || !ort || typeof ort.InferenceSession?.create !== "function") {
    state.engine.pawState = "unavailable";
    state.engine.reason = "onnxruntime-web CDN unavailable";
    setEngineBadge();
    return null;
  }
  const options = { executionProviders: ["wasm"], graphOptimizationLevel: "all" };
  let paw = null;
  let pawReason = "pawpularity vision student unavailable; composition fallback in use";
  try {
    if (ort.env?.wasm) {
      ort.env.wasm.wasmPaths = ORT_CDN_ROOT;
    }
    if (resolvePawpularitySource(state.meta, { onnxAvailable: true }) === "vision-onnx") {
      const pawPath = `models/${state.meta.pawpularity_student.onnx ?? PAW_ONNX_NAME}?v=${state.meta.pawpularity_student.sha256}`;
      try {
        paw = await ort.InferenceSession.create(pawPath, options);
        pawReason = `${visionDescription()} loaded`;
      } catch (error) {
        pawReason = `vision student unavailable (${
          error instanceof Error ? error.message : "ONNX session creation failed"
        }); composition heuristic in use`;
      }
    }
  } catch (error) {
    pawReason = error instanceof Error ? error.message : "ONNX session creation failed";
  }
  state.engine.paw = paw;
  state.engine.pawState = paw ? "ready" : "unavailable";
  state.engine.reason = pawReason;
  setEngineBadge();
  return paw;
}

function visionSize(digits = 2) {
  const bytes = state.meta?.pawpularity_student?.file_size_bytes;
  return bytes ? (bytes / 1e6).toFixed(digits) + " MB" : "size unavailable";
}

function visionDescription() {
  const student = state.meta?.pawpularity_student;
  return student ? `${student.architecture} INT8 · ${visionSize()} · ${student.license}` : "INT8 vision model";
}

function visionAvailable() {
  return (
    resolvePawpularitySource(state.meta, {
      onnxAvailable: state.engine.ortReady && Boolean(state.engine.paw),
    }) === "vision-onnx"
  );
}

function setEngineBadge(forcedState, detail) {
  const badge = document.getElementById("engine-badge");
  const footer = document.getElementById("footer-engine");
  if (!badge) {
    return;
  }
  let label;
  let status;
  if (forcedState === "unavailable") {
    label = "Models unavailable";
    status = "unavailable";
  } else if (state.engine.paw && visionAvailable()) {
    label = `WASM ONNX Active (${visionSize(1)})`;
    status = "onnx";
  } else if (state.engine.mode === "fallback" || state.engine.pawState === "unavailable") {
    label = "Offline Fallback";
    status = "fallback";
  } else {
    label = "Fast Mode · int8 photos";
    status = "precomputed";
  }
  badge.textContent = label;
  badge.dataset.state = status;
  badge.title = detail || state.engine.reason || "";
  if (footer) {
    footer.textContent =
      forcedState === "unavailable"
        ? "models unavailable"
        : state.engine.paw && visionAvailable()
          ? `WASM ONNX active · ${visionDescription()}`
          : state.engine.mode === "preview"
            ? "Precomputed int8 photo scores · local tabular coefficients"
            : "Offline Fallback · calibrated JS coefficients";
  }
  const badgeExtra = document.getElementById("vision-ready-note");
  if (badgeExtra) {
    badgeExtra.textContent = visionAvailable()
      ? "WASM ONNX"
      : COMPOSITION_HEURISTIC_LABEL;
  }
}

async function predictAdoptionRaw(tensor) {
  if (state.engine.mode === "onnx" && state.engine.adoption) {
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

async function runVisionModel(visionTensor224) {
  if (
    state.engine.paw &&
    visionAvailable() &&
    visionTensor224 instanceof Float32Array &&
    visionTensor224.length === 3 * 224 * 224
  ) {
    const ort = globalThis.ort;
    const started = performance.now();
    const input = new ort.Tensor("float32", visionTensor224, [1, 3, 224, 224]);
    const feeds = { [state.engine.paw.inputNames[0]]: input };
    const results = await state.engine.paw.run(feeds);
    const elapsedMs = performance.now() - started;
    const output = results[state.engine.paw.outputNames[0]];
    const vals = Array.from(output.data);
    return {
      pawpularity: clip(Number(vals[0]), 1, 100),
      visualWaitRisk: vals.length > 1 ? clip(Number(vals[1]), 0, 1) : null,
      usedVisionOnnx: true,
      latencyMs: elapsedMs,
    };
  }
  return null;
}

function pawFallbackFromMetrics(metrics) {
  const tensor = extractPawFeaturesFromListing({ photo_metrics: metrics }, state.meta);
  const linear = state.meta.js_fallback?.pawpularity_linear;
  if (!linear || !Array.isArray(linear.coef)) {
    return { pawpularity: 50, visualWaitRisk: null, usedVisionOnnx: false, latencyMs: 0 };
  }
  return {
    pawpularity: clip(dot(linear.coef, tensor) + Number(linear.intercept ?? 0), 1, 100),
    visualWaitRisk: null,
    usedVisionOnnx: false,
    latencyMs: 0,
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
/* Formatting                                                                  */
/* -------------------------------------------------------------------------- */

function formatMoney(rmValue) {
  const rm = Number(rmValue);
  if (!Number.isFinite(rm)) {
    return state.currency === "USD" ? "$0.00" : "RM 0";
  }
  if (state.currency === "USD") {
    return `$${(rm / USD_RATE).toFixed(2)}`;
  }
  return Number.isInteger(rm) ? `RM ${rm.toFixed(0)}` : `RM ${rm.toFixed(2)}`;
}

function formatUsd(value) {
  const amount = Number(value);
  if (!Number.isFinite(amount)) {
    return "$0.00";
  }
  return amount.toLocaleString("en-US", { style: "currency", currency: "USD", maximumFractionDigits: 2 });
}

function setStatus(id, message, tone) {
  const node = document.getElementById(id);
  if (!node) {
    return;
  }
  node.textContent = message;
  if (tone) {
    node.dataset.tone = tone;
  } else {
    delete node.dataset.tone;
  }
}

async function copyText(text, statusId, okMessage) {
  try {
    if (navigator.clipboard && typeof navigator.clipboard.writeText === "function") {
      await navigator.clipboard.writeText(text);
      setStatus(statusId, okMessage, "ok");
      return true;
    }
  } catch {
    /* fall through to legacy copy */
  }
  try {
    const area = document.createElement("textarea");
    area.value = text;
    area.setAttribute("readonly", "");
    area.style.position = "fixed";
    area.style.opacity = "0";
    document.body.append(area);
    area.select();
    const ok = typeof document.execCommand === "function" ? document.execCommand("copy") : false;
    area.remove();
    setStatus(statusId, ok ? okMessage : "Copy was blocked by the browser.", ok ? "ok" : "error");
    return ok;
  } catch {
    setStatus(statusId, "Copy was blocked by the browser.", "error");
    return false;
  }
}

function downloadBlob(filename, blob) {
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement("a");
  anchor.href = url;
  anchor.download = filename;
  document.body.append(anchor);
  anchor.click();
  anchor.remove();
  globalThis.setTimeout(() => URL.revokeObjectURL(url), 1500);
}

function downloadDataUrl(filename, dataUrl) {
  const anchor = document.createElement("a");
  anchor.href = dataUrl;
  anchor.download = filename;
  document.body.append(anchor);
  anchor.click();
  anchor.remove();
}

function loadImageUrl(url) {
  return new Promise((resolve, reject) => {
    const image = new Image();
    image.decoding = "async";
    image.onload = () => resolve(image);
    image.onerror = () => reject(new Error(`could not load image ${url}`));
    image.src = url;
  });
}

function loadImageFile(file) {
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
/* Currency + tabs                                                             */
/* -------------------------------------------------------------------------- */

function bindCurrency() {
  const rm = document.getElementById("currency-rm");
  const usd = document.getElementById("currency-usd");
  if (!rm || !usd) {
    return;
  }
  rm.addEventListener("click", () => setCurrency("RM"));
  usd.addEventListener("click", () => setCurrency("USD"));
}

function setCurrency(code) {
  state.currency = code === "USD" ? "USD" : "RM";
  const rm = document.getElementById("currency-rm");
  const usd = document.getElementById("currency-usd");
  if (rm && usd) {
    rm.setAttribute("aria-pressed", state.currency === "RM" ? "true" : "false");
    usd.setAttribute("aria-pressed", state.currency === "USD" ? "true" : "false");
  }
  renderGallery();
  renderQueue();
  renderBudget();
  renderKeepsake();
  if (state.selectedSupport) {
    renderSupportDialog(state.selectedSupport);
  }
}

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
  const heroIntro = document.getElementById("hero-intro");
  if (heroIntro) {
    heroIntro.hidden = tab.id !== "tab-queue";
  }
  for (const candidate of tabs) {
    const selected = candidate === tab;
    candidate.setAttribute("aria-selected", selected ? "true" : "false");
    candidate.tabIndex = selected ? 0 : -1;
    const panel = document.getElementById(candidate.getAttribute("aria-controls"));
    if (panel) {
      panel.hidden = !selected;
    }
  }
  if (tab.id === "tab-diagnostic") {
    ensureVisionSession()
      .then(() => {
        if (state.studio.candidates.length > 0) {
          refreshCandidatesWithVision().catch(() => undefined);
        }
      })
      .catch(() => undefined);
  }
  if (tab.id === "tab-costs") {
    renderCaptureChart();
  }
}

/* -------------------------------------------------------------------------- */
/* Tab 1 — Keepsake Studio                                                     */
/* -------------------------------------------------------------------------- */

function bindKeepsake() {
  const form = document.getElementById("keepsake-form");
  if (form) {
    form.addEventListener("submit", (event) => event.preventDefault());
  }
  const photoInput = document.getElementById("keepsake-photo");
  if (photoInput) {
    photoInput.addEventListener("change", () => {
      const file = photoInput.files?.[0];
      if (file) {
        handleKeepsakePhoto(file).catch((error) =>
          setStatus("keepsake-status", `Could not read that photo: ${error.message}`, "error"),
        );
      }
    });
  }
  const sample = document.getElementById("keepsake-sample");
  if (sample) {
    sample.addEventListener("click", () => {
      loadSampleKeepsakePhoto().catch((error) =>
        setStatus("keepsake-status", `Could not load sample photo: ${error.message}`, "error"),
      );
    });
  }
  const name = document.getElementById("keepsake-name");
  if (name) {
    name.addEventListener("input", () => renderKeepsake());
  }
  const memory = document.getElementById("keepsake-memory");
  if (memory) {
    memory.addEventListener("input", () => {
      const counter = document.getElementById("keepsake-memory-count");
      if (counter) {
        counter.textContent = String(memory.value.length);
      }
      renderKeepsake();
    });
  }
  const template = document.getElementById("keepsake-template");
  if (template) {
    template.addEventListener("change", () => {
      state.keepsake.template = template.value;
      renderKeepsake();
    });
  }
  const format = document.getElementById("keepsake-format");
  if (format) {
    format.addEventListener("change", () => {
      state.keepsake.format = format.value === "square" ? "square" : "portrait";
      renderKeepsake();
    });
  }
  const download = document.getElementById("keepsake-download");
  if (download) {
    download.addEventListener("click", () => {
      const result = renderKeepsake();
      if (result) {
        const suffix = result.format === "square" ? "1080x1080" : "1080x1350";
        downloadDataUrl(`shelterboost-keepsake-${suffix}.png`, result.dataUrl);
        setStatus("keepsake-status", `Downloaded keepsake PNG (${suffix}).`, "ok");
      }
    });
  }
  const share = document.getElementById("keepsake-share");
  if (share) {
    share.addEventListener("click", () => {
      shareKeepsake().catch((error) =>
        setStatus("keepsake-status", `Share failed: ${error.message}`, "error"),
      );
    });
  }
  document.getElementById("keepsake-copy").addEventListener("click", () => {
    copyKeepsakeCaption(keepsakeCaption());
  });
  document.getElementById("keepsake-swap")?.addEventListener("click", () => {
    const ordered = [...state.scored].sort((a, b) => b.wait100d - a.wait100d);
    if (ordered.length === 0) return;
    state.keepsake.shelterIndex = (state.keepsake.shelterIndex + 1) % ordered.length;
    pairKeepsakeShelter(ordered[state.keepsake.shelterIndex]).catch(() => undefined);
  });
}

function keepsakeCaption() {
  const { ownerName, ownerMemory, shelterPet: pet } = currentKeepsakeOptions();
  return `Celebrating ${ownerName}.${ownerMemory ? ` “${ownerMemory}”` : ""} I'm lending my spotlight to ${pet.name} (${pet.id}) at ${pet.rescue}. Demo campaign · No payment collected.`;
}

async function copyKeepsakeCaption(caption, prefix = "") {
  const manual = document.getElementById("keepsake-caption");
  const copied = await copyText(caption, "keepsake-status", prefix + "Caption copied for WhatsApp or Instagram.");
  manual.hidden = copied;
  if (!copied) {
    manual.value = caption;
    manual.focus();
    manual.select();
    setStatus("keepsake-status", prefix + "Copy the selected caption to share it.", "");
  }
}

async function handleKeepsakePhoto(file) {
  if (!file.type.startsWith("image/")) {
    throw new Error("that file is not an image");
  }
  const image = await loadImageFile(file);
  state.keepsake.ownerPhoto = image;
  renderKeepsake();
  setStatus("keepsake-status", "Photo added. Preview updated on-device.", "ok");
}

async function loadSampleKeepsakePhoto() {
  const image = await loadImageUrl(SAMPLE_PET_URL);
  document.getElementById("keepsake-photo").value = "";
  state.keepsake.ownerPhoto = image;
  renderKeepsake();
  setStatus("keepsake-status", "Sample pet photo loaded.", "ok");
  document.querySelector(".studio-grid").scrollIntoView({ block: "start" });
}

async function pairKeepsakeShelter(chosenRow = null) {
  if (state.scored.length === 0) {
    return;
  }
  const sorted = [...state.scored].sort((a, b) => b.wait100d - a.wait100d);
  const picked = chosenRow ?? sorted[state.keepsake.shelterIndex % sorted.length] ?? sorted[0];
  const idx = sorted.findIndex((entry) => entry.listing.id === picked.listing.id);
  if (idx >= 0) {
    state.keepsake.shelterIndex = idx;
  }
  const pet = picked.listing;
  state.keepsake.shelterPet = {
    ...pet,
    demo: true,
    refCode: `${pet.id}-SPOT`,
    carePurpose: pet.carePurpose,
  };
  try {
    state.keepsake.shelterImg = await loadImageUrl(pet.photoFile);
  } catch {
    state.keepsake.shelterImg = null;
  }
  const pairing = document.getElementById("keepsake-pairing");
  if (pairing) {
    pairing.textContent = `Paired with ${pet.name} (${pet.id}) at ${pet.rescue} — wait outlook: ${formatRiskPlainLanguage(
      picked.wait100d,
    )}.`;
  }
  renderKeepsake();
}

function currentKeepsakeOptions() {
  const ownerName = document.getElementById("keepsake-name")?.value || "Your pet";
  const ownerMemory = (document.getElementById("keepsake-memory")?.value || "").slice(0, 120);
  return {
    ownerPhoto: state.keepsake.ownerPhoto,
    ownerName,
    ownerMemory,
    shelterPet: state.keepsake.shelterPet,
    shelterPhoto: state.keepsake.shelterImg,
    template: state.keepsake.template,
    format: state.keepsake.format,
    currency: state.currency,
  };
}

function renderKeepsake() {
  const canvas = document.getElementById("keepsake-canvas");
  if (!canvas || typeof canvas.getContext !== "function") {
    return null;
  }
  try {
    const result = renderKeepsakeCard(canvas, currentKeepsakeOptions());
    state.keepsake.result = result;
    const ready = Boolean(state.keepsake.shelterPet && state.keepsake.ownerPhoto);
    document.getElementById("keepsake-caption").hidden = true;
    document.getElementById("keepsake-copy").disabled = !state.keepsake.shelterPet;
    document.getElementById("keepsake-share").disabled = !ready;
    document.getElementById("keepsake-download").disabled = !ready;
    return result;
  } catch (error) {
    setStatus("keepsake-status", `Preview failed: ${error.message}`, "error");
    return null;
  }
}

async function shareKeepsake() {
  const canvas = document.getElementById("keepsake-canvas");
  const caption = keepsakeCaption();
  const blob = await new Promise((resolve) => canvas.toBlob(resolve, "image/png"));
  const status = await shareOrSaveKeepsake(blob, caption, {
    navigator,
    download: downloadBlob,
    copy: (text) => copyKeepsakeCaption(text, "PNG downloaded. "),
  });
  if (status === "shared") setStatus("keepsake-status", "Shared via your device.", "ok");
  if (status === "cancelled") setStatus("keepsake-status", "Share cancelled.", "");
}

/* -------------------------------------------------------------------------- */
/* Tab 1 — Spotlight Gallery + Queue + Support dialog                          */
/* -------------------------------------------------------------------------- */

function bindViewToggle() {
  const cards = document.getElementById("view-cards");
  const table = document.getElementById("view-table");
  if (!cards || !table) {
    return;
  }
  cards.addEventListener("click", () => setQueueView("cards"));
  table.addEventListener("click", () => setQueueView("table"));
  document.getElementById("queue-controls").addEventListener("submit", (event) => event.preventDefault());
  document.getElementById("queue-sort").addEventListener("change", () => {
    renderQueue();
    renderGallery();
  });
  const pool = document.getElementById("pool-amount");
  pool.addEventListener("input", () => {
    if (!pool.value || !pool.validity.valid) {
      pool.setAttribute("aria-invalid", "true");
      setStatus("pledge-status", "Choose a pool between 50 and 50,000 USD in steps of 50.", "error");
      return;
    }
    pool.removeAttribute("aria-invalid");
    setStatus("pledge-status", "", "");
    renderQueue();
  });
}

function setQueueView(view) {
  const cards = document.getElementById("view-cards");
  const table = document.getElementById("view-table");
  const gallery = document.getElementById("spotlight-gallery");
  const tableShell = document.getElementById("queue-table-shell");
  const showTable = view === "table";
  cards?.setAttribute("aria-pressed", showTable ? "false" : "true");
  table?.setAttribute("aria-pressed", showTable ? "true" : "false");
  if (gallery) {
    gallery.hidden = showTable;
  }
  if (tableShell) {
    tableShell.hidden = !showTable;
  }
}

let supportReturnFocus = null;

function bindSupportDialog() {
  const dialog = document.getElementById("support-dialog");
  if (!dialog) {
    return;
  }
  const close = document.getElementById("support-close");
  close?.addEventListener("click", () => dialog.close());
  dialog.addEventListener("close", () => {
    if (supportReturnFocus?.isConnected) {
      supportReturnFocus.focus({ preventScroll: true });
    }
    supportReturnFocus = null;
  });
  dialog.addEventListener("keydown", (event) => {
    if (event.key === "Escape" && dialog.open) {
      event.preventDefault();
      dialog.close();
    }
  });
  // Modern Web Guidance light-dismiss fallback for browsers without closedby support.
  if (typeof HTMLDialogElement !== "undefined" && !("closedBy" in HTMLDialogElement.prototype)) {
    const outside = (e) => {
      const r = dialog.getBoundingClientRect();
      return e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom;
    };
    let pressedOutside = false;
    dialog.addEventListener("pointerdown", (event) => {
      pressedOutside = outside(event);
    });
    dialog.addEventListener("pointerup", (event) => {
      if (pressedOutside && outside(event)) {
        dialog.close();
      }
      pressedOutside = false;
    });
  }
  const copyRef = document.getElementById("support-copy-ref");
  copyRef?.addEventListener("click", () => {
    const code = document.getElementById("support-ref-code")?.textContent ?? "";
    copyText(code, "support-status", "Reference code copied.");
  });
  const ics = document.getElementById("support-ics");
  ics?.addEventListener("click", () => {
    const pet = state.selectedSupport;
    if (!pet) {
      return;
    }
    const campaignUrl = `${globalThis.location.origin}${globalThis.location.pathname}#card=${encodeCardHash(
      cardFromListing(pet),
    )}`;
    const content = buildMonthlyReminderIcs(pet, pet.rescue, campaignUrl);
    downloadBlob(`${pet.id}-monthly-reminder.ics`, new Blob([content], { type: "text/calendar" }));
    setStatus("support-status", "Monthly reminder .ics downloaded (6 monthly check-ins).", "ok");
  });
  const continueButton = document.getElementById("support-continue");
  continueButton?.addEventListener("click", () => {
    const pet = state.selectedSupport;
    if (!pet) {
      return;
    }
    const confirm = document.getElementById("support-confirm");
    if (confirm) {
      confirm.hidden = false;
      confirm.textContent = `Demo campaign · No payment collected. In a live pilot, this button opens only the shelter's own allowlisted donation page for ${pet.name} (${pet.id}) at ${pet.rescue}, with reference code ${pet.id}-SPOT. This demo does not navigate and collects nothing.`;
    }
    setStatus("support-status", "Demo confirmation shown — no payment collected.", "ok");
  });
}

function cardFromListing(pet) {
  return {
    name: pet.name,
    species: pet.speciesLabel ?? (pet.Type === 2 ? "Cat" : "Dog"),
    breed: pet.breedLabel ?? "",
    ageMonths: pet.Age,
    state: stateName(pet.State),
    story: pet.Description,
    careGoalRm: pet.careGoalRm,
    carePurpose: pet.carePurpose,
    refCode: `${pet.id}-SPOT`,
    wait100d: pet.plainWait100d,
  };
}

function stateName(code) {
  const found = STATE_CATALOG.find((entry) => entry.id === Number(code));
  return found ? found.name : "";
}

function openSupportDialog(scoredRow) {
  const dialog = document.getElementById("support-dialog");
  if (!dialog) {
    return;
  }
  supportReturnFocus = document.activeElement instanceof HTMLElement ? document.activeElement : null;
  state.selectedSupport = scoredRow.listing;
  state.supportClicks += 1;
  renderSupportDialog(scoredRow.listing);
  renderBankComparison();
  if (typeof dialog.showModal === "function") {
    if (!dialog.open) {
      dialog.showModal();
    }
  } else {
    dialog.setAttribute("open", "");
  }
}

function renderSupportDialog(pet) {
  const row = state.scored.find((entry) => entry.listing.id === pet.id);
  const setText = (id, text) => {
    const node = document.getElementById(id);
    if (node) {
      node.textContent = text;
    }
  };
  setText("support-title", `Share a second look for ${pet.name}`);
  setText("support-pet-name", `${pet.name} · ${pet.speciesLabel ?? ""} · ${pet.breedLabel ?? ""}`);
  setText(
    "support-pet-meta",
    `${pet.rescue} · ${pet.city} · in care ${pet.intakeDays} days · last confirmed ${pet.lastConfirmedDate}`,
  );
  setText("support-pet-outlook", row ? formatRiskPlainLanguage(row.wait100d) : "Outlook unavailable");
  setText(
    "support-pet-goal",
    `Concrete care goal: ${formatMoney(pet.careGoalRm)} for ${pet.carePurpose}.`,
  );
  setText("support-ref-code", `${pet.id}-SPOT`);
  // Only the bundled fictional listings have a QR. Never encode shared card data.
  const qr = document.getElementById("support-ref-qr");
  const qrFrame = document.getElementById("support-qr-frame");
  if (qr) {
    qr.hidden = !pet.demoOnly || !/^SB-00(?:0[1-9]|1[0-2])$/.test(pet.id);
    if (qrFrame) qrFrame.hidden = qr.hidden;
    if (qr.hidden) qr.removeAttribute("src");
    else qr.src = `assets/references/${pet.id}.svg`;
  }
  setText(
    "support-handoff",
    `In a pilot, the shelter would match ${pet.id}-SPOT to an entry on its own bank statement.`,
  );
  const confirm = document.getElementById("support-confirm");
  if (confirm) {
    confirm.hidden = true;
    confirm.textContent = "";
  }
  setText("support-status", "");
  setStatus("support-status", "", undefined);
}

// Native lazy loading may still fetch two rows of portraits on desktop
// before a supporter has scrolled past the card editor.
const galleryObserver = typeof IntersectionObserver === "function"
  ? new IntersectionObserver((entries, observer) => {
      for (const { target, isIntersecting } of entries) {
        if (!isIntersecting) continue;
        target.src = target.dataset.photo;
        observer.unobserve(target);
      }
    }, { rootMargin: "240px 0px" })
  : null;

function renderGallery() {
  const gallery = document.getElementById("spotlight-gallery");
  if (!gallery) {
    return;
  }
  galleryObserver?.disconnect();
  gallery.replaceChildren();
  const rows = sortedScored();
  for (const row of rows) {
    const listing = row.listing;
    const card = document.createElement("article");
    card.className = "spotlight-card";

    const media = document.createElement("div");
    media.className = "spotlight-media";
    const img = document.createElement("img");
    if (galleryObserver) {
      img.dataset.photo = listing.photoFile;
      galleryObserver.observe(img);
    } else {
      img.src = listing.photoFile;
    }
    img.alt = `Portrait of ${listing.name}, a fictional demo ${listing.speciesLabel?.toLowerCase() ?? "pet"}`;
    img.loading = "lazy";
    img.width = 480;
    img.height = 480;
    media.append(img);
    const demoPill = document.createElement("p");
    demoPill.className = "demo-pill";
    demoPill.textContent = "Demo campaign · No payment collected";
    media.append(demoPill);
    card.append(media);

    const body = document.createElement("div");
    body.className = "spotlight-body";
    const name = document.createElement("h3");
    name.textContent = `${listing.name}`;
    const meta = document.createElement("p");
    meta.className = "help";
    meta.textContent = `${listing.speciesLabel} · ${listing.breedLabel} · ${listing.city} · ${listing.intakeDays} days in care`;
    const rescue = document.createElement("p");
    rescue.className = "help";
    rescue.textContent = listing.rescue;

    const outlook = document.createElement("p");
    outlook.className = "outlook";
    outlook.dataset.tier = row.wait100d >= 0.45 ? "high" : row.wait100d >= 0.25 ? "mid" : "low";
    outlook.textContent = formatRiskPlainLanguage(row.wait100d);

    const goal = document.createElement("p");
    goal.className = "care-goal";
    goal.textContent = `${formatMoney(listing.careGoalRm)} · ${listing.carePurpose}`;

    const provenance = document.createElement("p");
    provenance.className = "provenance-pill";
    provenance.textContent = row.provenance;

    const actions = document.createElement("div");
    actions.className = "card-actions";
    const button = document.createElement("button");
    button.type = "button";
    button.className = "primary";
    button.textContent = "Support / Share";
    button.setAttribute("aria-label", `Support or share ${listing.name}`);
    button.addEventListener("click", () => openSupportDialog(row));

    const pairButton = document.createElement("button");
    pairButton.type = "button";
    pairButton.className = "quiet-btn";
    pairButton.textContent = "Pair card";
    pairButton.setAttribute("aria-label", `Pair ${listing.name} in Keepsake Studio`);
    pairButton.addEventListener("click", () => {
      pairKeepsakeShelter(row).then(() => {
        setStatus("keepsake-status", `Keepsake paired with ${listing.name}.`, "ok");
        document.querySelector(".studio-grid")?.scrollIntoView({ behavior: "smooth", block: "start" });
      });
    });

    actions.append(button, pairButton);
    body.append(name, meta, rescue, outlook, goal, provenance, actions);
    card.append(body);
    gallery.append(card);
  }
}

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
    const precomputed = listing.precomputedVision ?? {};
    const visualRisk = Number.isFinite(precomputed.visualWaitRisk) ? precomputed.visualWaitRisk : null;
    const fused = fuseListingRisks(summary.risk, visualRisk, visualRisk !== null, state.meta);
    scored.push({
      listing,
      summary,
      pawpularity: Number.isFinite(precomputed.pawpularity) ? precomputed.pawpularity : null,
      visualWaitRisk: visualRisk,
      wait100d: fused.wait100d,
      wait30d: fused.wait30d,
      provenance: visualRisk !== null ? "Precomputed int8 photo" : "Tabular coefficients",
    });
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
      return (a.pawpularity ?? 50) - (b.pawpularity ?? 50);
    }
    return b.wait100d - a.wait100d;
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
      risk: row.wait100d,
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
    tr.append(cell("", formatRiskPlainLanguage(row.wait100d), "Long-wait outlook"));
    tr.append(cell("", row.provenance, "Photo provenance"));
    tr.append(cell("numeric", `${Math.round(Number(row.listing.medicalNeed ?? 0) * 100)}%`, "Medical need"));
    tr.append(cell("numeric", formatMoney(rmFromUsd(share?.amountUsd ?? 0)), "Suggested preview"));

    const supportCell = document.createElement("td");
    supportCell.dataset.label = "Support";
    const button = document.createElement("button");
    button.type = "button";
    button.textContent = "Support / Share";
    button.addEventListener("click", () => openSupportDialog(row));
    supportCell.append(button);
    tr.append(supportCell);

    body.append(tr);
  });

  renderAllocationSummary(allocation);
  const status = document.getElementById("queue-status");
  if (status) {
    status.textContent = `${rows.length} fictional listings scored with local adoption coefficients and precomputed int8 photo scores.`;
    status.dataset.tone = "ok";
  }
}

function rmFromUsd(usd) {
  return Number(usd) * USD_RATE;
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

function summaryItem(label, value, { className = "", tone = "" } = {}) {
  const wrapper = document.createElement("div");
  if (className) {
    wrapper.className = className;
  }
  if (tone) {
    wrapper.dataset.tone = tone;
  }
  const dt = document.createElement("dt");
  dt.textContent = label;
  const dd = document.createElement("dd");
  dd.textContent = value;
  wrapper.append(dt, dd);
  return wrapper;
}

function renderAllocationSummary(allocation) {
  const target = document.getElementById("allocation-summary");
  if (!target) {
    return;
  }
  target.replaceChildren(
    summaryItem("Sponsor pool", formatMoney(rmFromUsd(allocation.poolAmount))),
    summaryItem("Allocated", formatMoney(rmFromUsd(allocation.allocatedUsd))),
    summaryItem("Unallocated", formatMoney(rmFromUsd(allocation.unallocatedUsd))),
    summaryItem("Per-pet cap", formatMoney(rmFromUsd(allocation.perPetCapUsd))),
    summaryItem("Largest preview", formatMoney(rmFromUsd(allocation.allocations[0]?.amountUsd ?? 0))),
  );
}

/* -------------------------------------------------------------------------- */
/* Hash card banner                                                            */
/* -------------------------------------------------------------------------- */

async function maybeLoadHashCard() {
  const hash = globalThis.location?.hash ?? "";
  const banner = document.getElementById("card-banner");
  if (!hash.includes("card=")) {
    if (banner) {
      banner.hidden = true;
    }
    return;
  }
  const queue = document.getElementById("tab-queue");
  if (queue.getAttribute("aria-selected") !== "true") queue.click();
  const card = decodeCardHash(hash);
  if (!card) {
    if (banner) {
      banner.hidden = false;
      setTextById("card-banner-title", "Shared spotlight link ignored");
      setTextById(
        "card-banner-text",
        "This #card= link was malformed or contained fields that are not allowed. Payment destinations are never read from links.",
      );
    }
    return;
  }
  if (banner) {
    banner.hidden = false;
    banner.scrollIntoView({ block: "nearest" });
    setTextById("card-banner-title", `Shared spotlight preview · ${card.name ?? "Shelter pet"}`);
    const bits = [];
    if (card.species) bits.push(card.species);
    if (card.breed) bits.push(card.breed);
    if (card.ageMonths !== undefined) bits.push(`${card.ageMonths} months old`);
    if (card.state) bits.push(card.state);
    if (card.careGoalRm !== undefined) {
      bits.push(`care goal ${formatMoney(card.careGoalRm)}`);
    }
    const summary = `${bits.join(" · ")}${card.refCode ? ` · ref ${card.refCode}` : ""}${
      card.story ? ` — ${card.story}` : ""
    }`;
    setTextById(
      "card-banner-text",
      `${summary} Demo campaign · No payment collected. ${card.carePurpose ? `Purpose: ${card.carePurpose}.` : ""}`,
    );
  }
}

function setTextById(id, text) {
  const node = document.getElementById(id);
  if (node) {
    node.textContent = text;
  }
}

/* -------------------------------------------------------------------------- */
/* Tab 2 — Catalogues, intake form, live scrub audit                           */
/* -------------------------------------------------------------------------- */

function populateCatalogs() {
  const speciesSelect = document.getElementById("f-type");
  const breed1 = document.getElementById("f-breed1");
  const breed2 = document.getElementById("f-breed2");
  const stateSelect = document.getElementById("f-state");
  const swatches = document.getElementById("color-swatches");
  const search = document.getElementById("breed-search");

  const fillBreeds = () => {
    const species = speciesSelect?.value === "2" ? "Cat" : "Dog";
    state.studio.species = species;
    const query = (search?.value ?? "").trim().toLowerCase();
    const options = BREED_CATALOG.filter(
      (entry) => entry.species === species && (!query || entry.name.toLowerCase().includes(query)),
    );
    const list = options.length > 0 ? options : BREED_CATALOG.filter((entry) => entry.species === species);
    if (breed1) {
      const previous = Number(breed1.value || state.studio.breed1);
      breed1.replaceChildren();
      for (const entry of list) {
        const option = document.createElement("option");
        option.value = String(entry.id);
        option.textContent = entry.name;
        breed1.append(option);
      }
      if (list.some((entry) => entry.id === previous)) {
        breed1.value = String(previous);
      }
      state.studio.breed1 = Number(breed1.value);
    }
    if (breed2) {
      const previous = Number(breed2.value || 0);
      breed2.replaceChildren();
      const single = document.createElement("option");
      single.value = "0";
      single.textContent = "Single breed";
      breed2.append(single);
      for (const entry of BREED_CATALOG.filter((entry) => entry.species === species)) {
        const option = document.createElement("option");
        option.value = String(entry.id);
        option.textContent = entry.name;
        breed2.append(option);
      }
      breed2.value = BREED_CATALOG.some((entry) => entry.species === species && entry.id === previous)
        ? String(previous)
        : "0";
      state.studio.breed2 = Number(breed2.value);
    }
  };

  if (stateSelect) {
    stateSelect.replaceChildren();
    for (const entry of STATE_CATALOG) {
      const option = document.createElement("option");
      option.value = String(entry.id);
      option.textContent = entry.name;
      stateSelect.append(option);
    }
    stateSelect.value = "41326";
  }

  if (swatches) {
    swatches.replaceChildren();
    for (const entry of COLOR_CATALOG) {
      const button = document.createElement("button");
      button.type = "button";
      button.className = "swatch";
      button.setAttribute("role", "radio");
      button.setAttribute("aria-checked", entry.id === state.studio.color1 ? "true" : "false");
      button.dataset.colorId = String(entry.id);
      const dot = document.createElement("span");
      dot.className = "swatch-dot";
      dot.style.backgroundColor = entry.hex;
      dot.style.setProperty("--swatch", entry.hex);
      const label = document.createElement("span");
      label.textContent = entry.name;
      button.append(dot, label);
      button.addEventListener("click", () => {
        state.studio.color1 = entry.id;
        for (const candidate of swatches.querySelectorAll(".swatch")) {
          candidate.setAttribute(
            "aria-checked",
            candidate.dataset.colorId === String(entry.id) ? "true" : "false",
          );
        }
      });
      swatches.append(button);
    }
  }

  speciesSelect?.addEventListener("change", fillBreeds);
  search?.addEventListener("input", fillBreeds);
  breed1?.addEventListener("change", () => {
    state.studio.breed1 = Number(breed1.value);
  });
  breed2?.addEventListener("change", () => {
    state.studio.breed2 = Number(breed2.value);
  });
  fillBreeds();
}

function bindDescriptionAudit() {
  const textarea = document.getElementById("f-description");
  if (!textarea) {
    return;
  }
  const update = () => {
    const audit = describeText(textarea.value, state.meta?.leak_blocklist ?? LEAK_BLOCKLIST);
    const node = document.getElementById("scrub-audit");
    if (!node) {
      return;
    }
    node.textContent = audit.flagged
      ? `TextLeakScrubber: removed ${audit.removed.join(", ")} · clean copy is ${audit.desc_len_clean} chars / ${audit.desc_word_count} words.`
      : `TextLeakScrubber: clean · ${audit.desc_len_clean} chars / ${audit.desc_word_count} words.`;
    node.dataset.tone = audit.flagged ? "error" : "ok";
  };
  textarea.addEventListener("input", update);
  update();
}

function bindStudio() {
  const form = document.getElementById("diagnostic-form");
  form?.addEventListener("submit", (event) => {
    event.preventDefault();
    runDiagnostic().catch((error) =>
      setStatus("diagnostic-status", `Diagnostic failed: ${error.message}`, "error"),
    );
  });

  const photoInput = document.getElementById("photo-input");
  photoInput?.addEventListener("change", () => {
    const files = Array.from(photoInput.files ?? []);
    addCandidateFiles(files).catch((error) =>
      setStatus("diagnostic-status", `Could not read that image: ${error.message}`, "error"),
    );
  });

  const dropzone = document.getElementById("photo-dropzone");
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
      const files = Array.from(event.dataTransfer?.files ?? []);
      addCandidateFiles(files).catch((error) =>
        setStatus("diagnostic-status", `Could not read that image: ${error.message}`, "error"),
      );
    });
  }

  document.getElementById("clear-photos").addEventListener("click", () => {
    state.studio.candidates = [];
    photoInput.value = "";
    renderCandidates();
    evaluateCandidates();
    setStatus("vision-latency", "", "");
    setStatus("diagnostic-status", "", "");
  });
  document.getElementById("load-sample-dim")?.addEventListener("click", () => {
    loadSampleDimPhoto().catch((error) =>
      setStatus("diagnostic-status", `Could not load sample photo: ${error.message}`, "error"),
    );
  });
  document.getElementById("run-live-vision")?.addEventListener("click", () => {
    runLiveVision().catch((error) =>
      setStatus("vision-latency", `Live vision failed: ${error.message}`, "error"),
    );
  });
  document.getElementById("auto-enhance")?.addEventListener("click", () => {
    runAutoEnhance().catch((error) =>
      setStatus("enhance-status", `Auto-enhance failed: ${error.message}`, "error"),
    );
  });
  document.getElementById("download-enhanced")?.addEventListener("click", () => {
    if (!state.studio.enhancedDataUrl) {
      setStatus("enhance-status", "Run conservative auto-enhance first.", "error");
      return;
    }
    downloadDataUrl("shelterboost-enhanced-4x5.png", state.studio.enhancedDataUrl);
    setStatus("enhance-status", "Enhanced 4:5 PNG downloaded (no EXIF metadata).", "ok");
  });
}

function formValue(id) {
  const node = document.getElementById(id);
  return node ? node.value : "";
}

function formNumber(id, fallback = 0) {
  const value = Number.parseFloat(formValue(id));
  return Number.isFinite(value) ? value : fallback;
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
  const breed1 = Number(document.getElementById("f-breed1")?.value || 0);
  if (!Number.isFinite(breed1) || breed1 < 1) {
    problems.push("Choose a primary breed.");
  }
  const stateCode = Number(document.getElementById("f-state")?.value || 0);
  if (!STATE_CATALOG.some((entry) => entry.id === stateCode)) {
    problems.push("Select a valid Malaysian state.");
  }
  return problems;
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

function canvasFromImage(image) {
  const sourceWidth = image.width || image.videoWidth || 640;
  const sourceHeight = image.height || image.videoHeight || 640;
  const scale = Math.min(1, MAX_CANVAS_EDGE / Math.max(sourceWidth, sourceHeight));
  const width = Math.max(1, Math.round(sourceWidth * scale));
  const height = Math.max(1, Math.round(sourceHeight * scale));
  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  if (!ctx) {
    throw new Error("canvas 2D context unavailable in this browser");
  }
  ctx.drawImage(image, 0, 0, width, height);
  return canvas;
}

function visionTensorFromCanvas(sourceCanvas) {
  const canvas224 = document.createElement("canvas");
  canvas224.width = 224;
  canvas224.height = 224;
  const ctx = canvas224.getContext("2d", { willReadFrequently: true });
  if (!ctx) {
    return null;
  }
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = "high";
  ctx.drawImage(sourceCanvas, 0, 0, 224, 224);
  const data = ctx.getImageData(0, 0, 224, 224);
  return rgbaToNchwFloat32(data.data, 224, 224, 224);
}

async function analyzeCanvas(sourceCanvas, label, registerDuplicate = true) {
  const ctx = sourceCanvas.getContext("2d", { willReadFrequently: true });
  const data = ctx.getImageData(0, 0, sourceCanvas.width, sourceCanvas.height);
  const metrics = extractImageMetricsFromRgba(data.data, sourceCanvas.width, sourceCanvas.height);
  const gray = gray64FromRgba(data.data, sourceCanvas.width, sourceCanvas.height);
  const pHash = computeDctPhash(gray);
  let duplicate = false;
  let distance = null;
  if (registerDuplicate) {
    const registration = state.ledger.registerImage({
      sessionId: state.sessionId,
      pHash,
      timestamp: state.trustClock,
    });
    duplicate = registration.duplicate;
    distance = registration.distance;
    state.trustClock += 250;
  } else {
    const existing = state.imageHashes.find((entry) => entry.pHash === pHash);
    duplicate = Boolean(existing);
  }
  const visionTensor = visionTensorFromCanvas(sourceCanvas);
  let visionOut = visionTensor ? await runVisionModel(visionTensor) : null;
  if (!visionOut) {
    visionOut = pawFallbackFromMetrics(metrics);
  }
  return {
    label,
    canvas: sourceCanvas,
    metrics,
    pHash,
    duplicate,
    distance,
    pawFlags: autoPawFlags(metrics),
    visionTensor,
    pawpularity: visionOut.pawpularity,
    visualWaitRisk: visionOut.visualWaitRisk,
    usedVisionOnnx: Boolean(visionOut.usedVisionOnnx),
    latencyMs: visionOut.latencyMs ?? 0,
  };
}

async function ensureVisionForStudio() {
  if (visionAvailable()) {
    return true;
  }
  setStatus("vision-latency", `Loading ${visionDescription()}…`, "loading");
  await ensureVisionSession();
  return visionAvailable();
}

async function addCandidateFiles(files) {
  if (!files || files.length === 0) {
    return;
  }
  for (const file of files) {
    if (state.studio.candidates.length >= COVER_MAX) {
      setStatus("vision-latency", `Cover picker accepts at most ${COVER_MAX} photos.`, "error");
      break;
    }
    if (!file.type.startsWith("image/")) {
      setStatus("vision-latency", "That file is not an image.", "error");
      continue;
    }
    await ensureVisionForStudio();
    const image = await loadImageFile(file);
    const canvas = canvasFromImage(image);
    const candidate = await analyzeCanvas(
      canvas,
      file.name || `Photo ${state.studio.candidates.length + 1}`,
    );
    pushCandidate(candidate);
  }
  renderCandidates();
}

async function loadSampleDimPhoto() {
  if (state.studio.candidates.length >= COVER_MAX) {
    setStatus("vision-latency", `Cover picker accepts at most ${COVER_MAX} photos.`, "error");
    return;
  }
  await ensureVisionForStudio();
  const image = await loadImageUrl(SAMPLE_DIM_URL);
  const canvas = canvasFromImage(image);
  const candidate = await analyzeCanvas(canvas, "Sample dim intake photo");
  pushCandidate(candidate);
  renderCandidates();
  document.getElementById("vision-latency").scrollIntoView({ block: "start" });
  setStatus("diagnostic-status", "Sample dim intake photo scored on-device.", "ok");
}

function pushCandidate(candidate) {
  if (state.studio.candidates.length >= COVER_MAX) return;
  state.studio.candidates.push(candidate);
  state.imageHashes.unshift({
    pHash: candidate.pHash,
    metrics: candidate.metrics,
    duplicate: candidate.duplicate,
    distance: candidate.distance,
    pawFlags: candidate.pawFlags,
    name: candidate.label,
  });
  state.imageHashes = state.imageHashes.slice(0, 8);
  renderTrust();
  evaluateCandidates();
}

function renderCandidates() {
  const target = document.getElementById("cover-candidates");
  if (!target) {
    return;
  }
  target.replaceChildren();
  state.studio.candidates.forEach((candidate, index) => {
    const card = document.createElement("div");
    card.className = `candidate-card${candidate.duplicate ? " is-duplicate" : ""}`;
    const heading = document.createElement("h4");
    heading.textContent = `${index + 1}. ${candidate.label}`;
    const thumb = document.createElement("canvas");
    const maxThumb = 220;
    const scale = Math.min(1, maxThumb / Math.max(candidate.canvas.width, candidate.canvas.height));
    thumb.width = Math.max(1, Math.round(candidate.canvas.width * scale));
    thumb.height = Math.max(1, Math.round(candidate.canvas.height * scale));
    const thumbCtx = thumb.getContext("2d");
    if (thumbCtx) {
      thumbCtx.drawImage(candidate.canvas, 0, 0, thumb.width, thumb.height);
    }
    const score = document.createElement("p");
    score.className = "metric";
    score.textContent = `${candidate.pawpularity.toFixed(1)} / 100`;
    const meter = document.createElement("div");
    meter.className = "score-meter";
    meter.setAttribute("aria-hidden", "true");
    const meterFill = document.createElement("div");
    meterFill.className = "score-meter-fill";
    meterFill.style.width = `${Math.max(4, Math.min(100, candidate.pawpularity)).toFixed(1)}%`;
    meter.append(meterFill);
    const pills = document.createElement("div");
    pills.className = "meta-pills";
    const enginePill = document.createElement("span");
    enginePill.className = candidate.usedVisionOnnx ? "pill pill-low" : "pill pill-mid";
    enginePill.textContent = candidate.usedVisionOnnx
      ? `WASM ONNX · ${candidate.latencyMs.toFixed(0)} ms`
      : "Offline fallback";
    const dupPill = document.createElement("span");
    dupPill.className = candidate.duplicate ? "pill pill-high" : "pill pill-low";
    dupPill.textContent = candidate.duplicate ? "Near-duplicate" : "Unique pHash";
    pills.append(enginePill, dupPill);
    const lines = document.createElement("ul");
    lines.className = "tips";
    const provenance = document.createElement("li");
    provenance.textContent = candidate.usedVisionOnnx
      ? `Live WASM Vision ONNX · ${candidate.latencyMs.toFixed(1)} ms inference`
      : `${COMPOSITION_HEURISTIC_LABEL} · composition fallback`;
    const hashLine = document.createElement("li");
    hashLine.textContent = `64-bit DCT pHash ${candidate.pHash}${
      candidate.duplicate
        ? ` · duplicate (Hamming ${candidate.distance ?? 0} <= ${PHASH_HAMMING_THRESHOLD})`
        : " · unique in this session"
    }`;
    const comp = document.createElement("li");
    comp.textContent = `Luma ${candidate.metrics.photo_brightness.toFixed(2)} · contrast ${candidate.metrics.photo_contrast.toFixed(
      2,
    )} · sharpness ${candidate.metrics.photo_sharpness.toFixed(2)}`;
    lines.append(provenance, hashLine, comp);
    card.append(heading, thumb, score, meter, pills, lines);
    target.append(card);
  });
}

function evaluateCandidates() {
  const resultNode = document.getElementById("cover-result");
  const empty = state.studio.candidates.length === 0;
  document.getElementById("enhance-actions").hidden = empty;
  document.getElementById("clear-photos").hidden = empty;
  document.getElementById("download-enhanced").disabled = true;
  document.getElementById("enhance-result").hidden = true;
  state.studio.enhancedDataUrl = null;
  setStatus("enhance-status", "", "");
  if (state.studio.candidates.length === 0) {
    if (resultNode) {
      resultNode.textContent = "";
    }
    state.studio.winnerIndex = -1;
    return;
  }
  const evaluation = evaluateCoverCandidates(
    state.studio.candidates.map((candidate, index) => ({
      pawpularity: candidate.pawpularity,
      label: `Photo ${index + 1} (${candidate.label})`,
    })),
    COVER_TIE_THRESHOLD,
  );
  state.studio.winnerIndex = evaluation.winnerIndex;
  if (resultNode) {
    resultNode.textContent = evaluation.summary;
    resultNode.dataset.tone = evaluation.tooCloseToCall ? "" : "ok";
  }
  const latencyNode = document.getElementById("vision-latency");
  if (latencyNode) {
    const latest = state.studio.candidates[state.studio.candidates.length - 1];
    latencyNode.textContent = latest.usedVisionOnnx
      ? `Live WASM Vision ONNX ran in ${latest.latencyMs.toFixed(1)} ms (${visionDescription()} · 224×224).`
      : `${COMPOSITION_HEURISTIC_LABEL} in use — ONNX runtime unavailable.`;
    latencyNode.dataset.tone = latest.usedVisionOnnx ? "ok" : "error";
  }
}

async function refreshCandidatesWithVision() {
  if (!visionAvailable()) {
    return;
  }
  let changed = false;
  for (let i = 0; i < state.studio.candidates.length; i += 1) {
    const candidate = state.studio.candidates[i];
    if (!candidate.usedVisionOnnx && candidate.visionTensor) {
      const out = await runVisionModel(candidate.visionTensor);
      if (out) {
        candidate.pawpularity = out.pawpularity;
        candidate.visualWaitRisk = out.visualWaitRisk;
        candidate.usedVisionOnnx = true;
        candidate.latencyMs = out.latencyMs;
        changed = true;
      }
    }
  }
  if (changed) {
    renderCandidates();
    evaluateCandidates();
  }
}

async function runLiveVision() {
  if (state.studio.candidates.length === 0) {
    await loadSampleDimPhoto();
    return;
  }
  if (!visionAvailable()) {
    await ensureVisionSession();
  }
  if (!visionAvailable()) {
    setStatus(
      "vision-latency",
      `${COMPOSITION_HEURISTIC_LABEL} — onnxruntime-web could not load; rebuild a tensor score is unavailable.`,
      "error",
    );
    return;
  }
  for (const candidate of state.studio.candidates) {
    if (!candidate.visionTensor) {
      candidate.visionTensor = visionTensorFromCanvas(candidate.canvas);
    }
    const out = await runVisionModel(candidate.visionTensor);
    if (out) {
      candidate.pawpularity = out.pawpularity;
      candidate.visualWaitRisk = out.visualWaitRisk;
      candidate.usedVisionOnnx = true;
      candidate.latencyMs = out.latencyMs;
    }
  }
  renderCandidates();
  evaluateCandidates();
  setStatus("vision-latency", "Live WASM Vision ONNX re-scored all candidate photos.", "ok");
}

async function runAutoEnhance() {
  if (state.studio.candidates.length === 0) {
    setStatus("enhance-status", "Load or drop a photo first.", "error");
    return;
  }
  const index =
    state.studio.winnerIndex >= 0 ? state.studio.winnerIndex : state.studio.candidates.length - 1;
  const source = state.studio.candidates[index];
  if (!source) {
    setStatus("enhance-status", "No candidate photo available.", "error");
    return;
  }
  const enhance = applyConservativeAutoEnhance(source.canvas);

  const before = source.pawpularity;
  const enhancedTensor = visionTensorFromCanvas(enhance.canvas);
  let afterOut = enhancedTensor ? await runVisionModel(enhancedTensor) : null;
  const afterUsedVision = Boolean(afterOut?.usedVisionOnnx);
  if (!afterOut) {
    const ctx = enhance.canvas.getContext("2d", { willReadFrequently: true });
    const data = ctx.getImageData(0, 0, enhance.canvas.width, enhance.canvas.height);
    const metrics = extractImageMetricsFromRgba(data.data, enhance.canvas.width, enhance.canvas.height);
    afterOut = pawFallbackFromMetrics(metrics);
  }
  if (source !== selectedCandidate()) return;
  state.studio.enhancedDataUrl = enhance.canvas.toDataURL("image/png");
  const after = afterOut.pawpularity;
  const delta = after - before;
  let shiftLabel = "Neutral shift";
  if (Math.abs(delta) < COVER_TIE_THRESHOLD) {
    shiftLabel = `Neutral shift (below the ${COVER_TIE_THRESHOLD}-point tie threshold)`;
  } else if (delta > 0) {
    shiftLabel = "Positive shift";
  } else {
    shiftLabel = "Negative shift";
  }

  const target = document.getElementById("enhance-result");
  if (target) {
    target.hidden = false;
    target.replaceChildren();
    const heading = document.createElement("h3");
    heading.textContent = source.usedVisionOnnx && afterUsedVision
      ? "Before and after · live WASM Vision ONNX"
      : "Before and after · composition estimate";
    const comparison = document.createElement("div");
    comparison.className = "photo-comparison";
    for (const [label, canvas, score] of [
      ["Before", source.canvas, before],
      ["After", enhance.canvas, after],
    ]) {
      const figure = document.createElement("figure");
      const caption = document.createElement("figcaption");
      caption.textContent = `${label}: ${score.toFixed(1)} / 100`;
      canvas.setAttribute("role", "img");
      canvas.setAttribute("aria-label", label === "Before" ? "Original photo" : "Enhanced 4:5 crop");
      figure.append(canvas, caption);
      comparison.append(figure);
    }
    const deltaLine = document.createElement("p");
    deltaLine.className = "metric";
    deltaLine.dataset.tone =
      Math.abs(delta) < COVER_TIE_THRESHOLD ? "neutral" : delta > 0 ? "positive" : "negative";
    deltaLine.textContent = `${delta >= 0 ? "+" : ""}${delta.toFixed(1)} pts · ${shiftLabel}`;
    const note = document.createElement("p");
    note.className = "help";
    note.textContent =
      "This compares photo scores. Adoption impact requires a field test. Only contrast, exposure and the 4:5 crop change. Markings are preserved.";
    const metaLine = document.createElement("p");
    metaLine.className = "help";
    metaLine.textContent = `Contrast window ${enhance.contrastStretch.low}–${enhance.contrastStretch.high} · exposure ${enhance.exposureFactor.toFixed(
      2,
    )}x · mean luma ${enhance.meanLumaBefore.toFixed(3)} → ${enhance.meanLumaAfter.toFixed(3)}.`;
    target.append(heading, comparison, deltaLine, metaLine, note);
    target.scrollIntoView({ block: "nearest" });
  }
  const download = document.getElementById("download-enhanced");
  if (download) {
    download.disabled = false;
  }
  setStatus("enhance-status", "Enhanced 4:5 copy ready to download.", "ok");
}

function selectedCandidate() {
  if (state.studio.candidates.length === 0) {
    return null;
  }
  const index =
    state.studio.winnerIndex >= 0 ? state.studio.winnerIndex : state.studio.candidates.length - 1;
  return state.studio.candidates[index] ?? null;
}

async function runDiagnostic() {
  await ensureEngine();
  if (!state.meta) {
    setStatus("diagnostic-status", "Models are not loaded yet.", "error");
    return;
  }
  const problems = validateDiagnosticForm();
  if (problems.length > 0) {
    setStatus("diagnostic-status", problems.join(" "), "error");
    return;
  }
  const candidate = selectedCandidate();
  const listing = {
    name: formValue("f-name") || "Unnamed pet",
    Type: formNumber("f-type", 1),
    Age: formNumber("f-age", 12),
    Breed1: Number(document.getElementById("f-breed1")?.value || 307),
    Breed2: Number(document.getElementById("f-breed2")?.value || 0),
    Gender: formNumber("f-gender", 1),
    Color1: state.studio.color1,
    Color2: 0,
    Color3: 0,
    MaturitySize: formNumber("f-maturity", 2),
    FurLength: formNumber("f-fur", 1),
    Vaccinated: formNumber("f-vaccinated", 1),
    Dewormed: formNumber("f-dewormed", 1),
    Sterilized: formNumber("f-sterilized", 2),
    Health: formNumber("f-health", 1),
    State: Number(document.getElementById("f-state")?.value || 41326),
    Description: formValue("f-description"),
    photo_metrics: candidate?.metrics ?? undefined,
    paw_flags: candidate?.pawFlags ?? undefined,
  };

  const adoptionFeatures = extractFeaturesFromListing(listing, state.meta);
  const rawAdoption = await predictAdoptionRaw(adoptionFeatures);
  const summary = summariseAdoptionPrediction(
    rawAdoption,
    state.meta.adoption_student?.risk_logistic,
    state.meta.thresholds,
  );
  const hasPhoto = Boolean(candidate);
  const visualWaitRisk = candidate?.usedVisionOnnx ? candidate.visualWaitRisk : null;
  const fused = fuseListingRisks(summary.risk, visualWaitRisk, hasPhoto, state.meta);
  const pawpularity = candidate ? candidate.pawpularity : null;
  const tips = computeCounterfactualTips(candidate?.metrics ?? {}, pawpularity ?? 50);
  const text = describeText(listing.Description, state.meta.leak_blocklist ?? LEAK_BLOCKLIST);
  const pawSource = candidate
    ? candidate.usedVisionOnnx
      ? "vision-onnx"
      : "composition-heuristic"
    : "none";

  renderDiagnostic({
    listing,
    summary,
    fused,
    pawpularity,
    visualWaitRisk,
    metrics: candidate?.metrics ?? null,
    tips,
    text,
    pawSource,
    candidate,
  });
  setStatus(
    "diagnostic-status",
    candidate
      ? candidate.usedVisionOnnx
        ? `Diagnostic complete. ${visionDescription()} scored the photo locally in ${candidate.latencyMs.toFixed(
            1,
          )} ms.`
        : `Diagnostic complete. Photo score uses ${COMPOSITION_HEURISTIC_LABEL}; upload a photo to run the ${visionSize()} INT8 vision model.`
      : state.engine.adoption
        ? "Diagnostic complete (tabular-only int8). Add a cover photo to run live vision fusion."
        : "Diagnostic complete using local tabular coefficients.",
    "ok",
  );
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

function renderDiagnostic({ listing, summary, fused, pawpularity, visualWaitRisk, metrics, tips, text, pawSource, candidate }) {
  const target = document.getElementById("diagnostic-results");
  if (!target) {
    return;
  }
  target.replaceChildren();
  const grid = document.createElement("div");
  grid.className = "result-grid";

  grid.append(
    resultCard("Calibrated fusion outlook", `${(fused.wait100d * 100).toFixed(1)}% >100d`, [
      `30-day approximation: ${(fused.wait30d * 100).toFixed(1)}% (prevalence adjustment, 49.7% base)`,
      `100-day estimate: ${(fused.wait100d * 100).toFixed(1)}% (primary target, 28.0% base)`,
      `Fusion mode: ${fused.mode} · vision used: ${fused.usedVision ? "yes" : "no"}`,
      formatRiskPlainLanguage(fused.wait100d),
    ]),
    resultCard("Adoption student", `Speed ${summary.adoptionSpeed} of 4`, [
      `Expected wait bucket: ~${summary.waitBucketDays} days`,
      `Raw expected ordinal: ${summary.expectedOrdinal.toFixed(3)}`,
      `Description scrub: ${text.flagged ? `removed ${text.removed.join(", ")}` : "clean"}`,
      `Leak flag: ${text.desc_leak_flagged === 1 ? "yes (stripped before scoring)" : "no"}`,
    ]),
    resultCard(
      pawSource === "vision-onnx"
        ? "Pawpularity · Live WASM Vision ONNX"
        : candidate
          ? COMPOSITION_HEURISTIC_LABEL
          : "Photo score · none yet",
      pawpularity !== null ? `${pawpularity.toFixed(1)} / 100` : "No photo",
      [
        candidate?.usedVisionOnnx
          ? `Live inference ${candidate.latencyMs.toFixed(1)} ms · ${visionDescription()}.`
          : candidate
            ? "Browser composition fallback over 18 photo features."
            : "Add a photo in the cover picker to run the vision student.",
        visualWaitRisk !== null
          ? `Visual wait-risk head: ${(visualWaitRisk * 100).toFixed(1)}% (photo-only CNN).`
          : "Visual wait-risk head requires a live ONNX photo tensor.",
        candidate
          ? `64-bit DCT pHash ${candidate.pHash} · ${
              candidate.duplicate ? "duplicate flagged" : "unique in this session"
            }`
          : "Duplicate guard runs when a photo is added.",
      ],
    ),
  );

  const tipsCard = document.createElement("div");
  tipsCard.className = "result-card";
  const tipsTitle = document.createElement("h3");
  tipsTitle.textContent = "Counterfactual photo coach tips";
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
      title.textContent = tip.title;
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
      resultCard("Photo composition", `${metrics.photo_brightness.toFixed(3)} luma`, [
        `Contrast ${metrics.photo_contrast.toFixed(3)}`,
        `Sharpness ${metrics.photo_sharpness.toFixed(3)}`,
        `Entropy ${metrics.photo_entropy.toFixed(3)}`,
        `Centre ratio ${metrics.photo_center_ratio.toFixed(3)}`,
        `Aspect ${metrics.photo_aspect_ratio.toFixed(3)}`,
      ]),
    );
  }

  target.append(grid);
}

/* -------------------------------------------------------------------------- */
/* Tab 2 — Batch CSV Triage & Campaign Publisher                              */
/* -------------------------------------------------------------------------- */

function sampleShelterCsv() {
  const rows = [
    ["SB-1001", "Biscuit Jr", "Dog", 84, "Mixed Breed", "Brown", "Perak", "Minor injury", "Yes", "Gentle older boy who loves slow walks and soft blankets."],
    ["SB-1002", "Mochi II", "Cat", 8, "Domestic Short Hair", "White", "Selangor", "Healthy", "Yes", "Playful kitten who naps on shoulders and chases bottle caps."],
    ["SB-1003", "Tofu II", "Dog", 40, "Mixed Breed", "Yellow", "Pulau Pinang", "Serious injury", "No", "Still learning that hands are kind; needs a patient adult home."],
    ["SB-1004", "Juniper II", "Dog", 20, "Labrador Retriever", "Gray", "Selangor", "Healthy", "Yes", "Bouncy adolescent who knows sit, down, and an enthusiastic recall."],
    ["SB-1005", "Pebble II", "Cat", 60, "Domestic Long Hair", "Golden", "Selangor", "Minor injury", "Yes", "Quiet senior who enjoys sunny windows and soft food."],
    ["SB-1006", "Nori II", "Dog", 13, "Terrier", "Black", "Pulau Pinang", "Healthy", "Yes", "Curious small dog who walks politely on a lead."],
    ["SB-1007", "Waffles II", "Dog", 110, "Mixed Breed", "Cream", "Perak", "Serious injury", "Yes", "Senior gentleman who needs daily medication and a calm corner."],
    ["SB-1008", "Saffron II", "Cat", 28, "Domestic Short Hair", "Yellow", "Selangor", "Healthy", "Yes", "Friendly cat who greets everyone at the door."],
    ["SB-1009", "Cinder II", "Cat", 48, "Domestic Short Hair", "Black", "Selangor", "Minor injury", "Yes", "Recovering well and looking for a quiet foster home."],
    ["SB-1010", "Basil II", "Dog", 32, "Beagle", "Golden", "Selangor", "Healthy", "Yes", "Food-motivated beagle who enjoys weekend enrichment."],
    ["SB-1011", "Hazel II", "Dog", 72, "Mixed Breed", "Brown", "Selangor", "Healthy", "Yes", "Calm companion who loves children and other dogs."],
    ["SB-1012", "Pickle II", "Cat", 102, "Domestic Short Hair", "White", "Selangor", "Serious injury", "Yes", "Needs a renal prescription diet and regular vet checks."],
    ["SB-1013", "Clover", "Dog", 16, "Shih Tzu", "Cream", "Johor", "Healthy", "Yes", "Fluffy lap dog who enjoys gentle brushing."],
    ["SB-1014", "Mango", "Cat", 14, "Siamese", "Cream", "Johor", "Healthy", "Yes", "Talkative Siamese who follows you room to room."],
    ["SB-1015", "Olive", "Dog", 52, "German Shepherd", "Black", "Kedah", "Minor injury", "Yes", "Loyal dog who knows basic commands and loves long sniff walks."],
    ["SB-1016", "Pip", "Cat", 5, "Tabby", "Brown", "Kedah", "Healthy", "Yes", "Tiny tabby kitten who purrs the moment you pick her up."],
    ["SB-1017", "Rusty", "Dog", 64, "Cocker Spaniel", "Golden", "Melaka", "Healthy", "Yes", "Sweet spaniel who enjoys water and gentle play."],
    ["SB-1018", "Sesame", "Cat", 36, "Calico", "White", "Melaka", "Healthy", "Yes", "Independent calico with a soft spot for chin scratches."],
    ["SB-1019", "Taro", "Dog", 96, "Husky", "Gray", "Sabah", "Minor injury", "Yes", "Older husky who still loves cool evening walks."],
    ["SB-1020", "Yuzu", "Cat", 76, "Persian", "Golden", "Sarawak", "Minor injury", "Yes", "Fluffy senior who needs daily brushing and a quiet home."],
  ];
  const header = ["id", "name", "type", "age", "breed", "color", "state", "health", "vaccinated", "description"];
  const escapeCell = (value) => {
    const text = String(value);
    return /[",\n]/.test(text) ? `"${text.replace(/"/g, '""')}"` : text;
  };
  return [header.join(",")].concat(rows.map((row) => row.map(escapeCell).join(","))).join("\n");
}

function sampleBankCsv() {
  return [
    "\uFEFFAccount Name,,,ShelterBoost Demo Rescue",
    "Account Number,,,000000000000",
    "Statement Period,,,01 Jan 2026 - 31 Jan 2026",
    "Transaction Date,Transaction Description,Debit (RM),Credit (RM),Balance (RM)",
    '02/01/2026,DUITNOW SB-0001-SPOT DEMO DONOR ONE,,RM 45.00,"1,045.00"',
    '03/01/2026,DUITNOW SB-0001-SPOT DEMO DONOR TWO,,+RM 20.00,"1,065.00"',
    '04/01/2026,SB-0003-CARE DEMO DONOR THREE,,65.00 CR,"1,130.00"',
    '05/01/2026,SB-0007-SPOT DEMO DONOR FOUR,,MYR 40.00,"1,170.00"',
    '06/01/2026,UNRELATED-REF,,15.00,"1,185.00"',
    '07/01/2026,SB-0012-CARE DEMO DONOR SIX,,37.50,"1,222.50"',
    '08/01/2026,SB-0001-SPOT SUPPLIES,12.50,,"1,210.00"',
  ].join("\n");
}

function bindBatch() {
  const csvInput = document.getElementById("csv-input");
  csvInput?.addEventListener("change", () => {
    const file = csvInput.files?.[0];
    if (file) {
      file.text()
        .then((text) => loadBatchCsv(text))
        .catch((error) => setStatus("csv-status", `Could not read CSV: ${error.message}`, "error"));
    }
  });
  document.getElementById("load-sample-csv")?.addEventListener("click", () => {
    loadBatchCsv(sampleShelterCsv()).catch((error) =>
      setStatus("csv-status", `Could not load sample CSV: ${error.message}`, "error"),
    );
  });
  const dropzone = document.getElementById("csv-dropzone");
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
        file.text()
          .then((text) => loadBatchCsv(text))
          .catch((error) => setStatus("csv-status", `Could not read CSV: ${error.message}`, "error"));
      }
    });
  }
  for (const id of ["spotlight-slots", "spotlight-rotation"]) {
    document.getElementById(id)?.addEventListener("input", () => {
      renderSpotlightBoard();
    });
  }
  document.getElementById("download-sponsor")?.addEventListener("click", () => {
    const canvas = document.getElementById("sponsor-canvas");
    if (!canvas || !state.batch.publishId) {
      setStatus("publisher-status", "Choose Publish on a pet first.", "error");
      return;
    }
    downloadDataUrl(`shelterboost-sponsor-${state.batch.publishId}.png`, canvas.toDataURL("image/png"));
    setStatus("publisher-status", "Sponsor card PNG downloaded (1080×1350, no EXIF).", "ok");
  });
  document.getElementById("export-csv")?.addEventListener("click", () => {
    if (state.batch.scored.length === 0) {
      setStatus("publisher-status", "Load a CSV first.", "error");
      return;
    }
    const rows = state.batch.scored.map((row) => ({
      id: row.row.id,
      name: row.row.name,
      species: row.row.Type === 2 ? "Cat" : "Dog",
      ageMonths: row.row.Age,
      state: stateName(row.row.State),
      description: row.row.Description,
      wait100d: row.wait100d,
      wait30dApprox: row.wait30d,
      plainOutlook: formatRiskPlainLanguage(row.wait100d),
    }));
    const csv = exportSafeCsv(rows, [
      "id",
      "name",
      "species",
      "ageMonths",
      "state",
      "description",
      "wait100d",
      "wait30dApprox",
      "plainOutlook",
    ]);
    downloadBlob("shelterboost-triage-safe.csv", new Blob([csv], { type: "text/csv" }));
    setStatus("publisher-status", "Formula-safe CSV exported.", "ok");
  });
  document.getElementById("export-json")?.addEventListener("click", () => {
    if (state.batch.scored.length === 0) {
      setStatus("publisher-status", "Load a CSV first.", "error");
      return;
    }
    const payload = {
      generatedAt: new Date().toISOString(),
      rows: state.batch.scored.map((row) => ({
        id: row.row.id,
        name: row.row.name,
        wait100d: row.wait100d,
        wait30dApprox: row.wait30d,
        outlook: formatRiskPlainLanguage(row.wait100d),
        selected: row.selected,
        priority: row.priority,
      })),
      spotlight: state.batch.spotlight
        ? {
            priorityIds: state.batch.spotlight.priorityIds,
            discoveryIds: state.batch.spotlight.discoveryIds,
            coverageRatio: state.batch.spotlight.coverageRatio,
          }
        : null,
    };
    downloadBlob(
      "campaign.json",
      new Blob([JSON.stringify(payload, null, 2)], { type: "application/json" }),
    );
    setStatus("publisher-status", "campaign.json downloaded.", "ok");
  });
  document.getElementById("copy-card-link")?.addEventListener("click", () => {
    const value = document.getElementById("card-link")?.value ?? "";
    if (!value) {
      setStatus("publisher-status", "Publish a pet first.", "error");
      return;
    }
    copyText(value, "publisher-status", "Preview link copied.");
  });
  document.getElementById("copy-embed")?.addEventListener("click", () => {
    const value = document.getElementById("embed-snippet")?.value ?? "";
    if (!value) {
      setStatus("publisher-status", "Publish a pet first.", "error");
      return;
    }
    copyText(value, "publisher-status", "Embed snippet copied.");
  });
}

async function loadBatchCsv(csvText) {
  const parsed = parseShelterCsv(csvText);
  state.batch.rows = parsed.rows;
  state.batch.warnings = parsed.warnings;
  state.batch.pinned = new Set();
  state.batch.excluded = new Set();
  state.batch.publishId = null;
  renderCsvWarnings(parsed.warnings);
  if (parsed.rows.length === 0) {
    setStatus("csv-status", "No rows found in that CSV.", "error");
    renderSpotlightBoard();
    return;
  }
  setStatus("csv-status", `Scoring ${parsed.rows.length} rows locally…`, "");
  await ensureEngine();
  const scored = [];
  const started = performance.now();
  for (const row of parsed.rows) {
    const features = extractFeaturesFromCsvRow(row, state.meta);
    const raw = await predictAdoptionRaw(features);
    const summary = summariseAdoptionPrediction(
      raw,
      state.meta.adoption_student?.risk_logistic,
      state.meta.thresholds,
    );
    const fused = fuseListingRisks(summary.risk, null, false, state.meta);
    scored.push({
      row,
      summary,
      wait100d: fused.wait100d,
      wait30d: fused.wait30d,
      mode: fused.mode,
      selected: false,
      priority: null,
    });
  }
  const elapsed = performance.now() - started;
  state.batch.scored = scored;
  setStatus(
    "csv-status",
    `Scored ${scored.length} pets in ${elapsed.toFixed(0)} ms · ${
      state.engine.mode === "onnx" ? "int8 tabular ONNX (WASM)" : "offline calibrated coefficients"
    } · ${parsed.warnings.length} row warnings. Missing category codes and photo features use training medians.`,
    parsed.warnings.length > 0 ? "" : "ok",
  );
  renderSpotlightBoard();
}

function renderCsvWarnings(warnings) {
  const target = document.getElementById("csv-warnings");
  if (!target) {
    return;
  }
  target.replaceChildren();
  if (warnings.length === 0) {
    return;
  }
  const list = document.createElement("ul");
  list.className = "tips";
  for (const warning of warnings.slice(0, 12)) {
    const item = document.createElement("li");
    item.textContent = `Row ${warning.row} · ${warning.field}: ${warning.message}`;
    list.append(item);
  }
  target.append(list);
}

function renderSpotlightBoard() {
  const board = document.getElementById("spotlight-board");
  const status = document.getElementById("spotlight-status");
  if (!board) {
    return;
  }
  board.replaceChildren();
  const scored = state.batch.scored;
  if (scored.length === 0) {
    if (status) {
      status.textContent = "Load the 20-pet sample CSV or drop a shelter CSV to build the fair spotlight board.";
    }
    return;
  }
  const slotsInput = document.getElementById("spotlight-slots");
  const rotationInput = document.getElementById("spotlight-rotation");
  const maxSlots = Math.max(1, Math.min(scored.length, Math.trunc(Number(slotsInput?.value || 10))));
  const rotationOffset = Math.max(0, Math.trunc(Number(rotationInput?.value || 0)));
  state.batch.rotationOffset = rotationOffset;
  const allocation = allocateFairSpotlight(
    scored.map((entry) => ({ id: entry.row.id, wait100d: entry.wait100d })),
    maxSlots,
    {
      pinned: [...state.batch.pinned],
      excluded: [...state.batch.excluded],
      rotationOffset,
    },
  );
  state.batch.spotlight = allocation;
  const prioritySet = new Set(allocation.priorityIds);
  const discoverySet = new Set(allocation.discoveryIds);
  const selectedSet = new Set(allocation.selected.map((pet) => pet.id));

  for (const entry of scored) {
    entry.selected = selectedSet.has(entry.row.id);
    entry.priority = prioritySet.has(entry.row.id)
      ? "Priority"
      : discoverySet.has(entry.row.id)
        ? "Rotation discovery"
        : null;
  }

  const table = document.createElement("table");
  table.className = "responsive-table";
  const caption = document.createElement("caption");
  caption.textContent =
    "Fair 80/20 spotlight: 80% long-wait priority, 20% rotation discovery. Staff can pin or exclude any pet.";
  const thead = document.createElement("thead");
  const headRow = document.createElement("tr");
  for (const label of [
    "Pet",
    "Long-wait outlook",
    "Wait >100d",
    "Spotlight slot",
    "Pin",
    "Exclude",
    "Publish",
  ]) {
    const th = document.createElement("th");
    th.scope = "col";
    th.textContent = label;
    headRow.append(th);
  }
  thead.append(headRow);
  const tbody = document.createElement("tbody");

  for (const entry of scored) {
    const tr = document.createElement("tr");
    const petCell = document.createElement("td");
    petCell.dataset.label = "Pet";
    const wrap = document.createElement("div");
    wrap.className = "pet-cell";
    const name = document.createElement("span");
    name.className = "pet-name";
    name.textContent = entry.row.name || entry.row.id;
    const meta = document.createElement("span");
    meta.className = "pet-meta";
    meta.textContent = `${entry.row.id} · ${entry.row.Type === 2 ? "Cat" : "Dog"} · ${entry.row.Age} mo · ${stateName(
      entry.row.State,
    )}`;
    wrap.append(name, meta);
    petCell.append(wrap);
    tr.append(petCell);
    tr.append(cell("", formatRiskPlainLanguage(entry.wait100d), "Long-wait outlook"));
    tr.append(cell("numeric", `${(entry.wait100d * 100).toFixed(1)}%`, "Wait >100d"));

    const slotCell = document.createElement("td");
    slotCell.dataset.label = "Spotlight slot";
    const badge = document.createElement("span");
    badge.className = entry.priority ? "pill pill-mid" : entry.selected ? "pill pill-low" : "pill pill-high";
    badge.textContent = entry.priority ?? (entry.selected ? "Selected" : "Not selected");
    slotCell.append(badge);
    tr.append(slotCell);

    const pinCell = document.createElement("td");
    pinCell.dataset.label = "Pin";
    pinCell.append(overrideCheckbox(entry.row.id, "pin"));
    tr.append(pinCell);

    const excludeCell = document.createElement("td");
    excludeCell.dataset.label = "Exclude";
    excludeCell.append(overrideCheckbox(entry.row.id, "exclude"));
    tr.append(excludeCell);

    const publishCell = document.createElement("td");
    publishCell.dataset.label = "Publish";
    const publish = document.createElement("button");
    publish.type = "button";
    publish.textContent = "Publish";
    publish.addEventListener("click", () => {
      state.batch.publishId = entry.row.id;
      publishBatchPet(entry).catch((error) =>
        setStatus("publisher-status", `Publish failed: ${error.message}`, "error"),
      );
    });
    publishCell.append(publish);
    tr.append(publishCell);

    tbody.append(tr);
  }
  table.append(caption, thead, tbody);
  board.append(table);

  if (status) {
    status.textContent = `${allocation.selected.length} of ${scored.length} pets selected · priority ${allocation.priorityIds.length} · rotation discovery ${allocation.discoveryIds.length} · coverage ${(allocation.coverageRatio * 100).toFixed(
      0,
    )}%.`;
    status.dataset.tone = "ok";
  }
}

function overrideCheckbox(id, kind) {
  const label = document.createElement("label");
  label.className = "checkbox-label";
  const input = document.createElement("input");
  input.type = "checkbox";
  input.checked = kind === "pin" ? state.batch.pinned.has(id) : state.batch.excluded.has(id);
  input.setAttribute("aria-label", `${kind === "pin" ? "Pin" : "Exclude"} ${id} from spotlight`);
  input.addEventListener("change", () => {
    const set = kind === "pin" ? state.batch.pinned : state.batch.excluded;
    if (input.checked) {
      set.add(id);
      const other = kind === "pin" ? state.batch.excluded : state.batch.pinned;
      other.delete(id);
    } else {
      set.delete(id);
    }
    renderSpotlightBoard();
  });
  const text = document.createElement("span");
  text.textContent = kind === "pin" ? "Pin" : "Exclude";
  label.append(input, text);
  return label;
}

async function publishBatchPet(entry) {
  const row = entry.row;
  const canvas = document.getElementById("sponsor-canvas");
  if (!canvas) {
    return;
  }
  let photo = null;
  const demoImage = state.listings.find((listing) => listing.id === row.id)?.photoFile;
  if (demoImage) {
    try {
      photo = await loadImageUrl(demoImage);
    } catch {
      photo = null;
    }
  }
  const pet = {
    id: row.id,
    name: row.name || row.id,
    Description: row.Description,
    careGoalRm: Math.max(20, Math.round(row.Age / 2) * 5),
    carePurpose: "Food, bedding & routine vet care (demo example)",
    demo: true,
  };
  const refCode = `${row.id}-SPOT`;
  renderShelterSponsorCard(canvas, {
    pet,
    petPhoto: photo,
    shelterName: "Demo shelter partner (fictional)",
    refCode,
    currency: state.currency,
  });
  const base = `${globalThis.location.origin}${globalThis.location.pathname}`;
  const hash = encodeCardHash({
    name: pet.name,
    species: row.Type === 2 ? "Cat" : "Dog",
    breed: BREED_CATALOG.find((breed) => breed.id === row.Breed1)?.name ?? "",
    ageMonths: row.Age,
    state: stateName(row.State),
    careGoalRm: pet.careGoalRm,
    carePurpose: pet.carePurpose,
    refCode,
    wait100d: entry.wait100d,
  });
  const link = `${base}#card=${hash}`;
  const cardLink = document.getElementById("card-link");
  if (cardLink) {
    cardLink.value = link;
  }
  const embed = document.getElementById("embed-snippet");
  if (embed) {
    embed.value = `<iframe src="${link}" title="ShelterBoost spotlight for ${pet.name}" width="720" height="900" loading="lazy" style="border:1px solid #c4d3cb;border-radius:14px"></iframe>`;
  }
  const download = document.getElementById("download-sponsor");
  if (download) {
    download.disabled = false;
  }
  const note = document.getElementById("publisher-note");
  if (note) {
    note.textContent = `Published ${pet.name} (${row.id}) · Demo campaign · No payment collected. `;
  }
  setStatus(
    "publisher-status",
    `Sponsor card rendered for ${pet.name} (${refCode}), preview link and embed snippet ready.`,
    "ok",
  );
}

/* -------------------------------------------------------------------------- */
/* Tab 3 — Bank reconciler + threat defaults + trust harness                  */
/* -------------------------------------------------------------------------- */

function bindBank() {
  const input = document.getElementById("bank-input");
  input?.addEventListener("change", () => {
    const file = input.files?.[0];
    if (file) {
      file.text()
        .then((text) => runBankReconcile(text))
        .catch((error) => setStatus("bank-status", `Could not read CSV: ${error.message}`, "error"));
    }
  });
  document.getElementById("load-sample-bank")?.addEventListener("click", () => {
    runBankReconcile(sampleBankCsv());
  });
  const dropzone = document.getElementById("bank-dropzone");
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
        file.text()
          .then((text) => runBankReconcile(text))
          .catch((error) => setStatus("bank-status", `Could not read CSV: ${error.message}`, "error"));
      }
    });
  }
  document.getElementById("download-confirmed-json")?.addEventListener("click", () => {
    if (!state.bank.result) {
      setStatus("bank-status", "Reconcile a bank CSV first.", "error");
      return;
    }
    const r = state.bank.result;
    const aggregate = {
      currency: "MYR",
      donorPiiIncluded: false,
      confirmedCount: r.confirmedCount,
      confirmedRm: r.confirmedRm,
      unmatchedCount: r.unmatchedCount,
      pets: r.pets.map((pet) => ({
        petId: pet.petId,
        known: pet.known,
        confirmedCount: pet.confirmedCount,
        confirmedRm: pet.confirmedRm,
        unmatchedCount: pet.unmatchedCount,
      })),
    };
    downloadBlob(
      "confirmed_totals.json",
      new Blob([JSON.stringify(aggregate, null, 2)], { type: "application/json" }),
    );
    setStatus("bank-status", "Aggregate-only confirmed_totals.json downloaded (zero donor PII).", "ok");
  });
}

function runBankReconcile(csvText) {
  const result = reconcileBankStatementCsv(csvText, state.listings);
  state.bank.result = result;
  renderBank();
  if (result.rows.length === 0) {
    setStatus(
      "bank-status",
      "No recognizable bank transactions found. Check for a date, reference or description column plus an amount, credit, deposit, or money-in column.",
      "error",
    );
    return;
  }
  setStatus(
    "bank-status",
    `Reconciled ${result.rows.length} statement rows locally · ${result.confirmedCount} confirmed receipts (${formatMoney(
      result.confirmedRm,
    )}) · ${result.unmatchedCount} unmatched · zero donor PII retained.`,
    result.confirmedCount > 0 ? "ok" : "",
  );
}

function renderBank() {
  const result = state.bank.result;
  const summary = document.getElementById("bank-summary");
  const body = document.getElementById("bank-body");
  const comparison = document.getElementById("bank-comparison");
  if (!summary || !body) {
    return;
  }
  if (!result) {
    summary.replaceChildren();
    body.replaceChildren();
    if (comparison) {
      comparison.replaceChildren();
    }
    return;
  }
  summary.replaceChildren(
    summaryItem("Confirmed receipts", String(result.confirmedCount)),
    summaryItem("Confirmed total", formatMoney(result.confirmedRm)),
    summaryItem("Unmatched rows", String(result.unmatchedCount)),
    summaryItem("Total statement rows", String(result.rows.length)),
    summaryItem("Donor PII in output", result.summary.donorPiiIncluded ? "yes" : "no"),
  );
  renderBankComparison();
  body.replaceChildren();
  if (result.rows.length === 0) {
    const tr = document.createElement("tr");
    const td = document.createElement("td");
    td.colSpan = 6;
    td.textContent = "No statement rows found.";
    tr.append(td);
    body.append(tr);
    return;
  }
  for (const row of result.rows) {
    const tr = document.createElement("tr");
    const statusPill = document.createElement("span");
    statusPill.className = row.matched ? "pill pill-low" : "pill pill-high";
    statusPill.textContent = row.matched ? "Matched" : "Unmatched";
    tr.append(
      cell("numeric", row.date || "—", "Date"),
      cell("", row.petId ?? "—", "Pet / reference"),
      cell("", row.tag ?? "—", "Tag"),
      cell("numeric", formatMoney(row.amountRm), "Amount (RM)"),
      cell("", statusPill, "Status"),
      cell("", row.reason ?? "—", "Reason"),
    );
    body.append(tr);
  }
}

function renderBankComparison() {
  const comparison = document.getElementById("bank-comparison");
  if (!comparison) {
    return;
  }
  const result = state.bank.result;
  const confirmedCount = result ? result.confirmedCount : 0;
  const confirmedRm = result ? result.confirmedRm : 0;
  comparison.replaceChildren(
    summaryItem("Shelter-confirmed receipts", `${confirmedCount} · ${formatMoney(confirmedRm)}`, {
      tone: confirmedCount > 0 ? "ok" : "",
    }),
    summaryItem("Gallery support clicks (unconfirmed)", String(state.supportClicks)),
    summaryItem("Confirmed money from clicks", formatMoney(0)),
    summaryItem(
      "Interpretation",
      "Clicks are never money. Only matched bank statement rows count as confirmed receipts.",
      { className: "summary-note" },
    ),
  );
}

function renderThreatDefaults() {
  renderBankComparison();
  renderThreatMatrixNote();
}

function renderThreatMatrixNote() {
  /* The threat matrix is authored statically in index.html; nothing to inject. */
}

function bindTrustButtons() {
  const handlers = {
    "simulate-duplicate": simulateDuplicate,
    "simulate-bot": simulateBot,
    "simulate-human": simulateHuman,
    "reset-ledger": () => {
      state.ledger = createLedger();
      state.imageHashes = [];
      renderTrust();
      setStatus("trust-status", "Harness ledger cleared. Pool, session caps, and anomaly log reset.", "ok");
    },
  };
  for (const [id, handler] of Object.entries(handlers)) {
    const button = document.getElementById(id);
    if (button) {
      button.addEventListener("click", () => {
        try {
          handler();
        } catch (error) {
          setStatus("trust-status", error instanceof Error ? error.message : String(error), "error");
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
  setStatus(
    "trust-status",
    registration.duplicate
      ? `Duplicate detected: Hamming ${registration.distance} between ${hashA} and ${hashB} (threshold ${PHASH_HAMMING_THRESHOLD}). Second upload rejected by the harness.`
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
  setStatus(
    "trust-status",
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
  setStatus(
    "trust-status",
    decision.accepted
      ? `Human donor accepted by harness: $${decision.amountUsd.toFixed(2)}. Pool remaining $${decision.poolRemainingUsd.toFixed(2)}.`
      : `Human donor blocked by harness: ${reasonText(decision.reason)}.`,
    decision.accepted ? "ok" : "error",
  );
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

function renderTrust() {
  const summary = state.ledger.summary();
  const target = document.getElementById("trust-summary");
  if (target) {
    target.replaceChildren(
      summaryItem("Accepted harness pledges", String(summary.pledges)),
      summaryItem("Accepted harness value", formatUsd(summary.acceptedUsd)),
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
/* Tab 4 — Science, costs, benchmark, chart                                    */
/* -------------------------------------------------------------------------- */

function renderCosts() {
  renderBenchmarkTable();
  renderLeakageProof();
  renderSubgroups();
  renderDoseResponse();
  renderCaptureChart();
  renderBudget();
}

function fixed(value, digits = 4) {
  const number = Number(value);
  return Number.isFinite(number) ? number.toFixed(digits) : "—";
}

function renderBenchmarkTable() {
  const head = document.getElementById("benchmark-head");
  const body = document.getElementById("benchmark-body");
  if (!head || !body || !state.meta) {
    return;
  }
  const ladder = state.meta.benchmark_ladder ?? {};
  const base100 = Number(ladder.B0_random_prevalence?.speed4_100d?.prevalence) * 100;
  const base30 = Number(ladder.B0_random_prevalence?.speed3_30d?.prevalence) * 100;
  head.replaceChildren();
  const row1 = document.createElement("tr");
  row1.className = "benchmark-group-row";
  const modelHead = document.createElement("th");
  modelHead.scope = "col";
  modelHead.rowSpan = 2;
  modelHead.textContent = "Model / ladder step";
  const group100 = document.createElement("th");
  group100.scope = "colgroup";
  group100.colSpan = 5;
  group100.textContent = `Speed == 4 (>100d) · primary · ${base100.toFixed(1)}% base`;
  const group30 = document.createElement("th");
  group30.scope = "colgroup";
  group30.colSpan = 4;
  group30.textContent = `Speed >= 3 (>30d) · secondary · ${base30.toFixed(1)}% base`;
  row1.append(modelHead, group100, group30);
  head.append(row1);

  const row2 = document.createElement("tr");
  for (const label of ["AUC", "PR-AUC", "Brier", "Pooled 20%", "Shelter 20%"]) {
    const th = document.createElement("th");
    th.scope = "col";
    th.className = "numeric";
    th.textContent = label;
    row2.append(th);
  }
  for (const label of ["AUC", "PR-AUC", "Brier", "Shelter 20%"]) {
    const th = document.createElement("th");
    th.scope = "col";
    th.className = "numeric";
    th.textContent = label;
    row2.append(th);
  }
  head.append(row2);

  body.replaceChildren();
  for (const [key, entry] of Object.entries(ladder)) {
    const s100 = entry.speed4_100d ?? {};
    const s30 = entry.speed3_30d ?? {};
    const ws100 = s100.within_shelter?.top_20pct;
    const ws30 = s30.within_shelter?.top_20pct;
    const tr = document.createElement("tr");
    if (entry.deployed_in_browser) {
      tr.className = "deployed-row";
    }
    const label = document.createElement("th");
    label.scope = "row";
    label.textContent = `${key.split("_")[0]} · ${entry.label}`;
    if (key === "B5_deployed_fusion_int8") {
      const tag = document.createElement("span");
      tag.className = "row-tag";
      tag.textContent = "Browser INT8";
      label.append(tag);
    } else if (key === "B6_offline_multimodal_teacher") {
      const tag = document.createElement("span");
      tag.className = "row-tag row-tag-subtle";
      tag.textContent = "Offline ceiling";
      label.append(tag);
    }
    tr.append(label);
    tr.append(
      cell("numeric", fixed(s100.roc_auc), "Speed==4 AUC"),
      cell("numeric", fixed(s100.pr_auc), "Speed==4 PR-AUC"),
      cell("numeric", fixed(s100.brier), "Speed==4 Brier"),
      cell("numeric", fixed(s100.pooled_top20_precision), "Speed==4 pooled Top-20%"),
      cell(
        "numeric",
        ws100
          ? `${(Number(ws100.model_rate ?? ws100.oldest_animal_age_rate ?? ws100.random_rate) * 100).toFixed(2)}%`
          : key === "B0_random_prevalence"
            ? `${(Number(ladder.B1_oldest_animal_age?.speed4_100d?.within_shelter?.top_20pct?.random_rate) * 100).toFixed(2)}% (random)`
            : "—",
        "Speed==4 WS Top-20% precision",
      ),
      cell("numeric", fixed(s30.roc_auc), "Speed>=3 AUC"),
      cell("numeric", fixed(s30.pr_auc), "Speed>=3 PR-AUC"),
      cell("numeric", fixed(s30.brier), "Speed>=3 Brier"),
      cell(
        "numeric",
        ws30
          ? `${(Number(ws30.model_rate ?? ws30.oldest_animal_age_rate ?? ws30.random_rate) * 100).toFixed(2)}%`
          : key === "B0_random_prevalence"
            ? `${(Number(ladder.B1_oldest_animal_age?.speed3_30d?.within_shelter?.top_20pct?.random_rate) * 100).toFixed(2)}% (random)`
            : "—",
        "Speed>=3 WS Top-20% precision",
      ),
    );
    body.append(tr);
  }
}

function renderCaptureChart() {
  const target = document.getElementById("capture-chart");
  if (!target || !state.meta) {
    return;
  }
  const ladder = state.meta.benchmark_ladder ?? {};
  const b1 = ladder.B1_oldest_animal_age?.speed4_100d?.within_shelter?.top_20pct ?? {};
  const b5 = ladder.B5_deployed_fusion_int8?.speed4_100d?.within_shelter?.top_20pct ?? {};
  const b6 = ladder.B6_offline_multimodal_teacher?.speed4_100d?.within_shelter?.top_20pct ?? {};
  const randPct = Number(b1.random_rate) * 100;
  const oldPct = Number(b1.oldest_animal_age_rate) * 100;
  const b5Pct = Number(b5.model_rate) * 100;
  const b6Pct = Number(b6.model_rate) * 100;
  const deltaVsOld = b5Pct - oldPct;
  const bars = [
    { label: "Random", sub: "Prevalence baseline", value: randPct, cls: "chart-bar-muted" },
    { label: "Oldest first", sub: "Age-only baseline", value: oldPct, cls: "chart-bar-sage" },
    {
      label: "B5 fusion",
      sub: "Deployed browser INT8",
      value: b5Pct,
      cls: "chart-bar-highlight",
      callout: `+${deltaVsOld.toFixed(2)} pp vs oldest`,
    },
    { label: "B6 offline", sub: "Offline teacher ceiling", value: b6Pct, cls: "chart-bar" },
  ];
  const maxValue = Math.max(...bars.map((bar) => bar.value), 1);
  const axisMax = Math.ceil((maxValue + 8) / 10) * 10;
  const svgNs = "http://www.w3.org/2000/svg";
  target.replaceChildren();
  const width = 720;
  const height = 336;
  const left = 160;
  const right = 82;
  const top = 38;
  const bottom = 48;
  const plotWidth = width - left - right;
  const plotHeight = height - top - bottom;
  const svg = document.createElementNS(svgNs, "svg");
  svg.setAttribute("viewBox", `0 0 ${width} ${height}`);
  svg.setAttribute("role", "img");
  svg.setAttribute(
    "aria-label",
    `Top-20% long-stay precision across 507 shelter groups: ${bars
      .map((bar) => `${bar.label} ${bar.value.toFixed(2)} percent`)
      .join(", ")}`,
  );
  svg.setAttribute("class", "capture-svg");

  const titleText = document.createElementNS(svgNs, "text");
  titleText.setAttribute("x", String(left));
  titleText.setAttribute("y", "20");
  titleText.setAttribute("class", "chart-title");
  titleText.textContent = "Top-20% within-shelter precision · Speed == 4 (>100d) · 507 shelters";
  svg.append(titleText);

  const axis = document.createElementNS(svgNs, "line");
  axis.setAttribute("x1", String(left));
  axis.setAttribute("y1", String(top + plotHeight));
  axis.setAttribute("x2", String(left + plotWidth));
  axis.setAttribute("y2", String(top + plotHeight));
  axis.setAttribute("class", "chart-axis");
  svg.append(axis);

  const yAxis = document.createElementNS(svgNs, "line");
  yAxis.setAttribute("x1", String(left));
  yAxis.setAttribute("y1", String(top));
  yAxis.setAttribute("x2", String(left));
  yAxis.setAttribute("y2", String(top + plotHeight));
  yAxis.setAttribute("class", "chart-axis");
  svg.append(yAxis);

  for (let tick = 0; tick <= axisMax; tick += 10) {
    const x = left + (tick / axisMax) * plotWidth;
    const grid = document.createElementNS(svgNs, "line");
    grid.setAttribute("x1", String(x));
    grid.setAttribute("y1", String(top));
    grid.setAttribute("x2", String(x));
    grid.setAttribute("y2", String(top + plotHeight));
    grid.setAttribute("class", "chart-grid");
    svg.append(grid);
    const label = document.createElementNS(svgNs, "text");
    label.setAttribute("x", String(x));
    label.setAttribute("y", String(top + plotHeight + 22));
    label.setAttribute("text-anchor", "middle");
    label.setAttribute("class", "chart-tick");
    label.textContent = `${tick}%`;
    svg.append(label);
  }

  const slot = plotHeight / bars.length;
  bars.forEach((bar, index) => {
    const y = top + index * slot + slot * 0.16;
    const barHeight = slot * 0.64;
    const barWidth = Math.max(0, (bar.value / axisMax) * plotWidth);
    const label = document.createElementNS(svgNs, "text");
    label.setAttribute("x", String(left - 12));
    label.setAttribute("y", String(y + barHeight / 2 - 2));
    label.setAttribute("text-anchor", "end");
    label.setAttribute("class", "chart-label");
    label.textContent = bar.label;
    svg.append(label);

    const sub = document.createElementNS(svgNs, "text");
    sub.setAttribute("x", String(left - 12));
    sub.setAttribute("y", String(y + barHeight / 2 + 13));
    sub.setAttribute("text-anchor", "end");
    sub.setAttribute("class", "chart-sublabel");
    sub.textContent = bar.sub;
    svg.append(sub);

    const rect = document.createElementNS(svgNs, "rect");
    rect.setAttribute("x", String(left));
    rect.setAttribute("y", String(y));
    rect.setAttribute("width", String(barWidth));
    rect.setAttribute("height", String(barHeight));
    rect.setAttribute("rx", "5");
    rect.setAttribute("class", bar.cls);
    svg.append(rect);

    const value = document.createElementNS(svgNs, "text");
    value.setAttribute("x", String(left + barWidth + 9));
    value.setAttribute("y", String(y + barHeight / 2 + (bar.callout ? -2 : 4)));
    value.setAttribute("class", "chart-value");
    value.textContent = `${bar.value.toFixed(2)}%`;
    svg.append(value);

    if (bar.callout) {
      const pillX = left + barWidth + 8;
      const pillY = y + barHeight / 2 + 4;
      const pillBg = document.createElementNS(svgNs, "rect");
      pillBg.setAttribute("x", String(pillX));
      pillBg.setAttribute("y", String(pillY));
      pillBg.setAttribute("width", "128");
      pillBg.setAttribute("height", "19");
      pillBg.setAttribute("rx", "9");
      pillBg.setAttribute("class", "chart-callout-bg");
      svg.append(pillBg);
      const pillText = document.createElementNS(svgNs, "text");
      pillText.setAttribute("x", String(pillX + 8));
      pillText.setAttribute("y", String(pillY + 13));
      pillText.setAttribute("class", "chart-callout-text");
      pillText.textContent = bar.callout;
      svg.append(pillText);
    }
  });

  target.append(svg);
  const caption = document.getElementById("capture-caption");
  if (caption) {
    caption.textContent =
      "Among the top 20% of listings per rescuer, what share had no adoption recorded by day 100? " +
      bars.map((bar) => `${bar.label} ${bar.value.toFixed(2)}%`).join(" · ");
  }
}

function renderLeakageProof() {
  const target = document.getElementById("leakage-summary");
  if (!target || !state.meta) {
    return;
  }
  const proof = state.meta.leakage_proof ?? {};
  target.replaceChildren(
    summaryItem("Naive KFold AUC", fixed(proof.naive_kfold_lgbm_speed4_auc)),
    summaryItem("Grouped KFold AUC", fixed(proof.grouped_kfold_lgbm_speed4_auc)),
    summaryItem(
      "Inflation prevented",
      `+${fixed(proof.leakage_inflation_delta_auc)} AUC`,
    ),
    summaryItem("Rescuers across folds", String(proof.rescuer_overlap), {
      tone: proof.rescuer_overlap === 0 ? "ok" : "",
    }),
    summaryItem("Adoption leaks", String(proof.adopt_phash_leak), {
      tone: proof.adopt_phash_leak === 0 ? "ok" : "",
    }),
    summaryItem("Pawpularity leaks", String(proof.paw_phash_leak), {
      tone: proof.paw_phash_leak === 0 ? "ok" : "",
    }),
    summaryItem("Cross-dataset leaks", String(proof.cross_dataset_phash_leak), {
      tone: proof.cross_dataset_phash_leak === 0 ? "ok" : "",
    }),
    summaryItem("Adoption near pairs", String(proof.near_phash_pairs_le8_within_adoption)),
  );
}

function renderSubgroups() {
  const body = document.getElementById("subgroup-body");
  if (!body || !state.meta) {
    return;
  }
  body.replaceChildren();
  const subgroups = state.meta.subgroup_error_analysis ?? {};
  for (const [key, entry] of Object.entries(subgroups)) {
    const tr = document.createElement("tr");
    if (key === "shelter_20plus_pets") {
      tr.className = "highlight-row";
    }
    const label = document.createElement("th");
    label.scope = "row";
    label.textContent = key === "shelter_20plus_pets" ? "20+ pet shelters (highlighted)" : key.replace(/_/g, " ");
    tr.append(
      label,
      cell("numeric", String(entry.n ?? "—"), "Rows"),
      cell("numeric", `${(Number(entry.speed4_prev ?? 0) * 100).toFixed(1)}%`, ">100d base"),
      cell("numeric", fixed(entry.speed4_auc), "Speed == 4 AUC"),
      cell("numeric", fixed(entry.speed4_brier), "Speed == 4 Brier"),
      cell("numeric", fixed(entry.speed3_auc), "Speed >= 3 AUC"),
    );
    body.append(tr);
  }
}

function renderDoseResponse() {
  const target = document.getElementById("dose-summary");
  if (!target || !state.meta) {
    return;
  }
  const demo = state.meta.photo_dose_response;
  const real = state.meta.real_photo_dose_response;
  const edits = real.perturbations;
  const dim = edits.conservative_auto_enhance_on_dim;
  target.replaceChildren(
    summaryItem("Held-out test photos", String(real.n_photos)),
    summaryItem("Test noise SD", `${real.augmentation_noise_floor_sd_paw} pts`),
    summaryItem("Test blur Δ", `${edits.gaussian_blur_r2_5.paw_delta.mean} pts`),
    summaryItem("Test dim edit Δ", `${dim.paw_delta.mean} pts`),
    summaryItem("Test risk Δ", String(dim.vis_risk_delta.mean)),
    summaryItem("Test tie estimate", `${real.recommended_cover_picker_tie_threshold_paw} pts`),
    summaryItem("Synthetic demo photos", String(demo.n_images)),
    summaryItem("Demo noise SD", `${demo.noise_floor_sd_paw} pts`),
    summaryItem("Demo blur Δ", `${demo.blur_mean_delta_paw} pts`),
    summaryItem("Demo dim edit Δ", `${demo.enh_on_dim_mean_delta_paw} pts`),
    summaryItem("Demo risk Δ", String(demo.enh_on_dim_mean_delta_risk)),
    summaryItem("Studio tie policy", `${COVER_TIE_THRESHOLD} pts`),
  );
}

/* -------------------------------------------------------------------------- */
/* Tab 4 — Budget economics                                                    */
/* -------------------------------------------------------------------------- */

const BUDGET_SCENARIOS = Object.freeze({
  zero: { handoff: 8, completion: 0, gift: 20, fee: 2.5, minutes: 30, hourly: 22, users: 1000, cached: 60 },
  conservative: { handoff: 4, completion: 15, gift: 15, fee: 2.5, minutes: 30, hourly: 22, users: 1000, cached: 60 },
  base: { handoff: 8, completion: 25, gift: 20, fee: 2.5, minutes: 30, hourly: 22, users: 1000, cached: 60 },
  optimistic: { handoff: 12, completion: 35, gift: 30, fee: 2.5, minutes: 30, hourly: 22, users: 1000, cached: 60 },
});

function bindBudget() {
  const form = document.getElementById("budget-form");
  form?.addEventListener("input", () => {
    renderBudget();
    markScenarioPressed(null);
  });
  form?.addEventListener("submit", (event) => event.preventDefault());
  for (const [id, scenario] of [
    ["scenario-zero", "zero"],
    ["scenario-conservative", "conservative"],
    ["scenario-base", "base"],
    ["scenario-optimistic", "optimistic"],
  ]) {
    document.getElementById(id)?.addEventListener("click", () => applyScenario(scenario));
  }
}

function markScenarioPressed(active) {
  for (const [id, scenario] of [
    ["scenario-zero", "zero"],
    ["scenario-conservative", "conservative"],
    ["scenario-base", "base"],
    ["scenario-optimistic", "optimistic"],
  ]) {
    document.getElementById(id)?.setAttribute("aria-pressed", scenario === active ? "true" : "false");
  }
}

function applyScenario(name) {
  const preset = BUDGET_SCENARIOS[name];
  if (!preset) {
    return;
  }
  const set = (id, value) => {
    const node = document.getElementById(id);
    if (node) {
      node.value = String(value);
    }
  };
  set("budget-users", preset.users);
  set("budget-handoff", preset.handoff);
  set("budget-completion", preset.completion);
  set("budget-gift", preset.gift);
  set("budget-fee", preset.fee);
  set("budget-minutes", preset.minutes);
  set("budget-hourly", preset.hourly);
  set("budget-cached", preset.cached);
  markScenarioPressed(name);
  renderBudget();
}

function readBudgetInputs() {
  return {
    activeUsers: formNumber("budget-users", 1000),
    handoffRate: formNumber("budget-handoff", 8) / 100,
    completionRate: formNumber("budget-completion", 25) / 100,
    avgGiftRm: formNumber("budget-gift", 20),
    processingFeePct: formNumber("budget-fee", 2.5),
    staffMinutesPerWeek: formNumber("budget-minutes", 30),
    hourlyRateRm: formNumber("budget-hourly", 22),
    coreTransferMb: 0.5,
    modelTransferMb: state.meta?.onnx_manifest?.total_onnx_bytes / 1e6,
    studioShare: 0.25,
    cachedReturnShare: formNumber("budget-cached", 60) / 100,
  };
}

function renderBudget() {
  const summary = document.getElementById("budget-summary");
  if (!summary) {
    return;
  }
  const econ = computeBudgetEconomics(readBudgetInputs());
  summary.replaceChildren(
    summaryItem("Gross gifts", formatMoney(econ.revenue.grossGiftRm)),
    summaryItem("Payment rail fee", `${formatMoney(econ.revenue.processingFeeRm)} (${econ.revenue.processingFeePct}%)`),
    summaryItem("Optional staff labor", formatMoney(econ.costs.staffLaborRm)),
    summaryItem("Net shelter proceeds", formatMoney(econ.netShelterProceedsRm), {
      tone: econ.netShelterProceedsRm > 0 ? "ok" : econ.netShelterProceedsRm < 0 ? "danger" : "",
    }),
    summaryItem("Monthly hosting", formatUsd(econ.hosting.monthlyHostingUsd), { tone: "ok" }),
    summaryItem("On-device inference", formatUsd(econ.hostedApiComparison.localMonthlyUsd), { tone: "ok" }),
  );
  const breakdown = document.getElementById("budget-breakdown");
  if (breakdown) {
    breakdown.replaceChildren(
      summaryItem("Handoffs", String(econ.funnel.handoffs)),
      summaryItem("Completed gifts", String(econ.funnel.completedGifts)),
      summaryItem("Gross gifts", formatMoney(econ.revenue.grossGiftRm)),
      summaryItem("Net after fees", formatMoney(econ.revenue.netAfterFeesRm)),
      summaryItem("Staff minutes / month", String(econ.costs.staffMinutesMonthly)),
      summaryItem("Net proceeds", formatMoney(econ.netShelterProceedsRm)),
    );
  }
  const hosting = document.getElementById("budget-hosting");
  if (hosting) {
    hosting.replaceChildren(
      summaryItem("Origin transfer / month", `${econ.hosting.transferGbPerMonth.toFixed(2)} GB`),
      summaryItem("GitHub Pages allowance", `${econ.hosting.githubPagesGbPerMonth} GB/mo`),
      summaryItem(
        "Within GitHub allowance",
        econ.hosting.withinGitHubPagesAllowance ? "yes" : "no — use Cloudflare Pages",
      ),
      summaryItem("Cloudflare Pages unlimited", econ.hosting.cloudflarePagesUnlimited ? "yes" : "no"),
      summaryItem("Monthly hosting USD", formatUsd(econ.hosting.monthlyHostingUsd)),
      summaryItem("Mean per uncached visit", `${(econ.hosting.transferGbPerNewVisitor * 1000).toFixed(2)} MB`),
      summaryItem(
        "Transfer assumptions",
        `${econ.inputs.coreTransferMb * 1000} KB core budget. ${econ.inputs.studioShare * 100}% open Studio and load ${econ.inputs.modelTransferMb.toFixed(1)} MB of ONNX models. CDN runtime excluded.`,
        { className: "summary-note" },
      ),
    );
  }
  const comparison = document.getElementById("budget-comparison");
  if (comparison) {
    comparison.replaceChildren(
      summaryItem("On-device int8 inference", formatUsd(econ.hostedApiComparison.localMonthlyUsd)),
      summaryItem("Example API rate", `$${econ.hostedApiComparison.hostedApiPerRequestUsd} per request`),
      summaryItem("One request per user", formatUsd(econ.hostedApiComparison.hostedApiMonthlyUsd)),
      summaryItem("Savings / month", formatUsd(econ.hostedApiComparison.savingsUsd)),
    );
  }
  const zeroNote = document.getElementById("budget-zero-note");
  if (zeroNote) {
    zeroNote.textContent = `Zero-Donation downside: ${formatMoney(econ.zeroDonation.netShelterProceedsRm)} net shelter proceeds (${econ.zeroDonation.note})`;
  }
}
