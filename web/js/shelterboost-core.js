/**
 * ShelterBoost Zero-Cost — pure ES module core.
 *
 * Every function in this file is browser-agnostic and runs unchanged in
 * Node.js (`node --test tests/core.test.mjs`).  No network calls, no API keys,
 * no DOM access: the UI layer in `app.js` is the only place that touches
 * Canvas, File, and onnxruntime-web.
 *
 * The featurisation deliberately mirrors `src/shelterboost_pipeline.py` so the
 * int8 ONNX student sees exactly the tensor the teacher was trained on.
 */

/* -------------------------------------------------------------------------- */
/* Constants — must stay aligned with the Python pipeline                       */
/* -------------------------------------------------------------------------- */

export const LEAK_BLOCKLIST = Object.freeze([
  "adopted",
  "reserved",
  "home found",
  "rehomed",
  "urgent",
  "fostered out",
  "already found",
  "found a home",
  "got a home",
  "no longer available",
]);

export const INTAKE_COLUMNS = Object.freeze([
  "Type",
  "Age",
  "Breed1",
  "Breed2",
  "Gender",
  "Color1",
  "Color2",
  "Color3",
  "MaturitySize",
  "FurLength",
  "Vaccinated",
  "Dewormed",
  "Sterilized",
  "Health",
  "State",
]);

export const DERIVED_COLUMNS = Object.freeze([
  "age_log",
  "is_mixed_breed",
  "medical_score",
  "is_baby",
]);

export const DESC_STAT_COLUMNS = Object.freeze([
  "desc_len_clean",
  "desc_word_count",
  "has_desc",
  "desc_leak_flagged",
]);

export const PHOTO_FEATURE_COLUMNS = Object.freeze([
  "photo_brightness",
  "photo_contrast",
  "photo_sharpness",
  "photo_entropy",
  "photo_center_ratio",
  "photo_aspect_ratio",
]);

export const STUDENT_FEATURES = Object.freeze([
  ...INTAKE_COLUMNS,
  ...DERIVED_COLUMNS,
  ...DESC_STAT_COLUMNS,
  ...PHOTO_FEATURE_COLUMNS,
]);

export const PAW_COMPOSITION_FLAGS = Object.freeze([
  "Subject Focus",
  "Eyes",
  "Face",
  "Near",
  "Action",
  "Accessory",
  "Group",
  "Collage",
  "Human",
  "Occlusion",
  "Info",
  "Blur",
]);

export const PAW_FEATURES = Object.freeze([
  ...PAW_COMPOSITION_FLAGS,
  ...PHOTO_FEATURE_COLUMNS,
]);

export const PHASH_HAMMING_THRESHOLD = 8;

/** Honest label for the offline photo composition fallback. */
export const COMPOSITION_HEURISTIC_LABEL = "Browser Composition Fallback (Offline Mode)";

/**
 * Which photo channel the UI should present.
 *
 * The vision student is used only when the shipped metadata enables it
 * (`pawpularity_onnx_enabled === true` with a named ONNX file) *and* a runtime
 * session actually exists. Anything else falls back to the browser-side
 * composition heuristic.
 *
 * @param {Record<string, any>} [meta] `models/shelterboost_meta.json`
 * @param {{onnxAvailable?: boolean}} [runtime]
 * @returns {"vision-onnx"|"composition-heuristic"}
 */
export function resolvePawpularitySource(meta, runtime = {}) {
  const enabled = meta?.pawpularity_onnx_enabled === true && Boolean(meta?.pawpularity_student?.onnx);
  return enabled && runtime.onnxAvailable === true ? "vision-onnx" : "composition-heuristic";
}

const BLOCKLIST_SORTED = [...LEAK_BLOCKLIST].sort((a, b) => b.length - a.length);

/* -------------------------------------------------------------------------- */
/* Text leak scrubber                                                          */
/* -------------------------------------------------------------------------- */

function escapeRegex(value) {
  return value.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

function buildBlocklistRegex(blocklist) {
  const terms = [...blocklist].sort((a, b) => b.length - a.length).map(escapeRegex);
  if (terms.length === 0) {
    return null;
  }
  return new RegExp(`\\b(${terms.join("|")})\\b`, "gi");
}

/**
 * Strip leakage blocklist terms from a description before featurisation.
 *
 * Mirrors `TextLeakScrubber.scrub`: case-insensitive whole-word removal,
 * whitespace collapsed, matched terms reported back for the audit trail.
 *
 * @param {unknown} text
 * @param {readonly string[]} [blocklist]
 * @returns {{ clean: string, flagged: boolean, removed: string[] }}
 */
export function scrubDescription(text, blocklist = LEAK_BLOCKLIST) {
  const raw = text === null || text === undefined ? "" : String(text);
  const regex = buildBlocklistRegex(blocklist);
  if (regex === null) {
    return { clean: collapseWhitespace(raw), flagged: false, removed: [] };
  }
  regex.lastIndex = 0;
  const removed = [];
  for (const match of raw.matchAll(regex)) {
    removed.push(match[0].toLowerCase());
  }
  const clean = collapseWhitespace(raw.replace(regex, " "));
  return { clean, flagged: removed.length > 0, removed };
}

function collapseWhitespace(value) {
  return value.replace(/\s+/g, " ").trim();
}

/**
 * Description statistics used by the distilled student.
 * @param {unknown} text
 * @param {readonly string[]} [blocklist]
 */
export function describeText(text, blocklist = LEAK_BLOCKLIST) {
  const scrubbed = scrubDescription(text, blocklist);
  const words = scrubbed.clean.length === 0 ? [] : scrubbed.clean.split(" ");
  return {
    clean: scrubbed.clean,
    flagged: scrubbed.flagged,
    removed: scrubbed.removed,
    desc_len_clean: scrubbed.clean.length,
    desc_word_count: words.length,
    has_desc: words.length > 0 ? 1 : 0,
    desc_leak_flagged: scrubbed.flagged ? 1 : 0,
  };
}

/* -------------------------------------------------------------------------- */
/* 64-bit DCT perceptual hash                                                  */
/* -------------------------------------------------------------------------- */

const DCT_N = 32;

function dctMatrix(n = DCT_N) {
  const mat = Array.from({ length: n }, () => new Float64Array(n));
  for (let k = 0; k < n; k += 1) {
    const scale = k === 0 ? Math.sqrt(1 / n) : Math.sqrt(2 / n);
    for (let x = 0; x < n; x += 1) {
      mat[k][x] = scale * Math.cos((Math.PI * (2 * x + 1) * k) / (2 * n));
    }
  }
  return mat;
}

const DCT32 = dctMatrix(DCT_N);

function asGray64(gray64x64) {
  if (!gray64x64 || (typeof gray64x64 !== "object" && !ArrayBuffer.isView(gray64x64))) {
    throw new TypeError("computeDctPhash requires a 64x64 grayscale array");
  }
  const isRowMajor = typeof gray64x64[0] === "number";
  if (isRowMajor) {
    const flat = Array.from(gray64x64);
    if (flat.length !== 64 * 64) {
      throw new RangeError(`computeDctPhash expected 4096 values, got ${flat.length}`);
    }
    return Array.from({ length: 64 }, (_, row) => Float64Array.from(flat.slice(row * 64, row * 64 + 64)));
  }
  if (gray64x64.length !== 64) {
    throw new RangeError(`computeDctPhash expected 64 rows, got ${gray64x64.length}`);
  }
  const rows = [];
  for (let row = 0; row < 64; row += 1) {
    const values = gray64x64[row];
    if (!values || values.length !== 64) {
      throw new RangeError(`computeDctPhash expected 64 columns in row ${row}`);
    }
    rows.push(Float64Array.from(values, Number));
  }
  return rows;
}

/**
 * Downsample arbitrary RGBA ImageData to a 64x64 grayscale (luma) grid.
 * @param {Uint8ClampedArray|Uint8Array|number[]} rgba
 * @param {number} width
 * @param {number} height
 * @returns {Float64Array[]} 64 rows of 64 luma values in 0..255
 */
export function gray64FromRgba(rgba, width, height) {
  if (!rgba || width <= 0 || height <= 0) {
    throw new RangeError("gray64FromRgba requires rgba data and positive dimensions");
  }
  if (rgba.length < width * height * 4) {
    throw new RangeError("gray64FromRgba received fewer RGBA values than width*height*4");
  }
  const out = Array.from({ length: 64 }, () => new Float64Array(64));
  const sums = new Float64Array(64 * 64);
  const counts = new Float64Array(64 * 64);
  for (let y = 0; y < height; y += 1) {
    const targetRow = Math.min(63, Math.floor((y * 64) / height));
    for (let x = 0; x < width; x += 1) {
      const src = (y * width + x) * 4;
      const luma = 0.2126 * rgba[src] + 0.7152 * rgba[src + 1] + 0.0722 * rgba[src + 2];
      const targetCol = Math.min(63, Math.floor((x * 64) / width));
      sums[targetRow * 64 + targetCol] += luma;
      counts[targetRow * 64 + targetCol] += 1;
    }
  }
  for (let i = 0; i < 64 * 64; i += 1) {
    out[Math.floor(i / 64)][i % 64] = counts[i] > 0 ? sums[i] / counts[i] : 0;
  }
  return out;
}

/**
 * 64-bit DCT perceptual hash of a 64x64 grayscale image.
 *
 * Block-averages to 32x32, applies an orthonormal DCT-II, compares the low
 * 8x8 coefficient block against the median of its non-DC coefficients.
 *
 * @param {ArrayLike<ArrayLike<number>>|ArrayLike<number>} gray64x64
 * @returns {string} 16 lowercase hex characters
 */
export function computeDctPhash(gray64x64) {
  const gray = asGray64(gray64x64);
  const blocks = Array.from({ length: DCT_N }, () => new Float64Array(DCT_N));
  for (let by = 0; by < DCT_N; by += 1) {
    for (let bx = 0; bx < DCT_N; bx += 1) {
      const r0 = by * 2;
      const c0 = bx * 2;
      blocks[by][bx] =
        (gray[r0][c0] + gray[r0][c0 + 1] + gray[r0 + 1][c0] + gray[r0 + 1][c0 + 1]) / 4;
    }
  }
  const temp = Array.from({ length: DCT_N }, () => new Float64Array(DCT_N));
  for (let i = 0; i < DCT_N; i += 1) {
    for (let j = 0; j < DCT_N; j += 1) {
      let sum = 0;
      for (let k = 0; k < DCT_N; k += 1) {
        sum += DCT32[i][k] * blocks[k][j];
      }
      temp[i][j] = sum;
    }
  }
  const coeffs = Array.from({ length: DCT_N }, () => new Float64Array(DCT_N));
  for (let i = 0; i < DCT_N; i += 1) {
    for (let j = 0; j < DCT_N; j += 1) {
      let sum = 0;
      for (let k = 0; k < DCT_N; k += 1) {
        sum += temp[i][k] * DCT32[j][k];
      }
      coeffs[i][j] = sum;
    }
  }

  const low = [];
  for (let i = 0; i < 8; i += 1) {
    for (let j = 0; j < 8; j += 1) {
      low.push(coeffs[i][j]);
    }
  }
  const median = medianOf(low.slice(1));
  let bits = "";
  for (const value of low) {
    bits += value > median ? "1" : "0";
  }
  return BigInt(`0b${bits}`).toString(16).padStart(16, "0");
}

function medianOf(values) {
  const sorted = [...values].sort((a, b) => a - b);
  const mid = Math.floor(sorted.length / 2);
  if (sorted.length === 0) {
    return 0;
  }
  return sorted.length % 2 === 0 ? (sorted[mid - 1] + sorted[mid]) / 2 : sorted[mid];
}

function toBigIntHash(value) {
  if (typeof value === "bigint") {
    return value;
  }
  if (typeof value === "number") {
    return BigInt(Math.trunc(value));
  }
  const text = String(value).trim();
  if (!/^[0-9a-f]+$/i.test(text)) {
    throw new TypeError(`not a hexadecimal perceptual hash: ${text}`);
  }
  return BigInt(`0x${text}`);
}

function popcount64(value) {
  let bits = value;
  let count = 0;
  while (bits > 0n) {
    count += Number(bits & 1n);
    bits >>= 1n;
  }
  return count;
}

/**
 * Hamming distance between two 64-bit hex perceptual hashes.
 * @param {string|bigint|number} hashA
 * @param {string|bigint|number} hashB
 * @returns {number} 0..64
 */
export function hammingDistanceHex(hashA, hashB) {
  return popcount64(toBigIntHash(hashA) ^ toBigIntHash(hashB));
}

/**
 * @param {string|bigint|number} hashA
 * @param {string|bigint|number} hashB
 * @param {number} threshold
 * @returns {boolean} true when the two hashes describe a near-duplicate photo
 */
export function isDuplicatePhash(hashA, hashB, threshold = PHASH_HAMMING_THRESHOLD) {
  return hammingDistanceHex(hashA, hashB) <= threshold;
}

/* -------------------------------------------------------------------------- */
/* Image composition metrics                                                   */
/* -------------------------------------------------------------------------- */

const EMPTY_PHOTO_METRICS = Object.freeze({
  photo_brightness: 0,
  photo_contrast: 0,
  photo_sharpness: 0,
  photo_entropy: 0,
  photo_center_ratio: 0,
  photo_aspect_ratio: 0,
});

/** @returns {Record<string, number>} the six photo features, all zero */
export function emptyPhotoMetrics() {
  return { ...EMPTY_PHOTO_METRICS };
}

/**
 * Composition descriptors from Canvas `ImageData`, matching
 * `image_metrics_from_rgb` in the Python pipeline.
 *
 * @param {Uint8ClampedArray|Uint8Array|number[]} rgba
 * @param {number} width
 * @param {number} height
 * @returns {Record<string, number>}
 */
export function extractImageMetricsFromRgba(rgba, width, height) {
  if (!rgba) {
    throw new TypeError("extractImageMetricsFromRgba requires RGBA data");
  }
  if (!Number.isInteger(width) || !Number.isInteger(height) || width <= 0 || height <= 0) {
    throw new RangeError("extractImageMetricsFromRgba requires positive integer dimensions");
  }
  if (rgba.length < width * height * 4) {
    throw new RangeError("extractImageMetricsFromRgba received fewer RGBA values than width*height*4");
  }

  const luminance = new Float64Array(width * height);
  let sum = 0;
  for (let i = 0; i < width * height; i += 1) {
    const src = i * 4;
    const value = (0.2126 * rgba[src] + 0.7152 * rgba[src + 1] + 0.0722 * rgba[src + 2]) / 255;
    luminance[i] = value;
    sum += value;
  }
  const mean = sum / luminance.length;
  let sqSum = 0;
  for (let i = 0; i < luminance.length; i += 1) {
    sqSum += (luminance[i] - mean) ** 2;
  }
  const std = Math.sqrt(sqSum / luminance.length);

  const at = (x, y) => luminance[clampIndex(y, height) * width + clampIndex(x, width)];
  let lapSum = 0;
  let lapSqSum = 0;
  for (let y = 0; y < height; y += 1) {
    for (let x = 0; x < width; x += 1) {
      const lap = -4 * at(x, y) + at(x, y - 1) + at(x, y + 1) + at(x - 1, y) + at(x + 1, y);
      lapSum += lap;
      lapSqSum += lap * lap;
    }
  }
  const lapMean = lapSum / luminance.length;
  const lapVar = Math.max(0, lapSqSum / luminance.length - lapMean * lapMean);

  const bins = new Float64Array(256);
  for (let i = 0; i < luminance.length; i += 1) {
    bins[Math.min(255, Math.max(0, Math.floor(luminance[i] * 256)))] += 1;
  }
  let entropyBits = 0;
  for (const count of bins) {
    if (count > 0) {
      const p = count / luminance.length;
      entropyBits -= p * Math.log2(p);
    }
  }

  const y0 = Math.floor(height * 0.25);
  const y1 = Math.max(Math.floor(height * 0.75), y0 + 1);
  const x0 = Math.floor(width * 0.25);
  const x1 = Math.max(Math.floor(width * 0.75), x0 + 1);
  let centerSum = 0;
  let centerCount = 0;
  let borderSum = 0;
  let borderCount = 0;
  for (let y = 0; y < height; y += 1) {
    for (let x = 0; x < width; x += 1) {
      const inside = y >= y0 && y < y1 && x >= x0 && x < x1;
      const value = luminance[y * width + x];
      if (inside) {
        centerSum += value;
        centerCount += 1;
      } else {
        borderSum += value;
        borderCount += 1;
      }
    }
  }
  const center = centerCount > 0 ? centerSum / centerCount : mean;
  const border = borderCount > 0 ? borderSum / borderCount : center;

  return {
    photo_brightness: clamp01(mean),
    photo_contrast: clamp01(std),
    photo_sharpness: clamp01(lapVar * 100),
    photo_entropy: clamp01(entropyBits / 8),
    photo_center_ratio: clamp01(center / Math.max(1e-6, center + border)),
    photo_aspect_ratio: width / Math.max(1, height),
  };
}

function clampIndex(value, limit) {
  if (value < 0) {
    return 0;
  }
  return value >= limit ? limit - 1 : value;
}

function clamp01(value) {
  if (!Number.isFinite(value)) {
    return 0;
  }
  return Math.min(1, Math.max(0, value));
}

/* -------------------------------------------------------------------------- */
/* Counterfactual lift tips                                                    */
/* -------------------------------------------------------------------------- */

/** Mirrors `COUNTERFACTUAL_TIPS` in the Python pipeline. */
export const COUNTERFACTUAL_RULES = Object.freeze([
  {
    id: "brightness_low",
    feature: "photo_brightness",
    op: "lt",
    value: 0.42,
    title: "Brighten the hero photo",
    detail:
      "Photos under 42% mean luminance lose detail on mobile screens. Shoot near a window or lift exposure ~+0.15 EV.",
    estDeltaPawpularity: 4.5,
  },
  {
    id: "brightness_high",
    feature: "photo_brightness",
    op: "gt",
    value: 0.88,
    title: "Recover blown-out highlights",
    detail: "Highlights above 88% clip fur texture. Pull exposure down ~-0.2 EV so the face keeps detail.",
    estDeltaPawpularity: 2.5,
  },
  {
    id: "contrast_low",
    feature: "photo_contrast",
    op: "lt",
    value: 0.16,
    title: "Add tonal separation",
    detail: "Flat lighting merges the pet with the background. Use side light or a gentle S-curve in post.",
    estDeltaPawpularity: 3.2,
  },
  {
    id: "sharpness_low",
    feature: "photo_sharpness",
    op: "lt",
    value: 0.18,
    title: "Sharpen the face",
    detail: "Soft focus reads as an old listing. Focus on the eyes and keep shutter speed >= 1/250 s.",
    estDeltaPawpularity: 4.0,
  },
  {
    id: "center_low",
    feature: "photo_center_ratio",
    op: "lt",
    value: 0.55,
    title: "Center the pet in frame",
    detail: "The subject is drifting toward the border. Crop so the face sits in the central third.",
    estDeltaPawpularity: 2.8,
  },
  {
    id: "entropy_low",
    feature: "photo_entropy",
    op: "lt",
    value: 0.62,
    title: "Introduce a calm, distinct background",
    detail: "Very plain backgrounds flatten attention. A soft, uncluttered backdrop adds context without noise.",
    estDeltaPawpularity: 2.0,
  },
  {
    id: "score_low",
    feature: "pawpularity",
    op: "lt",
    value: 45,
    title: "Reshoot the cover photo",
    detail:
      "Below 45/100 the listing thumbnail rarely earns a click. A single clean, eye-level portrait usually lifts attention most.",
    estDeltaPawpularity: 6.0,
  },
]);

/**
 * Actionable photo/profile lift tips with estimated Pawpularity deltas.
 *
 * @param {Record<string, number>} metrics six composition descriptors
 * @param {number} pawpularityScore model score in [1, 100]
 * @returns {Array<{id:string,feature:string,title:string,detail:string,observed:number,threshold:number,estDeltaPawpularity:number}>}
 */
export function computeCounterfactualTips(metrics, pawpularityScore) {
  const values = { ...EMPTY_PHOTO_METRICS, ...(metrics || {}) };
  const score =
    pawpularityScore === null || pawpularityScore === undefined ? Number.NaN : Number(pawpularityScore);
  values.pawpularity = Number.isFinite(score) ? score : Number.NaN;
  const tips = [];
  for (const rule of COUNTERFACTUAL_RULES) {
    const observed = values[rule.feature];
    if (!Number.isFinite(observed)) {
      continue;
    }
    const triggered = rule.op === "lt" ? observed < rule.value : observed > rule.value;
    if (!triggered) {
      continue;
    }
    tips.push({
      id: rule.id,
      feature: rule.feature,
      title: rule.title,
      detail: rule.detail,
      observed: round(observed, 4),
      threshold: rule.value,
      estDeltaPawpularity: rule.estDeltaPawpularity,
    });
  }
  return tips.sort((a, b) => b.estDeltaPawpularity - a.estDeltaPawpularity);
}

function round(value, digits) {
  const factor = 10 ** digits;
  return Math.round(value * factor) / factor;
}

/* -------------------------------------------------------------------------- */
/* Anti-abuse ledger                                                          */
/* -------------------------------------------------------------------------- */

const LEDGER_DEFAULTS = Object.freeze({
  windowMs: 60_000,
  maxPledgesPerWindow: 5,
  burstWindowMs: 5_000,
  burstMaxPledges: 3,
  dailyWindowMs: 86_400_000,
  dailyCapUsd: 250,
  poolCapUsd: 10_000,
  maxSinglePledgeUsd: 500,
  duplicateHammingThreshold: PHASH_HAMMING_THRESHOLD,
  maxImagesPerWindow: 8,
});

/**
 * Sliding-window rate limiter + velocity burst detector + duplicate pHash
 * flagger + sponsor-pool guard, with an auditable anomaly log.
 *
 * Time is injectable (`now`) so the behaviour is deterministic under test.
 */
export class AntiAbuseLedger {
  constructor(options = {}) {
    const settings = { ...LEDGER_DEFAULTS, ...(options || {}) };
    this.settings = { ...settings };
    this.now = typeof settings.now === "function" ? settings.now : () => Date.now();
    this.pledges = [];
    this.images = [];
    this.poolUsedUsd = 0;
    this.anomalies = [];
    this.knownHashes = [];
  }

  /** @returns {number} monotonically injected clock value */
  clock() {
    return Number(this.now());
  }

  _pushAnomaly(type, sessionId, detail, timestamp) {
    const entry = { type, sessionId, detail, at: timestamp };
    this.anomalies.push(entry);
    if (this.anomalies.length > 200) {
      this.anomalies.splice(0, this.anomalies.length - 200);
    }
    return entry;
  }

  _within(entries, key, sinceMs, timestamp) {
    return entries.filter((entry) => timestamp - entry[key] < sinceMs);
  }

  /**
   * Register an uploaded photo hash, flagging near-duplicates of anything the
   * ledger has already seen for this session or globally.
   *
   * @param {{sessionId?: string, pHash: string|bigint, timestamp?: number}} input
   * @returns {{accepted: boolean, duplicate: boolean, distance: number|null, matches: Array<{sessionId:string,pHash:string}>}}
   */
  registerImage(input) {
    const { sessionId = "anon", pHash } = input || {};
    if (pHash === undefined || pHash === null) {
      throw new TypeError("registerImage requires a pHash");
    }
    const timestamp = Number.isFinite(input?.timestamp) ? input.timestamp : this.clock();
    const hash = BigInt(`0x${String(pHash)}`);
    let bestDistance = null;
    const matches = [];
    for (const known of this.knownHashes) {
      const distance = hammingDistanceHex(hash, known.hash);
      if (bestDistance === null || distance < bestDistance) {
        bestDistance = distance;
      }
      if (distance <= this.settings.duplicateHammingThreshold) {
        matches.push({ sessionId: known.sessionId, pHash: known.hash.toString(16).padStart(16, "0") });
      }
    }
    if (matches.length > 0) {
      this._pushAnomaly(
        "duplicate_phash",
        sessionId,
        `near-duplicate photo (hamming ${bestDistance} <= ${this.settings.duplicateHammingThreshold})`,
        timestamp,
      );
      return { accepted: false, duplicate: true, distance: bestDistance, matches };
    }

    const recent = this._within(this.images, "at", this.settings.windowMs, timestamp);
    if (recent.filter((entry) => entry.sessionId === sessionId).length >= this.settings.maxImagesPerWindow) {
      this._pushAnomaly("image_rate_limited", sessionId, "image upload window exceeded", timestamp);
      return { accepted: false, duplicate: false, distance: bestDistance, matches, reason: "rate_limited" };
    }

    this.images.push({ sessionId, hash, at: timestamp });
    this.knownHashes.push({ sessionId, hash });
    return { accepted: true, duplicate: false, distance: bestDistance, matches };
  }

  /**
   * Attempt a pledge. Returns an auditable accept/reject decision.
   *
   * @param {{sessionId?: string, amountUsd: number, pHash?: string|null, isHuman?: boolean, timestamp?: number}} input
   */
  recordPledge(input) {
    const {
      sessionId = "anon",
      amountUsd,
      pHash = null,
      isHuman = true,
      timestamp = this.clock(),
    } = input || {};
    const amount = Number(amountUsd);
    const base = {
      sessionId,
      amountUsd: Number.isFinite(amount) ? round(amount, 2) : null,
      at: timestamp,
      duplicate: false,
    };

    if (!Number.isFinite(amount) || amount <= 0) {
      this._pushAnomaly("invalid_amount", sessionId, `amount ${amountUsd} rejected`, timestamp);
      return { ...base, accepted: false, reason: "invalid_amount", ...this._state(sessionId, timestamp) };
    }
    if (amount > this.settings.maxSinglePledgeUsd) {
      this._pushAnomaly("amount_over_cap", sessionId, `amount ${amount} over single-pledge cap`, timestamp);
      return { ...base, accepted: false, reason: "amount_over_cap", ...this._state(sessionId, timestamp) };
    }
    if (pHash !== null && pHash !== undefined) {
      let duplicate = false;
      for (const known of this.knownHashes) {
        if (hammingDistanceHex(pHash, known.hash) <= this.settings.duplicateHammingThreshold) {
          duplicate = true;
          break;
        }
      }
      if (duplicate) {
        this._pushAnomaly("duplicate_listing", sessionId, "pledge targeted an already-registered photo hash", timestamp);
        return { ...base, duplicate: true, accepted: false, reason: "duplicate_listing", ...this._state(sessionId, timestamp) };
      }
    }

    const sessionPledges = this.pledges.filter((entry) => entry.sessionId === sessionId);
    const burstCount = sessionPledges.filter(
      (entry) => timestamp - entry.at < this.settings.burstWindowMs,
    ).length;
    if (!isHuman && burstCount >= this.settings.burstMaxPledges) {
      this._pushAnomaly(
        "velocity_burst",
        sessionId,
        `${burstCount} pledges inside ${this.settings.burstWindowMs}ms from a non-human client`,
        timestamp,
      );
      return { ...base, accepted: false, reason: "velocity_burst", ...this._state(sessionId, timestamp) };
    }

    const windowCount = sessionPledges.filter(
      (entry) => timestamp - entry.at < this.settings.windowMs,
    ).length;
    if (windowCount >= this.settings.maxPledgesPerWindow) {
      this._pushAnomaly("rate_limited", sessionId, `${windowCount} pledges inside ${this.settings.windowMs}ms`, timestamp);
      return { ...base, accepted: false, reason: "rate_limited", ...this._state(sessionId, timestamp) };
    }

    const dailyUsed = sessionPledges
      .filter((entry) => timestamp - entry.at < this.settings.dailyWindowMs)
      .reduce((total, entry) => total + entry.amountUsd, 0);
    if (dailyUsed + amount > this.settings.dailyCapUsd) {
      this._pushAnomaly("daily_cap", sessionId, `daily cap ${this.settings.dailyCapUsd} would be exceeded`, timestamp);
      return { ...base, accepted: false, reason: "daily_cap", ...this._state(sessionId, timestamp) };
    }
    if (this.poolUsedUsd + amount > this.settings.poolCapUsd) {
      this._pushAnomaly("pool_exhausted", sessionId, "sponsor pool protection triggered", timestamp);
      return {
        ...base,
        accepted: false,
        reason: "pool_exhausted",
        ...this._state(sessionId, timestamp),
        poolProtectionActive: true,
      };
    }

    this.pledges.push({ sessionId, amountUsd: amount, at: timestamp, isHuman });
    this.poolUsedUsd += amount;
    return { ...base, accepted: true, reason: null, ...this._state(sessionId, timestamp) };
  }

  _state(sessionId, timestamp) {
    const sessionPledges = this.pledges.filter((entry) => entry.sessionId === sessionId);
    const dailyUsed = sessionPledges
      .filter((entry) => timestamp - entry.at < this.settings.dailyWindowMs)
      .reduce((total, entry) => total + entry.amountUsd, 0);
    const windowCount = sessionPledges.filter(
      (entry) => timestamp - entry.at < this.settings.windowMs,
    ).length;
    return {
      sessionDailyUsedUsd: round(dailyUsed, 2),
      sessionDailyRemainingUsd: round(Math.max(0, this.settings.dailyCapUsd - dailyUsed), 2),
      sessionPledgesInWindow: windowCount,
      poolUsedUsd: round(this.poolUsedUsd, 2),
      poolRemainingUsd: round(Math.max(0, this.settings.poolCapUsd - this.poolUsedUsd), 2),
      poolProtectionActive: this.poolUsedUsd >= this.settings.poolCapUsd,
      anomalyCount: this.anomalies.length,
    };
  }

  /** @returns {{pledges:number, acceptedUsd:number, images:number, anomalies:number, poolUsedUsd:number}} */
  summary() {
    return {
      pledges: this.pledges.length,
      acceptedUsd: round(
        this.pledges.reduce((total, entry) => total + entry.amountUsd, 0),
        2,
      ),
      images: this.images.length,
      anomalies: this.anomalies.length,
      poolUsedUsd: round(this.poolUsedUsd, 2),
      poolCapUsd: this.settings.poolCapUsd,
      anomalyTypes: this.anomalies.reduce((acc, entry) => {
        acc[entry.type] = (acc[entry.type] || 0) + 1;
        return acc;
      }, {}),
    };
  }

  /** @returns {Array<{type:string,sessionId:string,detail:string,at:number}>} */
  auditLog() {
    return this.anomalies.map((entry) => ({ ...entry }));
  }
}

/* -------------------------------------------------------------------------- */
/* Fair sponsor allocation                                                    */
/* -------------------------------------------------------------------------- */

/**
 * Weight each share by `floorWeight + P(wait > 100d) * (1 + unmet medical need)`.
 * A per-pet cap prevents any single listing from draining the pool.
 *
 * @param {Array<{id:string|number, risk?:number, waitProb?:number, medicalNeed?:number}>} pets
 * @param {number} poolAmount
 * @param {{maxSharePerPet?:number, floorWeight?:number}} [options]
 */
export function allocateSponsorBudget(pets, poolAmount, options = {}) {
  const pool = Number(poolAmount);
  if (!Number.isFinite(pool) || pool <= 0) {
    throw new RangeError("allocateSponsorBudget requires a positive pool amount");
  }
  const list = Array.isArray(pets) ? pets : [];
  if (list.length === 0) {
    return { poolAmount: round(pool, 2), allocatedUsd: 0, unallocatedUsd: round(pool, 2), allocations: [] };
  }
  const maxSharePerPet = clamp01(options.maxSharePerPet ?? 0.25) || 0.25;
  const floorWeight = Math.max(0, options.floorWeight ?? 0.05);
  const cap = pool * maxSharePerPet;

  const entries = list.map((pet, index) => {
    const risk = clamp01(pet?.risk ?? pet?.waitProb ?? 0);
    const need = clamp01(pet?.medicalNeed ?? 0);
    return {
      id: pet?.id ?? index,
      risk,
      medicalNeed: need,
      weight: floorWeight + risk * (1 + need),
      amountUsd: 0,
      capped: false,
    };
  });

  const totalWeight = entries.reduce((total, entry) => total + entry.weight, 0);
  for (const entry of entries) {
    const share = totalWeight > 0 ? (entry.weight / totalWeight) * pool : 0;
    if (share > cap) {
      entry.amountUsd = cap;
      entry.capped = true;
    } else {
      entry.amountUsd = share;
    }
  }

  const totalAllocated = entries.reduce((total, entry) => total + entry.amountUsd, 0);
  return {
    poolAmount: round(pool, 2),
    maxSharePerPet,
    perPetCapUsd: round(cap, 2),
    allocatedUsd: round(totalAllocated, 2),
    unallocatedUsd: round(Math.max(0, pool - totalAllocated), 2),
    allocations: entries
      .map((entry) => ({
        id: entry.id,
        risk: round(entry.risk, 4),
        medicalNeed: round(entry.medicalNeed, 4),
        weight: round(entry.weight, 4),
        weightShare: round(totalWeight > 0 ? entry.weight / totalWeight : 0, 4),
        amountUsd: round(entry.amountUsd, 2),
        capped: entry.capped,
      }))
      .sort((a, b) => b.amountUsd - a.amountUsd),
  };
}

/* -------------------------------------------------------------------------- */
/* Feature extraction                                                         */
/* -------------------------------------------------------------------------- */

function numeric(value, fallback = 0) {
  const parsed = typeof value === "number" ? value : Number.parseFloat(value);
  return Number.isFinite(parsed) ? parsed : fallback;
}

/**
 * Build the exact float32 tensor the distilled adoption student expects.
 *
 * Feature order comes from `meta.student_features` (falling back to
 * `STUDENT_FEATURES`), so a schema change in the pipeline breaks loudly here
 * rather than silently mis-aligning columns.
 *
 * @param {Record<string, unknown>} listing
 * @param {Record<string, any>} [meta] contents of models/shelterboost_meta.json
 * @returns {Float32Array}
 */
export function extractFeaturesFromListing(listing, meta = {}) {
  const item = listing || {};
  const names =
    Array.isArray(meta?.student_features) && meta.student_features.length > 0
      ? meta.student_features
      : STUDENT_FEATURES;
  const medians = meta?.feature_medians || {};
  const text = describeText(item.Description ?? item.description ?? "", meta?.leak_blocklist || LEAK_BLOCKLIST);
  const photo = { ...EMPTY_PHOTO_METRICS, ...(item.photo_metrics || {}) };
  for (const key of PHOTO_FEATURE_COLUMNS) {
    if (item[key] !== undefined) {
      photo[key] = numeric(item[key], photo[key]);
    }
  }

  const age = Math.max(0, numeric(item.Age, medians.Age ?? 0));
  const breed2 = numeric(item.Breed2, medians.Breed2 ?? 0);
  const vaccinated = numeric(item.Vaccinated, medians.Vaccinated ?? 0);
  const dewormed = numeric(item.Dewormed, medians.Dewormed ?? 0);
  const sterilized = numeric(item.Sterilized, medians.Sterilized ?? 0);
  const health = numeric(item.Health, medians.Health ?? 0);
  const maturity = numeric(item.MaturitySize, medians.MaturitySize ?? 0);

  const rawState = numeric(item.State, medians.State ?? 41326);
  const medianState = numeric(medians.State, 41326);
  const stateValue =
    medianState >= 40000 && rawState > 0 && rawState < 40000 ? medianState : rawState;

  const base = {
    Type: numeric(item.Type, medians.Type ?? 0),
    Age: age,
    Breed1: numeric(item.Breed1, medians.Breed1 ?? 0),
    Breed2: breed2,
    Gender: numeric(item.Gender, medians.Gender ?? 0),
    Color1: numeric(item.Color1, medians.Color1 ?? 0),
    Color2: numeric(item.Color2, medians.Color2 ?? 0),
    Color3: numeric(item.Color3, medians.Color3 ?? 0),
    MaturitySize: maturity,
    FurLength: numeric(item.FurLength, medians.FurLength ?? 0),
    Vaccinated: vaccinated,
    Dewormed: dewormed,
    Sterilized: sterilized,
    Health: health,
    State: stateValue,
    age_log: Math.log1p(age),
    is_mixed_breed: breed2 > 0 ? 1 : 0,
    medical_score:
      ((vaccinated === 1 ? 1 : 0) +
        (dewormed === 1 ? 1 : 0) +
        (sterilized === 1 ? 1 : 0) +
        (health === 1 ? 1 : 0)) /
      4,
    is_baby: maturity === 1 ? 1 : 0,
    desc_len_clean: text.desc_len_clean,
    desc_word_count: text.desc_word_count,
    has_desc: text.has_desc,
    desc_leak_flagged: text.desc_leak_flagged,
    ...photo,
  };

  const tensor = new Float32Array(names.length);
  names.forEach((name, index) => {
    const value = base[name];
    tensor[index] = Number.isFinite(value) ? value : numeric(medians[name], 0);
  });
  return tensor;
}

/**
 * Build the float32 tensor for the Pawpularity student (12 composition flags +
 * 6 image descriptors).
 *
 * @param {Record<string, unknown>} listing
 * @param {Record<string, any>} [meta]
 * @returns {Float32Array}
 */
export function extractPawFeaturesFromListing(listing, meta = {}) {
  const item = listing || {};
  const names =
    Array.isArray(meta?.pawpularity_student?.features) && meta.pawpularity_student.features.length > 0
      ? meta.pawpularity_student.features
      : PAW_FEATURES;
  const photo = { ...EMPTY_PHOTO_METRICS, ...(item.photo_metrics || {}) };
  for (const key of PHOTO_FEATURE_COLUMNS) {
    if (item[key] !== undefined) {
      photo[key] = numeric(item[key], photo[key]);
    }
  }
  const flags = PAW_COMPOSITION_FLAGS.reduce((acc, flag) => ({ ...acc, [flag]: 0 }), {});
  const source = { ...flags, ...photo, ...(item.paw_flags || {}), ...item };
  const tensor = new Float32Array(names.length);
  names.forEach((name, index) => {
    tensor[index] = numeric(source[name], 0);
  });
  return tensor;
}

/**
 * Map a raw adoption student output (expected ordinal 0..4) to an ordered
 * AdoptionSpeed label and a calibrated P(wait > 100d) risk score.
 *
 * @param {number} expectedOrdinal
 * @param {{a:number,b:number}} [riskLogistic] `meta.adoption_student.risk_logistic`
 * @param {number[]} [thresholds] `meta.thresholds`
 */
export function summariseAdoptionPrediction(expectedOrdinal, riskLogistic, thresholds) {
  const value = Math.min(4, Math.max(0, numeric(expectedOrdinal, 0)));
  const cuts =
    Array.isArray(thresholds) && thresholds.length === 4 ? [...thresholds].sort((a, b) => a - b) : [0.5, 1.5, 2.5, 3.5];
  let label = 0;
  for (const cut of cuts) {
    if (value >= cut) {
      label += 1;
    }
  }
  const a = numeric(riskLogistic?.a, 1);
  const b = numeric(riskLogistic?.b, 0);
  const risk = 1 / (1 + Math.exp(-(a * value + b)));
  const waitDays = Math.round([7, 21, 45, 90, 150][label]);
  return {
    expectedOrdinal: round(value, 4),
    adoptionSpeed: label,
    waitBucketDays: waitDays,
    risk: round(Math.min(1, Math.max(0, risk)), 4),
    thresholds: cuts,
  };
}

/* -------------------------------------------------------------------------- */
/* Cost model                                                                 */
/* -------------------------------------------------------------------------- */

const CDN_TIERS = Object.freeze([
  { minUsers: 0, monthlyUsd: 0 },
  { minUsers: 100_000, monthlyUsd: 0.45 },
]);

/**
 * Hosting + inference cost per 1,000 active users, mirroring
 * `compute_cost_model` in the Python pipeline.
 *
 * @param {number} activeUsers
 * @param {number} avgDonationUsd
 * @param {number} conversionRate
 */
export function computeCostModel(activeUsers = 1000, avgDonationUsd = 18, conversionRate = 0.06) {
  const users = Math.max(0, Math.trunc(numeric(activeUsers, 0)));
  const donations = Math.max(0, numeric(avgDonationUsd, 0));
  const conversion = clamp01(numeric(conversionRate, 0));
  const donors = users * conversion;
  const fundsRaised = donors * donations;
  let cdnMonthly = 0;
  for (const tier of CDN_TIERS) {
    if (users >= tier.minUsers) {
      cdnMonthly = tier.monthlyUsd;
    }
  }
  const monthlyCost = cdnMonthly;
  return {
    activeUsers: users,
    donors: round(donors, 3),
    avgDonationUsd: donations,
    conversionRate: conversion,
    inferenceCostPer1k: 0,
    inferenceCostPer1kUsers: 0,
    dbCostPer1k: 0,
    gpuInferenceUsd: 0,
    apiKeyRequired: false,
    cdnMonthlyUsd: cdnMonthly,
    monthlyHostingCostUsd: round(monthlyCost, 4),
    costPer1kUsersUsd: round((monthlyCost / Math.max(1, users)) * 1000, 6),
    fundsRaisedUsd: round(fundsRaised, 2),
    netMarginUsd: round(fundsRaised - monthlyCost, 2),
  };
}

/**
 * Convert an RGBA pixel buffer (width x height) to a float32 NCHW tensor
 * [1, 3, size, size] scaled to [0, 1] RGB for the ConvNeXt-Pico ONNX student.
 *
 * @param {Uint8ClampedArray|Uint8Array|number[]} rgba
 * @param {number} width
 * @param {number} height
 * @param {number} [size=224]
 * @returns {Float32Array}
 */
export function rgbaToNchwFloat32(rgba, width, height, size = 224) {
  if (!rgba || width <= 0 || height <= 0 || size <= 0) {
    throw new RangeError("rgbaToNchwFloat32 requires valid rgba data and positive dimensions");
  }
  if (rgba.length < width * height * 4) {
    throw new RangeError("rgbaToNchwFloat32 received fewer RGBA values than width*height*4");
  }
  const plane = size * size;
  const out = new Float32Array(3 * plane);
  for (let y = 0; y < size; y += 1) {
    const sy = Math.min(height - 1, Math.floor((y * height) / size));
    for (let x = 0; x < size; x += 1) {
      const sx = Math.min(width - 1, Math.floor((x * width) / size));
      const src = (sy * width + sx) * 4;
      const dst = y * size + x;
      out[dst] = rgba[src] / 255;
      out[plane + dst] = rgba[src + 1] / 255;
      out[2 * plane + dst] = rgba[src + 2] / 255;
    }
  }
  return out;
}

/**
 * Blend calibrated tabular wait risk with the vision CNN wait risk in log-odds
 * space when an uploaded photo has been scored by the int8 vision student.
 *
 * @param {number} tabularRisk probability in (0, 1)
 * @param {number} visualRisk probability in (0, 1)
 * @param {number} [visualWeight=0.3]
 * @returns {number}
 */
export function blendTabularAndVisualRisk(tabularRisk, visualRisk, visualWeight = 0.3) {
  const t = Math.min(0.999, Math.max(0.001, numeric(tabularRisk, 0.5)));
  const v = Math.min(0.999, Math.max(0.001, numeric(visualRisk, 0.5)));
  const w = Math.min(1, Math.max(0, numeric(visualWeight, 0.3)));
  const lt = Math.log(t / (1 - t));
  const lv = Math.log(v / (1 - v));
  const fused = 1 / (1 + Math.exp(-((1 - w) * lt + w * lv)));
  return round(Math.min(1, Math.max(0, fused)), 4);
}

/* -------------------------------------------------------------------------- */
/* Catalogs — human-readable intake pickers                                    */
/* -------------------------------------------------------------------------- */

/** Common dog and cat breeds mapped to the PetFinder.my numeric Breed1 codes. */
export const BREED_CATALOG = Object.freeze([
  { id: 307, species: "Dog", name: "Mixed Breed" },
  { id: 15, species: "Dog", name: "Labrador Retriever" },
  { id: 201, species: "Dog", name: "Golden Retriever" },
  { id: 224, species: "Dog", name: "Poodle" },
  { id: 59, species: "Dog", name: "Beagle" },
  { id: 137, species: "Dog", name: "Terrier" },
  { id: 300, species: "Dog", name: "Shih Tzu" },
  { id: 235, species: "Dog", name: "Husky" },
  { id: 184, species: "Dog", name: "German Shepherd" },
  { id: 102, species: "Dog", name: "Cocker Spaniel" },
  { id: 202, species: "Cat", name: "Domestic Short Hair" },
  { id: 266, species: "Cat", name: "Domestic Short Hair" },
  { id: 265, species: "Cat", name: "Domestic Medium Hair" },
  { id: 264, species: "Cat", name: "Domestic Long Hair" },
  { id: 262, species: "Cat", name: "Domestic Short Hair" },
  { id: 263, species: "Cat", name: "Domestic Long Hair" },
  { id: 111, species: "Cat", name: "Siamese" },
  { id: 151, species: "Cat", name: "Persian" },
  { id: 274, species: "Cat", name: "Calico" },
  { id: 278, species: "Cat", name: "Tabby" },
].map((entry) => Object.freeze(entry)));

/** Fur/coat colour codes with accessible swatch hexes. */
export const COLOR_CATALOG = Object.freeze([
  { id: 1, name: "Black", hex: "#1c1c1c" },
  { id: 2, name: "Brown", hex: "#6b4423" },
  { id: 3, name: "Golden", hex: "#c8901e" },
  { id: 4, name: "Yellow", hex: "#e8c84a" },
  { id: 5, name: "Cream", hex: "#f0e2c8" },
  { id: 6, name: "Gray", hex: "#808080" },
  { id: 7, name: "White", hex: "#f4f4f4" },
].map((entry) => Object.freeze(entry)));

/** All 15 Malaysian state/territory codes used by the adoption dataset. */
export const STATE_CATALOG = Object.freeze([
  { id: 41324, name: "Johor" },
  { id: 41325, name: "Kedah" },
  { id: 41326, name: "Selangor" },
  { id: 41327, name: "Pulau Pinang" },
  { id: 41328, name: "Pahang" },
  { id: 41329, name: "Negeri Sembilan" },
  { id: 41330, name: "Perak" },
  { id: 41331, name: "Kelantan" },
  { id: 41332, name: "Terengganu" },
  { id: 41333, name: "Melaka" },
  { id: 41334, name: "Sarawak" },
  { id: 41335, name: "Sabah" },
  { id: 41336, name: "Perlis" },
  { id: 41337, name: "Kuala Lumpur" },
  { id: 41415, name: "Putrajaya" },
].map((entry) => Object.freeze(entry)));

function normalizeLabel(value) {
  return String(value ?? "")
    .trim()
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, " ");
}

function findByCatalogName(catalog, value) {
  const key = normalizeLabel(value);
  if (key.length === 0) {
    return null;
  }
  for (const entry of catalog) {
    if (normalizeLabel(entry.name) === key) {
      return entry;
    }
  }
  for (const entry of catalog) {
    if (normalizeLabel(entry.name).includes(key) || key.includes(normalizeLabel(entry.name))) {
      return entry;
    }
  }
  return null;
}

function findByCatalogId(catalog, value) {
  const numericValue = Number(value);
  if (!Number.isFinite(numericValue)) {
    return null;
  }
  return catalog.find((entry) => entry.id === numericValue) ?? null;
}

function resolveCode(value, catalog, fallback = 0) {
  if (value === null || value === undefined || String(value).trim() === "") {
    return fallback;
  }
  const byName = findByCatalogName(catalog, value);
  if (byName) {
    return byName.id;
  }
  const parsed = Number(String(value).trim());
  if (Number.isFinite(parsed) && parsed > 0) {
    return parsed;
  }
  return fallback;
}

/* -------------------------------------------------------------------------- */
/* Calibrated nested-OOF fusion                                               */
/* -------------------------------------------------------------------------- */

const FUSION_100D_DEFAULTS = Object.freeze({
  intercept: 0.102526,
  w_logit_tab: 0.464312,
  w_logit_vis: 0.682802,
  w_photo_missing: 0.416403,
});

const FUSION_30D_DEFAULTS = Object.freeze({
  intercept: 0.654045,
  w_logit_tab: 0.387409,
  w_logit_vis: 0.549092,
  w_photo_missing: -0.022729,
});

function logit(probability) {
  const p = Math.min(0.999, Math.max(0.001, Number(probability)));
  return Math.log(p / (1 - p));
}

function sigmoid(value) {
  return 1 / (1 + Math.exp(-value));
}

function resolveFusionParams(fusionParams) {
  const source = fusionParams || {};
  const hasSplit = source.speed4_100d || source.speed3_30d;
  const param100 = hasSplit ? source.speed4_100d : source;
  const param30 = hasSplit ? source.speed3_30d : source;
  return {
    p100: { ...FUSION_100D_DEFAULTS, ...(param100 || {}) },
    p30: { ...FUSION_30D_DEFAULTS, ...(param30 || {}) },
  };
}

/**
 * risk_logistic was fitted on AdoptionSpeed == 4 in shelterboost_pipeline.py.
 * Keep that probability on its original 100-day target. Only the secondary
 * 30-day tabular input uses a prevalence-based shift in log odds.
 */
export function fuseListingRisks(risk100, visualRisk, hasPhoto, meta) {
  const { long_wait_100, long_wait_30 } = meta.target_registry;
  const shift = logit(long_wait_30.prevalence) - logit(long_wait_100.prevalence);
  const risk30Approx = sigmoid(logit(risk100) + shift);
  return fuseCalibratedRisks(risk100, risk30Approx, visualRisk, hasPhoto, meta.calibrated_fusion);
}

/**
 * Apply the calibrated nested-OOF logistic fusion stacker.
 *
 * @param {number} tabRisk100 tabular P(wait > 100d) in (0, 1)
 * @param {number} tabRisk30 tabular P(wait > 30d) in (0, 1)
 * @param {number|null} visRisk vision P(wait > 100d) from the int8 CNN
 * @param {boolean} hasPhoto whether a photo was scored
 * @param {Record<string, any>} [fusionParams] `meta.calibrated_fusion`
 * @returns {{wait100d: number, wait30d: number, usedVision: boolean, mode: string}}
 */
export function fuseCalibratedRisks(tabRisk100, tabRisk30, visRisk, hasPhoto, fusionParams) {
  const params = resolveFusionParams(fusionParams);
  const tab100 = Math.min(0.999, Math.max(0.001, numeric(tabRisk100, 0.5)));
  const tab30 = Math.min(0.999, Math.max(0.001, numeric(tabRisk30, 0.5)));
  const visionUsable = Boolean(hasPhoto) && visRisk !== null && visRisk !== undefined && Number.isFinite(Number(visRisk));
  const visionTerm = visionUsable ? logit(Number(visRisk)) : 0;

  const combine = (p, values) => {
    const linear = visionUsable
      ? values.intercept + values.w_logit_tab * logit(p) + values.w_logit_vis * visionTerm
      : values.intercept + values.w_logit_tab * logit(p) + values.w_photo_missing;
    return clamp01(sigmoid(linear));
  };

  const raw100 = combine(tab100, params.p100);
  const raw30 = combine(tab30, params.p30);
  const wait30d = round(raw30, 4);
  const wait100d = round(Math.min(raw100, raw30), 4);
  return {
    wait100d,
    wait30d,
    usedVision: visionUsable,
    mode: visionUsable ? "fused-int8" : "tabular-only-int8",
  };
}

/* -------------------------------------------------------------------------- */
/* Fair 80/20 spotlight allocation                                            */
/* -------------------------------------------------------------------------- */

function petIdOf(pet, index) {
  if (pet && typeof pet === "object" && pet.id !== undefined && pet.id !== null) {
    return String(pet.id);
  }
  return String(index);
}

function waitRiskOf(pet) {
  if (!pet || typeof pet !== "object") {
    return 0;
  }
  const value = pet.wait100d ?? pet.risk ?? pet.waitProb ?? pet.risk100d ?? 0;
  return clamp01(numeric(value, 0));
}

/**
 * Transparent 80/20 spotlight: most slots go to pets with the longest expected
 * wait, the rest rotate for discovery. Staff can exclude or pin pets.
 *
 * @param {Array<{id?: string, wait100d?: number, risk?: number}>} pets
 * @param {number} maxSlots
 * @param {{priorityShare?: number, excluded?: Iterable<string>, pinned?: Iterable<string>, rotationOffset?: number}} [options]
 * @returns {{selected: Array<object>, priorityIds: string[], discoveryIds: string[], coverageRatio: number}}
 */
export function allocateFairSpotlight(pets, maxSlots, options = {}) {
  const list = Array.isArray(pets) ? pets : [];
  const slots = Math.max(0, Math.trunc(numeric(maxSlots, 0)));
  const priorityShare = clamp01(options.priorityShare ?? 0.8);
  const excludedSet = new Set([...(options.excluded || [])].map(String));
  const pinnedList = [...(options.pinned || [])].map(String);
  const pinnedSet = new Set(pinnedList);
  const rotationOffset = Math.max(0, Math.trunc(numeric(options.rotationOffset, 0)));

  const eligible = list
    .map((pet, index) => ({ pet, id: petIdOf(pet, index), risk: waitRiskOf(pet), index }))
    .filter((entry) => !excludedSet.has(entry.id));

  const byId = new Map(eligible.map((entry) => [entry.id, entry]));
  const selected = [];
  const priorityIds = [];
  const discoveryIds = [];

  for (const pinId of pinnedList) {
    if (selected.length >= slots) {
      break;
    }
    const entry = byId.get(pinId);
    if (entry) {
      selected.push(entry.pet);
      priorityIds.push(entry.id);
      byId.delete(pinId);
    }
  }

  const remaining = [...byId.values()].sort((a, b) => {
    if (b.risk !== a.risk) {
      return b.risk - a.risk;
    }
    return a.id < b.id ? -1 : a.id > b.id ? 1 : 0;
  });
  const slotsLeft = Math.max(0, slots - selected.length);
  const prioritySlots = Math.min(remaining.length, Math.round(slotsLeft * priorityShare));
  const priorityPicks = remaining.slice(0, prioritySlots);
  const discoveryPool = remaining.slice(prioritySlots);
  const discoverySlots = Math.min(discoveryPool.length, slotsLeft - priorityPicks.length);
  const start = discoveryPool.length > 0 ? rotationOffset % discoveryPool.length : 0;
  const rotated = [...discoveryPool.slice(start), ...discoveryPool.slice(0, start)];
  const discoveryPicks = rotated.slice(0, discoverySlots);

  for (const entry of priorityPicks) {
    selected.push(entry.pet);
    priorityIds.push(entry.id);
  }
  for (const entry of discoveryPicks) {
    selected.push(entry.pet);
    discoveryIds.push(entry.id);
  }

  const coverageDenominator = Math.min(slots, eligible.length);
  const coverageRatio = coverageDenominator > 0 ? round(selected.length / coverageDenominator, 4) : eligible.length === 0 ? 0 : 1;
  return { selected, priorityIds, discoveryIds, coverageRatio };
}

/* -------------------------------------------------------------------------- */
/* Empathetic plain-language risk copy                                        */
/* -------------------------------------------------------------------------- */

/**
 * Turn P(wait > 100d) into non-stigmatising frequency wording.
 * Never emits the word "risk" or a raw percentage.
 *
 * @param {number} prob100
 * @returns {string}
 */
export function formatRiskPlainLanguage(prob100) {
  const p = clamp01(numeric(prob100, 0));
  const tenths = Math.max(1, Math.min(9, Math.round(p * 10)));
  const tail = `~${tenths} in 10 similar pets wait past 100 days`;
  if (p >= 0.45) {
    return `Needs extra visibility (${tail})`;
  }
  if (p >= 0.25) {
    return `Could use a second look (${tail})`;
  }
  return `Likely steady interest (${tail})`;
}

/* -------------------------------------------------------------------------- */
/* CSV triage + formula-safe export                                           */
/* -------------------------------------------------------------------------- */

function parseCsvMatrixWithDelimiter(text, delimiter) {
  const rows = [];
  let row = [];
  let field = "";
  let inQuotes = false;
  for (let i = 0; i < text.length; i += 1) {
    const char = text[i];
    if (inQuotes) {
      if (char === '"') {
        if (text[i + 1] === '"') {
          field += '"';
          i += 1;
        } else {
          inQuotes = false;
        }
      } else {
        field += char;
      }
      continue;
    }
    if (char === '"') {
      inQuotes = true;
    } else if (char === delimiter) {
      row.push(field);
      field = "";
    } else if (char === "\n" || char === "\r") {
      if (char === "\r" && text[i + 1] === "\n") {
        i += 1;
      }
      row.push(field);
      field = "";
      rows.push(row);
      row = [];
    } else {
      field += char;
    }
  }
  row.push(field);
  rows.push(row);
  return rows.filter((cells) => cells.some((cell) => cell.trim().length > 0));
}

function csvDelimiterScore(matrix) {
  let score = 0;
  const widths = new Map();
  for (const row of matrix) {
    if (row.length > 1) {
      score += row.length + 2;
      widths.set(row.length, (widths.get(row.length) ?? 0) + 1);
    }
  }
  if (widths.size === 0) {
    return 0;
  }
  const [modeWidth, modeCount] = [...widths.entries()].sort((a, b) => b[1] - a[1] || b[0] - a[0])[0];
  return score + modeCount * 8 + modeWidth;
}

function parseCsvMatrix(csvText) {
  const text = String(csvText ?? "").replace(/^\uFEFF/, "");
  if (text.trim().length === 0) {
    return [];
  }
  let bestRows = [];
  let bestScore = -1;
  for (const delimiter of [",", ";", "\t", "|"]) {
    const rows = parseCsvMatrixWithDelimiter(text, delimiter);
    const score = csvDelimiterScore(rows);
    if (score > bestScore) {
      bestRows = rows;
      bestScore = score;
    }
  }
  return bestRows;
}

const SPECIES_CODES = Object.freeze({ dog: 1, dogs: 1, puppy: 1, cat: 2, cats: 2, kitten: 2, rabbit: 3, bird: 4 });

function parseSpecies(value) {
  const key = normalizeLabel(value);
  if (key.length === 0) {
    return null;
  }
  if (SPECIES_CODES[key] !== undefined) {
    return SPECIES_CODES[key];
  }
  const parsed = Number(value);
  return Number.isFinite(parsed) && parsed > 0 ? parsed : null;
}

const COLUMN_ALIASES = Object.freeze({
  id: ["id", "petid", "pet id", "ref", "reference"],
  name: ["name", "petname", "pet name"],
  Type: ["type", "species"],
  Age: ["age", "agemonths", "age months"],
  Breed1: ["breed1", "breed", "primary breed"],
  Breed2: ["breed2", "secondary breed"],
  Gender: ["gender", "sex"],
  Color1: ["color1", "colour1", "color", "colour"],
  Color2: ["color2", "colour2"],
  Color3: ["color3", "colour3"],
  MaturitySize: ["maturitysize", "maturity", "size"],
  FurLength: ["furLength", "furlength", "fur"],
  Vaccinated: ["vaccinated"],
  Dewormed: ["dewormed"],
  Sterilized: ["sterilized"],
  Health: ["health"],
  State: ["state", "negeri"],
  Description: ["description", "story", "notes"],
});

function resolveHeaderMap(headerRow) {
  const indexByKey = {};
  const normalized = headerRow.map((cell) => normalizeLabel(cell));
  for (const [key, aliases] of Object.entries(COLUMN_ALIASES)) {
    const aliasKeys = aliases.map(normalizeLabel);
    const found = normalized.findIndex((label) => aliasKeys.includes(label));
    if (found >= 0) {
      indexByKey[key] = found;
    }
  }
  return indexByKey;
}

function shelterHeaderScore(headerRow) {
  const headerMap = resolveHeaderMap(headerRow);
  const coreKeys = ["Type", "Age", "Breed1", "Color1", "State"];
  const coreCount = coreKeys.filter((key) => headerMap[key] !== undefined).length;
  if (headerMap.Type === undefined || headerMap.Age === undefined || coreCount < 3) {
    return 0;
  }
  return Object.keys(headerMap).length + coreCount * 3 + (headerMap.id !== undefined ? 1 : 0);
}

function findShelterHeaderIndex(matrix) {
  let bestIndex = -1;
  let bestScore = 0;
  for (let index = 0; index < Math.min(matrix.length, 25); index += 1) {
    const score = shelterHeaderScore(matrix[index]);
    if (score > bestScore) {
      bestIndex = index;
      bestScore = score;
    }
  }
  return bestIndex;
}

const YES_NO_MAP = Object.freeze({ yes: 1, y: 1, true: 1, no: 2, n: 2, false: 2, unknown: 3 });
const HEALTH_CODES = new Map([
  ["healthy", 1],
  ["minor injury", 2],
  ["serious injury", 3],
]);

function parseCodeField(value) {
  const key = normalizeLabel(value);
  if (YES_NO_MAP[key] !== undefined) {
    return YES_NO_MAP[key];
  }
  const parsed = Number(String(value ?? "").trim());
  return Number.isFinite(parsed) ? parsed : null;
}

/**
 * Parse a shelter intake CSV. Quoted commas/newlines are supported; human
 * breed/colour/species/state names are mapped to numeric codes; malformed
 * fields produce row-level warnings instead of crashing.
 *
 * @param {string} csvText
 * @returns {{rows: Array<Record<string, any>>, warnings: Array<{row: number, field: string, message: string}>}}
 */
export function parseShelterCsv(csvText) {
  const matrix = parseCsvMatrix(csvText);
  if (matrix.length === 0) {
    return { rows: [], warnings: [] };
  }
  const detectedHeaderIndex = findShelterHeaderIndex(matrix);
  if (detectedHeaderIndex < 0 && Object.keys(resolveHeaderMap(matrix[0])).length === 0) {
    return { rows: [], warnings: [] };
  }
  const headerIndex = detectedHeaderIndex >= 0 ? detectedHeaderIndex : 0;
  const header = matrix[headerIndex];
  const headerMap = resolveHeaderMap(header);
  const warnings = [];
  const rows = [];
  for (let r = headerIndex + 1; r < matrix.length; r += 1) {
    const cells = matrix[r];
    const rowNumber = r + 1;
    const cell = (key) => {
      const index = headerMap[key];
      return index === undefined ? "" : String(cells[index] ?? "").trim();
    };
    const rowWarnings = [];
    const warn = (field, message) => {
      rowWarnings.push({ row: rowNumber, field, message });
      warnings.push({ row: rowNumber, field, message });
    };

    const rawType = cell("Type");
    const species = parseSpecies(rawType);
    if (species === null) {
      warn("Type", `missing or unknown species "${rawType}"`);
    }
    const rawAge = cell("Age");
    const age = Number(rawAge);
    if (rawAge === "" || !Number.isFinite(age) || age < 0) {
      warn("Age", `invalid age "${rawAge}"`);
    }
    const rawBreed = cell("Breed1");
    if (rawBreed === "") {
      warn("Breed1", "missing breed");
    }
    const rawColor = cell("Color1");
    if (rawColor === "") {
      warn("Color1", "missing colour");
    }
    const rawState = cell("State");
    if (rawState === "") {
      warn("State", "missing state");
    } else if (!findByCatalogId(STATE_CATALOG, rawState) && !findByCatalogName(STATE_CATALOG, rawState)) {
      warn("State", `unknown state "${rawState}"`);
    }

    const numericOrZero = (key) => {
      const raw = cell(key);
      if (raw === "") {
        return 0;
      }
      if (key === "Health") {
        const code = HEALTH_CODES.get(normalizeLabel(raw)) ?? Number(raw);
        if ([0, 1, 2, 3].includes(code)) return code;
        warn(key, `unknown health status "${raw}"`);
        return 0;
      }
      const parsed = parseCodeField(raw);
      if (parsed === null) {
        warn(key, `invalid number "${raw}"`);
        return 0;
      }
      return parsed;
    };

    rows.push({
      id: cell("id") || `ROW-${String(rowNumber).padStart(4, "0")}`,
      name: cell("name") || cell("id") || "",
      Type: species ?? 0,
      Age: Number.isFinite(age) ? age : 0,
      Breed1: resolveCode(rawBreed, BREED_CATALOG, 0),
      Breed2: resolveCode(cell("Breed2"), BREED_CATALOG, 0),
      Gender: numericOrZero("Gender"),
      Color1: resolveCode(rawColor, COLOR_CATALOG, 0),
      Color2: resolveCode(cell("Color2"), COLOR_CATALOG, 0),
      Color3: resolveCode(cell("Color3"), COLOR_CATALOG, 0),
      MaturitySize: numericOrZero("MaturitySize"),
      FurLength: numericOrZero("FurLength"),
      Vaccinated: numericOrZero("Vaccinated"),
      Dewormed: numericOrZero("Dewormed"),
      Sterilized: numericOrZero("Sterilized"),
      Health: numericOrZero("Health"),
      State: resolveCode(rawState, STATE_CATALOG, 0),
      Description: cell("Description"),
      warnings: rowWarnings,
    });
  }
  return { rows, warnings };
}

// A blank one-based code and the lack of a photo should not look like
// observations far outside the training distribution. Keep the original
// row for display and export, including meaningful zeroes such as age.
export function extractFeaturesFromCsvRow(row, meta) {
  const medians = meta.feature_medians;
  const listing = { ...row };
  for (const key of [
    "Type", "Breed1", "Gender", "Color1", "MaturitySize", "FurLength",
    "Vaccinated", "Dewormed", "Sterilized", "Health", "State",
  ]) {
    if (listing[key] === 0) listing[key] = medians[key];
  }
  for (const key of PHOTO_FEATURE_COLUMNS) listing[key] = medians[key];
  return extractFeaturesFromListing(listing, meta);
}

const FORMULA_PREFIX = /^\s*[=+\-@\t\r]/;

function neutralizeCsvValue(value) {
  if (value === null || value === undefined) {
    return "";
  }
  let text = typeof value === "object" ? JSON.stringify(value) : String(value);
  if (FORMULA_PREFIX.test(text)) {
    text = `'${text}`;
  }
  return text;
}

function quoteCsvValue(text) {
  if (/[",\r\n]/.test(text)) {
    return `"${text.replace(/"/g, '""')}"`;
  }
  return text;
}

/**
 * Export rows as CSV, neutralising spreadsheet formula injection.
 *
 * @param {Array<Record<string, any>>} rows
 * @param {Array<string|{key: string, label?: string}>} columns
 * @returns {string}
 */
export function exportSafeCsv(rows, columns) {
  const list = Array.isArray(rows) ? rows : [];
  const defs = (Array.isArray(columns) ? columns : []).map((column) =>
    typeof column === "string" ? { key: column, label: column } : { key: column?.key, label: column?.label ?? column?.key },
  );
  const resolved =
    defs.length > 0
      ? defs
      : [...new Set(list.flatMap((row) => (row && typeof row === "object" ? Object.keys(row) : [])))].map((key) => ({
          key,
          label: key,
        }));
  const lines = [];
  lines.push(resolved.map((column) => quoteCsvValue(neutralizeCsvValue(column.label ?? column.key ?? ""))).join(","));
  for (const row of list) {
    lines.push(
      resolved
        .map((column) => quoteCsvValue(neutralizeCsvValue(row ? row[column.key] : "")))
        .join(","),
    );
  }
  return `${lines.join("\r\n")}\r\n`;
}

/* -------------------------------------------------------------------------- */
/* Local bank statement reconciliation (zero donor PII)                       */
/* -------------------------------------------------------------------------- */

const SB_REFERENCE = /SB-(\d+)-([A-Z0-9]+)/i;

function normalizeBankHeader(value) {
  return String(value ?? "")
    .trim()
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, " ")
    .replace(/\s+/g, " ")
    .trim();
}

const BANK_DIRECTION_LABELS = Object.freeze([
  "transaction type",
  "txn type",
  "type",
  "direction",
  "dr cr",
  "cr dr",
  "d c",
  "c d",
  "debit credit",
  "credit debit",
  "debit or credit",
]);
const BANK_CREDIT_TOKENS = /\b(credits?|deposits?|money in|paid in|inflow|cr|crd)\b/;
const BANK_DEBIT_TOKENS = /\b(debits?|withdrawals?|money out|paid out|outflow|dr|dbt)\b/;

function isBankDirectionLabel(label) {
  if (BANK_DIRECTION_LABELS.includes(label)) {
    return true;
  }
  if (/\bcard\b/.test(label)) {
    return false;
  }
  return (
    (/\b(dr|cr|debit|credit)\b/.test(label) && /\b(direction|indicator|type)\b/.test(label)) ||
    /\b(transaction|txn|trans) type\b/.test(label)
  );
}

function isBankCreditLabel(label) {
  if (isBankDirectionLabel(label) || BANK_DEBIT_TOKENS.test(label) || /\b(card|balance|limit)\b/.test(label)) {
    return false;
  }
  return BANK_CREDIT_TOKENS.test(label);
}

function isBankDebitLabel(label) {
  if (isBankDirectionLabel(label) || /\b(balance|card|limit)\b/.test(label)) {
    return false;
  }
  return BANK_DEBIT_TOKENS.test(label);
}

function isBankGenericAmountLabel(label) {
  if (
    isBankDirectionLabel(label) ||
    isBankCreditLabel(label) ||
    isBankDebitLabel(label) ||
    /\b(date|balance|fee|charge|total|opening|closing)\b/.test(label)
  ) {
    return false;
  }
  return (
    ["amount", "value", "rm", "myr"].includes(label) ||
    /\bamount\b/.test(label) ||
    /\bringgit\b/.test(label) ||
    /(?:^|\s)(?:rm|myr)(?:\s|$)/.test(label)
  );
}

function isBankDateLabel(label) {
  return /\bdate\b/.test(label);
}

function isBankReferenceLabel(label) {
  if (
    label.length === 0 ||
    isBankDirectionLabel(label) ||
    isBankCreditLabel(label) ||
    isBankDebitLabel(label) ||
    isBankGenericAmountLabel(label) ||
    isBankDateLabel(label) ||
    /\b(account|name|balance|amount|type)\b/.test(label)
  ) {
    return false;
  }
  return (
    label === "transaction" ||
    /\b(reference|ref|memo|description|note|notes|remark|remarks|narrative|particular|particulars|detail|details|e2e|end to end)\b/.test(label)
  );
}

function analyzeBankHeaderRow(headerRow) {
  const normalizedHeader = headerRow.map(normalizeBankHeader);
  const findColumn = (predicate) => normalizedHeader.findIndex((label) => predicate(label));
  const directionIndices = normalizedHeader
    .map((label, index) => (isBankDirectionLabel(label) ? index : -1))
    .filter((index) => index >= 0);
  const directionIndex = directionIndices[0] ?? -1;
  const creditIndex = findColumn(isBankCreditLabel);
  const debitIndex = findColumn(isBankDebitLabel);
  const genericAmountIndex = findColumn(isBankGenericAmountLabel);
  const amountIndex = creditIndex >= 0 ? creditIndex : genericAmountIndex >= 0 ? genericAmountIndex : debitIndex;
  const amountKind = creditIndex >= 0 ? "credit" : genericAmountIndex >= 0 ? "generic" : debitIndex >= 0 ? "debit" : null;
  const referenceIndices = normalizedHeader
    .map((label, index) => (isBankReferenceLabel(label) ? index : -1))
    .filter((index) => index >= 0);
  const dateIndex = findColumn(isBankDateLabel);
  let score = 0;
  if (amountKind === "credit") score += 5;
  if (amountKind === "generic") score += 4;
  if (amountKind === "debit") score += 3;
  if (referenceIndices.length > 0) score += 4;
  if (dateIndex >= 0) score += 1;
  if (creditIndex >= 0 && debitIndex >= 0) score += 2;
  if (directionIndices.length > 0) score += 1;
  return {
    normalizedHeader,
    directionIndex,
    directionIndices,
    creditIndex,
    debitIndex,
    genericAmountIndex,
    amountIndex,
    amountKind,
    referenceIndices,
    dateIndex,
    valid: amountIndex >= 0 && referenceIndices.length > 0,
    score,
  };
}

function findBankHeader(matrix) {
  let best = null;
  for (let index = 0; index < Math.min(matrix.length, 50); index += 1) {
    const roles = analyzeBankHeaderRow(matrix[index]);
    if (roles.valid && (!best || roles.score > best.roles.score)) {
      best = { index, roles };
    }
  }
  return best;
}

function isValidRmNumericText(text) {
  if (/^(?:\d+(?:\.\d*)?|\.\d+)$/.test(text)) {
    return true;
  }
  return [",", " ", "'", "’"].some((separator) => {
    if (!text.includes(separator)) {
      return false;
    }
    const escaped = separator.replace(/[\\^$.*+?()[\]{}|]/g, "\\$&");
    return new RegExp(`^\\d{1,3}(?:${escaped}\\d{3})+(?:\\.\\d*)?$`).test(text);
  });
}

function parseRmAmount(raw) {
  if (raw === null || raw === undefined) {
    return { value: Number.NaN, debit: false, credit: false, blank: true };
  }
  let text = String(raw).replace(/\uFEFF/g, "").replace(/\u00a0/g, " ").trim();
  const blank = text.length === 0 || /^[-–—]$/.test(text);
  if (blank) {
    return { value: Number.NaN, debit: false, credit: false, blank: true };
  }
  let debit = false;
  let credit = false;
  let negative = false;

  const suffix = text.match(/\s*(cr|dr)\.?$/i);
  if (suffix) {
    credit = suffix[1].toLowerCase() === "cr";
    debit = suffix[1].toLowerCase() === "dr";
    text = text.slice(0, suffix.index).trim();
  }
  const prefix = text.match(/^(cr|dr)\.?\s*/i);
  if (prefix) {
    credit = credit || prefix[1].toLowerCase() === "cr";
    debit = debit || prefix[1].toLowerCase() === "dr";
    text = text.slice(prefix[0].length).trim();
  }
  if (/^\(.*\)$/.test(text)) {
    negative = true;
    text = text.slice(1, -1).trim();
  }
  if (text.startsWith("+")) {
    text = text.slice(1).trim();
  } else if (text.startsWith("-")) {
    negative = true;
    text = text.slice(1).trim();
  } else if (text.endsWith("-")) {
    negative = true;
    text = text.slice(0, -1).trim();
  }
  text = text.replace(/myr/gi, "").replace(/rm/gi, "");
  if (text.trim().startsWith("+")) {
    text = text.trim().slice(1);
  } else if (text.trim().startsWith("-")) {
    negative = true;
    text = text.trim().slice(1);
  }
  const numericSource = text.trim().replace(/\s+/g, " ");
  if (!isValidRmNumericText(numericSource)) {
    return { value: Number.NaN, debit, credit, blank };
  }
  const numericText = numericSource.replace(/[,\s'’]/g, "");
  const magnitude = Number(numericText);
  return {
    value: negative ? -magnitude : magnitude,
    debit: debit || negative,
    credit,
    blank,
  };
}

function parseBankDirection(raw) {
  const value = normalizeBankHeader(raw);
  if (
    ["d", "out"].includes(value) ||
    BANK_DEBIT_TOKENS.test(value)
  ) {
    return "debit";
  }
  if (
    ["c", "in"].includes(value) ||
    BANK_CREDIT_TOKENS.test(value)
  ) {
    return "credit";
  }
  return null;
}

function extractSbReference(cells, preferredIndices) {
  const ordered = [];
  const seen = new Set();
  for (const index of preferredIndices) {
    if (index >= 0 && !seen.has(index)) {
      seen.add(index);
      ordered.push(index);
    }
  }
  for (const index of ordered) {
    const match = SB_REFERENCE.exec(String(cells[index] ?? ""));
    if (match) {
      return { petId: `SB-${match[1].padStart(4, "0")}`, tag: match[2].toUpperCase() };
    }
  }
  return { petId: null, tag: null };
}

/**
 * Reconcile a local bank/DuitNow statement CSV against `SB-<PETID>-<TAG>`
 * reference codes. Donor names, account numbers and free-text descriptions
 * never leave this function: only reference codes, amounts and aggregate
 * totals are returned.
 *
 * @param {string} csvText
 * @param {Array<{id: string}>|Record<string, any>} [knownPets]
 * @returns {{confirmedCount: number, confirmedRm: number, unmatchedCount: number, rows: Array<object>, pets: Array<object>, summary: Record<string, any>}}
 */
export function reconcileBankStatementCsv(csvText, knownPets = []) {
  const matrix = parseCsvMatrix(csvText);
  const knownIds = new Set();
  if (Array.isArray(knownPets)) {
    for (const pet of knownPets) {
      if (typeof pet === "string") {
        knownIds.add(pet.toUpperCase());
      } else if (pet && pet.id !== undefined && pet.id !== null) {
        knownIds.add(String(pet.id).toUpperCase());
      }
    }
  } else if (knownPets && typeof knownPets === "object") {
    for (const key of Object.keys(knownPets)) {
      knownIds.add(String(key).toUpperCase());
    }
  }

  const emptyResult = () => ({
    confirmedCount: 0,
    confirmedRm: 0,
    unmatchedCount: 0,
    rows: [],
    pets: [],
    summary: {
      confirmedCount: 0,
      confirmedRm: 0,
      unmatchedCount: 0,
      matchedRows: 0,
      totalRows: 0,
      currency: "MYR",
      donorPiiIncluded: false,
    },
  });
  if (matrix.length === 0) {
    return emptyResult();
  }

  const header = findBankHeader(matrix);
  if (!header) {
    return emptyResult();
  }
  const {
    directionIndices,
    creditIndex,
    debitIndex,
    genericAmountIndex,
    amountIndex,
    amountKind,
    referenceIndices,
    dateIndex,
  } = header.roles;

  const perPet = new Map();
  const rows = [];
  let confirmedCount = 0;
  let confirmedRm = 0;
  let unmatchedCount = 0;

  for (let r = header.index + 1; r < matrix.length; r += 1) {
    const cells = matrix[r];
    const rawDate = dateIndex >= 0 ? String(cells[dateIndex] ?? "").trim() : "";
    const { petId, tag } = extractSbReference(cells, referenceIndices);
    const amountColumns = [...new Set([creditIndex, debitIndex, genericAmountIndex, amountIndex])].filter((index) => index >= 0);
    const hasAmountEvidence = amountColumns.some((index) => String(cells[index] ?? "").trim().length > 0);
    const rowText = cells.join(" ").toLowerCase();
    if (
      petId === null &&
      (!hasAmountEvidence || /\b(total|opening balance|closing balance|end of statement)\b/.test(rowText))
    ) {
      continue;
    }

    const directions = directionIndices.map((index) => parseBankDirection(cells[index]));
    const directionDebit = directions.includes("debit");
    const creditInfo = creditIndex >= 0 ? parseRmAmount(cells[creditIndex]) : null;
    const debitInfo = debitIndex >= 0 ? parseRmAmount(cells[debitIndex]) : null;
    const genericInfo = genericAmountIndex >= 0 ? parseRmAmount(cells[genericAmountIndex]) : null;
    const amountInfo = amountKind === "credit" ? creditInfo : amountKind === "generic" ? genericInfo : debitInfo;
    const parsedAmount = amountInfo ? amountInfo.value : Number.NaN;
    let amount = Number.isFinite(parsedAmount) ? round(parsedAmount, 2) : 0;
    const debitHasOutflow =
      debitInfo !== null &&
      !debitInfo.blank &&
      (!Number.isFinite(debitInfo.value) || debitInfo.value !== 0 || debitInfo.debit);

    let amountValid = Number.isFinite(parsedAmount);
    let debitLike = directionDebit || (amountInfo?.debit ?? false) || amount < 0 || debitHasOutflow;
    if (amountKind === "credit") {
      if (creditInfo.blank) {
        amountValid = true;
        debitLike = true;
      }
      if (
        (creditInfo.blank || creditInfo.value === 0) &&
        debitInfo &&
        Number.isFinite(debitInfo.value) &&
        debitInfo.value !== 0
      ) {
        amount = -round(Math.abs(debitInfo.value), 2);
      }
    } else if (amountKind === "debit") {
      amountValid = amountInfo.blank || Number.isFinite(parsedAmount);
      if (Number.isFinite(parsedAmount)) {
        amount = -round(Math.abs(parsedAmount), 2);
      }
      debitLike = true;
    }

    const known = petId !== null && (knownIds.size === 0 || knownIds.has(petId.toUpperCase()));
    const rejectionReason =
      petId === null
        ? "missing_reference_code"
        : !amountValid
          ? "invalid_amount"
          : debitLike || amount <= 0
            ? "non_positive_or_debit"
            : null;
    if (rejectionReason !== null) {
      unmatchedCount += 1;
      rows.push({
        date: rawDate,
        reference: petId ?? null,
        tag,
        petId,
        amountRm: amount,
        matched: false,
        reason: rejectionReason,
      });
      continue;
    }

    const entry = perPet.get(petId) ?? {
      petId,
      confirmedCount: 0,
      confirmedRm: 0,
      unmatchedCount: 0,
      known,
    };
    if (known) {
      confirmedCount += 1;
      confirmedRm += amount;
      entry.confirmedCount += 1;
      entry.confirmedRm += amount;
    } else {
      unmatchedCount += 1;
      entry.unmatchedCount += 1;
    }
    perPet.set(petId, entry);
    rows.push({
      date: rawDate,
      reference: petId,
      tag,
      petId,
      amountRm: amount,
      matched: known,
      reason: known ? null : "unknown_pet",
    });
  }

  const pets = [...perPet.values()]
    .map((entry) => ({
      petId: entry.petId,
      known: entry.known,
      confirmedCount: entry.confirmedCount,
      confirmedRm: round(entry.confirmedRm, 2),
      unmatchedCount: entry.unmatchedCount,
    }))
    .sort((a, b) => (a.petId < b.petId ? -1 : a.petId > b.petId ? 1 : 0));

  const result = {
    confirmedCount,
    confirmedRm: round(confirmedRm, 2),
    unmatchedCount,
    rows,
    pets,
    summary: {
      confirmedCount,
      confirmedRm: round(confirmedRm, 2),
      unmatchedCount,
      matchedRows: confirmedCount,
      totalRows: rows.length,
      petCount: pets.length,
      currency: "MYR",
      donorPiiIncluded: false,
    },
  };
  return result;
}

/* -------------------------------------------------------------------------- */
/* Safe #card= fragment encoding                                              */
/* -------------------------------------------------------------------------- */

const CARD_ALLOWED_FIELDS = Object.freeze([
  "name",
  "species",
  "breed",
  "ageMonths",
  "state",
  "story",
  "careGoalRm",
  "carePurpose",
  "refCode",
  "wait100d",
]);

const CARD_FORBIDDEN_FIELDS = Object.freeze([
  "paymentUrl",
  "donateUrl",
  "qrUrl",
  "iban",
  "accountNumber",
  "bankAccount",
  "walletAddress",
  "checkoutUrl",
]);

const UNSAFE_URL_PATTERN = /(https?:\/\/|javascript:|data:|vbscript:)/i;

function sanitizeCardFields(input) {
  const source = input && typeof input === "object" ? input : {};
  const safe = {};
  for (const field of CARD_ALLOWED_FIELDS) {
    if (!(field in source) || source[field] === undefined || source[field] === null) {
      continue;
    }
    const value = source[field];
    if (typeof value === "number") {
      if (Number.isFinite(value)) {
        safe[field] = value;
      }
      continue;
    }
    const text = String(value);
    if (UNSAFE_URL_PATTERN.test(text)) {
      continue;
    }
    safe[field] = text.slice(0, 1200);
  }
  for (const forbidden of CARD_FORBIDDEN_FIELDS) {
    delete safe[forbidden];
  }
  return safe;
}

function encodeBase64Url(text) {
  let base64;
  if (typeof Buffer !== "undefined") {
    base64 = Buffer.from(text, "utf8").toString("base64");
  } else {
    const bytes = new TextEncoder().encode(text);
    let binary = "";
    for (const byte of bytes) {
      binary += String.fromCharCode(byte);
    }
    base64 = btoa(binary);
  }
  return base64.replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/, "");
}

function decodeBase64Url(value) {
  const normalized = String(value).replace(/-/g, "+").replace(/_/g, "/");
  const padded = normalized + "=".repeat((4 - (normalized.length % 4)) % 4);
  if (typeof Buffer !== "undefined") {
    return Buffer.from(padded, "base64").toString("utf8");
  }
  const binary = atob(padded);
  const bytes = Uint8Array.from(binary, (char) => char.charCodeAt(0));
  return new TextDecoder().decode(bytes);
}

/**
 * Encode display-only pet card fields into a URL-safe base64 fragment body.
 * Payment destinations are never encoded.
 *
 * @param {Record<string, any>} card
 * @returns {string}
 */
export function encodeCardHash(card) {
  const safe = sanitizeCardFields(card);
  return encodeBase64Url(JSON.stringify(safe));
}

/**
 * Decode an untrusted `#card=` fragment into safe display-only fields.
 * Any payment URL, bank destination or http(s) value is stripped.
 *
 * @param {string} hashStr
 * @returns {Record<string, any>|null}
 */
export function decodeCardHash(hashStr) {
  if (typeof hashStr !== "string" || hashStr.trim().length === 0) {
    return null;
  }
  let payload = hashStr.trim();
  const cardIndex = payload.indexOf("card=");
  if (cardIndex >= 0) {
    payload = payload.slice(cardIndex + 5);
  }
  payload = payload.split("&")[0];
  if (payload.length === 0) {
    return null;
  }
  try {
    const parsed = JSON.parse(decodeBase64Url(payload));
    if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) {
      return null;
    }
    return sanitizeCardFields(parsed);
  } catch {
    return null;
  }
}

/* -------------------------------------------------------------------------- */
/* Monthly reminder .ics export                                               */
/* -------------------------------------------------------------------------- */

function icsEscape(value) {
  return String(value ?? "")
    .replace(/\\/g, "\\\\")
    .replace(/\r?\n/g, "\\n")
    .replace(/,/g, "\\,")
    .replace(/;/g, "\\;");
}

function icsFold(line) {
  const limit = 75;
  if (line.length <= limit) {
    return line;
  }
  const parts = [];
  let rest = line;
  parts.push(rest.slice(0, limit));
  rest = rest.slice(limit);
  while (rest.length > 0) {
    parts.push(` ${rest.slice(0, limit - 1)}`);
    rest = rest.slice(limit - 1);
  }
  return parts.join("\r\n");
}

function icsDateTime(date) {
  const pad = (value) => String(value).padStart(2, "0");
  return `${date.getUTCFullYear()}${pad(date.getUTCMonth() + 1)}${pad(date.getUTCDate())}T${pad(date.getUTCHours())}${pad(date.getUTCMinutes())}${pad(date.getUTCSeconds())}Z`;
}

/**
 * Build an RFC-5545 monthly check-in reminder for a shelter pet.
 *
 * @param {{id?: string, name?: string, carePurpose?: string, careGoalRm?: number}} pet
 * @param {string} [shelterName]
 * @param {string} [campaignUrl]
 * @returns {string}
 */
export function buildMonthlyReminderIcs(pet, shelterName = "", campaignUrl = "") {
  const petName = pet?.name || pet?.id || "this pet";
  const petId = pet?.id || "pet";
  const now = new Date();
  const dtstamp = icsDateTime(now);
  const start = new Date(Date.UTC(now.getUTCFullYear(), now.getUTCMonth(), now.getUTCDate(), 9, 0, 0));
  const goal = pet?.careGoalRm !== undefined ? ` Care goal: RM ${numeric(pet.careGoalRm, 0)}.` : "";
  const purpose = pet?.carePurpose ? ` Purpose: ${pet.carePurpose}.` : "";
  const lines = [
    "BEGIN:VCALENDAR",
    "VERSION:2.0",
    "PRODID:-//ShelterBoost Zero-Cost//Monthly Reminder//EN",
    "CALSCALE:GREGORIAN",
    "METHOD:PUBLISH",
    "BEGIN:VEVENT",
    `UID:${icsEscape(`${petId}-monthly-reminder@shelterboost.local`)}`,
    `DTSTAMP:${dtstamp}`,
    `DTSTART:${icsDateTime(start)}`,
    "DURATION:PT15M",
    `SUMMARY:${icsEscape(`Check in on ${petName}${shelterName ? ` at ${shelterName}` : ""}`)}`,
    `DESCRIPTION:${icsEscape(`Monthly ShelterBoost check-in for ${petName} (${petId}).${goal}${purpose}`)}`,
    "RRULE:FREQ=MONTHLY;COUNT=6",
    campaignUrl ? `URL:${icsEscape(campaignUrl)}` : null,
    "END:VEVENT",
    "END:VCALENDAR",
  ].filter(Boolean);
  return `${lines.map(icsFold).join("\r\n")}\r\n`;
}

/* -------------------------------------------------------------------------- */
/* Cover photo picker                                                         */
/* -------------------------------------------------------------------------- */

/**
 * Compare 1-5 scored cover photo candidates for one pet.
 *
 * @param {Array<number|{pawpularity?: number, score?: number, label?: string}>} candidates
 * @param {number} [tieThreshold=1.5]
 * @returns {{winnerIndex: number, tooCloseToCall: boolean, gap: number, summary: string}}
 */
export function evaluateCoverCandidates(candidates, tieThreshold = 1.5) {
  if (!Array.isArray(candidates)) {
    throw new TypeError("evaluateCoverCandidates requires an array of scored candidates");
  }
  const threshold = Math.max(0, numeric(tieThreshold, 1.5));
  if (candidates.length === 0) {
    return { winnerIndex: -1, tooCloseToCall: true, gap: 0, summary: "No photo candidates supplied" };
  }
  const scored = candidates.map((candidate, index) => {
    const raw = typeof candidate === "number" ? candidate : candidate?.pawpularity ?? candidate?.score;
    const value = numeric(raw, 0);
    const label = typeof candidate === "object" && candidate?.label ? String(candidate.label) : `Photo ${index + 1}`;
    return { index, value, label };
  });
  const sorted = [...scored].sort((a, b) => {
    if (b.value !== a.value) {
      return b.value - a.value;
    }
    return a.index - b.index;
  });
  const winner = sorted[0];
  const runnerUp = sorted[1] ?? null;
  const gap = runnerUp ? round(winner.value - runnerUp.value, 4) : round(winner.value, 4);
  const tooCloseToCall = Boolean(runnerUp) && gap < threshold;
  const summary = tooCloseToCall
    ? `Too close to call: ${winner.label} leads ${runnerUp.label} by ${gap.toFixed(1)} pts (< ${threshold}-point tie threshold)`
    : runnerUp
      ? `${winner.label} is the clear cover pick (+${gap.toFixed(1)} pts vs ${runnerUp.label})`
      : `${winner.label} is the only candidate (${winner.value.toFixed(1)} pts)`;
  return {
    winnerIndex: winner.index,
    tooCloseToCall,
    gap,
    summary,
  };
}

/* -------------------------------------------------------------------------- */
/* Honest budget deployment economics                                         */
/* -------------------------------------------------------------------------- */

const BUDGET_DEFAULTS = Object.freeze({
  activeUsers: 1000,
  handoffRate: 0.08,
  completionRate: 0.25,
  avgGiftRm: 20,
  processingFeePct: 2.5,
  staffMinutesPerWeek: 30,
  hourlyRateRm: 22,
  modelTransferMb: 9.292303,
  coreTransferMb: 0.5,
  studioShare: 0.25,
  cachedReturnShare: 0.6,
});

/**
 * Full, honest unit economics for a shelter pilot deployment.
 *
 * @param {Partial<typeof BUDGET_DEFAULTS>} [inputs]
 * @returns {Record<string, any>}
 */
export function computeBudgetEconomics(inputs = {}) {
  const cfg = { ...BUDGET_DEFAULTS, ...(inputs || {}) };
  const activeUsers = Math.max(0, numeric(cfg.activeUsers, 0));
  const handoffRate = clamp01(numeric(cfg.handoffRate, 0));
  const completionRate = clamp01(numeric(cfg.completionRate, 0));
  const avgGiftRm = Math.max(0, numeric(cfg.avgGiftRm, 0));
  const processingFeePct = Math.max(0, numeric(cfg.processingFeePct, 0));
  const staffMinutesPerWeek = Math.max(0, numeric(cfg.staffMinutesPerWeek, 0));
  const hourlyRateRm = Math.max(0, numeric(cfg.hourlyRateRm, 0));
  const modelTransferMb = Math.max(0, numeric(cfg.modelTransferMb, BUDGET_DEFAULTS.modelTransferMb));
  const coreTransferMb = Math.max(0, numeric(cfg.coreTransferMb, BUDGET_DEFAULTS.coreTransferMb));
  const studioShare = clamp01(numeric(cfg.studioShare, BUDGET_DEFAULTS.studioShare));
  const cachedReturnShare = clamp01(numeric(cfg.cachedReturnShare, 0));

  const handoffs = round(activeUsers * handoffRate, 2);
  const completedGifts = round(handoffs * completionRate, 2);
  const grossGiftRm = round(completedGifts * avgGiftRm, 2);
  const processingFeeRm = round(grossGiftRm * (processingFeePct / 100), 2);
  const netAfterFeesRm = round(grossGiftRm - processingFeeRm, 2);
  const staffMinutesMonthly = round((staffMinutesPerWeek * 52) / 12, 2);
  const staffLaborRm = round((staffMinutesMonthly / 60) * hourlyRateRm, 2);
  const netShelterProceedsRm = round(netAfterFeesRm - staffLaborRm, 2);

  const newVisitorShare = 1 - cachedReturnShare;
  const newVisitors = activeUsers * newVisitorShare;
  // Decimal MB and GB. Every uncached visit loads the shell. Only Studio loads ONNX.
  const transferMbPerNewVisitor = coreTransferMb + studioShare * modelTransferMb;
  const transferGb = (newVisitors * transferMbPerNewVisitor) / 1000;
  const githubPagesAllowanceGb = 100;
  const hosting = {
    githubPagesGbPerMonth: githubPagesAllowanceGb,
    cloudflarePagesUnlimited: true,
    transferGbPerNewVisitor: round(transferMbPerNewVisitor / 1000, 6),
    transferGbPerMonth: round(transferGb, 4),
    withinGitHubPagesAllowance: transferGb <= githubPagesAllowanceGb,
    monthlyHostingUsd: 0,
  };

  const requestsPerMonth = activeUsers;
  const hostedApiPerRequestUsd = 0.0004;
  const hostedApiMonthlyUsd = round(requestsPerMonth * hostedApiPerRequestUsd, 2);
  const hostedApiComparison = {
    localMonthlyUsd: 0,
    selfHostedMonthlyUsd: 0,
    hostedApiPerRequestUsd,
    hostedApiMonthlyUsd,
    savingsUsd: hostedApiMonthlyUsd,
    note: "Shipped int8 ONNX runs on-device in WebAssembly; no server GPU or hosted API is called.",
  };

  const zeroDonation = {
    label: "Zero-Donation",
    grossGiftRm: 0,
    processingFeeRm: 0,
    netAfterFeesRm: 0,
    staffLaborRm,
    netShelterProceedsRm: round(0 - staffLaborRm, 2),
    note: "Even with zero gifts the tool still scores listings and pairs spotlight pets; only optional staff time is spent.",
  };

  return {
    inputs: {
      activeUsers,
      handoffRate,
      completionRate,
      avgGiftRm,
      processingFeePct,
      staffMinutesPerWeek,
      hourlyRateRm,
      modelTransferMb,
      coreTransferMb,
      studioShare,
      cachedReturnShare,
    },
    funnel: { activeUsers, handoffs, completedGifts },
    revenue: {
      grossGiftRm,
      processingFeePct,
      processingFeeRm,
      netAfterFeesRm,
    },
    costs: {
      staffMinutesMonthly,
      staffMinutesPerWeek,
      staffLaborRm,
      hourlyRateRm,
      monthlyHostingUsd: 0,
      processingFeeRm,
    },
    netShelterProceedsRm,
    hosting,
    hostedApiComparison,
    zeroDonation,
  };
}
