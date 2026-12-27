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

/** Honest label for the photo score while the vision student is gated. */
export const COMPOSITION_HEURISTIC_LABEL = "Composition Heuristic (Vision ONNX gated for Jan 10 sprint)";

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
 * Allocate a sponsor pool away from the Matthew effect: weight is
 * `P(wait > 30d) * (1 + unmet medical need)` so long-stayers with untreated
 * conditions receive the largest share, while a per-pet cap stops any single
 * listing from draining the pool.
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
 * AdoptionSpeed label and a calibrated P(wait > 30d) risk score.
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
 * [1, 3, size, size] scaled to [0, 1] RGB for the MobileNetV3-Small ONNX student.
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
