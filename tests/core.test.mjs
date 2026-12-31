/**
 * ShelterBoost Zero-Cost — Node test suite for the pure ES module core.
 *
 * Run with: node --test tests/core.test.mjs
 */

import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { existsSync, readdirSync, readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import path from "node:path";
import test from "node:test";
import { gzipSync } from "node:zlib";
import { shareOrSaveKeepsake } from "../web/js/keepsake-canvas.js";

import {
  AntiAbuseLedger,
  COMPOSITION_HEURISTIC_LABEL,
  COUNTERFACTUAL_RULES,
  DERIVED_COLUMNS,
  DESC_STAT_COLUMNS,
  INTAKE_COLUMNS,
  LEAK_BLOCKLIST,
  PAW_COMPOSITION_FLAGS,
  PAW_FEATURES,
  PHASH_HAMMING_THRESHOLD,
  PHOTO_FEATURE_COLUMNS,
  STUDENT_FEATURES,
  allocateSponsorBudget,
  computeCostModel,
  computeCounterfactualTips,
  computeDctPhash,
  describeText,
  emptyPhotoMetrics,
  extractFeaturesFromCsvRow,
  extractFeaturesFromListing,
  extractImageMetricsFromRgba,
  extractPawFeaturesFromListing,
  gray64FromRgba,
  hammingDistanceHex,
  isDuplicatePhash,
  resolvePawpularitySource,
  rgbaToNchwFloat32,
  blendTabularAndVisualRisk,
  scrubDescription,
  summariseAdoptionPrediction,
  BREED_CATALOG,
  COLOR_CATALOG,
  STATE_CATALOG,
  fuseCalibratedRisks,
  fuseListingRisks,
  allocateFairSpotlight,
  formatRiskPlainLanguage,
  parseShelterCsv,
  exportSafeCsv,
  reconcileBankStatementCsv,
  encodeCardHash,
  decodeCardHash,
  buildMonthlyReminderIcs,
  evaluateCoverCandidates,
  computeBudgetEconomics,
} from "../web/js/shelterboost-core.js";

const HERE = path.dirname(fileURLToPath(import.meta.url));
const WEB = path.resolve(HERE, "..", "web");

/* -------------------------------------------------------------------------- */
/* helpers                                                                     */
/* -------------------------------------------------------------------------- */

function makeGray64(fn) {
  return Array.from({ length: 64 }, (_, y) => Array.from({ length: 64 }, (_, x) => fn(x, y)));
}

function solidRgba(width, height, [r, g, b]) {
  const data = new Uint8ClampedArray(width * height * 4);
  for (let i = 0; i < width * height; i += 1) {
    data[i * 4] = r;
    data[i * 4 + 1] = g;
    data[i * 4 + 2] = b;
    data[i * 4 + 3] = 255;
  }
  return data;
}

function readText(relative) {
  return readFileSync(path.join(WEB, relative), "utf8");
}

/* -------------------------------------------------------------------------- */
/* schema constants                                                           */
/* -------------------------------------------------------------------------- */

test("student feature vector mirrors the Python intake_only schema", () => {
  assert.equal(STUDENT_FEATURES.length, 29);
  assert.deepEqual([...STUDENT_FEATURES].slice(0, 15), [...INTAKE_COLUMNS]);
  assert.deepEqual([...STUDENT_FEATURES].slice(15, 19), [...DERIVED_COLUMNS]);
  assert.deepEqual([...STUDENT_FEATURES].slice(19, 23), [...DESC_STAT_COLUMNS]);
  assert.deepEqual([...STUDENT_FEATURES].slice(23), [...PHOTO_FEATURE_COLUMNS]);
  for (const forbidden of ["Quantity", "Fee", "VideoAmt", "PhotoAmt"]) {
    assert.ok(!STUDENT_FEATURES.includes(forbidden), `${forbidden} must never reach intake_only`);
  }
});

test("pawpularity vector is twelve composition flags plus six descriptors", () => {
  assert.equal(PAW_COMPOSITION_FLAGS.length, 12);
  assert.equal(PAW_FEATURES.length, 18);
  assert.deepEqual([...PAW_FEATURES].slice(12), [...PHOTO_FEATURE_COLUMNS]);
});

test("leak blocklist matches the frozen specification", () => {
  for (const term of [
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
  ]) {
    assert.ok(LEAK_BLOCKLIST.includes(term), `missing blocklist term: ${term}`);
  }
});

/* -------------------------------------------------------------------------- */
/* scrubDescription                                                           */
/* -------------------------------------------------------------------------- */

test("scrubDescription strips blocklist phrases case-insensitively", () => {
  const result = scrubDescription("Luna is RESERVED and already found a home. Very gentle.");
  assert.equal(result.flagged, true);
  assert.ok(!/reserved/i.test(result.clean));
  assert.ok(!/already found/i.test(result.clean));
  assert.ok(result.clean.includes("Very gentle"));
  assert.ok(result.removed.includes("reserved"));
  assert.ok(result.removed.includes("already found"));
});

test("scrubDescription leaves benign copy untouched and flags nothing", () => {
  const text = "Marlow is a calm dog who loves long walks and other dogs.";
  const result = scrubDescription(text);
  assert.equal(result.flagged, false);
  assert.equal(result.clean, text);
  assert.deepEqual(result.removed, []);
});

test("scrubDescription respects word boundaries and custom blocklists", () => {
  assert.equal(scrubDescription("readopted home").clean, "readopted home");
  const custom = scrubDescription("adopted and reserved", ["adopted"]);
  assert.equal(custom.clean, "and reserved");
  assert.equal(custom.removed.length, 1);
  assert.equal(scrubDescription(null).clean, "");
});

test("describeText reports cleaned stats and the leak flag", () => {
  const stats = describeText("Urgent: two friendly dogs.");
  assert.equal(stats.flagged, true);
  assert.equal(stats.desc_leak_flagged, 1);
  assert.equal(stats.has_desc, 1);
  assert.ok(stats.desc_word_count >= 3);
  assert.equal(stats.desc_len_clean, stats.clean.length);
  const blank = describeText("   ");
  assert.equal(blank.has_desc, 0);
  assert.equal(blank.desc_word_count, 0);
});

/* -------------------------------------------------------------------------- */
/* perceptual hash                                                            */
/* -------------------------------------------------------------------------- */

test("computeDctPhash is deterministic and returns 16 hex characters", () => {
  const gray = makeGray64((x, y) => (x * 4 + y * 2) % 256);
  const first = computeDctPhash(gray);
  const second = computeDctPhash(gray);
  assert.equal(first, second);
  assert.match(first, /^[0-9a-f]{16}$/);
  assert.equal(hammingDistanceHex(first, second), 0);
});

test("computeDctPhash accepts a flat 4096-value array", () => {
  const nested = makeGray64((x, y) => ((x * 3 + y * 5) % 32) * 8);
  const flat = nested.flat();
  assert.equal(computeDctPhash(nested), computeDctPhash(flat));
});

test("identical images hash to distance 0 while character changes exceed 8", () => {
  const portrait = makeGray64((x, y) => (Math.hypot(x - 32, y - 32) < 18 ? 220 : 30));
  const inverted = makeGray64((x, y) => (Math.hypot(x - 32, y - 32) < 18 ? 30 : 220));
  const checker = makeGray64((x, y) => ((x >> 2) + (y >> 2)) % 2 === 0 ? 240 : 15);

  const hashPortrait = computeDctPhash(portrait);
  const hashSame = computeDctPhash(portrait);
  assert.equal(hammingDistanceHex(hashPortrait, hashSame), 0);

  assert.ok(
    hammingDistanceHex(hashPortrait, computeDctPhash(inverted)) > PHASH_HAMMING_THRESHOLD,
    "inverted image must not be a near-duplicate",
  );
  assert.ok(
    hammingDistanceHex(hashPortrait, computeDctPhash(checker)) > PHASH_HAMMING_THRESHOLD,
    "checkerboard must not be a near-duplicate of a radial portrait",
  );
});

test("hammingDistanceHex and isDuplicatePhash agree on the 8-bit boundary", () => {
  assert.equal(hammingDistanceHex("0000000000000000", "00000000000000ff"), 8);
  assert.equal(isDuplicatePhash("0000000000000000", "00000000000000ff"), true);
  assert.equal(hammingDistanceHex("0000000000000000", "00000000000001ff"), 9);
  assert.equal(isDuplicatePhash("0000000000000000", "00000000000001ff"), false);
  assert.throws(() => hammingDistanceHex("not-hex", "0000000000000000"), TypeError);
});

test("computeDctPhash rejects malformed input", () => {
  assert.throws(() => computeDctPhash(null), TypeError);
  assert.throws(() => computeDctPhash(new Array(100).fill(0)), RangeError);
  assert.throws(() => computeDctPhash(Array.from({ length: 64 }, () => [1, 2, 3])), RangeError);
});

/* -------------------------------------------------------------------------- */
/* image metrics                                                              */
/* -------------------------------------------------------------------------- */

test("extractImageMetricsFromRgba measures luminance, contrast and aspect", () => {
  const flat = extractImageMetricsFromRgba(solidRgba(40, 20, [128, 128, 128]), 40, 20);
  assert.ok(Math.abs(flat.photo_brightness - 128 / 255) < 0.01);
  assert.ok(flat.photo_contrast < 0.01);
  assert.ok(flat.photo_sharpness < 0.01);
  assert.ok(Math.abs(flat.photo_aspect_ratio - 2) < 1e-9);

  const width = 64;
  const height = 64;
  const gradient = new Uint8ClampedArray(width * height * 4);
  for (let y = 0; y < height; y += 1) {
    for (let x = 0; x < width; x += 1) {
      const value = Math.round((x / (width - 1)) * 255);
      const index = (y * width + x) * 4;
      gradient[index] = value;
      gradient[index + 1] = value;
      gradient[index + 2] = value;
      gradient[index + 3] = 255;
    }
  }
  const metrics = extractImageMetricsFromRgba(gradient, width, height);
  assert.ok(metrics.photo_contrast > 0.2);
  assert.ok(metrics.photo_entropy > 0.3);
  for (const key of PHOTO_FEATURE_COLUMNS) {
    assert.ok(Number.isFinite(metrics[key]), `${key} must be finite`);
  }
});

test("extractImageMetricsFromRgba flags a bright centre against a dark border", () => {
  const width = 80;
  const height = 80;
  const data = new Uint8ClampedArray(width * height * 4);
  for (let y = 0; y < height; y += 1) {
    for (let x = 0; x < width; x += 1) {
      const inside = x > 30 && x < 50 && y > 30 && y < 50;
      const value = inside ? 240 : 20;
      const index = (y * width + x) * 4;
      data[index] = value;
      data[index + 1] = value;
      data[index + 2] = value;
      data[index + 3] = 255;
    }
  }
  const metrics = extractImageMetricsFromRgba(data, width, height);
  assert.ok(metrics.photo_center_ratio > 0.6, `centre ratio ${metrics.photo_center_ratio}`);
  assert.ok(metrics.photo_contrast > 0.15, `contrast ${metrics.photo_contrast}`);
});

test("extractImageMetricsFromRgba validates its inputs", () => {
  assert.throws(() => extractImageMetricsFromRgba(null, 2, 2), TypeError);
  assert.throws(() => extractImageMetricsFromRgba(new Uint8ClampedArray(4), 0, 2), RangeError);
  assert.throws(() => extractImageMetricsFromRgba(new Uint8ClampedArray(4), 4, 4), RangeError);
});

test("gray64FromRgba downsamples to a 64x64 grid", () => {
  const grid = gray64FromRgba(solidRgba(120, 80, [200, 200, 200]), 120, 80);
  assert.equal(grid.length, 64);
  assert.equal(grid[0].length, 64);
  assert.ok(Math.abs(grid[10][10] - 200) < 1);
  const hash = computeDctPhash(grid);
  assert.match(hash, /^[0-9a-f]{16}$/);
  assert.equal(computeDctPhash(gray64FromRgba(solidRgba(120, 80, [200, 200, 200]), 120, 80)), hash);
});

/* -------------------------------------------------------------------------- */
/* counterfactual tips                                                        */
/* -------------------------------------------------------------------------- */

test("computeCounterfactualTips surfaces the low-light and low-score fixes", () => {
  const tips = computeCounterfactualTips(
    {
      photo_brightness: 0.2,
      photo_contrast: 0.08,
      photo_sharpness: 0.05,
      photo_entropy: 0.3,
      photo_center_ratio: 0.2,
      photo_aspect_ratio: 0.75,
    },
    28,
  );
  const ids = tips.map((tip) => tip.id);
  assert.ok(ids.includes("brightness_low"));
  assert.ok(ids.includes("score_low"));
  assert.ok(ids.includes("sharpness_low"));
  for (let i = 1; i < tips.length; i += 1) {
    assert.ok(tips[i - 1].estDeltaPawpularity >= tips[i].estDeltaPawpularity);
  }
});

test("computeCounterfactualTips stays quiet for a well-composed, high-scoring photo", () => {
  const tips = computeCounterfactualTips(
    {
      photo_brightness: 0.62,
      photo_contrast: 0.28,
      photo_sharpness: 0.34,
      photo_entropy: 0.72,
      photo_center_ratio: 0.68,
      photo_aspect_ratio: 1.0,
    },
    82,
  );
  assert.deepEqual(tips, []);
});

test("computeCounterfactualTips flags blown highlights only when the rest is healthy", () => {
  const healthy = {
    photo_brightness: 0.62,
    photo_contrast: 0.28,
    photo_sharpness: 0.34,
    photo_entropy: 0.72,
    photo_center_ratio: 0.68,
    photo_aspect_ratio: 1.0,
  };
  const tips = computeCounterfactualTips({ ...healthy, photo_brightness: 0.95 }, 90);
  assert.deepEqual(
    tips.map((tip) => tip.id),
    ["brightness_high"],
  );
  assert.equal(COUNTERFACTUAL_RULES.length, 7);
});

test("computeCounterfactualTips treats absent metrics as zero and skips the score rule", () => {
  const tips = computeCounterfactualTips(null, null);
  assert.deepEqual(
    tips.map((tip) => tip.id).sort(),
    ["brightness_low", "center_low", "contrast_low", "entropy_low", "sharpness_low"],
  );
});

/* -------------------------------------------------------------------------- */
/* AntiAbuseLedger                                                            */
/* -------------------------------------------------------------------------- */

function makeLedger(overrides = {}) {
  const clock = { now: 1_000_000 };
  const ledger = new AntiAbuseLedger({ ...overrides, now: () => clock.now });
  return { ledger, clock };
}

test("AntiAbuseLedger accepts a normal pledge and tracks the pool", () => {
  const { ledger } = makeLedger();
  const decision = ledger.recordPledge({ sessionId: "s1", amountUsd: 40 });
  assert.equal(decision.accepted, true);
  assert.equal(decision.reason, null);
  assert.equal(decision.poolUsedUsd, 40);
  assert.equal(decision.poolRemainingUsd, 9_960);
  assert.equal(decision.sessionDailyRemainingUsd, 210);
  assert.equal(ledger.summary().pledges, 1);
  assert.equal(ledger.summary().acceptedUsd, 40);
});

test("AntiAbuseLedger blocks the sixth pledge inside the sliding window", () => {
  const { ledger, clock } = makeLedger();
  for (let i = 0; i < 5; i += 1) {
    clock.now += 1_000;
    assert.equal(ledger.recordPledge({ sessionId: "s1", amountUsd: 10 }).accepted, true);
  }
  clock.now += 1_000;
  const blocked = ledger.recordPledge({ sessionId: "s1", amountUsd: 10 });
  assert.equal(blocked.accepted, false);
  assert.equal(blocked.reason, "rate_limited");
  const types = ledger.auditLog().map((entry) => entry.type);
  assert.ok(types.includes("rate_limited"));

  clock.now += 61_000;
  assert.equal(ledger.recordPledge({ sessionId: "s1", amountUsd: 10 }).accepted, true, "window slides");
});

test("AntiAbuseLedger rejects a duplicate photo hash and logs the anomaly", () => {
  const { ledger, clock } = makeLedger();
  const first = ledger.registerImage({ sessionId: "s1", pHash: "fedcba9876543210" });
  assert.equal(first.accepted, true);
  assert.equal(first.duplicate, false);

  clock.now += 500;
  const second = ledger.registerImage({ sessionId: "s1", pHash: "fedcba9876543210" });
  assert.equal(second.duplicate, true);
  assert.equal(second.accepted, false);
  assert.equal(second.distance, 0);
  assert.equal(second.matches.length, 1);

  clock.now += 500;
  const nearDuplicate = ledger.registerImage({ sessionId: "s2", pHash: "fedcba987654321f" });
  assert.equal(nearDuplicate.duplicate, true);
  assert.equal(nearDuplicate.distance, 4);

  const pledge = ledger.recordPledge({ sessionId: "s1", amountUsd: 25, pHash: "fedcba9876543210" });
  assert.equal(pledge.accepted, false);
  assert.equal(pledge.reason, "duplicate_listing");
  assert.ok(ledger.auditLog().some((entry) => entry.type === "duplicate_phash"));
  assert.ok(ledger.auditLog().some((entry) => entry.type === "duplicate_listing"));
});

test("AntiAbuseLedger caps the sponsor pool", () => {
  const { ledger, clock } = makeLedger({ poolCapUsd: 100 });
  assert.equal(ledger.recordPledge({ sessionId: "s1", amountUsd: 60 }).accepted, true);
  clock.now += 1_000;
  const blocked = ledger.recordPledge({ sessionId: "s2", amountUsd: 60 });
  assert.equal(blocked.accepted, false);
  assert.equal(blocked.reason, "pool_exhausted");
  assert.equal(blocked.poolProtectionActive, true);
  assert.equal(blocked.poolRemainingUsd, 40);
});

test("AntiAbuseLedger enforces the per-session daily cap", () => {
  const { ledger, clock } = makeLedger({ dailyCapUsd: 80 });
  assert.equal(ledger.recordPledge({ sessionId: "s1", amountUsd: 50 }).accepted, true);
  clock.now += 1_000;
  const blocked = ledger.recordPledge({ sessionId: "s1", amountUsd: 50 });
  assert.equal(blocked.accepted, false);
  assert.equal(blocked.reason, "daily_cap");
  clock.now += 86_400_000;
  assert.equal(ledger.recordPledge({ sessionId: "s1", amountUsd: 50 }).accepted, true, "daily window rolls");
});

test("AntiAbuseLedger detects a non-human velocity burst", () => {
  const { ledger, clock } = makeLedger();
  const outcomes = [];
  for (let i = 0; i < 5; i += 1) {
    clock.now += 200;
    outcomes.push(ledger.recordPledge({ sessionId: "bot", amountUsd: 25, isHuman: false }));
  }
  const blocked = outcomes.filter((outcome) => !outcome.accepted);
  assert.ok(blocked.length >= 2);
  assert.equal(blocked[0].reason, "velocity_burst");
  assert.ok(ledger.auditLog().some((entry) => entry.type === "velocity_burst"));
});

test("AntiAbuseLedger rejects invalid and oversized pledges", () => {
  const { ledger } = makeLedger();
  assert.equal(ledger.recordPledge({ sessionId: "s1", amountUsd: 0 }).reason, "invalid_amount");
  assert.equal(ledger.recordPledge({ sessionId: "s1", amountUsd: -5 }).reason, "invalid_amount");
  assert.equal(ledger.recordPledge({ sessionId: "s1", amountUsd: Number.NaN }).reason, "invalid_amount");
  assert.equal(ledger.recordPledge({ sessionId: "s1", amountUsd: 900 }).reason, "amount_over_cap");
  assert.equal(ledger.summary().pledges, 0);
});

test("AntiAbuseLedger summary and audit log are machine readable", () => {
  const { ledger, clock } = makeLedger();
  ledger.recordPledge({ sessionId: "s1", amountUsd: 20 });
  clock.now += 1_000;
  ledger.recordPledge({ sessionId: "s1", amountUsd: 900 });
  ledger.registerImage({ sessionId: "s1", pHash: "0000000000000001" });
  ledger.registerImage({ sessionId: "s1", pHash: "0000000000000001" });
  const summary = ledger.summary();
  assert.equal(summary.pledges, 1);
  assert.equal(summary.acceptedUsd, 20);
  assert.equal(summary.images, 1);
  assert.equal(summary.anomalies, 2);
  assert.deepEqual(summary.anomalyTypes, { amount_over_cap: 1, duplicate_phash: 1 });
  const log = ledger.auditLog();
  assert.ok(log.every((entry) => typeof entry.type === "string" && typeof entry.detail === "string"));
});

/* -------------------------------------------------------------------------- */
/* sponsor allocation                                                         */
/* -------------------------------------------------------------------------- */

test("allocateSponsorBudget gives long-stayers more than fast movers", () => {
  const result = allocateSponsorBudget(
    [
      { id: "long", risk: 0.92, medicalNeed: 0.8 },
      { id: "fast", risk: 0.05, medicalNeed: 0.0 },
    ],
    1_000,
  );
  const long = result.allocations.find((entry) => entry.id === "long");
  const fast = result.allocations.find((entry) => entry.id === "fast");
  assert.ok(long.amountUsd > fast.amountUsd, `${long.amountUsd} vs ${fast.amountUsd}`);
  assert.equal(long.amountUsd, result.perPetCapUsd, "the dominant pet is capped, not starved");
  assert.equal(long.capped, true);
  assert.equal(fast.capped, false);
  assert.ok(result.allocatedUsd <= 1_000 + 1e-6);
  assert.ok(result.unallocatedUsd >= 0);
});

test("allocateSponsorBudget caps any single pet at a quarter of the pool", () => {
  const pets = Array.from({ length: 8 }, (_, index) => ({
    id: `pet-${index}`,
    risk: index === 0 ? 0.99 : 0.4,
    medicalNeed: index === 0 ? 1 : 0.1,
  }));
  const result = allocateSponsorBudget(pets, 4_000);
  const biggest = result.allocations[0];
  assert.ok(biggest.amountUsd <= 1_000 + 1e-6, `cap violated: ${biggest.amountUsd}`);
  assert.equal(biggest.amountUsd, 1_000);
  assert.equal(biggest.capped, true);
  assert.equal(result.allocations.length, 8);
  assert.ok(result.unallocatedUsd > 0, "overflow above the cap stays unallocated");
  assert.ok(
    Math.abs(result.allocations.reduce((total, entry) => total + entry.amountUsd, 0) - result.allocatedUsd) < 0.05,
  );
});

test("allocateSponsorBudget handles empty pools and invalid amounts", () => {
  const empty = allocateSponsorBudget([], 500);
  assert.equal(empty.allocations.length, 0);
  assert.equal(empty.unallocatedUsd, 500);
  assert.throws(() => allocateSponsorBudget([], 0), RangeError);
  assert.throws(() => allocateSponsorBudget([], -5), RangeError);
  const zeroRisk = allocateSponsorBudget([{ id: "a", risk: 0, medicalNeed: 0 }], 100);
  assert.ok(zeroRisk.allocations[0].amountUsd > 0, "floor weight still funds a low-risk pet");
});

/* -------------------------------------------------------------------------- */
/* feature extraction                                                         */
/* -------------------------------------------------------------------------- */

test("extractFeaturesFromListing aligns with the metadata schema", () => {
  const meta = {
    student_features: [...STUDENT_FEATURES],
    feature_medians: { Age: 12, State: 7 },
    leak_blocklist: [...LEAK_BLOCKLIST],
  };
  const tensor = extractFeaturesFromListing(
    {
      Type: 1,
      Age: 36,
      Breed1: 307,
      Breed2: 5,
      Gender: 1,
      Color1: 2,
      MaturitySize: 1,
      FurLength: 1,
      Vaccinated: 1,
      Dewormed: 1,
      Sterilized: 2,
      Health: 1,
      State: 7,
      Description: "Sweet dog, reserved for the right family.",
      photo_metrics: {
        photo_brightness: 0.5,
        photo_contrast: 0.2,
        photo_sharpness: 0.3,
        photo_entropy: 0.6,
        photo_center_ratio: 0.6,
        photo_aspect_ratio: 0.75,
      },
    },
    meta,
  );
  assert.equal(tensor.length, meta.student_features.length);
  assert.equal(tensor[0], 1);
  assert.equal(tensor[1], 36);
  assert.ok(Math.abs(tensor[15] - Math.log1p(36)) < 1e-5);
  assert.equal(tensor[16], 1, "is_mixed_breed");
  assert.ok(Math.abs(tensor[17] - 0.75) < 1e-6, "medical_score");
  assert.equal(tensor[18], 1, "is_baby");
  assert.equal(tensor[22], 1, "desc_leak_flagged");
  assert.equal(tensor[23], 0.5, "photo_brightness");
  assert.equal(tensor[28], 0.75, "photo_aspect_ratio");
});

test("extractFeaturesFromListing falls back to medians then zero", () => {
  const meta = { student_features: [...STUDENT_FEATURES], feature_medians: { Age: 18, State: 3 } };
  const tensor = extractFeaturesFromListing({}, meta);
  assert.equal(tensor.length, STUDENT_FEATURES.length);
  assert.equal(tensor[1], 18);
  assert.equal(tensor[14], 3);
  for (let i = 0; i < tensor.length; i += 1) {
    assert.ok(Number.isFinite(tensor[i]), `feature ${i} must be finite`);
  }
  const defaulted = extractFeaturesFromListing({ Age: 6 });
  assert.equal(defaulted.length, STUDENT_FEATURES.length);
  assert.equal(defaulted[22], 0);
  assert.ok(defaulted instanceof Float32Array);
});

test("extractPawFeaturesFromListing emits the eighteen-feature vector", () => {
  const meta = { pawpularity_student: { features: [...PAW_FEATURES] } };
  const tensor = extractPawFeaturesFromListing(
    {
      paw_flags: { Eyes: 1, Face: 1, Blur: 1 },
      photo_metrics: { photo_brightness: 0.4, photo_sharpness: 0.2 },
    },
    meta,
  );
  assert.equal(tensor.length, 18);
  assert.equal(tensor[1], 1, "Eyes flag");
  assert.equal(tensor[2], 1, "Face flag");
  assert.equal(tensor[11], 1, "Blur flag");
  assert.ok(Math.abs(tensor[12] - 0.4) < 1e-6, "photo_brightness");
  assert.ok(Math.abs(tensor[14] - 0.2) < 1e-6, "photo_sharpness");
});

test("summariseAdoptionPrediction maps ordinals to speeds and monotone risk", () => {
  const riskLogistic = { a: 1.4, b: -3.2 };
  const thresholds = [0.5, 1.5, 2.5, 3.5];
  const low = summariseAdoptionPrediction(0.2, riskLogistic, thresholds);
  const high = summariseAdoptionPrediction(3.8, riskLogistic, thresholds);
  assert.equal(low.adoptionSpeed, 0);
  assert.equal(high.adoptionSpeed, 4);
  assert.ok(low.risk < high.risk);
  assert.ok(high.risk <= 1 && low.risk >= 0);
  const clamped = summariseAdoptionPrediction(99, riskLogistic, thresholds);
  assert.equal(clamped.expectedOrdinal, 4);
  assert.equal(clamped.adoptionSpeed, 4);
});

/* -------------------------------------------------------------------------- */
/* cost model                                                                 */
/* -------------------------------------------------------------------------- */

test("computeCostModel reports zero inference and database cost", () => {
  const model = computeCostModel(1_000, 18, 0.06);
  assert.equal(model.inferenceCostPer1k, 0);
  assert.equal(model.inferenceCostPer1kUsers, 0);
  assert.equal(model.dbCostPer1k, 0);
  assert.equal(model.gpuInferenceUsd, 0);
  assert.equal(model.apiKeyRequired, false);
  assert.equal(model.fundsRaisedUsd, 1_080);
  assert.equal(model.costPer1kUsersUsd, 0);
  assert.equal(model.netMarginUsd, 1_080);
});

test("computeCostModel keeps static hosting under $0.50/month at 100K users", () => {
  const model = computeCostModel(100_000, 18, 0.05);
  assert.ok(model.cdnMonthlyUsd < 0.5, `cdn cost ${model.cdnMonthlyUsd}`);
  assert.ok(model.costPer1kUsersUsd < 0.01);
  assert.equal(model.fundsRaisedUsd, 90_000);
  const free = computeCostModel(50_000, 18, 0.05);
  assert.equal(free.cdnMonthlyUsd, 0);
});

test("computeCostModel clamps nonsense inputs instead of throwing", () => {
  const model = computeCostModel(-10, -5, 2);
  assert.equal(model.activeUsers, 0);
  assert.equal(model.avgDonationUsd, 0);
  assert.equal(model.conversionRate, 1);
  assert.equal(model.fundsRaisedUsd, 0);
});

/* -------------------------------------------------------------------------- */
/* shared empty metrics helper                                                */
/* -------------------------------------------------------------------------- */

test("emptyPhotoMetrics returns fresh zeroed objects", () => {
  const first = emptyPhotoMetrics();
  first.photo_brightness = 0.9;
  const second = emptyPhotoMetrics();
  assert.equal(second.photo_brightness, 0);
  assert.deepEqual(Object.keys(second).sort(), [...PHOTO_FEATURE_COLUMNS].sort());
});

/* -------------------------------------------------------------------------- */
/* demo data + static app hygiene                                             */
/* -------------------------------------------------------------------------- */

test("demo_listings.json ships twelve fictional listings", () => {
  const payload = JSON.parse(readText("data/demo_listings.json"));
  assert.equal(payload.listings.length, 12);
  const ids = new Set();
  for (const listing of payload.listings) {
    assert.ok(listing.id && !ids.has(listing.id));
    ids.add(listing.id);
    for (const key of INTAKE_COLUMNS) {
      assert.ok(listing[key] !== undefined, `${listing.id} missing ${key}`);
    }
    assert.ok(Number.isFinite(listing.intakeDays));
    assert.ok(listing.medicalNeed >= 0 && listing.medicalNeed <= 1);
    assert.deepEqual(Object.keys(listing.photo_metrics).sort(), [...PHOTO_FEATURE_COLUMNS].sort());
    assert.deepEqual(Object.keys(listing.paw_flags).sort(), [...PAW_COMPOSITION_FLAGS].sort());
    assert.ok(!/petfinder\.my/i.test(JSON.stringify(listing)), "no live PetFinder.my content");
    assert.ok(!/https?:\/\//i.test(listing.Description), "no URLs in demo copy");
  }
  assert.match(payload.notice, /fictional/i);
});

test("demo listings survive the leakage scrubber", () => {
  const payload = JSON.parse(readText("data/demo_listings.json"));
  const flagged = payload.listings.filter((listing) => describeText(listing.Description).flagged);
  assert.ok(flagged.length >= 1, "at least one listing demonstrates a blocked phrase");
  assert.ok(flagged.length < payload.listings.length);
  for (const listing of flagged) {
    const cleaned = describeText(listing.Description);
    assert.ok(!/reserved|urgent|already adopted/i.test(cleaned.clean));
    assert.equal(cleaned.desc_leak_flagged, 1);
  }
});

test("index.html provides accessible landmarks, tabs, and no inline handlers", () => {
  const html = readText("index.html");
  assert.match(html, /class="skip-link" href="#main"/);
  assert.match(html, /<main id="main"/);
  assert.match(html, /role="tablist"/);
  assert.match(html, /role="tabpanel"/);
  assert.match(html, /aria-live="polite"/);
  assert.match(html, /aria-describedby=/);
  assert.match(html, /tabindex="0"\s+role="region"/);
  assert.match(html, /<html lang="en">/);
  assert.doesNotMatch(html, /\son[a-z]+\s*=/i, "no inline event handlers");
  assert.doesNotMatch(html, /https?:\/\/[^"'\s]*petfinder\.my/i, "no live PetFinder.my URLs");
  assert.doesNotMatch(html, /(KGAT_|AIza|sk-[A-Za-z0-9]{20,}|ghp_)/);

  const tabIds = [...html.matchAll(/id="(tab-[a-z]+)"/g)].map((match) => match[1]);
  const controls = [...html.matchAll(/aria-controls="(panel-[a-z]+)"/g)].map((match) => match[1]);
  assert.equal(tabIds.length, 4);
  assert.deepEqual(
    tabIds.map((id) => id.replace("tab-", "panel-")),
    controls,
  );
  for (const panel of controls) {
    assert.ok(html.includes(`id="${panel}"`), `missing panel ${panel}`);
  }
});

test("styles.css is responsive, container-query aware, and motion-safe", () => {
  const css = readText("styles.css");
  assert.match(css, /@container \(max-width: 44rem\)/);
  assert.match(css, /container-type: inline-size/);
  assert.match(css, /position: sticky/);
  assert.match(css, /prefers-reduced-motion: reduce/);
  assert.match(css, /prefers-color-scheme: dark/);
  assert.match(css, /--paper:/);
  assert.doesNotMatch(css, /@import|url\(\s*['"]?https?:/i);
});

test("app.js wires the ONNX runtime with an offline fallback and no inline HTML", () => {
  const source = readText("js/app.js");
  assert.match(source, /onnxruntime-web@1\.20\.1/);
  assert.match(source, /script\.crossOrigin = "anonymous"/);
  assert.match(source, /Offline Fallback/);
  assert.match(source, /WASM ONNX/);
  assert.match(source, /js_fallback/);
  assert.match(source, /supportReturnFocus/);
  assert.match(source, /addEventListener\("close"/);
  assert.match(source, /event\.key === "Escape"/);
  assert.doesNotMatch(source, /navigator\.onLine/, "cached ONNX runtime must still be attempted when the device is offline");
  assert.doesNotMatch(source, /innerHTML|outerHTML|document\.write|eval\(/);
  assert.doesNotMatch(source, /petfinder\.my/i);
  assert.doesNotMatch(source, /(KGAT_|AIza|sk-[A-Za-z0-9]{20,}|ghp_)/);
  assert.match(readText("index.html"), /onnxruntime-web@1\.20\.1/);
});

/* -------------------------------------------------------------------------- */
/* gated vision student                                                       */
/* -------------------------------------------------------------------------- */

test("resolvePawpularitySource needs the metadata flag and a live session", () => {
  const enabledMeta = {
    pawpularity_onnx_enabled: true,
    pawpularity_student: { onnx: "shelterboost_pawpularity_int8.onnx" },
  };
  assert.equal(resolvePawpularitySource(enabledMeta, { onnxAvailable: true }), "vision-onnx");
  assert.equal(resolvePawpularitySource(enabledMeta, { onnxAvailable: false }), "composition-heuristic");
  assert.equal(resolvePawpularitySource(enabledMeta), "composition-heuristic");

  assert.equal(
    resolvePawpularitySource(
      { pawpularity_onnx_enabled: false, pawpularity_student: { onnx: "shelterboost_pawpularity_int8.onnx" } },
      { onnxAvailable: true },
    ),
    "composition-heuristic",
  );
  assert.equal(
    resolvePawpularitySource({ pawpularity_onnx_enabled: true, pawpularity_student: null }, { onnxAvailable: true }),
    "composition-heuristic",
  );
  assert.equal(
    resolvePawpularitySource(
      { pawpularity_onnx_enabled: true, pawpularity_student: { onnx: null } },
      { onnxAvailable: true },
    ),
    "composition-heuristic",
  );
  assert.equal(resolvePawpularitySource({}, { onnxAvailable: true }), "composition-heuristic");
  assert.equal(resolvePawpularitySource(undefined, { onnxAvailable: true }), "composition-heuristic");
  assert.equal(resolvePawpularitySource(null), "composition-heuristic");
});

test("the composition heuristic label names the offline fallback", () => {
  assert.equal(COMPOSITION_HEURISTIC_LABEL, "Browser Composition Fallback (Offline Mode)");
});

test("shipped metadata and web/models agree on the vision gate", () => {
  const meta = JSON.parse(readText("models/shelterboost_meta.json"));
  const files = readdirSync(path.join(WEB, "models")).filter((name) => !name.startsWith("."));
  const enabled = meta.pawpularity_onnx_enabled === true;

  assert.equal(meta.adoption_student.onnx, "shelterboost_adoption_int8.onnx");
  assert.equal(meta.adoption_student.parity.parity_ok, true);
  assert.equal(meta.pawpularity_gate.enabled, enabled);
  assert.equal(meta.pawpularity_gate.min_cv_spearman, 0.25);
  assert.equal(
    enabled,
    meta.pawpularity_gate.parity_ok === true && meta.pawpularity_gate.cv_spearman >= 0.25,
    "the shipped flag must be the gate verdict",
  );
  assert.ok(files.includes("shelterboost_adoption_int8.onnx"));
  assert.ok(files.includes("shelterboost_meta.json"));

  const pawFile = path.join(WEB, "models", "shelterboost_pawpularity_int8.onnx");
  if (enabled) {
    assert.ok(existsSync(pawFile));
    assert.equal(meta.pawpularity_student.onnx, "shelterboost_pawpularity_int8.onnx");
    assert.equal(meta.pawpularity_student.parity.parity_ok, true);
  } else {
    assert.equal(existsSync(pawFile), false, "a gated vision student must not ship in web/models");
    assert.equal(meta.pawpularity_student.onnx, null);
    assert.deepEqual(files.sort(), ["shelterboost_adoption_int8.onnx", "shelterboost_meta.json"]);
  }
  assert.equal(
    resolvePawpularitySource(meta, { onnxAvailable: true }),
    enabled ? "vision-onnx" : "composition-heuristic",
  );
});

test("app.js creates the vision session only behind the gate", () => {
  const source = readText("js/app.js");
  const gateIndex = source.indexOf(
    'if (resolvePawpularitySource(state.meta, { onnxAvailable: true }) === "vision-onnx") {',
  );
  const sessionIndex = source.indexOf("ort.InferenceSession.create(pawPath");
  assert.ok(gateIndex > 0, "app.js must gate the vision session on resolvePawpularitySource");
  assert.ok(sessionIndex > gateIndex, "the vision session must be created inside the gated branch");
  assert.equal(source.split("InferenceSession.create(pawPath").length - 1, 1, "exactly one guarded paw session");
  assert.match(source, /COMPOSITION_HEURISTIC_LABEL/);
  assert.match(source, /resolvePawpularitySource/);
});

test("rgbaToNchwFloat32 produces a normalized [1,3,size,size] float32 RGB tensor", () => {
  const rgba = new Uint8ClampedArray([
    255, 0, 128, 255, 0, 255, 64, 255,
    128, 64, 0, 255, 255, 255, 255, 255,
  ]);
  const out = rgbaToNchwFloat32(rgba, 2, 2, 2);
  assert.equal(out.length, 3 * 2 * 2);
  assert.ok(Math.abs(out[0] - 1.0) < 1e-5);
  assert.ok(Math.abs(out[4 + 1] - 1.0) < 1e-5);
  assert.ok(Math.abs(out[8 + 3] - 1.0) < 1e-5);
  assert.throws(() => rgbaToNchwFloat32(rgba, 0, 2, 2), RangeError);
});

test("blendTabularAndVisualRisk fuses probabilities smoothly in log-odds space", () => {
  const mid = blendTabularAndVisualRisk(0.5, 0.5, 0.3);
  assert.equal(mid, 0.5);
  const higher = blendTabularAndVisualRisk(0.4, 0.8, 0.3);
  const lower = blendTabularAndVisualRisk(0.4, 0.1, 0.3);
  assert.ok(higher > 0.4 && higher < 0.8);
  assert.ok(lower < 0.4 && lower > 0.1);
});

test("unlocked vision student ships under 15 MB with cleared parity and CV Spearman", () => {
  const meta = JSON.parse(readText("models/shelterboost_meta.json"));
  assert.equal(meta.pawpularity_onnx_enabled, true);
  assert.ok(meta.pawpularity_gate.cv_spearman >= 0.25);
  assert.equal(meta.pawpularity_student.parity.parity_ok, true);
  assert.deepEqual(meta.pawpularity_student.input_shape, [1, 3, 224, 224]);
  assert.ok(meta.pawpularity_student.file_size_bytes < 15 * 1024 * 1024);
});


/* -------------------------------------------------------------------------- */
/* v2 catalogs                                                                */
/* -------------------------------------------------------------------------- */

test("BREED_CATALOG covers common dogs and cats with the required codes", () => {
  assert.ok(Array.isArray(BREED_CATALOG) && BREED_CATALOG.length >= 15);
  const ids = new Set(BREED_CATALOG.map((entry) => entry.id));
  for (const code of [307, 266, 265, 264, 262, 263]) {
    assert.ok(ids.has(code), `missing breed code ${code}`);
  }
  assert.ok(BREED_CATALOG.some((entry) => entry.species === "Dog" && /Labrador/i.test(entry.name)));
  assert.ok(BREED_CATALOG.some((entry) => entry.species === "Cat" && /Siamese/i.test(entry.name)));
  for (const entry of BREED_CATALOG) {
    assert.ok(entry.id > 0 && typeof entry.name === "string" && ["Dog", "Cat"].includes(entry.species));
  }
});

test("COLOR_CATALOG exposes 1-7 with accessible swatch hexes", () => {
  assert.equal(COLOR_CATALOG.length, 7);
  assert.deepEqual(
    COLOR_CATALOG.map((entry) => entry.id),
    [1, 2, 3, 4, 5, 6, 7],
  );
  assert.deepEqual(
    COLOR_CATALOG.map((entry) => entry.name),
    ["Black", "Brown", "Golden", "Yellow", "Cream", "Gray", "White"],
  );
  for (const entry of COLOR_CATALOG) {
    assert.match(entry.hex, /^#[0-9a-f]{6}$/i);
  }
});

test("STATE_CATALOG lists all 15 Malaysian states from 41324 to 41415", () => {
  assert.equal(STATE_CATALOG.length, 15);
  const ids = STATE_CATALOG.map((entry) => entry.id).sort((a, b) => a - b);
  assert.equal(ids[0], 41324);
  assert.equal(ids[ids.length - 1], 41415);
  assert.equal(new Set(ids).size, 15);
  assert.ok(STATE_CATALOG.some((entry) => entry.id === 41326 && /Selangor/i.test(entry.name)));
  for (const entry of STATE_CATALOG) {
    assert.ok(entry.name.length > 0);
  }
});

/* -------------------------------------------------------------------------- */
/* fuseCalibratedRisks                                                        */
/* -------------------------------------------------------------------------- */

test("the adoption sigmoid is already a 100-day estimate, only 30 days uses a prevalence shift", () => {
  const meta = JSON.parse(readText("models/shelterboost_meta.json"));
  const { long_wait_100: primary, long_wait_30: secondary } = meta.target_registry;
  const identity = { intercept: 0, w_logit_tab: 1, w_logit_vis: 0, w_photo_missing: 0 };
  const identityMeta = { ...meta, calibrated_fusion: identity };
  const atBase = fuseListingRisks(primary.prevalence, null, false, identityMeta);
  assert.equal(atBase.wait100d, Number(primary.prevalence.toFixed(4)));
  assert.equal(atBase.wait30d, Number(secondary.prevalence.toFixed(4)));
  const odds = (p) => p / (1 - p);
  for (const ordinal of [0.5, 2.2, 3.8]) {
    const prediction = summariseAdoptionPrediction(ordinal, meta.adoption_student.risk_logistic, meta.thresholds);
    const odds30 = odds(prediction.risk) * odds(secondary.prevalence) / odds(primary.prevalence);
    for (const visual of [null, 0.37]) {
      const result = fuseListingRisks(prediction.risk, visual, visual !== null, meta);
      const expected = fuseCalibratedRisks(
        prediction.risk, odds30 / (1 + odds30), visual, visual !== null, meta.calibrated_fusion,
      );
      assert.deepEqual(result, expected);
      assert.ok(result.wait100d <= result.wait30d);
    }
  }
});

test("fuseCalibratedRisks applies the metadata fusion params and reports mode", () => {
  const meta = { calibrated_fusion: JSON.parse(readText("models/shelterboost_meta.json")).calibrated_fusion };
  const fused = fuseCalibratedRisks(0.4, 0.6, 0.5, true, meta.calibrated_fusion);
  assert.equal(fused.mode, "fused-int8");
  assert.equal(fused.usedVision, true);
  assert.ok(fused.wait100d > 0 && fused.wait100d < 1);
  assert.ok(fused.wait30d > 0 && fused.wait30d < 1);
  assert.ok(fused.wait100d <= fused.wait30d, "P(100d) must never exceed P(30d)");
  assert.ok(meta.calibrated_fusion.speed4_100d.intercept === 0.102526);
});

test("fuseCalibratedRisks enforces monotonicity P(100d) <= P(30d)", () => {
  for (const [t100, t30, vis] of [
    [0.9, 0.1, 0.95],
    [0.2, 0.2, 0.99],
    [0.99, 0.01, 0.01],
    [0.5, 0.5, 0.5],
  ]) {
    const fused = fuseCalibratedRisks(t100, t30, vis, true);
    assert.ok(fused.wait100d <= fused.wait30d, `monotonicity violated for ${t100}/${t30}/${vis}`);
  }
});

test("fuseCalibratedRisks falls back to tabular-only when no photo is present", () => {
  const fused = fuseCalibratedRisks(0.4, 0.7, 0.9, false);
  assert.equal(fused.mode, "tabular-only-int8");
  assert.equal(fused.usedVision, false);
  const noVision = fuseCalibratedRisks(0.4, 0.7, Number.NaN, true);
  assert.equal(noVision.usedVision, false);
  assert.equal(noVision.mode, "tabular-only-int8");
  const higher = fuseCalibratedRisks(0.8, 0.9, 0.5, true);
  const lower = fuseCalibratedRisks(0.1, 0.2, 0.5, true);
  assert.ok(higher.wait100d > lower.wait100d, "higher tabular risk must produce higher fused risk");
});

test("fuseCalibratedRisks is monotone in the vision risk term", () => {
  const lowVis = fuseCalibratedRisks(0.4, 0.7, 0.1, true);
  const highVis = fuseCalibratedRisks(0.4, 0.7, 0.9, true);
  assert.ok(highVis.wait100d > lowVis.wait100d);
});

/* -------------------------------------------------------------------------- */
/* allocateFairSpotlight                                                      */
/* -------------------------------------------------------------------------- */

function makeSpotlightPets(count = 20) {
  return Array.from({ length: count }, (_, index) => ({
    id: `P-${String(index + 1).padStart(2, "0")}`,
    wait100d: 1 - index / count,
  }));
}

test("allocateFairSpotlight splits slots 80/20 between priority and discovery", () => {
  const pets = makeSpotlightPets(20);
  const result = allocateFairSpotlight(pets, 10);
  assert.equal(result.selected.length, 10);
  assert.equal(result.priorityIds.length, 8);
  assert.equal(result.discoveryIds.length, 2);
  assert.equal(result.priorityIds[0], "P-01", "highest wait risk first");
  assert.equal(new Set([...result.priorityIds, ...result.discoveryIds]).size, 10, "no duplicates");
  assert.equal(result.coverageRatio, 1);
});

test("allocateFairSpotlight respects staff pinned and excluded overrides", () => {
  const pets = makeSpotlightPets(10);
  const result = allocateFairSpotlight(pets, 5, {
    pinned: ["P-10"],
    excluded: ["P-01", "P-02"],
  });
  const ids = result.selected.map((pet) => pet.id);
  assert.ok(ids.includes("P-10"), "pinned pet must be selected");
  assert.ok(!ids.includes("P-01") && !ids.includes("P-02"), "excluded pets must be dropped");
  assert.equal(ids.length, 5);
});

test("allocateFairSpotlight is deterministic and rotates discovery by offset", () => {
  const pets = makeSpotlightPets(20);
  const first = allocateFairSpotlight(pets, 10);
  const repeat = allocateFairSpotlight(pets, 10);
  assert.deepEqual(
    first.selected.map((pet) => pet.id),
    repeat.selected.map((pet) => pet.id),
  );
  const rotated = allocateFairSpotlight(pets, 10, { rotationOffset: 3 });
  assert.notDeepEqual(first.discoveryIds, rotated.discoveryIds);
});

test("allocateFairSpotlight handles zero slots, empty lists, and custom shares", () => {
  assert.equal(allocateFairSpotlight([], 5).selected.length, 0);
  assert.equal(allocateFairSpotlight(makeSpotlightPets(3), 0).selected.length, 0);
  const allPriority = allocateFairSpotlight(makeSpotlightPets(10), 4, { priorityShare: 1 });
  assert.equal(allPriority.discoveryIds.length, 0);
  assert.equal(allPriority.priorityIds.length, 4);
  const capped = allocateFairSpotlight(makeSpotlightPets(3), 10);
  assert.equal(capped.selected.length, 3);
});

/* -------------------------------------------------------------------------- */
/* formatRiskPlainLanguage                                                    */
/* -------------------------------------------------------------------------- */

test("formatRiskPlainLanguage never stigmatizes or emits a raw percentage", () => {
  for (const prob of [0.05, 0.28, 0.62, 0.97]) {
    const text = formatRiskPlainLanguage(prob);
    assert.ok(!/%/.test(text), `no raw percent in: ${text}`);
    assert.ok(!/risk/i.test(text), `no risk jargon in: ${text}`);
    assert.ok(/in 10 similar pets wait past 100 days/.test(text));
  }
});

test("formatRiskPlainLanguage picks the right empathetic tier and clamps extremes", () => {
  assert.match(formatRiskPlainLanguage(0.6), /^Needs extra visibility/);
  assert.match(formatRiskPlainLanguage(0.3), /^Could use a second look/);
  assert.match(formatRiskPlainLanguage(0.1), /^Likely steady interest/);
  assert.match(formatRiskPlainLanguage(0.9), /~9 in 10/);
  assert.match(formatRiskPlainLanguage(0), /~1 in 10/);
  assert.match(formatRiskPlainLanguage(Number.NaN), /~1 in 10/);
  assert.match(formatRiskPlainLanguage(5), /~9 in 10/);
});

/* -------------------------------------------------------------------------- */
/* parseShelterCsv + exportSafeCsv                                            */
/* -------------------------------------------------------------------------- */

const SAMPLE_CSV = [
  "id,name,type,age,breed,colouR,state,description",
  'SB-0001,Biscuit,Dog,36,Mixed Breed,Brown,Selangor,"Gentle, calm boy"',
  'SB-0002,Mochi,Cat,12,"Domestic Short Hair",White,Pulau Pinang,"Loves\nwindows"',
].join("\n");

test("parseShelterCsv handles quoted commas and newlines and maps human labels", () => {
  const { rows, warnings } = parseShelterCsv(SAMPLE_CSV);
  assert.equal(rows.length, 2);
  assert.deepEqual(warnings, []);
  assert.equal(rows[0].id, "SB-0001");
  assert.equal(rows[0].Type, 1);
  assert.equal(rows[0].Breed1, 307);
  assert.equal(rows[0].Color1, 2);
  assert.equal(rows[0].State, 41326);
  assert.equal(rows[0].Description, "Gentle, calm boy");
  assert.equal(rows[1].Type, 2);
  assert.equal(rows[1].Color1, 7);
  assert.equal(rows[1].State, 41327);
  assert.match(rows[1].Description, /Loves\s+windows/);
});

test("CSV health labels map to the intake form codes without treating yes/no as a diagnosis", () => {
  const health = ["Healthy", "minor INJURY", "Serious injury", "2", "", "yes", "4"];
  const csv = ["type,age,breed,color,state,health", ...health.map((v) =>
    `Dog,48,Mixed Breed,Brown,Perak,${v}`)].join("\n");
  const { rows, warnings } = parseShelterCsv(csv);
  assert.deepEqual(rows.map((row) => row.Health), [1, 2, 3, 2, 0, 0, 0]);
  assert.deepEqual(warnings.map((w) => [w.row, w.field]), [[7, "Health"], [8, "Health"]]);
});

test("CSV scoring uses training medians before deriving medical and size features", () => {
  const meta = JSON.parse(readText("models/shelterboost_meta.json"));
  const row = Object.freeze(parseShelterCsv(SAMPLE_CSV).rows[0]);
  const tensor = extractFeaturesFromCsvRow(row, meta);
  const value = (key) => tensor[meta.student_features.indexOf(key)];
  for (const key of [
    "Gender", "MaturitySize", "FurLength", "Vaccinated", "Dewormed", "Sterilized", "Health",
    ...PHOTO_FEATURE_COLUMNS,
  ]) {
    assert.equal(value(key), Math.fround(meta.feature_medians[key]), key);
  }
  assert.equal(value("medical_score"), 0.5);
  assert.equal(value("is_baby"), 0);
  assert.equal(row.Dewormed, 0);
});

test("CSV scoring preserves supplied intake values and legitimate zeroes", () => {
  const meta = JSON.parse(readText("models/shelterboost_meta.json"));
  const csv = [
    "type,age,breed,breed2,color,color2,color3,state,gender,size,fur,vaccinated,dewormed,sterilized,health",
    "Cat,0,Tabby,0,White,0,0,Perak,1,1,3,Yes,No,Yes,Minor injury",
  ].join("\n");
  const row = parseShelterCsv(csv).rows[0];
  const tensor = extractFeaturesFromCsvRow(row, meta);
  for (const key of INTAKE_COLUMNS) {
    assert.equal(tensor[meta.student_features.indexOf(key)], row[key], key);
  }
  assert.equal(tensor[meta.student_features.indexOf("is_baby")], 1);
  assert.equal(tensor[meta.student_features.indexOf("medical_score")], 0.5);
});

test("every demo handoff QR identifies its own campaign and embeds no links", () => {
  const { listings } = JSON.parse(readFileSync(path.join(WEB, "data/demo_listings.json"), "utf8"));
  for (const { id } of listings) {
    const svg = readFileSync(path.join(WEB, "assets/references", `${id}.svg`), "utf8");
    assert.ok(svg.includes(`<title>${id}-SPOT</title>`));
    assert.doesNotMatch(svg, /href=|<script|<image|<foreignObject/i);
  }
});

test("parseShelterCsv reports row-level warnings for invalid fields", () => {
  const csv = "id,name,type,age,breed,color,state\nSB-1,Test,Unicorn,abc,,Brown,Atlantis\n";
  const { rows, warnings } = parseShelterCsv(csv);
  assert.equal(rows.length, 1);
  const fields = warnings.map((entry) => entry.field);
  assert.ok(fields.includes("Type"));
  assert.ok(fields.includes("Age"));
  assert.ok(fields.includes("Breed1"));
  assert.ok(fields.includes("State"));
  assert.equal(rows[0].Age, 0);
  assert.equal(rows[0].Breed1, 0);
  assert.equal(warnings[0].row, 2);
});

test("parseShelterCsv tolerates empty input and a header-only file", () => {
  assert.deepEqual(parseShelterCsv(""), { rows: [], warnings: [] });
  assert.deepEqual(parseShelterCsv("   \n  "), { rows: [], warnings: [] });
  const headerOnly = parseShelterCsv("id,name,type,age,breed,color,state\n");
  assert.equal(headerOnly.rows.length, 0);
  const bom = parseShelterCsv(`\uFEFF${SAMPLE_CSV}`);
  assert.equal(bom.rows.length, 2);
});

test("parseShelterCsv skips intake preamble rows and accepts semicolon or tab delimiters", () => {
  const semicolon = [
    "\uFEFFPersatuan Contoh; intake export",
    "Generated;2026-01-31",
    "",
    "id;name;type;age;breed;color;state;description",
    "SB-0003;Kuci;Cat;18;Domestic Short Hair;White;Perak;Semicolon row",
  ].join("\n");
  const parsed = parseShelterCsv(semicolon);
  assert.equal(parsed.rows.length, 1);
  assert.equal(parsed.rows[0].id, "SB-0003");
  assert.equal(parsed.rows[0].Type, 2);
  assert.equal(parsed.rows[0].State, 41330);
  assert.deepEqual(parsed.warnings, []);

  const tabbed = `\t\nid\tname\ttype\tage\tbreed\tcolor\tstate\nSB-0004\tPi\tDog\t24\tMixed Breed\tBrown\tSelangor\n`;
  const tabParsed = parseShelterCsv(tabbed);
  assert.equal(tabParsed.rows.length, 1);
  assert.equal(tabParsed.rows[0].name, "Pi");
  assert.equal(tabParsed.rows[0].Type, 1);
});

test("parseShelterCsv keeps required columns when optional intake columns are absent", () => {
  const csv = [
    "type,age,breed,color,state",
    "Dog,5,Mixed Breed,Brown,Perak",
    "Cat,0,Domestic Short Hair,White,Selangor",
  ].join("\n");
  const { rows, warnings } = parseShelterCsv(csv);
  assert.equal(rows.length, 2);
  assert.deepEqual(warnings, []);
  assert.equal(rows[0].Vaccinated, 0);
  assert.equal(rows[0].Description, "");
  assert.equal(rows[1].Age, 0);
});

test("formula-like intake text is preserved locally and neutralized on export", () => {
  const csv = [
    "id,name,type,age,breed,color,state,description",
    'SB-0005,+1+1,Dog,12,Mixed Breed,Brown,Perak,"=CMD(""calc"")"',
    'SB-0006,Minus,Cat,10,Domestic Short Hair,White,Perak,"-1"',
    'SB-0007,AtSum,Cat,11,Domestic Short Hair,White,Perak,"@SUM(A1:A2)"',
    'SB-0008,Tabbed,Cat,12,Domestic Short Hair,White,Perak,"\t="',
  ].join("\n");
  const { rows } = parseShelterCsv(csv);
  assert.equal(rows.length, 4);
  const exported = exportSafeCsv(rows.map(({ id, name, Description }) => ({ id, name, Description })), [
    "id",
    "name",
    "Description",
  ]);
  for (const dangerous of ["=CMD", "+1+1", "-1", "@SUM", "\t="]) {
    assert.ok(!exported.includes(`"${dangerous}"`), `${dangerous} must not be exported as a live formula`);
  }
  assert.ok(exported.includes("'=CMD"), "equals-prefixed commands receive a leading apostrophe");
  assert.ok(exported.includes("'+1+1"));
  assert.ok(exported.includes("'-1"));
  assert.ok(exported.includes("'@SUM"));
});

test("exportSafeCsv neutralizes formula injection and round-trips", () => {
  const csv = exportSafeCsv(
    [
      { id: "SB-1", name: "=cmd|' /C calc'!A0", story: "+SUM(A1:A2)", note: "-2+3", handle: "@evil", tab: "\tx" },
      { id: "SB-2", name: "Normal, quoted", story: 'He said "hi"', note: "plain", handle: "ok", tab: "y" },
    ],
    ["id", "name", "story", "note", "handle", "tab"],
  );
  assert.ok(csv.startsWith("id,name,story,note,handle,tab"));
  assert.ok(csv.includes("'=cmd|' /C calc'!A0"), "= prefix must be neutralized");
  assert.ok(csv.includes("'+SUM(A1:A2)"));
  assert.ok(csv.includes("'-2+3"));
  assert.ok(csv.includes("'@evil"));
  assert.ok(csv.includes("'\tx"));
  assert.ok(csv.includes('"Normal, quoted"'));
  assert.ok(csv.includes('"He said ""hi"""'));
  const parsed = parseShelterCsv(csv);
  assert.equal(parsed.rows.length, 2);
  assert.equal(parsed.rows[0].name, "'=cmd|' /C calc'!A0");
});

test("exportSafeCsv handles empty rows and infers columns", () => {
  assert.equal(exportSafeCsv([], ["a", "b"]), "a,b\r\n");
  const inferred = exportSafeCsv([{ a: 1, b: 2 }], []);
  assert.equal(inferred, "a,b\r\n1,2\r\n");
  assert.equal(exportSafeCsv([{ a: 1 }], ["a", { key: "b", label: "Bee" }]), "a,Bee\r\n1,\r\n");
});

/* -------------------------------------------------------------------------- */
/* reconcileBankStatementCsv                                                  */
/* -------------------------------------------------------------------------- */

const BANK_CSV = [
  "date,reference,amount_rm,description,donor_name,account_no",
  "2025-01-02,SB-0001-SPOT,20.00,Gift from Aisyah, Aisyah binti Ali,1234567890",
  "2025-01-03,SB-0001-SPOT,15.50,Gift from Daniel,Daniel Tan,9876543210",
  "2025-01-04,SB-0002-CARE,RM 30.00,Gift from Mei,Mei Ling,5555555555",
  "2025-01-05,UNRELATED-REF,10.00,Unknown transfer,Someone Else,1111111111",
].join("\n");

test("reconcileBankStatementCsv confirms per-pet totals from SB reference codes", () => {
  const result = reconcileBankStatementCsv(BANK_CSV, [{ id: "SB-0001" }, { id: "SB-0002" }]);
  assert.equal(result.confirmedCount, 3);
  assert.equal(result.confirmedRm, 65.5);
  assert.equal(result.unmatchedCount, 1);
  assert.equal(result.rows.length, 4);
  const pet1 = result.pets.find((entry) => entry.petId === "SB-0001");
  assert.equal(pet1.confirmedCount, 2);
  assert.equal(pet1.confirmedRm, 35.5);
  const pet2 = result.pets.find((entry) => entry.petId === "SB-0002");
  assert.equal(pet2.confirmedRm, 30);
  assert.equal(result.summary.donorPiiIncluded, false);
  assert.equal(result.summary.currency, "MYR");
});

test("reconcileBankStatementCsv never leaks donor names or account numbers", () => {
  const result = reconcileBankStatementCsv(BANK_CSV, [{ id: "SB-0001" }, { id: "SB-0002" }]);
  const serialized = JSON.stringify(result) + JSON.stringify(result.summary);
  for (const secret of ["Aisyah", "Daniel Tan", "Mei Ling", "1234567890", "9876543210", "Someone Else"]) {
    assert.ok(!serialized.includes(secret), `donor PII leaked: ${secret}`);
  }
  for (const row of result.rows) {
    assert.deepEqual(
      Object.keys(row).sort(),
      ["amountRm", "date", "matched", "petId", "reason", "reference", "tag"],
    );
  }
});

test("reconcileBankStatementCsv flags unknown pets and invalid amounts", () => {
  const csv = [
    "date,reference,amount_rm",
    "2025-01-01,SB-0099-SPOT,10.00",
    "2025-01-02,SB-0001-SPOT,not-a-number",
    "2025-01-03,,5.00",
  ].join("\n");
  const result = reconcileBankStatementCsv(csv, [{ id: "SB-0001" }]);
  assert.equal(result.confirmedCount, 0);
  assert.equal(result.confirmedRm, 0);
  assert.equal(result.unmatchedCount, 3);
  assert.equal(result.rows[0].reason, "unknown_pet");
  assert.equal(result.rows[1].reason, "invalid_amount");
  assert.equal(result.rows[2].reason, "missing_reference_code");
});

test("reconcileBankStatementCsv handles flexible headers and empty input", () => {
  const flexible = ["DuitNow Ref,Memo,Amount", "SB-0003-CARE,thank you,12.50"].join("\n");
  const result = reconcileBankStatementCsv(flexible, ["SB-0003"]);
  assert.equal(result.confirmedCount, 1);
  assert.equal(result.confirmedRm, 12.5);
  const empty = reconcileBankStatementCsv("", []);
  assert.equal(empty.confirmedCount, 0);
  assert.equal(empty.rows.length, 0);
  const noColumns = reconcileBankStatementCsv("foo,bar\n1,2\n", []);
  assert.equal(noColumns.rows.length, 0);
  const noKnown = reconcileBankStatementCsv("date,reference,amount_rm\n2025-01-01,SB-0001-X,5.00\n", []);
  assert.equal(noKnown.confirmedCount, 1, "empty known list confirms any valid SB code");
});

test("reconcileBankStatementCsv reads a Maybank-style preamble and separate credit and debit columns", () => {
  const maybank = [
    "\uFEFFAccount Name,,,Persatuan Contoh",
    "Account Number,,,512345678901",
    "Statement Period,,,01 Jan 2026 - 31 Jan 2026",
    "Transaction Date,Transaction Description,Debit (RM),Credit (RM),Balance (RM)",
    '02/01/2026,DUITNOW SB-0001-SPOT AISYAH,,"RM 1,250.50","1,300.50"',
    '03/01/2026,SB-0001-SPOT VET SUPPLIES,45.00,,"1,255.50"',
    '04/01/2026,SB-0002-CARE DONATION,,+RM 25,"1,280.50"',
    '05/01/2026,SB-0001-SPOT REVERSAL,,-10.00,"1,270.50"',
  ].join("\n");
  const result = reconcileBankStatementCsv(maybank, ["SB-0001", "SB-0002"]);
  assert.equal(result.rows.length, 4);
  assert.equal(result.confirmedCount, 2);
  assert.equal(result.confirmedRm, 1275.5);
  assert.equal(result.unmatchedCount, 2);
  assert.equal(result.rows[1].reason, "non_positive_or_debit");
  assert.equal(result.rows[1].amountRm, -45);
  assert.equal(result.rows[3].reason, "non_positive_or_debit");
  const serialized = JSON.stringify(result);
  assert.ok(!serialized.includes("AISYAH"));
  assert.ok(!serialized.includes("512345678901"));
});

test("reconcileBankStatementCsv reads CIMB-style semicolon files with CR and DR suffixes", () => {
  const cimb = [
    "CIMB Clicks;Account Summary",
    "Account No;888800001111",
    "Posting Date;Payment Details;Amount (MYR);Transaction Type",
    "05/01/2026;DUITNOW SB-0003-CARE;50.00 CR;Credit",
    "06/01/2026;SB-0003-CARE;25.00 DR;Debit",
    "07/01/2026;UNRELATED;10.00 CR;Credit",
  ].join("\n");
  const result = reconcileBankStatementCsv(cimb, ["SB-0003"]);
  assert.equal(result.confirmedCount, 1);
  assert.equal(result.confirmedRm, 50);
  assert.equal(result.unmatchedCount, 2);
  assert.equal(result.rows[1].reason, "non_positive_or_debit");
  const serialized = JSON.stringify(result);
  assert.ok(!serialized.includes("888800001111"));
});

test("reconcileBankStatementCsv reads DuitNow-style tab files with Money In and Money Out columns", () => {
  const duitnow = [
    "\uFEFFDuitNow QR Merchant Report",
    "Value Date\tRecipient Reference\tMoney In\tMoney Out",
    "2026-01-08\tSB-0004-SPOT\tMYR 1,250.50\t",
    "2026-01-09\tSB-0004-SPOT\t\t15.00",
  ].join("\n");
  const result = reconcileBankStatementCsv(duitnow, [{ id: "SB-0004" }]);
  assert.equal(result.confirmedCount, 1);
  assert.equal(result.confirmedRm, 1250.5);
  assert.equal(result.unmatchedCount, 1);
  assert.equal(result.rows[1].reason, "non_positive_or_debit");
  assert.equal(result.rows[1].amountRm, -15);
});

test("reconcileBankStatementCsv recognises Malaysian narrative, particulars, remarks and deposit aliases", () => {
  const samples = [
    ["Value Date,Narrative,Deposit,Withdrawal", "2026-01-10,TRANSFER SB-0005-SPOT,RM 30.00,"],
    ["Posting Date,Particulars,Credit Amount,Debit Amount", "2026-01-11,DUITNOW SB-0005-SPOT,40.00,"],
    ["Transaction Date,Remarks,Money In,Money Out", "2026-01-12,SB-0005-SPOT THANK YOU,MYR 20.00,"],
  ];
  for (const lines of samples) {
    const result = reconcileBankStatementCsv(lines.join("\n"), ["SB-0005"]);
    assert.equal(result.confirmedCount, 1, lines[0]);
    assert.equal(result.unmatchedCount, 0, lines[0]);
  }
  assert.equal(reconcileBankStatementCsv(samples[0].join("\n"), ["SB-0005"]).confirmedRm, 30);
  assert.equal(reconcileBankStatementCsv(samples[1].join("\n"), ["SB-0005"]).confirmedRm, 40);
  assert.equal(reconcileBankStatementCsv(samples[2].join("\n"), ["SB-0005"]).confirmedRm, 20);
});

test("reconcileBankStatementCsv rejects plural debit headers, DR markers and generic-amount outflows", () => {
  const plural = [
    "Date,Description,Withdrawals (RM),Deposits (RM),Balance (RM)",
    '02/01/2026,SB-0001-SPOT VET SUPPLIES,45.00,,955.00',
    '03/01/2026,SB-0001-SPOT DONATION,,MYR 50.00,"1,005.00"',
  ].join("\n");
  const pluralResult = reconcileBankStatementCsv(plural, ["SB-0001"]);
  assert.equal(pluralResult.confirmedCount, 1);
  assert.equal(pluralResult.confirmedRm, 50);
  assert.equal(pluralResult.rows[0].reason, "non_positive_or_debit");

  for (const header of [
    "Date,Description,Debits (RM),Credits (RM)",
    "Date,Description,DR Amount,CR Amount",
  ]) {
    const csv = [
      header,
      "2026-01-02,SB-0002-SPOT EXPENSE,25.00,",
      "2026-01-03,SB-0002-SPOT GIFT,,30.00",
    ].join("\n");
    const result = reconcileBankStatementCsv(csv, ["SB-0002"]);
    assert.equal(result.confirmedCount, 1, header);
    assert.equal(result.confirmedRm, 30, header);
    assert.equal(result.rows[0].reason, "non_positive_or_debit", header);
  }

  const genericWithDebit = [
    "Reference,Amount,Debit",
    "SB-0001-SPOT,45,45",
    "SB-0001-SPOT,50,",
  ].join("\n");
  const genericResult = reconcileBankStatementCsv(genericWithDebit, ["SB-0001"]);
  assert.equal(genericResult.confirmedCount, 1);
  assert.equal(genericResult.confirmedRm, 50);
  assert.equal(genericResult.rows[0].reason, "non_positive_or_debit");
});

test("reconcileBankStatementCsv understands direction indicator variants and tokenised debit types", () => {
  const indicator = [
    "Date,Reference,Amount,CR/DR Indicator",
    "2026-01-01,SB-0001-SPOT,25.00,DR",
    "2026-01-02,SB-0001-SPOT,25.00,CR",
  ].join("\n");
  const indicatorResult = reconcileBankStatementCsv(indicator, ["SB-0001"]);
  assert.equal(indicatorResult.confirmedCount, 1);
  assert.equal(indicatorResult.rows[0].reason, "non_positive_or_debit");

  const multiDirection = [
    "Transaction Date,Transaction Type,Reference,Amount,DR/CR",
    "2026-01-01,DuitNow Transfer,SB-0001-SPOT,45.00,DR",
    "2026-01-02,Debit Transfer,SB-0001-SPOT,45.00,CR",
    "2026-01-03,DuitNow Transfer,SB-0001-SPOT,45.00,CR",
  ].join("\n");
  const result = reconcileBankStatementCsv(multiDirection, ["SB-0001"]);
  assert.equal(result.confirmedCount, 1);
  assert.equal(result.confirmedRm, 45);
  assert.deepEqual(result.rows.map((row) => row.reason), ["non_positive_or_debit", "non_positive_or_debit", null]);
});

test("reconcileBankStatementCsv rejects malformed thousands and ignores references in donor-name columns", () => {
  const malformed = reconcileBankStatementCsv(
    ["Reference,Amount", "SB-0001-SPOT,\"1,2,3\"", "SB-0001-SPOT,25"].join("\n"),
    ["SB-0001"],
  );
  assert.equal(malformed.confirmedCount, 1);
  assert.equal(malformed.confirmedRm, 25);
  assert.equal(malformed.rows[0].reason, "invalid_amount");

  const donorColumn = reconcileBankStatementCsv(
    ["Reference,Amount,Donor Name", ",25,SB-0001-SPOT"].join("\n"),
    ["SB-0001"],
  );
  assert.equal(donorColumn.confirmedCount, 0);
  assert.equal(donorColumn.rows[0].reason, "missing_reference_code");
  assert.ok(!JSON.stringify(donorColumn).includes("Donor Name"));

  const ambiguous = reconcileBankStatementCsv(
    [
      "Date,Description,Debit (RM),Credit (RM)",
      "2026-01-02,SB-0001-SPOT BOTH SIDES,0.01,RM 1,250.50",
    ].join("\n"),
    ["SB-0001"],
  );
  assert.equal(ambiguous.confirmedCount, 0);
  assert.equal(ambiguous.rows[0].reason, "non_positive_or_debit");
});

test("reconcileBankStatementCsv classifies malformed, negative and debit rows without counting them", () => {
  const csv = [
    "Transaction Date,Reference,Amount,Direction",
    "2026-01-01,SB-0001-SPOT,not-a-number,CR",
    "2026-01-02,SB-0001-SPOT,-5.00,CR",
    "2026-01-03,SB-0001-SPOT,5.00,DR",
    "2026-01-04,SB-0001-SPOT,0.00,CR",
    "2026-01-05,SB-0001-SPOT,5.00,CR",
  ].join("\n");
  const result = reconcileBankStatementCsv(csv, ["SB-0001"]);
  assert.equal(result.confirmedCount, 1);
  assert.equal(result.confirmedRm, 5);
  assert.deepEqual(
    result.rows.map((row) => row.reason),
    ["invalid_amount", "non_positive_or_debit", "non_positive_or_debit", "non_positive_or_debit", null],
  );
});

/* -------------------------------------------------------------------------- */
/* encodeCardHash / decodeCardHash                                            */
/* -------------------------------------------------------------------------- */

test("encodeCardHash round-trips safe display fields", () => {
  const card = {
    name: "Biscuit",
    species: "Dog",
    breed: "Mixed Breed",
    ageMonths: 36,
    state: "Perak",
    story: "Calm older gentleman",
    careGoalRm: 45,
    carePurpose: "monthly heart check-up",
    refCode: "SB-0001-SPOT",
    wait100d: 0.62,
  };
  const hash = encodeCardHash(card);
  assert.match(hash, /^[A-Za-z0-9_-]+$/, "must be URL-safe base64");
  const decoded = decodeCardHash(`#card=${hash}`);
  assert.deepEqual(decoded, card);
});

test("decodeCardHash strips untrusted payment URLs and bank destinations", () => {
  const evil = {
    name: "Biscuit",
    careGoalRm: 45,
    paymentUrl: "https://evil.example/pay",
    donateUrl: "javascript:alert(1)",
    qrUrl: "data:text/html,<script>1</script>",
    iban: "MY00EVIL0000000000",
    story: "Call https://evil.example/now",
    carePurpose: "http://phish.example/donate",
  };
  const hash = encodeCardHash(evil);
  const decoded = decodeCardHash(`card=${hash}`);
  assert.equal(decoded.name, "Biscuit");
  assert.equal(decoded.careGoalRm, 45);
  for (const forbidden of ["paymentUrl", "donateUrl", "qrUrl", "iban", "accountNumber", "bankAccount"]) {
    assert.ok(!(forbidden in decoded), `${forbidden} must be stripped`);
  }
  assert.ok(!("story" in decoded), "http(s) field value must be rejected");
  assert.ok(!("carePurpose" in decoded), "javascript/http value must be rejected");
  assert.ok(!/https?:\/\//.test(JSON.stringify(decoded)));
});

test("decodeCardHash rejects malformed and non-object payloads", () => {
  assert.equal(decodeCardHash(""), null);
  assert.equal(decodeCardHash(null), null);
  assert.equal(decodeCardHash("#card="), null);
  assert.equal(decodeCardHash("#card=not-valid-base64!!!"), null);
  const arrayPayload = Buffer.from("[1,2,3]", "utf8").toString("base64url");
  assert.equal(decodeCardHash(`#card=${arrayPayload}`), null);
  const stringPayload = Buffer.from('"hello"', "utf8").toString("base64url");
  assert.equal(decodeCardHash(`#card=${stringPayload}`), null);
  const nullPayload = Buffer.from("null", "utf8").toString("base64url");
  assert.equal(decodeCardHash(`#card=${nullPayload}`), null);
});

/* -------------------------------------------------------------------------- */
/* buildMonthlyReminderIcs                                                    */
/* -------------------------------------------------------------------------- */

test("buildMonthlyReminderIcs emits RFC-5545 structure with monthly recurrence", () => {
  const ics = buildMonthlyReminderIcs(
    { id: "SB-0001", name: "Biscuit", careGoalRm: 45, carePurpose: "monthly heart check-up" },
    "Willow Lane Kennel (fictional)",
    "https://example.org/campaign/SB-0001",
  );
  assert.ok(ics.startsWith("BEGIN:VCALENDAR\r\n"));
  assert.ok(ics.includes("VERSION:2.0"));
  assert.ok(ics.includes("PRODID:"));
  assert.ok(ics.includes("BEGIN:VEVENT"));
  assert.ok(ics.includes("END:VEVENT"));
  assert.ok(ics.includes("END:VCALENDAR"));
  assert.ok(ics.includes("RRULE:FREQ=MONTHLY;COUNT=6"));
  assert.match(ics, /UID:SB-0001-monthly-reminder@shelterboost\.local/);
  assert.match(ics, /DTSTAMP:\d{8}T\d{6}Z/);
  assert.match(ics, /DTSTART:\d{8}T090000Z/);
  assert.ok(ics.includes("SUMMARY:Check in on Biscuit at Willow Lane Kennel (fictional)"));
  assert.ok(ics.includes("45"));
  assert.ok(ics.endsWith("\r\n"));
  for (const line of ics.split("\r\n")) {
    assert.ok(Buffer.byteLength(line, "utf8") <= 76, `line exceeds 75 octets: ${line}`);
  }
});

test("buildMonthlyReminderIcs escapes special characters and works without optional args", () => {
  const ics = buildMonthlyReminderIcs({ id: "SB-0002", name: "Mochi; the, cat" });
  assert.ok(!ics.includes("Mochi; the, cat"), "raw delimiter characters must be escaped");
  assert.ok(ics.includes("Mochi\\; the\\, cat"));
  assert.ok(!ics.includes("URL:"));
  assert.ok(ics.includes("RRULE:FREQ=MONTHLY;COUNT=6"));
  const bare = buildMonthlyReminderIcs({});
  assert.ok(bare.includes("UID:pet-monthly-reminder@shelterboost.local"));
  assert.ok(bare.includes("Check in on this pet"));
});

/* -------------------------------------------------------------------------- */
/* evaluateCoverCandidates                                                    */
/* -------------------------------------------------------------------------- */

test("evaluateCoverCandidates picks a clear winner above the 1.5-pt threshold", () => {
  const result = evaluateCoverCandidates([62.4, 71.8, 68.0]);
  assert.equal(result.winnerIndex, 1);
  assert.equal(result.tooCloseToCall, false);
  assert.equal(result.gap, 3.8);
  assert.match(result.summary, /clear cover pick/);
});

test("evaluateCoverCandidates declares Too close to call below 1.5 pts", () => {
  const close = evaluateCoverCandidates([70.0, 69.1, 40.0]);
  assert.equal(close.winnerIndex, 0);
  assert.equal(close.tooCloseToCall, true);
  assert.ok(close.gap < 1.5);
  assert.match(close.summary, /Too close to call/);

  const boundary = evaluateCoverCandidates([70.0, 68.5]);
  assert.equal(boundary.gap, 1.5);
  assert.equal(boundary.tooCloseToCall, false, "exact threshold is not too close");

  const custom = evaluateCoverCandidates([70.0, 68.0], 2.5);
  assert.equal(custom.tooCloseToCall, true, "caller can widen the noise floor");
});

test("evaluateCoverCandidates handles objects, single candidate, and bad input", () => {
  const objects = evaluateCoverCandidates([
    { pawpularity: 55, label: "Dim intake" },
    { score: 66.5, label: "Window light" },
  ]);
  assert.equal(objects.winnerIndex, 1);
  assert.equal(objects.tooCloseToCall, false);
  assert.match(objects.summary, /Window light/);
  const single = evaluateCoverCandidates([48]);
  assert.equal(single.winnerIndex, 0);
  assert.equal(single.tooCloseToCall, false);
  const empty = evaluateCoverCandidates([]);
  assert.equal(empty.winnerIndex, -1);
  assert.throws(() => evaluateCoverCandidates("nope"), TypeError);
});

/* -------------------------------------------------------------------------- */
/* computeBudgetEconomics                                                     */
/* -------------------------------------------------------------------------- */

test("computeBudgetEconomics reports the honest zero-donation downside", () => {
  const econ = computeBudgetEconomics({
    activeUsers: 1000,
    handoffRate: 0.1,
    completionRate: 0,
    avgGiftRm: 20,
    processingFeePct: 2.5,
    staffMinutesPerWeek: 30,
    hourlyRateRm: 22,
    modelTransferMb: 9.292303,
    cachedReturnShare: 0.6,
  });
  assert.equal(econ.revenue.grossGiftRm, 0);
  assert.equal(econ.revenue.processingFeeRm, 0);
  assert.equal(econ.zeroDonation.grossGiftRm, 0);
  assert.equal(econ.zeroDonation.processingFeeRm, 0);
  assert.ok(econ.zeroDonation.netShelterProceedsRm <= 0);
  assert.equal(econ.zeroDonation.netShelterProceedsRm, -econ.costs.staffLaborRm);
  assert.match(econ.zeroDonation.note, /zero gifts/i);
});

test("computeBudgetEconomics computes fees, labor, hosting caps, and hosted-API savings", () => {
  const econ = computeBudgetEconomics({
    activeUsers: 1000,
    handoffRate: 0.08,
    completionRate: 0.25,
    avgGiftRm: 20,
    processingFeePct: 2.5,
    staffMinutesPerWeek: 30,
    hourlyRateRm: 22,
    modelTransferMb: 9.292303,
    cachedReturnShare: 0.6,
  });
  assert.equal(econ.funnel.handoffs, 80);
  assert.equal(econ.funnel.completedGifts, 20);
  assert.equal(econ.revenue.grossGiftRm, 400);
  assert.equal(econ.revenue.processingFeeRm, 10);
  assert.equal(econ.revenue.netAfterFeesRm, 390);
  assert.equal(econ.costs.staffMinutesMonthly, 130);
  assert.ok(Math.abs(econ.costs.staffLaborRm - 47.67) < 0.01);
  assert.ok(Math.abs(econ.netShelterProceedsRm - 342.33) < 0.01);
  assert.equal(econ.hosting.monthlyHostingUsd, 0);
  assert.equal(econ.hosting.githubPagesGbPerMonth, 100);
  assert.equal(econ.hosting.cloudflarePagesUnlimited, true);
  assert.ok(econ.hosting.withinGitHubPagesAllowance);
  assert.ok(econ.hosting.transferGbPerMonth < 100);
  assert.equal(econ.hostedApiComparison.localMonthlyUsd, 0);
  assert.equal(econ.hostedApiComparison.selfHostedMonthlyUsd, 0);
  assert.ok(econ.hostedApiComparison.hostedApiMonthlyUsd > 0);
  assert.equal(econ.hostedApiComparison.savingsUsd, econ.hostedApiComparison.hostedApiMonthlyUsd);
});

test("origin budget counts the shell once and only downloads ONNX for uncached Studio visits", () => {
  const { total_onnx_bytes } = JSON.parse(readText("models/shelterboost_meta.json")).onnx_manifest;
  const options = {
    activeUsers: 1000, cachedReturnShare: 0.6, studioShare: 0.25,
    coreTransferMb: 0.5, modelTransferMb: total_onnx_bytes / 1e6,
  };
  const transfer = (changes) => computeBudgetEconomics({ ...options, ...changes }).hosting.transferGbPerMonth;
  assert.equal(transfer(), Number(((400 * 500000 + 100 * total_onnx_bytes) / 1e9).toFixed(4)));
  assert.equal(transfer({ studioShare: 0 }), 0.2);
  assert.equal(transfer({ cachedReturnShare: 1 }), 0);
  assert.equal(transfer({ cachedReturnShare: 0, studioShare: 1 }),
    Number((0.5 + total_onnx_bytes / 1e6).toFixed(4)));
});

test("computeBudgetEconomics scales transfer caps and clamps nonsense inputs", () => {
  const huge = computeBudgetEconomics({
    activeUsers: 50_000,
    cachedReturnShare: 0,
    modelTransferMb: 9.292303,
  });
  assert.ok(huge.hosting.transferGbPerMonth > 100, "large uncached traffic exceeds the 100 GB GitHub Pages cap");
  assert.equal(huge.hosting.withinGitHubPagesAllowance, false);
  const clamped = computeBudgetEconomics({
    activeUsers: -5,
    handoffRate: 5,
    completionRate: -1,
    avgGiftRm: -10,
    processingFeePct: -1,
    staffMinutesPerWeek: -20,
    hourlyRateRm: -3,
    cachedReturnShare: 3,
  });
  assert.equal(clamped.inputs.activeUsers, 0);
  assert.equal(clamped.inputs.handoffRate, 1);
  assert.equal(clamped.inputs.completionRate, 0);
  assert.equal(clamped.inputs.avgGiftRm, 0);
  assert.equal(clamped.inputs.cachedReturnShare, 1);
  assert.equal(clamped.revenue.grossGiftRm, 0);
  assert.equal(clamped.netShelterProceedsRm, 0);
  const defaults = computeBudgetEconomics();
  assert.ok(defaults.funnel.activeUsers > 0);
});

/* -------------------------------------------------------------------------- */
/* v2 shell assets (service worker, keepsake canvas, health endpoint)         */
/* -------------------------------------------------------------------------- */

test("keepsake-canvas.js exports the three Section B renderers with no unsafe sinks", () => {
  const source = readText("js/keepsake-canvas.js");
  assert.match(source, /export function renderKeepsakeCard\(/);
  assert.match(source, /export function renderShelterSponsorCard\(/);
  assert.match(source, /export function applyConservativeAutoEnhance\(/);
  assert.match(source, /1080/);
  assert.match(source, /1350/);
  assert.match(source, /1\.25/);
  assert.match(source, /Demo campaign/);
  assert.doesNotMatch(source, /innerHTML|outerHTML|document\.write|eval\(/);
  assert.ok(!new RegExp("petfinder" + "\\.my", "i").test(source));
});

test("web/sw.js is a same-origin cache-first offline service worker", () => {
  const source = readText("sw.js");
  assert.match(source, /addEventListener\("install"/);
  assert.match(source, /addEventListener\("activate"/);
  assert.match(source, /addEventListener\("fetch"/);
  assert.match(source, /caches\.open\(CACHE_NAME\)/);
  const shell = source.match(/const SHELL_ASSETS = \[([\s\S]*?)\];/)[1];
  assert.match(shell, /"\.\/"/);
  assert.match(shell, /shelterboost_adoption_int8\.onnx/, "the 6.7 KB tabular model is small enough for the offline shell");
  assert.doesNotMatch(shell, /shelterboost_pawpularity_int8\.onnx/, "the 9.3 MB vision model stays cache-on-demand");
  assert.match(shell, /assets\/demo\/SB-0012\.webp/, "demo portraits are available offline after first load");
  assert.doesNotMatch(shell, /assets\/demo\/sample_dim_intake\.webp/, "optional sample photos stay cache-on-demand");
  assert.match(shell, /assets\/references\/SB-0001\.svg/);
  assert.match(shell, /assets\/og-cover\.svg/);
  assert.match(shell, /assets\/ATTRIBUTION\.md/);
  assert.match(shell, /\.\/js\/app\.js\?v=5/);
  assert.match(readText("index.html"), /js\/app\.js\?v=5/);
  assert.doesNotMatch(readText("index.html"), /<script[^>]*src="[^"]*onnxruntime-web/);
  assert.match(source, /event\.waitUntil\(/, "runtime cache writes must outlive the fetch handler");
  assert.match(source, /cacheWrite = cacheResponse\(request, response\);\s*return response;/, "clone the response in the single network pipeline before returning it");
  assert.match(source, /key\.startsWith\(CACHE_PREFIX\)/, "leave other GitHub Pages caches alone");
  assert.match(source, /url\.origin === self\.location\.origin/);
  assert.match(source, /onnxruntime-web@1\.20\.1\/dist\//, "the exact pinned ONNX runtime CDN is cache-on-demand for offline Studio reuse");
  assert.match(source, /!sameOriginInScope && !onnxRuntimeCdn/, "other cross-origin requests must bypass the cache");
  assert.doesNotMatch(source, /innerHTML|eval\(/);
  assert.ok(!new RegExp("petfinder" + "\\.my", "i").test(source));
});

test("the offline first-load shell remains inside the compressed transfer budget", () => {
  const source = readText("sw.js");
  const shellSource = source.match(/const SHELL_ASSETS = \[([\s\S]*?)\];/)[1];
  const assets = [...shellSource.matchAll(/"([^"]+)"/g)].map((match) => {
    const clean = match[1].replace(/^\.\//, "").split(/[?#]/, 1)[0];
    return clean === "" ? "index.html" : clean;
  });
  assert.ok(assets.length >= 30);
  let compressedBytes = 0;
  for (const asset of assets) {
    const file = path.join(WEB, asset);
    assert.ok(existsSync(file), `missing service-worker shell asset: ${asset}`);
    compressedBytes += gzipSync(readFileSync(file)).length;
  }
  assert.ok(compressedBytes < 500_000, `compressed shell is ${compressedBytes} bytes, above the 500 KB supporter budget`);
  assert.ok(compressedBytes < 672_000, `compressed shell is ${compressedBytes} bytes, above the hard 672 KB cap`);
});

test("every same-origin asset linked by index.html exists in web/", () => {
  const html = readText("index.html");
  const refs = [...html.matchAll(/(?:src|href)="([^"]+)"/g)]
    .map((match) => match[1])
    .filter((ref) => !/^(?:https?:|mailto:|#|data:)/.test(ref));
  assert.ok(refs.length >= 4);
  for (const ref of refs) {
    const clean = ref.split(/[?#]/, 1)[0];
    assert.ok(existsSync(path.join(WEB, clean)), `missing same-origin asset: ${ref}`);
  }
});

test("web/api/health is a plain static JSON health endpoint", () => {
  const raw = readText("api/health/index.html").trim();
  const parsed = JSON.parse(raw);
  assert.deepEqual(parsed, { status: "ok", service: "shelterboost-zero-cost" });
});

test("web ships zero .png/.jpg/.csv assets and zero stub markers", () => {
  const walk = (dir) => {
    const entries = [];
    for (const entry of readdirSync(dir, { withFileTypes: true })) {
      const full = path.join(dir, entry.name);
      if (entry.isDirectory()) {
        if (entry.name === "__pycache__") {
          continue;
        }
        entries.push(...walk(full));
      } else {
        entries.push(full);
      }
    }
    return entries;
  };
  const files = walk(WEB);
  for (const file of files) {
    assert.ok(!/\.(png|jpe?g|csv|zip)$/i.test(file), `forbidden binary/data asset in web/: ${file}`);
  }
  for (const file of files.filter((name) => /\.(js|html|css|json)$/i.test(name))) {
    const text = readFileSync(file, "utf8");
    for (const marker of ["TO" + "DO", "FIX" + "ME", "X" + "XX", "NotImplemented" + "Error", "PLACE" + "HOLDER"]) {
      assert.ok(!text.includes(marker), `${file} contains an unfinished-work marker`);
    }
    assert.doesNotMatch(text, /(KGAT_[A-Za-z0-9]{10,}|AIza[0-9A-Za-z_-]{20,}|sk-[A-Za-z0-9]{20,}|ghp_[A-Za-z0-9]{20,})/);
  }
});

test("bank reconciler excludes withdrawals and only confirms positive credits", () => {
  const csv = [
    "Transaction Date,Debit (RM),Credit (RM),Reference",
    "2026-01-01,25,,SB-0001-SPOT",
    "2026-01-02,,10,SB-0001-SPOT",
    "2026-01-03,,0,SB-0001-SPOT",
    "2026-01-04,,-8,SB-0001-SPOT",
    "2026-01-05,,10,SB-9999-SPOT",
  ].join("\n");
  const result = reconcileBankStatementCsv(csv, ["SB-0001"]);
  assert.equal(result.confirmedRm, 10);
  assert.equal(result.confirmedCount, 1);
  assert.equal(result.unmatchedCount, 4);
  assert.equal(reconcileBankStatementCsv("Reference,Debit Amount\nSB-0001-SPOT,40").confirmedCount, 0);
  const signed = "Reference,Amount,Type\nSB-0001-SPOT,25,DR\nSB-0001-SPOT,5,CR";
  assert.equal(reconcileBankStatementCsv(signed).confirmedRm, 5);
});

test("Web Share sends a PNG File and the same caption to the device", async () => {
  const blob = new Blob(["pixels"], { type: "image/png" });
  let payload;
  const status = await shareOrSaveKeepsake(blob, "For Bella", {
    navigator: { canShare: () => true, share: async (data) => { payload = data; } },
    download: assert.fail,
    copy: assert.fail,
  });
  assert.equal(status, "shared");
  assert.equal(payload.files.length, 1);
  assert.ok(payload.files[0] instanceof File);
  assert.equal(payload.files[0].type, "image/png");
  assert.equal(payload.files[0].name, "shelterboost-keepsake.png");
  assert.equal(await payload.files[0].text(), "pixels");
  assert.equal(payload.text, "For Bella");
});

test("cancelling the share sheet does not download or overwrite the clipboard", async () => {
  const status = await shareOrSaveKeepsake(new Blob(["pixels"]), "For Bella", {
    navigator: {
      canShare: () => true,
      share: async () => { throw new DOMException("Cancelled", "AbortError"); },
    },
    download: assert.fail,
    copy: assert.fail,
  });
  assert.equal(status, "cancelled");
});

test("absent or rejected Web Share downloads once and copies the WhatsApp / Instagram caption", async () => {
  const blob = new Blob(["pixels"], { type: "image/png" });
  for (const navigator of [
    {},
    { canShare: () => false, share: assert.fail },
    { canShare: () => { throw new TypeError(); }, share: assert.fail },
    { canShare: () => true, share: async () => { throw new DOMException("Denied", "NotAllowedError"); } },
  ]) {
    const calls = [];
    const result = await shareOrSaveKeepsake(blob, "For Bella", {
      navigator,
      download: (name, data) => calls.push([name, data]),
      copy: async (text) => calls.push(text),
    });
    assert.equal(result, "downloaded");
    assert.deepEqual(calls, [["shelterboost-keepsake.png", blob], "For Bella"]);
  }
});

test("the two shipped graphs match the selected student, report and decimal size budget", () => {
  const meta = JSON.parse(readText("models/shelterboost_meta.json"));
  const report = JSON.parse(readText("../artifacts/deployed_stack_report.json"));
  const { selected, candidates } = report.selection;
  const winner = candidates[selected];
  assert.equal(selected, "convnext_pico");
  assert.equal(selected, report.candidate);
  assert.equal(winner.eligible, true);
  assert.equal(Object.keys(winner.gates).length, 7);
  assert.ok(Object.values(winner.gates).every(Boolean));
  assert.deepEqual(meta.onnx_manifest, report.onnx_manifest);
  const { adoption_int8, vision_int8, total_onnx_bytes } = meta.onnx_manifest;
  for (const entry of [adoption_int8, vision_int8]) {
    const bytes = readFileSync(path.join(WEB, "models", entry.file));
    assert.equal(bytes.length, entry.bytes);
    assert.equal(createHash("sha256").update(bytes).digest("hex"), entry.sha256);
  }
  assert.equal(vision_int8.sha256, winner.sha256);
  assert.equal(vision_int8.bytes, meta.pawpularity_student.file_size_bytes);
  assert.equal(adoption_int8.bytes + vision_int8.bytes, total_onnx_bytes);
  assert.equal(total_onnx_bytes, winner.bytes);
  assert.ok(total_onnx_bytes < 12_000_000);
  assert.equal(computeBudgetEconomics().inputs.modelTransferMb, total_onnx_bytes / 1e6);
});

test("both fusion defaults reproduce the report with and without a photo", () => {
  const report = JSON.parse(readText("../artifacts/deployed_stack_report.json"));
  const meta = JSON.parse(readText("models/shelterboost_meta.json"));
  assert.deepEqual(meta.calibrated_fusion, report.calibrated_fusion_params);
  assert.deepEqual(meta.benchmark_ladder, report.benchmark_ladder);
  assert.deepEqual(meta.subgroup_error_analysis, report.subgroup_error_analysis_deployed_fusion);
  assert.deepEqual(meta.real_photo_dose_response, report.photo_dose_response);
  assert.deepEqual(meta.leakage_proof, report.leakage_proof);
  for (const key of ["rescuer_overlap", "adopt_phash_leak", "paw_phash_leak", "cross_dataset_phash_leak"]) {
    assert.equal(meta.leakage_proof[key], 0);
  }
  for (const p of [0.08, 0.32, 0.58]) {
    for (const risk of [null, 0.19, 0.48, 0.81]) {
      const args = [p, p + 0.2, risk, risk !== null];
      assert.deepEqual(fuseCalibratedRisks(...args), fuseCalibratedRisks(...args, report.calibrated_fusion_params));
    }
  }
});

test("the donor previews and both photo experiments belong to the active vision graph", () => {
  const meta = JSON.parse(readText("models/shelterboost_meta.json"));
  const report = JSON.parse(readText("../artifacts/deployed_stack_report.json"));
  const demo = JSON.parse(readText("data/demo_listings.json"));
  const hash = meta.onnx_manifest.vision_int8.sha256;
  assert.equal(demo.vision_sha256, hash);
  assert.equal(meta.pawpularity_student.sha256, hash);
  assert.equal(report.photo_dose_response.onnx_sha256, hash);
  assert.equal(report.synthetic_demo_dose_response.onnx_sha256, hash);
  assert.equal(report.photo_dose_response.n_photos, 200);
  assert.equal(report.synthetic_demo_dose_response.n_photos, 14);
  assert.deepEqual(meta.demo_listings, report.demo_listings);
  for (const listing of demo.listings) {
    assert.deepEqual(listing.precomputedVision, meta.demo_listings[listing.id]);
  }
});
