/**
 * ShelterBoost Zero-Cost — Node test suite for the pure ES module core.
 *
 * Run with: node --test tests/core.test.mjs
 */

import assert from "node:assert/strict";
import { existsSync, readdirSync, readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import path from "node:path";
import test from "node:test";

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
  assert.match(source, /Offline Fallback/);
  assert.match(source, /WASM ONNX/);
  assert.match(source, /js_fallback/);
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

test("the composition heuristic label names the Jan 10 vision gate", () => {
  assert.equal(COMPOSITION_HEURISTIC_LABEL, "Composition Heuristic (Vision ONNX gated for Jan 10 sprint)");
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
