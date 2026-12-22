# SPEC_FREEZE — ShelterBoost Zero-Cost (`petfinder-ai-fur-good-50k`)

## Objective
Build the clean, MIT-licensed, zero-leakage Hour-0 foundation for **ShelterBoost Zero-Cost** targeting **Kaggle PetFinder.my - AI Fur Good** (`$50,000` cash: Main #1 `$20K` + Budget Deployment `$5K` stackable).
- Hard bans: NO scraping live `petfinder.my`, NO API keys anywhere in repo/writeup/web, NO physical merch/logistics, NO Kaggle 3.52 GB dataset downloads onto `upcloud` (datasets live strictly on `antigravity:/home/dell/work/competitions-2027/petfinder-ai-fur-good/data/`).

## Deliverables (in `/home/dell/work/petfinder-ai-fur-good/`)

### 1. `src/shelterboost_pipeline.py` — Zero-Leakage Dual-Task ML & `int8` ONNX Distillation
Must support both `--self-test` (synthetic deterministic schema matching Kaggle Adoption Prediction + Pawpularity CSVs) and `--data-dir <path>` (real Kaggle CSVs + optional images directory, plus `--pawpularity-dir <path>`).

Required technical invariants:
1. **RescuerID + Cross-Fold `pHash` Group Isolation:**
   - Compute 64-bit DCT perceptual hash (`imagehash.phash` or pure numpy 8x8 DCT fallback when an image file is readable, or precomputed hash column if present).
   - Build union-find connected components uniting pets sharing the same `RescuerID` OR near-duplicate photo `pHash` with `Hamming distance <= 8` (use efficient bucketing or pairwise check when `N_images <= 20k`).
   - Primary split: `StratifiedGroupKFold(n_splits=5)` grouped by the combined cluster ID (`RescuerID + pHash cluster`).
   - Assert **zero `RescuerID` overlap AND zero `pHash` (`Hamming <= 8`) cluster overlap** across every train/val fold (`group_leak_folds == 0`, `phash_leak_folds == 0`).
2. **In-Fold Text Leakage Scrubber (`TextLeakScrubber`):**
   - Blocklist regex (case-insensitive word boundaries): `\b(adopted|reserved|home found|rehomed|urgent|fostered out|already found|found a home|got a home|no longer available)\b`. Strip matched tokens from descriptions before featurization and count flagged rows.
   - Automated n-gram correlation filter fit **STRICTLY inside each training fold**: `TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=3000)` on scrubbed training text -> compute Pearson correlation against `AdoptionSpeed` -> drop every n-gram with `|corr| > 0.15` before fitting downstream `TruncatedSVD` / text features on that fold.
   - Record all dropped n-grams and flagged blocklist row counts in `metrics["text_leak_report"]`.
3. **Two Honest Feature Sets Reported Side-by-Side:**
   - `intake_only`: strictly rescue-intake attributes (`Type`, `Age`, `Breed1`, `Breed2`, `Gender`, `Color1`, `Color2`, `Color3`, `MaturitySize`, `FurLength`, `Vaccinated`, `Dewormed`, `Sterilized`, `Health`, `State`) + derived intake interactions (`age_log`, `is_mixed_breed`, `medical_score`, `is_baby`) + scrubbed description stats (`desc_len_clean`, `desc_word_count`, `has_desc`, `desc_leak_flagged`) + in-fold scrubbed TF-IDF SVD (4 dims) + photo composition summary (`photo_brightness`, `photo_contrast`, `photo_sharpness`, `photo_entropy`, `photo_center_ratio`, `photo_aspect_ratio`, all `0.0` defaults if no photo). Zero post-outcome leakage (`Quantity`, `Fee`, `VideoAmt`, `PhotoAmt` EXCLUDED from `intake_only`!).
   - `full_offline`: `intake_only` + historical benchmark columns (`Quantity`, `Fee`, `VideoAmt`, `PhotoAmt`).
4. **Multi-Family Adoption Ensemble + Exact Metric Optimization:**
   - Diverse families on identical `StratifiedGroupKFold` indices:
     - `LightGBM` (`LGBMRegressor` + 5-class `LGBMClassifier`)
     - `XGBoost` (`XGBRegressor` + 5-class `XGBClassifier`)
     - `CatBoost` (`CatBoostRegressor`, silent, fast CPU settings; gracefully falls back to `HistGradientBoostingRegressor` only if runtime error occurs)
     - `Ridge` (`StandardScaler` + `Ridge` inside pipeline)
   - Expected ordinal value from 5-class probabilities: `E[y] = sum(k * p_k for k in 0..4)` blended with continuous regression predictions.
   - **Out-of-fold QWK Threshold Optimization (NO in-sample threshold overfit!):**
     - Implement multi-start `Nelder-Mead` and `Powell` optimization of 4 sorted cutpoints `(t0 < t1 < t2 < t3)` maximizing `cohen_kappa_score(..., weights="quadratic")`.
     - Evaluate **strict nested OOF QWK** (fit thresholds on the 4 training folds, apply to the held-out 5th fold) AND report raw rounded/argmax QWK, full-OOF optimized QWK, and nested-OOF QWK, plus `P(wait > 30d)` (`AdoptionSpeed == 4`) ROC-AUC, PR-AUC (average precision), and Brier score (with Platt scaling / sigmoid calibration check).
   - Also implement **Pawpularity `[1, 100]` pipeline** (`run_pawpularity_cv`): accepts Pawpularity `train.csv` (12 binary composition flags + optional image composition descriptors) or deterministic synthetic Pawpularity dataframe in `--self-test`; runs 5-fold CV (`Ridge` + `LGBMRegressor` + `HistGradientBoostingRegressor`), clips all predictions strictly to `[1.0, 100.0]`, and reports CV RMSE + MAE + Spearman rank correlation.
5. **Distilled Client-Side Student (`int8` ONNX, `<15 MB`):**
   - Train a compact multi-head distilled student (`MLPRegressor` via `sklearn.neural_network` inside `Pipeline(StandardScaler, MLPRegressor)`) matching the teacher ensemble on the **strict `intake_only` feature vector** (including the 6 browser-computable image composition features):
     - Head A (`adoption_student`): predicts expected ordinal adoption speed (0–4) + calibrated risk score mapping to `P(wait > 30d)`.
     - Head B (`pawpularity_student`): predicts `[1, 100]` photo attention score from composition flags + 6 image composition descriptors.
   - Also save a small pure-JS logistic/ridge calibration metadata block inside `models/shelterboost_meta.json` (feature order, medians, scaler stats, thresholds, leak blocklist, top dropped n-grams, counterfactual composition tips, CV metrics, cost model).
   - Export both students via `skl2onnx.convert_sklearn(..., target_opset=17)` -> quantize dynamically via `onnxruntime.quantization.quantize_dynamic(..., weight_type=QuantType.QInt8)` into:
     - `models/shelterboost_adoption_int8.onnx`
     - `models/shelterboost_pawpularity_int8.onnx`
   - Verification invariants:
     - Both `.onnx` files exist, pass `onnx.checker.check_model`, combined size `< 15 MB` (target `< 1 MB`).
     - Parity check against fp32 ONNX: `max_abs_diff < 0.05` (or Spearman rank correlation `>= 0.99`).
     - Save `artifacts/baseline_metrics.json`, `artifacts/oof_intake.npy`, `artifacts/oof_full.npy`, `artifacts/oof_y.npy`.
     - Zero hardcoded API keys, zero `requests`/`urllib` calls to `petfinder.my`.

### 2. `web/` — ShelterBoost Zero-Cost Static App (`onnxruntime-web`, `$0.00` GPU server inference)
Pure static HTML5 + modern CSS + ES module JavaScript (zero build step required, works directly on GitHub Pages / Cloudflare Pages / `python3 -m http.server`):
- `web/index.html` — accessible semantic HTML (skip link, landmark regions, `<main>`, accessible `role="tablist"`/`aria-controls` tabs with keyboard ArrowLeft/Right/Home/End support, `responsive-table` with `@container` queries and sticky headers + `tabindex="0" role="region"`, accessible `aria-live="polite"` result announcements, proper `<label>`/`aria-describedby` form validation, zero inline event handlers, zero API keys).
- `web/styles.css` — clean, high-contrast, mobile-responsive modern ShelterBoost design (warm editorial shelter palette, clear visual hierarchy, dark/light safe contrast `>=4.5:1`, `@container` query responsive table, reduced-motion respect).
- `web/js/shelterboost-core.js` — pure ES module testable in Node.js (`node --test`):
  - `scrubDescription(text, blocklist)` — mirrors Python leak scrubber for fresh unseen user inputs.
  - `computeDctPhash(gray64x64)` + `hammingDistanceHex(h1, h2)` — pure JS 64-bit DCT perceptual hash duplicate detector (`Hamming <= 8` flagged).
  - `extractImageMetricsFromRgba(rgba, width, height)` — computes brightness, contrast, Laplacian sharpness, color entropy, center-vs-border ratio, aspect ratio from Canvas `ImageData`.
  - `computeCounterfactualTips(metrics, pawpularityScore)` — actionable photo & profile lift tips with estimated delta.
  - `AntiAbuseLedger` class — sliding-window rate limiter, velocity burst anomaly detector, duplicate `pHash` flagger, per-session daily cap, sponsor-pool cap, auditable anomaly log.
  - `allocateSponsorBudget(pets, poolAmount)` — fair anti-Matthew-effect allocation proportional to `P(wait > 30d)` and unmet medical need (capped per pet so no single pet drains the pool).
  - `extractFeaturesFromListing(listing, meta)` — builds exact float32 tensor aligned with `models/shelterboost_meta.json` `intake_only` schema.
  - `computeCostModel(activeUsers, avgDonationUsd, conversionRate)` — returns exact hosting + inference cost per `1,000` active users (`$0.00` GPU inference, `$0.00` DB, static CDN `<$0.50/mo` at 100K users) vs estimated funds raised & net margin.
- `web/js/app.js` — loads `models/shelterboost_meta.json` and runs **`onnxruntime-web`** (loaded from `https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/ort.wasm.min.js` with clear error boundary + graceful pure-JS calibrated fallback ONLY if offline/CDN blocked — explicitly badged `WASM ONNX` vs `Offline Fallback`). Supports 4 tabs:
  1. **Priority Queue (`Sponsor a Long-Stayer`)**: sortable responsive table ranked by `P(wait > 30d)` + fair sponsor-matching allocation + simulated pledge flow wired through `AntiAbuseLedger`.
  2. **Intake & Photo Diagnostic**: live unseen listing form + drag/drop or file-input image analyzer (Canvas -> composition metrics + 64-bit DCT `pHash` duplicate check + `int8` ONNX inference -> `AdoptionSpeed`, `P(wait > 30d)`, `Pawpularity [1, 100]`, counterfactual lift tips).
  3. **Anti-Abuse & Trust Ledger**: test duplicate `pHash` upload detection, simulate bot pledge burst vs human donor, inspect live anomaly ledger & sponsor pool protection.
  4. **Costs & Validation**: CV ledger (`intake_only` vs `full_offline`, `RescuerID` + `pHash` GroupCV, scrubbed leakage stats, QWK raw vs nested-OOF optimized, Pawpularity RMSE), interactive cost-per-1,000-users calculator, MIT license & zero-API-key attestation.
- `web/data/demo_listings.json` — 12 fictional rescue listings (zero real PetFinder.my scraped content!).

### 3. Tests (`tests/test_shelterboost.py` & `tests/core.test.mjs`)
- `tests/test_shelterboost.py` (`pytest`):
  - Zero `RescuerID` overlap AND zero `pHash` (`Hamming <= 8`) cluster overlap across folds.
  - Text leak scrubber strips blocklist terms AND drops synthetically injected leaky n-grams (`|corr| > 0.15`) strictly in-fold.
  - `intake_only` excludes `Quantity`, `Fee`, `VideoAmt`, `PhotoAmt`.
  - Nested-OOF QWK optimizer strictly uses non-overlapping folds and beats/matches random baseline; Pawpularity outputs strictly inside `[1.0, 100.0]`.
  - Both `int8` ONNX models exist, pass `onnx.checker.check_model`, total size `< 15 MB`, run in `onnxruntime.InferenceSession`, and match fp32 parity (`max_abs_diff < 0.05` or Spearman `>= 0.99`).
  - Static security check: zero hardcoded API keys (`KGAT_`, `AIza`, `sk-`, `ghp_`), zero references to scraping `petfinder.my` (`urlopen`/`requests.get`/`fetch("https://www.petfinder.my`).
- `tests/core.test.mjs` (`node --test`):
  - Tests `scrubDescription`, `computeDctPhash` + `hammingDistanceHex` (identical image -> `0`, flipped noise -> `> 8`), `extractImageMetricsFromRgba`, `computeCounterfactualTips`, `AntiAbuseLedger` (rate-limit burst + duplicate `pHash` block + sponsor pool cap), `allocateSponsorBudget` (long-stay receives higher share than fast-stay), `extractFeaturesFromListing` (length matches meta), `computeCostModel` (`inferenceCostPer1k === 0`).

## Done When
- `bash verify.sh` exits `0` with ALL pytest tests, `shelterboost_pipeline.py --self-test`, ONNX checker + parity check, `node --test`, and static hygiene check passing cleanly.
- Zero Kaggle datasets stored on `upcloud`.
- Clean MIT `LICENSE` and concise `README.md`.
