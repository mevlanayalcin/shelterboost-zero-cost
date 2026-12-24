# ShelterBoost Zero-Cost: A Calibrated, $0.00/1K-User Intake Triage Tool That Runs Entirely in the Visitor's Browser

**Tags:** `tabular`, `onnx`, `webapp`, `calibration`, `grouped-validation`, `socialimpact`, `budget-deployment`

## Problem & Funding Path

PetFinder.my hosts 14,993 labeled adoption profiles across 5,595 unique `RescuerID`s. Rescue organizations triage these listings with no cheap, offline-first way to rank pets by likely time-to-adoption. ShelterBoost Zero-Cost is a static web app (no server, no database, no API keys) that scores a rescue-intake listing from 29 deployable fields — the data a shelter actually has at intake, excluding post-outcome columns (`Quantity`, `Fee`, `VideoAmt`, `PhotoAmt`).

The product has four tabs. **Priority Queue** ranks pets by `P(wait > 30d)` and allocates sponsor attention with an explicit anti-Matthew-effect cap of 25% per pet; the pledge flow is labeled `SIMULATION`, not a real payment. **Intake & Photo Diagnostic** scores an unseen listing, offers a Malaysian `StateID` dropdown (`41324–41415`), computes browser-side Canvas photo metrics, runs a 64-bit DCT pHash duplicate check, and shows what-if sensitivity tips. **Anti-Abuse Trust Ledger** combines a sliding-window rate limiter, velocity burst detector, pHash `Hamming <= 8` duplicate rejection, a daily cap, and a pool cap — with an explicit note that production payouts would require server-side enforcement. **Costs & Validation** carries the unit economics and a visible Limitations section.

Funding path: a zero-marginal-cost public tool for shelters, paired with an optional donor-facing pledge flow. The scenario economics are illustrative and editable in the UI, not measured revenue.

## Data Science & Zero-Leakage Validation

Two leak vectors were closed on the real starter data:

1. **Group leakage.** Union-find connected components unite pets sharing a `RescuerID` OR a near-duplicate photo (`118` duplicate pairs at `Hamming <= 8`; `0` spanning clusters). `StratifiedGroupKFold(n_splits=5)` reports `group_leak_folds=0`, `phash_leak_folds=0`, `cross_fold_phash_pairs=0`.
2. **Text leakage.** An in-fold `TextLeakScrubber` blocklist regex strips post-outcome terms (`adopted`, `reserved`, `home found`, `rehomed`, `urgent`, `fostered out`, etc.), flagging `1,460 / 14,993` rows (`9.74%`). A subsequent in-fold TF-IDF (1,2)-gram filter for `|Pearson corr| > 0.15` dropped `0` additional n-grams.

Model: a 4-family teacher ensemble (`LightGBM`, `XGBoost`, `CatBoost`, `Ridge`) with multi-start Nelder-Mead/Powell nested-OOF QWK threshold optimization. The deployable feature set is `intake_only` (29 features):

| Metric | `intake_only` (deployable) | `full_offline` (benchmark) |
|---|---|---|
| QWK (rounded raw) | 0.2523 | 0.2576 |
| QWK (argmax) | 0.3180 | 0.3349 |
| QWK (OOF-optimized) | 0.3823 | 0.3953 |
| **QWK (strict nested)** | **0.3761** | **0.3897** |
| `P(wait > 30d)` ROC-AUC (95% bootstrap CI) | 0.7412 (`[0.7320, 0.7496]`) | 0.7522 (`[0.7394, 0.7569]`) |
| Top-20% long-stay targeting lift (base 28.0%) | **2.01×** (`56.4%`, CI `[1.96×, 2.07×]`) | 2.06× (`57.5%`, CI `[2.00×, 2.11×]`) |
| Brier (Platt) | 0.1713 | 0.1683 |

The gap between OOF-optimized and nested QWK (~0.006) is the honest cost of threshold tuning; nested is the number we report.

The student model is a distilled `int8` ONNX file: `models/shelterboost_adoption_int8.onnx`, **6,718 bytes**, signature `float32[None, 29] -> float32[unk__0, 1]`, opset `ai.onnx 16 + ai.onnx.ml 1`. Teacher OOF agreement: MAE 0.0930, Spearman 0.9547. Int8 vs fp32 parity: `max_abs_diff=0.0307`, Spearman 0.9992, `parity_ok=true`. It runs live in Chrome via `onnxruntime-web@1.20.1` WebAssembly (`WASM ONNX`), producing a calibrated 12-pet spread of `9.2%–80.2%` with 0 console errors.

## Honest Negative Result on Pawpularity

`petfinder-pawpularity-score` (9,912 photos) was attempted as a secondary vision model using tabular-only 12 binary flags plus basic image stats. Result: CV RMSE `20.624`, MAE `15.440`, Spearman `0.0297`, `parity_ok=false` — no usable signal. Rather than shipping noise, the Pawpularity ONNX is gated OFF (`pawpularity_onnx_enabled: false`) behind a strict release gate (`parity_ok && Spearman >= 0.25`). The UI instead uses a clearly labeled browser Canvas composition heuristic plus the 64-bit DCT pHash duplicate guard until frozen vision embeddings are added. This is documented, not hidden.

## Product & Anti-Abuse Flow

- **Priority Queue:** ranks by `P(wait > 30d)`; sponsor allocation capped at 25% per pet to avoid concentration; pledge flow is a labeled `SIMULATION`.
- **Intake & Photo Diagnostic:** scores an unseen listing, StateID dropdown, Canvas metrics, pHash duplicate check, what-if tips.
- **Anti-Abuse Trust Ledger:** sliding-window rate limiter, velocity burst detector, pHash `Hamming <= 8` duplicate rejection, daily cap, pool cap; explicit note that production payouts need server-side enforcement.
- **Costs & Validation:** unit economics and visible Limitations & Non-Causal Scope.

## Operating Cost & Margin per 1,000 Users

Zero-cost by construction:

| Cost line | Per 1,000 active users |
|---|---|
| GPU/server inference | `$0.00` (WASM on visitor CPU) |
| Database | `$0.00` |
| Static hosting | `$0.00/mo` (GitHub Pages / Cloudflare Pages free tier; modeled `$0.45/mo` at 100K active users = `$0.0045` per 1,000) |

Illustrative scenario (editable in UI, **not** measured revenue): `6%` donor conversion × `$18` avg gift = `$1,080` gross per 1,000 active users. We state this as a scenario assumption, not a causal donation lift.

## Limitations & Non-Causal Scope

The model measures historical association between intake features and observed time-to-adoption. It does **not** measure causal donation lift. Proving that would require a randomized trial. No line in this submission claims "boosts adoption by X%". Thresholds are dataset-specific; the `intake_only` QWK (nested 0.3761) reflects 4-class ordinal difficulty. Duplicate detection covers pHash near-duplicates only — not semantic duplicates. Pawpularity vision is off by gate design. Anti-abuse controls are client-side demonstration logic; production payouts require server enforcement.

## Reproducibility & License

Notebook: `[KAGGLE_NOTEBOOK_URL]`. Repo: `[GITHUB_REPO_URL]`. Live demo: `[LIVE_DEMO_URL]`. Video: `[YOUTUBE_VIDEO_URL]`. Environment is pinned; all leakage checks (`group_leak_folds=0`, `phash_leak_folds=0`, `cross_fold_phash_pairs=0`) reproduce in the notebook. Code is MIT; docs are CC BY 4.0. No live `petfinder.my` scraping, no physical merch, no API keys, no raw Competition Data redistributed — all demo listings are 100% synthetic.
