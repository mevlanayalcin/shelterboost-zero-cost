# ShelterBoost Zero-Cost: Browser-Only Adoption Triage for Small Rescues at $0.00 Marginal Cost per 1,000 Users

**Tags:** `tabular`, `onnx`, `webapp`, `calibration`, `grouped-validation`, `socialimpact`, `budget-deployment`

## Problem & Funding Path

Small rescues triage PetFinder.my listings with no cheap, offline-first way to rank pets by likely time-to-adoption. ShelterBoost Zero-Cost is built strictly on the supplied PetFinder.my starter datasets (14,993 profiles, 5,595 rescuers), with zero live scraping and 100% synthetic demo listings. It is a static web app — no server, no database, no API keys — that scores a rescue-intake listing from 29 deployable fields: the data a shelter actually has at intake, excluding post-outcome columns (`Quantity`, `Fee`, `VideoAmt`, `PhotoAmt`).

The product has four tabs. **Priority Queue** ranks pets by `P(wait > 30d)` and allocates sponsor attention under an explicit 25% per-pet cap; that cap prevents a single high-risk listing from absorbing an entire sponsor pool. The pledge flow is labeled `SIMULATION`, not a real payment. **Intake & Photo Diagnostic** scores an unseen listing, offers a Malaysian `StateID` dropdown (`41324–41415`), computes browser-side Canvas photo metrics, runs a 64-bit DCT pHash duplicate check, and shows what-if sensitivity tips. **Anti-Abuse Trust Ledger** combines a sliding-window rate limiter, velocity burst detector, pHash `Hamming <= 8` duplicate rejection, a daily cap, and a pool cap — with an explicit note that production payouts would require server-side enforcement. **Costs & Validation** carries the unit economics and a visible Limitations section.

Funding path: a zero-marginal-cost public tool for shelters, paired with an optional donor-facing pledge flow. The scenario economics are illustrative and editable in the UI, not measured revenue.

## Data Science & Zero-Leakage Validation

Two leak vectors were closed on the real starter data:

1. **Group leakage.** Union-find connected components unite pets sharing a `RescuerID` OR a near-duplicate photo (`118` duplicate pairs at `Hamming <= 8`; `0` spanning clusters). `StratifiedGroupKFold(n_splits=5)` reports `group_leak_folds=0`, `phash_leak_folds=0`, `cross_fold_phash_pairs=0`.
2. **Text leakage.** An in-fold `TextLeakScrubber` blocklist regex strips post-outcome terms (`adopted`, `reserved`, `home found`, `rehomed`, `urgent`, `fostered out`, etc.), flagging `1,460 / 14,993` rows (`9.74%`). A subsequent in-fold TF-IDF (1,2)-gram filter for `|Pearson corr| > 0.15` dropped `0` additional n-grams.

Model: a 4-family teacher ensemble (`LightGBM`, `XGBoost`, `CatBoost`, `Ridge`) with multi-start Nelder-Mead/Powell nested-OOF QWK threshold optimization. The deployable feature set is `intake_only` (29 features):

| Metric | Majority/random baseline | `intake_only` (deployable) | `full_offline` (benchmark) |
|---|---|---|---|
| QWK (rounded raw) | — | 0.2523 | 0.2576 |
| QWK (argmax) | — | 0.3180 | 0.3349 |
| QWK (OOF-optimized) | — | 0.3823 | 0.3953 |
| **QWK (strict nested)** | **0.0000** | **0.3761** | **0.3897** |
| `P(wait > 30d)` ROC-AUC (95% bootstrap CI) | 0.5000 | 0.7412 (`[0.7320, 0.7496]`) | 0.7522 (`[0.7394, 0.7569]`) |
| Top-20% long-stay targeting lift (base 28.0%) | 1.00× (`28.0%`) | **2.01×** (`56.4%`, CI `[1.96×, 2.07×]`) | 2.06× (`57.5%`, CI `[2.00×, 2.11×]`) |
| Brier (Platt) | — | 0.1713 | 0.1683 |

A majority-class or random ranker scores QWK `0.0000` and a top-20% long-stay (`AdoptionSpeed == 4`) rate of `28.0%` (`1.00x` lift). The deployable `intake_only` model reaches strict nested QWK `0.3761` (`0.3737` in the pinned Kaggle CPU reproduction) and a pooled top-20% long-stay rate of `56.4%` (`2.01x` lift; `56.6%` / `2.02x` on Kaggle CPU, 95% bootstrap CI `[1.96x, 2.08x]`; ROC-AUC `0.7434` CI `[0.7347, 0.7521]`). The gap between OOF-optimized and nested QWK (~0.006) is the honest cost of threshold tuning; nested is the number we report.

### Within-Shelter Fixed-Budget `top-K` Triage (Paired Cluster Bootstrap)

Pooled metrics mix easy and hard shelters. To test how triage behaves inside an individual shelter with a fixed promotion budget, we evaluated strictly held-out OOF `intake_only` rankings across all **507 held-out `RescuerID`s** with `>= 5` listings (`7,924 / 14,993` profiles) using a **2,000-resample paired shelter-cluster bootstrap** (resampling shelters, not rows):

| Fixed per-shelter budget | Slots (`507` shelters) | ShelterBoost `intake_only` | Random order | Paired gain vs random (95% CI) | Oldest-first (`Age`) | Paired gain vs oldest (95% CI) |
|---|---|---|---|---|---|---|
| Top 20% / shelter | 1,569 | **33.72%** | 19.54% | **+14.18 pp** (`[+11.07, +17.20]`, **1.73×**) | 27.34% | **+6.37 pp** (`[+3.15, +9.98]`) |
| Top 2 slots / shelter | 1,014 | **33.23%** | 22.66% | **+10.57 pp** (`[+8.38, +12.60]`, **1.47×**) | 28.70% | **+4.54 pp** (`[+2.27, +6.90]`) |
| Top 3 slots / shelter | 1,521 | **31.23%** | 22.66% | **+8.57 pp** (`[+6.84, +10.39]`, **1.38×**) | 28.60% | **+2.63 pp** (`[+0.85, +4.40]`) |

This benchmark is strictly observational: it confirms that fixed promotion slots land on historically long-stay pets more often than random or oldest-first order, without claiming causal donation lift. To measure live field behavior honestly, we pre-registered a 14-day, `1:1` within-shelter randomized pilot protocol (`writeup/SHELTER_PILOT_PROTOCOL.md`, async outreach to 1 shelter, Feb 10 onboarding cutoff, null/negative results published verbatim).

The student model is a distilled `int8` ONNX file: `models/shelterboost_adoption_int8.onnx`, **6,718 bytes**, signature `float32[None, 29] -> float32[unk__0, 1]`, opset `ai.onnx 16 + ai.onnx.ml 1`. Teacher OOF agreement: MAE 0.0930, Spearman 0.9547. Int8 vs fp32 parity: `max_abs_diff=0.0307`, Spearman 0.9992, `parity_ok=true`. It runs live in Chrome via `onnxruntime-web@1.20.1` WebAssembly, producing a calibrated 12-pet spread of `9.2%–80.2%` with 0 console errors.

## Honest Negative Result on Pawpularity

`petfinder-pawpularity-score` (9,912 photos) was attempted as a secondary vision model using tabular-only 12 binary flags plus basic image stats. Result: CV RMSE `20.624`, MAE `15.440`, Spearman `0.0297`, `parity_ok=false` — no usable signal. Rather than shipping noise, the Pawpularity ONNX is gated OFF (`pawpularity_onnx_enabled: false`) behind a strict release gate (`parity_ok && Spearman >= 0.25`). The Photo Diagnostic's browser Canvas composition heuristic is explicitly not a trained vision model and carries no accuracy claim; it exists alongside the 64-bit DCT pHash duplicate guard only until frozen vision embeddings are added. This is documented, not hidden.

## Product & Anti-Abuse Flow

- **Priority Queue:** ranks by `P(wait > 30d)`; sponsor allocation capped at 25% per pet so a single listing cannot absorb a whole sponsor pool; pledge flow is a labeled `SIMULATION`.
- **Intake & Photo Diagnostic:** scores an unseen listing, StateID dropdown, Canvas composition heuristic (not a trained model, no accuracy claim), pHash duplicate check, what-if tips.
- **Anti-Abuse Trust Ledger:** sliding-window rate limiter, velocity burst detector, pHash `Hamming <= 8` duplicate rejection, daily cap, pool cap; explicit note that production payouts need server-side enforcement. The production path replaces the labeled `SIMULATION` hook with a payment-processor checkout plus a server-side webhook ledger enforcing rate limits, identity checks, and payout caps.
- **Costs & Validation:** unit economics and visible Limitations & Non-Causal Scope.

## Operating Cost & Margin per 1,000 Users

Zero-cost by construction. Compute runs on the visitor's CPU via WebAssembly (6,718-byte model, <50 ms); no server is provisioned.

| Cost line | Per 1,000 active users |
|---|---|
| GPU/server inference | `$0.00` (WASM on visitor CPU) |
| Database | `$0.00` |
| Static hosting (deployed free tier — GitHub Pages) | `$0.00/mo` |
| Static hosting (modeled at 100K active users) | `$0.45/mo ($0.0045 per 1,000 users)` |

Illustrative pledge scenario — not a forecast (default values: 6% conversion × $18 average gift = $1,080 gross per 1,000 users; not measured, no source claimed, user-editable in UI).

## Limitations & Non-Causal Scope

The model measures historical association between intake features and observed time-to-adoption. It does **not** measure causal donation lift. Proving that would require a randomized trial. No line in this submission claims "boosts adoption by X%". Thresholds are dataset-specific; the `intake_only` QWK (nested 0.3761) reflects 4-class ordinal difficulty. Duplicate detection covers pHash near-duplicates only — not semantic duplicates. Pawpularity vision is off by gate design. Anti-abuse controls are client-side demonstration logic; production payouts require server enforcement.

## Reproducibility & License

Kaggle Notebook (verified end-to-end on `/kaggle/input/competitions/petfinder-ai-fur-good`, attached & made public at final submission): `https://www.kaggle.com/code/mevlanayaln/shelterboost-zero-cost-grouped-cv-int8-onnx` (source mirror: `https://github.com/mevlanayalcin/shelterboost-zero-cost/blob/master/notebooks/shelterboost_validation_and_onnx.ipynb`). Public repo: `https://github.com/mevlanayalcin/shelterboost-zero-cost`. Live demo: `https://mevlanayalcin.github.io/shelterboost-zero-cost/`. Walkthrough video: **to be filled at final submission via `compete-submit`**. Environment is pinned; all leakage checks (`group_leak_folds=0`, `phash_leak_folds=0`, `cross_fold_phash_pairs=0`) reproduce in the notebook. Code is MIT; docs are CC BY 4.0. No live `petfinder.my` scraping, no physical merch, no API keys, no raw Competition Data redistributed — all demo listings are 100% synthetic.
