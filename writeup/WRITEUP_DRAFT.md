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

Model: a 4-family teacher ensemble (`LightGBM`, `XGBoost`, `CatBoost`, `Ridge`) with multi-start Powell/Nelder-Mead nested-OOF QWK threshold optimization. On **Google Ironwood TPU v7x** (`$0.00` shared community slot, 16 TensorCores), we extracted frozen Apache-2.0 vision embeddings (`google/siglip-so400m-patch14-384`, PyTorch parity `cos_sim=0.999989`; `facebook/dinov2-large`, `cos_sim=0.999944`) plus in-fold scrubbed TF-IDF `SVD(64)` and strictly inner-OOF vision meta-features (`0` outer-fold leakage) on the exact same zero-leak `RescuerID + pHash` folds:

| Metric | Majority/random | `intake_only` tabular (Kaggle v4) | `intake_only` + Ironwood vision | `full_offline` + Ironwood vision |
|---|---|---|---|---|
| **QWK (strict nested OOF)** | **0.0000** | 0.3737 (0.3761 local) | **0.4368** (+0.0631) | **0.4507** |
| QWK (full OOF) | — | 0.3823 | 0.4433 | 0.4550 |
| `P(Speed == 4, >100d)` ROC-AUC (95% CI) | 0.5000 | 0.7434 (`[0.7347, 0.7521]`) | **0.7756** (`[0.7674, 0.7838]`) | — |
| `P(Speed == 4)` PR-AUC / Brier | 0.280 / — | 0.5243 / 0.1708 | **0.5651 / 0.1620** | — |
| Pooled top-20% long-stay lift (base 28.0%) | 1.00× (`28.0%`) | 2.02× (`[1.96×, 2.08×]`) | **2.15×** (`[2.09×, 2.21×]`) | — |
| `P(wait > 30d, Speed >= 3)` ROC-AUC / Brier | 0.5000 / — | 0.6828 / 0.2244 (SVD64 tab) | **0.7242 / 0.2122** | **0.7286 / 0.2107** |

Adding frozen Apache-2.0 Ironwood vision features lifted deployable `intake_only` strict nested QWK from `0.3737` (and `0.3589` on identical SVD64 folds) to **`0.4368`** (`+0.0631` to `+0.0779` QWK) and `full_offline` to **`0.4507`** with `rescuer_overlap=0` and `phash_cross_fold=0`. Pure vision embeddings alone (zero tabular or text fields) achieved `0.7116` OOF ROC-AUC on `P(wait > 30d)`.

### Within-Shelter Fixed-Budget `top-K` Triage (Paired Cluster Bootstrap)

Pooled metrics mix easy and hard shelters. To test how triage behaves inside an individual shelter with a fixed promotion budget, we evaluated strictly held-out OOF `intake_only` rankings across all **507 held-out `RescuerID`s** with `>= 5` listings (`7,924 / 14,993` profiles) using a **2,000-resample paired shelter-cluster bootstrap** (resampling shelters, not rows):

| Fixed per-shelter budget (`Speed == 4` >100d) | Slots (`507` shelters) | ShelterBoost `intake_only` multimodal | Random order | Paired gain vs random (95% CI) | Oldest-first (`Age`) | Paired gain vs oldest (95% CI) |
|---|---|---|---|---|---|---|
| Top 20% / shelter | 1,569 | **36.02%** (tab: 33.72%) | 23.99% | **+12.03 pp** (`[+9.31, +14.91]`, **1.50×**) | 29.80% | **+6.23 pp** (`[+4.07, +8.57]`, **1.21×**) |
| Top 2 slots / shelter | 1,014 | **36.09%** | 23.27% | **+12.82 pp** (`[+10.06, +15.48]`, **1.55×**) | 28.30% | **+7.79 pp** (`[+5.42, +10.45]`, **1.28×**) |
| Top 3 slots / shelter | 1,521 | **33.53%** | 22.68% | **+10.85 pp** (`[+8.74, +12.95]`, **1.48×**) | 28.40% | **+5.13 pp** (`[+3.29, +7.03]`, **1.18×**) |

On `P(wait > 30d, Speed >= 3)` across the same 507 shelters, `intake_only` multimodal hit **`60.38%`** top-20% precision (`+14.72 pp` vs random, `+9.43 pp` vs oldest; tabular SVD64 baseline: `54.24%`). This benchmark is strictly observational: it confirms that fixed promotion slots land on historically long-stay pets more often than random or oldest-first order, without claiming causal donation lift. To measure live field behavior honestly, we pre-registered a 14-day, `1:1` within-shelter randomized pilot protocol (`writeup/SHELTER_PILOT_PROTOCOL.md`, async outreach to 1 shelter, Feb 10 onboarding cutoff, null/negative results published verbatim).

### Browser-Side ONNX Students (`3.90 MB` Total, Zero Server Cost)

Two self-contained ONNX students ship under `web/models/` (total **`3.90 MB`**, well under our 15 MB browser budget) and execute live in Chrome via `onnxruntime-web@1.20.1` WebAssembly:

1. **Tabular Adoption Student (`shelterboost_adoption_int8.onnx`, 6,718 B):** `float32[None, 29] -> float32[unk__0, 1]`, teacher MAE `0.0930`, Spearman `0.9547`, int8 parity `max_abs_diff=0.0307`, Spearman `0.9992`, `parity_ok=true`, calibrated 12-pet spread `9.2%–80.2%`.
2. **Unlocked Vision Student (`shelterboost_pawpularity_int8.onnx`, 3.89 MB):** Tabular-only Pawpularity failed (`RMSE 20.624`, `Spearman 0.0297`, `parity_ok=false`) and stayed gated OFF (`Spearman >= 0.25 && parity_ok`). With Ironwood `SigLIP-SO400M + DINOv2-Large`, the 5-fold Teacher jumped to **`RMSE 17.1841`, `MAE 12.3904`, `Spearman 0.5182`** (vision-only `17.2093`, `0.5157`). Distilling into **MobileNetV3-Small** (BSD-3-Clause) dual-head CNN (`[batch, 3, 224, 224]` -> `[pawpularity_1_100, visual_wait_risk_0_1]`) hit 5-fold CV **`Spearman 0.3218`** (MLP, `RMSE 19.108`; Ridge `0.3447`, `RMSE 18.938`) and photo-only visual wait-risk `ROC-AUC 0.6422` (`Teacher Spearman 0.6646`). Quantizing MatMul/Gemm to `uint8` (after verifying `Conv` int8/QDQ broke depthwise MobileNetV3 parity) cleared both gates: **`3.89 MB`**, parity **`Spearman 0.9996`** (`max_abs_diff=0.186` / `0.0057`), `pawpularity_onnx_enabled: true`.

## Product & Anti-Abuse Flow

- **Priority Queue:** ranks by `P(wait > 30d)`; sponsor allocation capped at 25% per pet so a single listing cannot absorb a whole sponsor pool; pledge flow is a labeled `SIMULATION`.
- **Intake & Photo Diagnostic:** scores an unseen listing, StateID dropdown, on-device `224x224` MobileNetV3-Small int8 vision CNN (Pawpularity + visual wait-risk log-odds blend when a photo is uploaded, with honest heuristic fallback when no image pixels exist), pHash duplicate check, what-if tips.
- **Anti-Abuse Trust Ledger:** sliding-window rate limiter, velocity burst detector, pHash `Hamming <= 8` duplicate rejection, daily cap, pool cap; explicit note that production payouts need server-side enforcement. The production path replaces the labeled `SIMULATION` hook with a payment-processor checkout plus a server-side webhook ledger enforcing rate limits, identity checks, and payout caps.
- **Costs & Validation:** unit economics, full tabular-vs-Ironwood multimodal CV table, and visible Limitations & Non-Causal Scope.

## Operating Cost & Margin per 1,000 Users

Zero-cost by construction. Compute runs on the visitor's CPU via WebAssembly (`6.7 KB` tabular + `3.89 MB` vision CNN, cached once in browser); no server is provisioned.

| Cost line | Per 1,000 active users |
|---|---|
| GPU/server inference | `$0.00` (WASM on visitor CPU) |
| Database | `$0.00` |
| Static hosting (deployed free tier — GitHub Pages) | `$0.00/mo` |
| Static hosting (modeled at 100K active users) | `$0.45/mo ($0.0045 per 1,000 users)` |

Illustrative pledge scenario — not a forecast (default values: 6% conversion × $18 average gift = $1,080 gross per 1,000 users; not measured, no source claimed, user-editable in UI).

## Limitations & Non-Causal Scope

The model measures historical association between intake features/photos and observed time-to-adoption. It does **not** measure causal donation lift. Proving that would require a randomized trial. No line in this submission claims "boosts adoption by X%". Thresholds are dataset-specific; even with multimodal vision features (`intake_only` nested QWK `0.4368`), 5-class ordinal adoption speed retains substantial irreducible variance. Duplicate detection covers pHash near-duplicates only — not semantic duplicates. Photo tips reflect score-sensitivity heuristics, not guaranteed adoption acceleration. Anti-abuse controls are client-side demonstration logic; production payouts require server enforcement.

## Reproducibility & License

Kaggle Notebook (verified end-to-end on `/kaggle/input/competitions/petfinder-ai-fur-good`, attached & public at final submission): `https://www.kaggle.com/code/mevlanayaln/shelterboost-zero-cost-grouped-cv-int8-onnx`. Full Ironwood multimodal CV and vision distillation metrics ship in `web/models/shelterboost_meta.json`. Repo: `https://github.com/mevlanayalcin/shelterboost-zero-cost`. Live demo: `https://mevlanayalcin.github.io/shelterboost-zero-cost/`. Walkthrough video: **to be filled at final submission via `compete-submit`**. Code is MIT; docs are CC BY 4.0; pretrained weights retain upstream licenses with attribution (`google/siglip-so400m-patch14-384` & `facebook/dinov2-large` Apache-2.0; `MobileNetV3-Small` BSD-3-Clause). Zero live `petfinder.my` scraping, zero API keys, zero raw Competition Data redistributed — all demo listings are 100% synthetic.
