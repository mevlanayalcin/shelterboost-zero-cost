# ShelterBoost Zero-Cost v2.0 — Celebrate Your Pet. Help Another Get Noticed.

**Tags:** `onnx`, `webapp`, `multimodal`, `calibration`, `grouped-validation`, `socialimpact`, `budget-deployment`

## The Hook & What Ships Today

**Celebrate your pet. Help another get noticed.** A supporter uploads a photo of their own pet, turns it into a shareable 1080×1350 keepsake card, and the same card pairs that pet with an overlooked shelter animal that needs visibility. The shelter receives a direct handoff link plus an optional `.ics` monthly reminder, and every campaign uses a copyable `SB-<PETID>-<TAG>` reference code.

Behind the card is the deployed stack, tested at zero server cost:

- **Shipped browser fusion (`3.90 MB`, Tabular int8 + MobileNetV3-Small Vision int8):** within-shelter Top-20% precision **`33.65%`** across **507 held-out shelters** — **`+6.50 pp` (`1.24×`)** over oldest-animal-first and **`+14.12 pp` (`1.72×`, unrounded `33.652% − 19.535%`)** over random order. On shelters with 20+ listings, `Speed == 4` AUC is **`0.7711`** (Brier `0.1330`).
- **Offline multimodal teacher** (Ironwood TPU v7x: SigLIP-SO400M-384 + DINOv2-Large + SVD64): strict nested **QWK `0.4368`**, `Speed == 4` **AUC `0.7756`**, within-shelter Top-20% **`37.03%`**.
- **Reproducible local-first product:** four accessible tabs — Lend Your Spotlight, Shelter Studio & Photo Coach, Verification & Bank Reconciliation, Science/Costs/Pilot — running ONNX Runtime Web WASM, service-worker caching, and zero API keys.

No raw Competition Data is bundled, no live `petfinder.my` requests occur, and all 12 demo listings are synthetic.

## Zero-Leakage Validation

Two leak vectors were closed on the 14,993-row starter data (`5,595` rescuers):

1. **Group leakage.** Union-find clusters join pets sharing a `RescuerID` or a near-duplicate photo (`118` pairs at pHash Hamming `<= 8`, `0` spanning clusters). `StratifiedGroupKFold(5)` audits `group_leak_folds=0`, `phash_leak_folds=0`, `cross_fold_phash_pairs=0`, `rescuer_overlap=0`.
2. **Text leakage.** An in-fold blocklist scrubber strips outcome phrases (`adopted`, `reserved`, `home found`, `rehomed`, `urgent`, `fostered out`, etc.), flagging `1,460 / 14,993` rows (`9.74%`). An in-fold TF-IDF `|Pearson corr| > 0.15` filter dropped `0` extra n-grams.

**Leakage proof:** the same LightGBM target scored **`0.7679` AUC** under naive K-Fold versus **`0.7275`** under grouped `RescuerID + pHash` folds — **`+0.0404` AUC of inflated performance prevented**. Naive CV flatters a model that memorises rescuer style and duplicate photos; grouped CV is the only number reported below.

## Standardized Benchmark Ladder (All 8 Rows, Separate Targets)

All rows share the same held-out folds. `Speed == 4` = no adoption recorded by 100 days (prevalence `28.0%`, right-censored, primary target). `Speed >= 3` = no adoption recorded by 30 days (prevalence `49.7%`, secondary target). Columns never mix targets. `WS Top-20%` is within-shelter Top-20% precision across the 507 shelters with `>= 5` listings (`7,924` rows); `—` marks rows where that fixed-budget slice is not defined.

| Row | Model | QWK (nested) | S4 AUC | S4 PR-AUC | S4 Brier | S4 WS Top-20% | S3 AUC | S3 PR-AUC | S3 Brier | S3 WS Top-20% |
|---|---|---|---|---|---|---|---|---|---|---|
| B0 | Random / prevalence | 0.0000 | 0.5000 | 0.2799 | 0.2016 | 19.54% | 0.5000 | 0.4973 | 0.2500 | 45.98% |
| B1 | Oldest-animal-first (`Age`) | — | 0.6424 | 0.3679 | 0.1946 | 27.15% | 0.6046 | 0.5727 | 0.2436 | 53.73% |
| B2 | 5-feature logistic regression | — | 0.6389 | 0.3641 | 0.1956 | 26.83% | 0.6111 | 0.5785 | 0.2424 | 54.56% |
| B3 | Shipped tabular int8 (`6.7 KB`) | — | 0.7056 | 0.4797 | 0.1808 | 32.12% | 0.6665 | 0.6608 | 0.2311 | 60.48% |
| B4 | Shipped vision int8 (`3.89 MB`, photo only) | — | 0.6590 | 0.4245 | 0.1918 | 28.81% | 0.6263 | 0.6087 | 0.2424 | 56.15% |
| **B5** | **Shipped fusion int8 (`3.90 MB`)** | — | **0.7264** | **0.5081** | **0.1747** | **33.65%** | **0.6810** | **0.6747** | **0.2248** | **61.12%** |
| B6 | Offline multimodal teacher (intake + SigLIP + DINOv2) | **0.4368** | 0.7756 | 0.5651 | 0.1620 | 37.03% | 0.7242 | 0.7174 | 0.2122 | 65.01% |
| B7 | Offline full-listing upper bound | **0.4507** | 0.7709 | 0.5554 | 0.1680 | 34.48% | 0.7286 | 0.7207 | 0.2107 | — |

B5 fusion uses `sigmoid(intercept + w_tab·logit(p_tab) + w_vis·logit(p_vis) + missing_photo_adjustment)` with `p100 <= p30` enforced. B3/B4/B5 outer-fold metrics evaluate the exact fold-matched student architecture and nested calibration pipeline prior to final full-data int8 export, paired with the exact shipped ONNX SHA-256 digests (adoption `f9fb0653...`, vision `b97b70a4...`) and fp32-vs-int8 parity (`Spearman 0.9992` / `0.9996`). B5 calibration is tight: `ECE@10bin = 0.0077` (S4) and `0.0079` (S3). Subgroup errors remain visible (`no_photo` S4 AUC `0.5961` versus `has_photo` `0.7208`; cats `0.7067`, dogs `0.7433`).

## Vision Student & Photo Coach

Tabular-only Pawpularity failed (`Spearman 0.0297`) and could not ship. With Ironwood embeddings, the teacher reached 5-fold `RMSE 17.1841`, `Spearman 0.5182`; a **MobileNetV3-Small** dual-head CNN distils to `[1, 3, 224, 224] -> [pawpularity_1_100, visual_wait_risk_0_1]` at **`3.89 MB`**, CV `Spearman 0.3218` (Ridge `0.3447`), parity `Spearman 0.9996` (`max_abs_diff 0.186` on `[1,100]`, `0.0057` on `[0,1]`). ONNX runs live in WASM on demand; in the 14-image dose-response set the Pawpularity noise floor is `0.118` SD, so the cover picker declares "too close to call" below a `1.5`-point gap and auto-enhance reports positive, neutral, or negative deltas honestly.

## Receipts, Not Clicks — Anti-Abuse & Reconciliation

Clicks are not money. The supporting flow records copyable `SB-` reference codes only and labels every demo card **"Demo campaign · No payment collected."** A local bank/DuitNow statement CSV reconciler matches `SB-<PETID>-<TAG>` on-device to produce per-pet confirmed counts and RM totals plus unmatched rows, exporting aggregate-only JSON with zero donor names, accounts, or PII. A threat model covers 8 abuse paths with real controls and explicit residual gaps: untrusted `#card=` hashes strip any payment URL, IBAN, or `http(s):` field, so destinations can only come from same-origin allowlisted config; CSV export neutralises formula injection (`=`, `+`, `-`, `@`); duplicate photos are rejected at pHash Hamming `<= 8`; the verification harness exercises rate-limit, velocity-burst, and daily/pool caps. Client-side checks are demonstration logic — production payouts still require server-side enforcement.

## Honest Budget Deployment Economics

Zero marginal inference cost: compute runs on the visitor's CPU via WASM, with no server, no database, and no API keys.

| Cost line | Realistic figure |
|---|---|
| Initial supporter route (keepsake studio, no vision model) | `580–672 KB` measured cold load (live Chrome CDP; HTML/CSS/JS + visible `.webp`), zero ONNX — `~0.58–0.67 GB` per 1,000 uncached core visits |
| Lazy vision ONNX (`shelterboost_pawpularity_int8.onnx`) | `3.89 MB` fetched only when Shelter Studio runs; cached by service worker after first visit |
| Shelter Studio origin cold load | `~4.57 MB` origin (`0.67 MB` core + `3.90 MB` dual int8 ONNX; `onnxruntime-web@1.20.1` WASM loaded & cached via jsDelivr CDN) |
| Tabular int8 ONNX | `6.7 KB` |
| Static hosting | GitHub Pages (`100 GB/month` soft cap) + Cloudflare Pages (`$0.00` unlimited bandwidth): at 60% Service Worker cache hit (`400` uncached/1,000) and 25% of uncached opening Studio (`100` ONNX loads), origin transfer is `400×0.67 + 100×3.90 = 0.66 GB` per 1,000 visits (worst-case 100% uncached Studio = `4.57 GB`); `$0.00/mo` at demo scale, modelled `$0.45/mo` at 100K active users (`$0.0045`/1K) |
| Payment processing | Shelter-owned rail only; modelled example `~3%` processing fee (`RM`/USD), deducted before net shelter proceeds |
| Zero-donation scenario | `$0.00` raised, `$0.00` hosting and inference outlay; optional staff time (e.g. `10 min/week`) is the only non-cash cost |

Illustrative base scenario (not a forecast): 6% conversion × `$18` average gift = `$1,080` gross per 1,000 active users, `$0.00` inference/database.

## Limitations & Live Pilot

The benchmark is observational: it shows fixed promotion slots land on historically long-stay pets more often than random or oldest-animal-first order, not causal donation lift. Thresholds are dataset-specific, 5-class ordinal adoption speed keeps substantial irreducible variance even for the offline teacher (nested QWK `0.4507` upper bound), pHash duplicate checks miss semantic duplicates, and photo tips are score-sensitivity heuristics. Anti-abuse controls are client-side demonstration logic. A 14-day, `1:1` within-shelter randomized pilot protocol is pre-registered (`writeup/SHELTER_PILOT_PROTOCOL.md`, 13 organizations contacted on `2026-12-27` seeking at least 1 pilot shelter, Feb 10 onboarding cutoff); null or negative results will be published verbatim. Until then, no line here claims "boosts adoption by X%".

## Reproducibility & Licenses

Walkthrough video: `media/shelterboost_walkthrough_v2.mp4` (`160.07s <= 165s`, `7.2 MB`, `1920x1080` narrated, captions `media/walkthrough_v2.srt`; YouTube upload link attached at final Kaggle submission before `2027-02-28`). Kaggle Notebook: `https://www.kaggle.com/code/mevlanayaln/shelterboost-zero-cost-grouped-cv-int8-onnx`. Repo: `https://github.com/mevlanayalcin/shelterboost-zero-cost`. Live demo: `https://mevlanayalcin.github.io/shelterboost-zero-cost/`. All numbers come from `web/models/shelterboost_meta.json`. Code MIT; docs CC BY 4.0; upstream weights Apache-2.0 (SigLIP-SO400M-384, DINOv2-Large) and BSD-3-Clause (MobileNetV3-Small) with attribution in `web/assets/ATTRIBUTION.md`. Zero live scraping, zero API keys, zero raw Competition Data redistributed.

**Pilot outreach status (`2026-12-27`):** Wave 1 async email outreach has been sent to 13 organizations (10 Malaysian shelters/rescues + 3 Turkish usability partners, sourced exclusively from each organization's own public website; 0 replies recorded at send time; follow-up scheduled `2027-01-02`; full protocol in `writeup/SHELTER_PILOT_PROTOCOL.md`).
