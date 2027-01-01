# ShelterBoost Zero-Cost

Every evening, Bella waits by the door. Her owner can post that photo in ten seconds. Across town, a shelter volunteer has five weekly social slots and dozens of pets waiting for a home. ShelterBoost links both moments: pet owners turn their own pet’s photo into a keepsake paired with a long-waiting shelter animal, while volunteers run triage, cover-photo checks, and Malaysian bank CSV reconciliation locally in the browser for **$0.00** in server compute.

[Open ShelterBoost](https://mevlanayalcin.github.io/shelterboost-zero-cost/) and click **Try Sample Pet**. The studio renders a matted, EXIF-stripped PNG pairing your pet with a shelter animal. Swap featured pets in one click, copy a caption, or save a monthly calendar reminder with zero login. The support modal gives an `SB-` reference rescues can verify against their own bank statement. All 12 demo listings are fictional and collect no money.

## Who gets a spotlight?

We included rescuers with at least five listings and reserved the top 20% per rescuer for promotion. Across **507 groups**, that gave **1,569 slots** among **7,924 listings**. We counted selected pets with no adoption recorded by day 100.

- Oldest-first selected **426** such pets (**27.15%**).
- Calibrated browser fusion (B5) selected **556** (**35.44%**): **130 more pets**, a gain of **+8.29 percentage points** (95% paired cluster-bootstrap CI **+5.09 to +12.26**; beats age in **74.24%** of non-tied groups).
- At top 10% (892 slots), B5 reached **38.90%** (347/892), **+12.33 points** over age (**+8.33 to +16.71**).
- Random selection averaged **19.54%** at top 20%. B5 beat random by **+15.90 points** (**+12.64 to +19.38**), computed before rounding.
- Reserving 20% of slots for discovery rotation yielded **33.33%** expected precision so overlooked pets still get a turn. Staff can pin or exclude listings.

These historical rankings show who would have appeared. Only a live field test can measure whether posts change adoptions or donations.

## Zero-leak grouped validation and true INT8 benchmarks

The adoption data cover 14,993 listings from 5,595 rescuers (`RescuerID` as shelter proxy). We placed each rescuer and connected photo cluster into one fold out of five. At Hamming distance ≤8, 64-bit perceptual hashes found 118 pairs within adoption, 28 within Pawpularity (9,912 images), and 1,688 across datasets, with **0 rescuer overlaps** and **0 cross-fold pHash leaks** within or between datasets.

A 29-feature LightGBM check shows why grouping matters: the same 100-day task scored AUC **0.7679** on naive folds versus **0.7275** on grouped folds (+0.0404 inflation). We scrubbed outcome clues like “home found” from descriptions, masked the leak-flag column out of deployed models, and excluded mutable counts (`Quantity`, `Fee`, `VideoAmt`, `PhotoAmt`).

**S4** means no adoption recorded by day 100 (`AdoptionSpeed == 4`, 28.0% prevalence; right-censored, later outcomes unknown). **S3** means none by day 30 (`AdoptionSpeed >= 3`, 49.7%). **WS20** is within-shelter top-20% precision pooled across 1,569 slots. **QWK** measures five-class agreement using strictly nested cut-points.

| Row | Model | QWK (nested) | S4 AUC | S4 PR-AUC | S4 Brier | S4 WS20 | S3 AUC | S3 PR-AUC | S3 Brier | S3 WS20 |
|---|---|---|---|---|---|---|---|---|---|---|
| B0 | Random / prevalence | 0.0000 | 0.5000 | 0.2799 | 0.2016 | 19.54% | 0.5000 | 0.4973 | 0.2500 | 45.98% |
| B1 | Oldest animal first | — | 0.6424 | 0.3679 | 0.1946 | 27.15% | 0.6046 | 0.5727 | 0.2436 | 53.73% |
| B2 | 5-feature logistic regression | — | 0.6389 | 0.3641 | 0.1956 | 26.83% | 0.6111 | 0.5785 | 0.2424 | 54.56% |
| B3 | Shipped tabular INT8 (`MicroTabM-K6`) | — | 0.7394 | 0.5243 | 0.1733 | 33.14% | 0.6795 | 0.6752 | 0.2324 | 58.51% |
| B4 | Shipped vision INT8 (`ConvNeXt-Pico`) | — | 0.7305 | 0.5052 | 0.1749 | 32.95% | 0.6865 | 0.6741 | 0.2239 | 60.23% |
| **B5** | **Calibrated browser fusion (INT8+INT8)** | — | **0.7657** | **0.5600** | **0.1644** | **35.44%** | **0.7101** | **0.7041** | **0.2164** | **63.03%** |
| B6 | Offline intake multimodal v3 | **0.4523** | 0.7893 | 0.5921 | 0.1573 | 36.71% | 0.7299 | 0.7241 | 0.2100 | 64.12% |
| B7 | Offline full listing (historical ref) | 0.4507 | 0.7709 | 0.5554 | 0.1680 | 34.48% | 0.7286 | 0.7207 | 0.2107 | — |

Both **B3** and **B5** evaluate exported fold-specific INT8 ONNX graphs (five outer and five inner models) with **zero tabular proxy**. The 16.8 KB `MicroTabM-K6` student uses per-channel UINT8 quantization, 5-bin piecewise-linear encoding, and in-fold target priors distilled from 4-family teachers on exact browser preprocessing (delta vs legacy preprocessing: −0.000009 AUC). Each fusion calibrator fits on fold `(f+1)%5` using inner-fold INT8 predictions trained without fold `f` or `(f+1)%5`. Offline **B6** stacks CatBoost, LightGBM, XGBoost, Ridge, MLP, SigLIP, DINOv2, and scrubbed word/char SVD to reach nested QWK **0.4523**, beating the full-listing reference using intake-only fields.

B5 combines tabular and visual log odds, adjusts for missing photos, and enforces `S4 ≤ S3` (0 violations before clamping). For 30-day display, browser tabular log odds shift by the training prevalence offset. Ten-bin ECE was **0.0107** (S4) and **0.0095** (S3). S4 AUC reached **0.8012** in shelters with 20+ listings (4,479 rows) and stayed balanced across dogs (0.7766), cats (0.7508), healthy (0.7652), and injured pets (0.7652), but fell to **0.6581** on 341 photo-free listings (62.46% long-wait rate). Staff should review photo-free cases directly.

## What a volunteer sees in Shelter Studio

Try the dim intake photo in **Shelter Studio** and click **Auto-Enhance**. In Chrome, ConvNeXt-Pico scored the original **32.6** and the edit **34.5** out of 100. Across 9,912 Pawpularity photos, five-fold Spearman was **0.4751** (RMSE 17.76, MAE 12.74). On 14,652 photographed listings, visual risk scored **0.7249** S4 AUC; B4 adds photo-free listings via the training fold’s missing-photo rate (**0.7305**).

On 200 held-out samples, FP32 and INT8 agreed with Spearman **0.99996** (max diff 0.0110) for `MicroTabM-K6`, and **0.9995** (Pawpularity, max diff 1.343) and **0.9991** (visual risk, max diff 0.0282) for ConvNeXt-Pico.

Photo scores can reward poor edits. On 200 real test photos, Gaussian blur raised mean Pawpularity by **+1.1687** points and enhancing dimmed copies lowered it by **−0.6308** (versus +0.1287 on 14 synthetic portraits). The cover picker treats gaps under **1.5 points** as ties (above the 0.25-point noise estimate) and leaves cover selection to staff.

The sample shelter CSV lets staff rank listings, tune 80/20 rotation, export EXIF-stripped sponsor cards or `#card=` previews, and save formula-safe CSVs. Previews carry text only and cannot alter payment links.

## Local Malaysian bank reconciliation

A click records intent. In **Verification**, shelters match `SB-` references locally against **Maybank, CIMB, Public Bank, RHB, Hong Leong, or DuitNow merchant** CSVs, handling preamble rows, UTF-8 BOM, comma/semicolon/tab delimiters, and separate debit/credit columns. Debits, withdrawals, zero, and negative rows are excluded. Try the sample Malaysian bank CSV to view matched totals and unresolved entries. Exported JSON omits donor names, IC numbers, and account numbers; shelters retain custody of all funds.

A local file cannot prove bank authenticity. Demo duplicate checks and contribution caps are illustrative; live payouts require independent settlement verification and server-side controls.

## Budget deployment: $0.00 hosting and inference

Supporters see precomputed photo scores so cold loads stay under **500 KB** gzipped. The service worker precaches the shell, 12 portraits, 12 QR SVGs, and the **16.8 KB** (`16,845` B) `MicroTabM-K6` tabular ONNX (under **500 KB** gzipped total) for offline use on weak mobile links. Only Shelter Studio fetches the **9.29 MB** (`9,285,585` B) Apache-2.0 ConvNeXt-Pico model on demand; both ONNX files total **9,302,430 bytes** (**9.30 MB**).

WebAssembly inference (`onnxruntime-web 1.20.1`) averaged **5.74 ms/pet** for `MicroTabM-K6` in Chrome, while warmed ConvNeXt-Pico peaked at **466.2 ms** across 14 portraits at two viewports on one computer (phones may be slower). Photos and statements stay on device.

For 1,000 monthly visits (500 KB uncached core, 60% cached, 25% of uncached opening Studio), origin egress is **1.13 GB**, excluding CDN runtime files. Under illustrative base assumptions (8% handoff, 25% completion, RM 20 gift = RM 400 gross, 2.5% fee, 30 min/week labor at RM 22/hour), net proceeds are **RM 342.33**. Under **Zero-Donation**, optional labor costs **RM 47.67**, while hosting and server inference cost **$0.00**.

## Field test and reproducibility

We emailed 10 Malaysian shelters and 3 Turkish usability partners on 27 December 2026 (`0` bounces, `1` auto-acknowledgement, `0` human replies over holidays; follow-up queued 2 January 2027), and verified 20 more organizations offline for optional Wave 2 (`0` sent yet). No pilot outcomes are claimed. The [14-day pilot protocol](https://github.com/mevlanayalcin/shelterboost-zero-cost/blob/master/writeup/SHELTER_PILOT_PROTOCOL.md) and [5-minute shelter quickstart](https://github.com/mevlanayalcin/shelterboost-zero-cost/blob/master/writeup/SHELTER_QUICKSTART_5MIN.md) document the email-only workflow and commit to publishing null or negative results.

The [Kaggle notebook](https://www.kaggle.com/code/mevlanayaln/shelterboost-zero-cost-grouped-cv-int8-onnx) verifies grouped validation, plots, and ONNX parity alongside saved multimodal results. The [repository](https://github.com/mevlanayalcin/shelterboost-zero-cost) ships the app, tests, and [v2.3.0 report](https://github.com/mevlanayalcin/shelterboost-zero-cost/blob/master/artifacts/deployed_stack_report.json). No competition data or live listings are redistributed. Code is MIT, documentation is CC BY 4.0, and [upstream licenses](https://github.com/mevlanayalcin/shelterboost-zero-cost/blob/master/web/assets/ATTRIBUTION.md) apply to pretrained weights.
