# ShelterBoost Zero-Cost

A rescue has five posts to fill this week and dozens of pets to choose from. Which pets risk waiting months for a home? How can a pet owner lend one of them an audience?

[Open ShelterBoost](https://mevlanayalcin.github.io/shelterboost-zero-cost/) and try the sample pet. A keepsake card pairs your pet with a shelter animal. Share the PNG, copy a caption, or save a monthly reminder. The support panel gives you a reference that a rescue can check against its own bank statement. All 12 demo listings are fictional and the demo collects no money.

## Who gets a spotlight?

We included rescuers with at least five listings and reserved the top 20% of each rescuer’s listings for promotion. Across **507 groups**, that gave us **1,569 slots** among **7,924 listings**. We counted selected pets with no adoption recorded by day 100.

- Choosing the oldest animals first selected **426** such pets (**27.15%**).
- Ranking by calibrated fusion selected **552** (**35.18%**). That’s **126 more pets** in the same slots, a gain of **8.03 percentage points**. The paired 95% bootstrap interval across rescuer groups was **+4.81 to +11.85 points**.
- Random selection averaged **19.54%**. The score advantage was **+15.65 points**, calculated before rounding.
- Reserving roughly 20% of slots for rotation reduced expected precision to **32.96%**. More pets get a turn. Staff can pin or exclude listings.

These historical rankings tell us who would have appeared. Only a field test can tell us whether a post changes adoptions or donations.

## How we tested the ranking

The adoption data contain 14,993 listings from 5,595 rescuers. We used `RescuerID` as a proxy for a shelter. We assigned each rescuer and each connected group of similar photos to a single fold out of five. At Hamming distance ≤8, perceptual hashes identified 118 pairs within adoption, 28 within Pawpularity and 1,688 between datasets. The audit found **0 rescuer overlaps** and **0 cross-fold pHash leaks** in all three comparisons, including cross-dataset matches.

A LightGBM comparison illustrates why grouping matters. The same 100-day task scored AUC **0.7679** on naive folds and **0.7275** on grouped folds. We scrubbed outcome clues such as “home found” from descriptions and excluded quantity, fee, video count and photo count from intake features.

**S4** means no adoption recorded by day 100 (`AdoptionSpeed == 4`, 28.0% prevalence). Later outcomes are unknown. **S3** means no adoption recorded by day 30 (`AdoptionSpeed >= 3`, 49.7%). **WS** measures precision within each shelter’s slot budget, pooled across slots. **QWK** measures agreement across five speed classes with nested thresholds. A dash indicates an unavailable result.

| Row | Model | QWK (nested) | S4 AUC | S4 PR-AUC | S4 Brier | S4 WS Top-20% | S3 AUC | S3 PR-AUC | S3 Brier | S3 WS Top-20% |
|---|---|---|---|---|---|---|---|---|---|---|
| B0 | Random / prevalence | 0.0000 | 0.5000 | 0.2799 | 0.2016 | 19.54% | 0.5000 | 0.4973 | 0.2500 | 45.98% |
| B1 | Oldest animal first | — | 0.6424 | 0.3679 | 0.1946 | 27.15% | 0.6046 | 0.5727 | 0.2436 | 53.73% |
| B2 | 5-feature logistic regression | — | 0.6389 | 0.3641 | 0.1956 | 26.83% | 0.6111 | 0.5785 | 0.2424 | 54.56% |
| B3 | Tabular proxy | — | 0.7056 | 0.4797 | 0.1808 | 32.12% | 0.6665 | 0.6609 | 0.2351 | 60.55% |
| B4 | INT8 vision with missing-photo prior | — | 0.7305 | 0.5052 | 0.1749 | 32.95% | 0.6865 | 0.6741 | 0.2239 | 60.23% |
| **B5** | **Calibrated fusion** | — | **0.7529** | **0.5398** | **0.1682** | **35.18%** | **0.7064** | **0.7002** | **0.2177** | **63.42%** |
| B6 | Offline intake with text, SigLIP, DINOv2 and student | **0.4396** | 0.7684 | 0.5574 | 0.1644 | 37.22% | 0.7193 | 0.7150 | 0.2138 | 65.01% |
| B7 | Offline full listing | **0.4507** | 0.7709 | 0.5554 | 0.1680 | 34.48% | 0.7286 | 0.7207 | 0.2107 | — |

B3 and B5 use a 32/16-unit tabular network refitted on observed labels as a proxy for the browser’s distilled 48/24-unit model. Vision uses held-out INT8 fold exports. We fitted each fusion calibrator on a separate inner fold, keeping the evaluation fold out of training and calibration. Using browser preprocessing in a sensitivity check gave B5 S4 AUC **0.7514**.

B5 combines tabular and image log odds, adjusts for missing photos and caps 100-day risk at 30-day risk. The browser approximates the 30-day tabular input by shifting the 100-day log odds for the difference in prevalence. Ten-bin calibration error was 0.0086 for S4 and 0.0127 for S3. S4 AUC reached 0.7889 in groups with at least 20 listings but fell to 0.6080 across 341 listings without photos. Staff should review those cases directly.

## What a volunteer sees

Try the dim intake photo in **Shelter Studio** and select Auto-Enhance. In our Chrome test, ConvNeXt-Pico scored the original **32.6** and the edit **34.5** out of 100. Across 9,912 Pawpularity photos, five-fold Spearman correlation was **0.4751** (RMSE 17.76, MAE 12.74). On the 14,652 adoption listings with photos, visual wait risk alone scored **0.7249** S4 ROC AUC. B4 assigns listings without photos the observed long-wait rate for similar missing-photo cases in the training fold.

On 200 held-out photos, FP32 and INT8 scores had Spearman correlations of **0.9995** for Pawpularity and **0.9991** for risk. The largest absolute differences were 1.343 points and 0.0282 respectively.

The score can reward a poor edit. Blurring 200 real test photos raised Pawpularity by 1.1687 points on average. Enhancing dimmed copies lowered it by 0.6308 points. The same enhancement raised it by 0.1287 points on 14 synthetic demo portraits. The cover picker treats gaps below 1.5 points as ties, a conservative margin above the 0.25-point estimate from small brightness changes. Volunteers choose the cover.

The sample shelter CSV lets staff rank listings, adjust rotation and export a card, shared preview or spreadsheet. Previews cannot set payment destinations. The exporter neutralizes spreadsheet formulas.

## What counts as support?

A click records interest. A shelter can match an `SB-` reference against its own Maybank, CIMB, Public Bank, RHB, Hong Leong, or DuitNow merchant statement on the device, including files with preamble rows and separate debit/credit columns. Debit, withdrawal, zero, and negative rows are excluded. Try the sample Malaysian bank CSV to see matched totals and unresolved entries. The JSON export omits donor names and account numbers. The shelter retains custody of funds.

A local file cannot prove that a bank issued it. The demo illustrates duplicate checks and contribution limits. A real payout system would require independent settlement verification and server-side enforcement.

## What it costs

Supporters see precomputed photo scores. Only Shelter Studio loads the **9.29 MB** ConvNeXt-Pico model (Apache-2.0) on demand. Both ONNX files together total **9,292,303 bytes**. Inference runs in WebAssembly. In the integrated app’s local Chrome test, the slowest warmed inference took 466.2 ms across 14 portraits at each of two viewport sizes on one computer. Photos and statements stay on the device.

For 1,000 visits, the calculator budgets 500 KB per uncached supporter view. With 60% cached and 25% of uncached visitors using Studio, the origin serves 400 core loads and 100 model downloads, about **1.13 GB**. This excludes the runtime served by a CDN.

Assume 8% reach the handoff, 25% of those complete a gift, and the average gift is RM 20. That yields RM 400 gross. A 2.5% fee and 30 minutes of staff time per week at RM 22 per hour leave **RM 342.33**. With no gifts, optional labor costs **RM 47.67**. Demo hosting and server inference each cost **$0.00**. The gift rates are illustrative.

## Field test and reproducibility

We emailed 10 Malaysian shelters and rescues and 3 Turkish usability partners on 27 December 2026. We have no pilot outcomes. The [14-day pilot protocol](https://github.com/mevlanayalcin/shelterboost-zero-cost/blob/master/writeup/SHELTER_PILOT_PROTOCOL.md) compares usual posting choices with model-guided promotion. We will report inquiries, tagged contributions and staff workload, including null or negative results.

The [Kaggle notebook](https://www.kaggle.com/code/mevlanayaln/shelterboost-zero-cost-grouped-cv-int8-onnx) separates CPU validation from saved multimodal results. The [repository](https://github.com/mevlanayalcin/shelterboost-zero-cost) includes the static app, tests and [Ironwood job 9401 report](https://github.com/mevlanayalcin/shelterboost-zero-cost/blob/master/artifacts/deployed_stack_report.json). No raw competition data or live listings are redistributed. Code is MIT and documentation is CC BY 4.0. [Upstream licenses](https://github.com/mevlanayalcin/shelterboost-zero-cost/blob/master/web/assets/ATTRIBUTION.md) apply to the original weights.
