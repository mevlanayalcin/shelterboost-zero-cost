# ShelterBoost Zero-Cost

A rescue can feature only a few pets each week. Which animals are most likely to be waiting months from now? And how can a pet owner help one of them today?

[Open ShelterBoost](https://mevlanayalcin.github.io/shelterboost-zero-cost/) and try the sample pet. A keepsake card pairs your pet with a shelter animal. Share the PNG, copy a caption, or save a monthly reminder. The support panel gives you a reference that a rescue can check against its own bank statement. All 12 demo listings are fictional and the demo collects no money.

## What changes with the same number of slots?

We treated each rescuer with at least five listings as a shelter group and reserved the top 20% of each group for promotion. Across **507 groups**, that gave us **1,569 slots** among **7,924 listings**. We asked how often a selected pet had no adoption recorded by day 100.

- Oldest-animal-first ranking selected **426** such pets (**27.15%**).
- Ranking by the browser model’s score selected **528** (**33.65%**). The difference was **+6.50 percentage points** with a paired 95% bootstrap interval of **+3.29 to +10.21 points**.
- Random selection averaged **19.54%**. The score advantage was **+14.12 points**, calculated before rounding.
- Reserving 20% of slots for rotation brought precision to **31.95%**. A shelter trades some concentration on predicted long waits for a way to give other pets a turn. Staff can pin or exclude listings.

These are historical selection results. They tell us which pets would have appeared in the available slots. They cannot tell us whether a post changed an adoption or generated a donation.

## How we tested the ranking

The adoption data contain 14,993 listings from 5,595 rescuers. We joined listings sharing a `RescuerID` or a near-duplicate photo into connected groups before splitting the data into five folds. A 64-bit perceptual hash with Hamming distance at most 8 identified 118 near-duplicate pairs. No rescuer or detected pair crossed folds. We use rescuer IDs as a proxy because one account need not correspond to a single shelter.

A LightGBM comparison illustrates why grouping matters. The same 100-day task scored AUC **0.7679** on naive folds and **0.7275** on grouped folds, a gap of **0.0404**. The text scrubber flagged 1,460 descriptions (9.74%) for phrases such as “home found”. An additional fold-specific correlation filter removed no further terms. Intake models exclude quantity, fee, video count and photo count, which can change after a listing goes live.

**S4** means no adoption recorded by day 100 (`AdoptionSpeed == 4`, 28.0% prevalence). Later outcomes are unknown. **S3** means no adoption recorded by day 30 (`AdoptionSpeed >= 3`, 49.7%). **WS** measures precision within each shelter’s slot budget, pooled across slots. **QWK** measures agreement across all five speed classes with nested thresholds. A dash means the result was unavailable.

| Row | Model | QWK (nested) | S4 AUC | S4 PR-AUC | S4 Brier | S4 WS Top-20% | S3 AUC | S3 PR-AUC | S3 Brier | S3 WS Top-20% |
|---|---|---|---|---|---|---|---|---|---|---|
| B0 | Random / prevalence | 0.0000 | 0.5000 | 0.2799 | 0.2016 | 19.54% | 0.5000 | 0.4973 | 0.2500 | 45.98% |
| B1 | Oldest-animal-first (`Age`) | — | 0.6424 | 0.3679 | 0.1946 | 27.15% | 0.6046 | 0.5727 | 0.2436 | 53.73% |
| B2 | 5-feature logistic regression | — | 0.6389 | 0.3641 | 0.1956 | 26.83% | 0.6111 | 0.5785 | 0.2424 | 54.56% |
| B3 | Shipped tabular int8 (`6.7 KB`) | — | 0.7056 | 0.4797 | 0.1808 | 32.12% | 0.6665 | 0.6608 | 0.2311 | 60.48% |
| B4 | Shipped vision int8 (`3.89 MB`, photo only) | — | 0.6590 | 0.4245 | 0.1918 | 28.81% | 0.6263 | 0.6087 | 0.2424 | 56.15% |
| **B5** | **Shipped fusion int8 (`3.9 MB`)** | — | **0.7264** | **0.5081** | **0.1747** | **33.65%** | **0.6810** | **0.6747** | **0.2248** | **61.12%** |
| B6 | Offline multimodal teacher (intake + SigLIP + DINOv2) | **0.4368** | 0.7756 | 0.5651 | 0.1620 | 37.03% | 0.7242 | 0.7174 | 0.2122 | 65.01% |
| B7 | Offline full-listing upper bound | **0.4507** | 0.7709 | 0.5554 | 0.1680 | 34.48% | 0.7286 | 0.7207 | 0.2107 | — |

B5 combines tabular and image scores with a calibrated logistic model. A missing photo has its own adjustment, and the estimated 100-day probability cannot exceed the 30-day probability. Expected calibration error across ten bins was 0.0077 for S4 and 0.0079 for S3. S4 AUC was 0.7711 for shelters with at least 20 listings, but just 0.5961 across listings without photos. Staff should review those cases directly.

The browser uses a sigmoid fitted to S4. For S3 it adjusts the tabular log odds using the difference in target prevalence on the log-odds scale. The app labels this an approximation. The S3 benchmark evaluates the separate historical target.

The table reports held-out estimates for the model designs. The final browser files are separate int8 exports. Rank correlation between floating-point and int8 predictions was 0.9992 for the tabular model and 0.9996 for the photo score. The larger SigLIP and DINOv2 teacher runs offline.

## What a volunteer sees

In **Shelter Studio**, try the dim intake photo and select Auto-Enhance. The browser scores the original and edited pixels with MobileNetV3-Small. A lower score remains visible. In a separate check on 14 images, enhancing dimmed photos changed Pawpularity by **−0.512 points** on average. The cover picker treats gaps below 1.5 points as ties. Its score is a cue for human review.

The five-fold Pawpularity rank correlation was 0.0297 for the tabular baseline, 0.3218 for the browser vision student and 0.5182 for the offline teacher. A photo score cannot measure a pet’s suitability for adoption.

For a full intake, the sample shelter CSV shows how to rank listings, adjust the 80/20 rotation and export a card, shared preview link or spreadsheet. Shared previews cannot set payment destinations. The CSV exporter neutralizes spreadsheet formulas.

## What counts as support?

A click records interest. A shelter can match an `SB-` reference against its own bank or DuitNow statement on the device. Try the sample bank CSV to see matched totals and unresolved entries. The JSON export omits donor names and account numbers. The shelter retains custody of funds.

A local file cannot prove that a bank issued it. The demo illustrates duplicate checks and contribution limits. A real payout system would require independent settlement verification and server-side enforcement.

## What it costs

The static app needs no API keys or inference server. Personal photos and statements stay on the device. The supporter view uses precomputed photo scores. Shelter Studio loads both ONNX files on demand, totaling **3,892,889 bytes**. The browser runs inference in WebAssembly.

For 1,000 visits, the calculator budgets 672 KB per uncached supporter view. If 60% of visits are cached and 25% of uncached visits open Studio, the origin serves 400 core loads and 100 model downloads, about **0.66 GB**. This estimate excludes the runtime served by a CDN.

The base example assumes 8% of visitors reach the handoff, 25% of those complete a gift, and the average gift is RM 20. That yields RM 400 gross. A 2.5% fee and 30 minutes of staff time per week at RM 22 per hour leave **RM 342.33**. With no gifts, the same optional labor costs **RM 47.67**. Hosting at demo scale and server inference each cost **$0.00** in both scenarios. The gift rates are illustrative.

## Field test and reproducibility

We emailed 10 Malaysian shelters and rescues and 3 Turkish usability partners on 27 December 2026. We have no pilot outcomes. The [14-day pilot protocol](https://github.com/mevlanayalcin/shelterboost-zero-cost/blob/master/writeup/SHELTER_PILOT_PROTOCOL.md) compares the shelter’s usual posting choices with model-guided promotion. We will report inquiries, tagged contributions and staff workload, including null or negative results.

The [Kaggle notebook](https://www.kaggle.com/code/mevlanayaln/shelterboost-zero-cost-grouped-cv-int8-onnx) separates CPU validation from saved multimodal results. The [repository](https://github.com/mevlanayalcin/shelterboost-zero-cost) includes the static app, test suites, narrated walkthrough and [model metadata](https://github.com/mevlanayalcin/shelterboost-zero-cost/blob/master/web/models/shelterboost_meta.json). No raw competition data or live listings are redistributed. Code is MIT and documentation is CC BY 4.0. [Upstream licenses](https://github.com/mevlanayalcin/shelterboost-zero-cost/blob/master/web/assets/ATTRIBUTION.md) apply to the original weights.
