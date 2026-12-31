# ShelterBoost Zero-Cost

Turn a picture of your pet into a keepsake that also introduces a shelter animal. For a rescuer with a handful of promotion slots, ShelterBoost suggests which listings to feature, compares cover photos, and matches campaign references to a local bank statement.

[Try the demo](https://mevlanayalcin.github.io/shelterboost-zero-cost/) · [Kaggle notebook](https://www.kaggle.com/code/mevlanayaln/shelterboost-zero-cost-grouped-cv-int8-onnx) · [2:33 walkthrough](media/shelterboost_walkthrough_v2.mp4) · [timed captions](media/walkthrough_v2.srt)

The recording and the [v2.2.0 evaluation](artifacts/deployed_stack_report.json) below cover ConvNeXt-Pico from Ironwood job 9401.

## Try it without uploading a file

1. In **Lend Your Spotlight**, try the sample pet. Share or download the paired PNG. Open **Support** for a demo reference and optional monthly reminder. All 12 listings are fictional. The demo collects no money.
2. In **Shelter Studio**, try the dim intake photo. Compare the live score before and after Auto-Enhance. A gap under 1.5 points is a tie in the cover picker. Load the sample shelter CSV to try the 80/20 rotation and staff overrides.
3. In **Verification**, load the sample Malaysian bank CSV. Inspect matched receipts, excluded debit rows, and unresolved rows, then export totals without donor names or account numbers.
4. In **Science**, compare the models and try the Zero-Donation scenario. Optional staff time still has a cost.

## Which pets would get a spotlight?

For each rescuer with at least five listings, we ranked the top 20% and checked how many selected pets had no adoption recorded by day 100. We used `RescuerID` as a shelter proxy. Across **507 groups** and **1,569 slots**, the fusion benchmark selected **552** such pets, compared with **426** under oldest-animal-first ranking.

| Ranking policy | Within-shelter Top-20% precision |
|---|---:|
| Random order | 19.54% |
| Oldest animal first | 27.15% |
| Fusion with 80/20 rotation (expected) | 32.96% |
| Fusion by score | **35.18%** |
| Offline multimodal intake model | 37.22% |

The score-only advantage was **+8.03 percentage points** over age order and **+15.65 points** over random, calculated before rounding. These are historical rankings. A [proposed pilot](writeup/SHELTER_PILOT_PROTOCOL.md) would measure what happens after a post goes live.

For the 100-day target, calibrated fusion (B5) scored ROC AUC **0.7529**, PR-AUC **0.5398** and Brier **0.1682**. Without a photo, AUC fell to **0.6080**. The separate 30-day target scored ROC AUC **0.7064**. The offline intake model (B6) reached nested QWK **0.4396** across the five adoption speed classes.

The tabular benchmark (B3) and B5 use a refitted 32/16-unit network as a proxy for the distilled 48/24-unit tabular model in the browser. Vision scores come from held-out INT8 fold exports. The [writeup](writeup/WRITEUP_DRAFT.md) covers all eight rows. The [deployment metadata](web/models/shelterboost_meta.json) contains the scores, calibration coefficients and model hashes.

## What the photo tells us

ConvNeXt-Pico predicts a photo’s Pawpularity and its visual wait risk. Five-fold Spearman correlation was **0.4751** on 9,912 Pawpularity photos. For the 14,652 adoption listings with photos, 100-day ROC AUC was **0.7249**. B4 includes 341 more listings using a missing-photo prior, giving **0.7305** across all 14,993 listings. On 200 held-out photos, FP32 and INT8 rankings agreed closely (Spearman **0.9995** for Pawpularity and **0.9991** for risk).

The photo score can reward a poor edit. Blurring 200 real test images increased average Pawpularity by 1.1687 points. Enhancing dimmed copies lowered it by 0.6308 points. The same enhancement raised the average by 0.1287 points on 14 synthetic demo portraits. Volunteers can inspect both versions and choose the cover themselves.

## What runs where

The exported adoption sigmoid estimates the 100-day target. For the 30-day display, the app shifts tabular log odds by the difference in population log odds before fusion. This is an approximation. The separate 30-day benchmark above comes from held-out evaluation.

The supporter view uses local coefficients and precomputed photo scores to keep a compressed first-load shell **under 500 KB**. Only Shelter Studio loads ONNX Runtime Web and the INT8 models on demand. ConvNeXt-Pico (Apache-2.0) is **9.29 MB** (9,285,585 bytes). With the 6,718-byte adoption model, both files total **9,292,303 bytes** (about **9.3 MB**). The browser runs inference in WebAssembly for **$0.00** in server compute. A fallback is labelled separately. Photos and statements stay on the device unless the user explicitly shares an output.

We timed the warmed vision model on 14 demo portraits per viewport in local Chrome using ONNX Runtime Web 1.20.1. The integrated app measured 274.65 ms median and 442.0 ms maximum at 1440×900, and 263.4 ms median and 466.2 ms maximum at 390×844. The cold supporter document and page resources transferred 469,687 bytes in an uncompressed local test before service-worker warmup; the compressed offline shell is tested below 500,000 bytes. Both timing runs used the same computer. Phones may take longer.

We grouped listings by rescuer and near-duplicate photo before splitting both datasets into five folds. The perceptual hash audit found 1,688 cross-dataset pairs at Hamming distance ≤8. **Zero** rescuer overlaps or detected photo pairs crossed folds, within either dataset or between them. A LightGBM comparison scored AUC 0.7679 with naive folds and 0.7275 with grouped folds. The offline model uses SigLIP and DINOv2 embeddings. The static site contains no raw competition data, API keys or live listing requests.

## Run and verify

From the repository root, start a static server and visit [localhost](http://localhost:8000/).

```bash
python3 -m http.server -d web 8000
```

Run the local asset, JavaScript and notebook checks with Python 3 and Node.js 22.

```bash
bash verify.sh --local
```

In an environment with the ML dependencies, use separate output directories for the synthetic self-test. For a real training run, supply your own authorized dataset paths.

```bash
python -m pytest -q tests/test_shelterboost.py
python src/shelterboost_pipeline.py --self-test --models-dir /tmp/shelterboost/models --artifacts-dir /tmp/shelterboost/artifacts
python src/shelterboost_pipeline.py --data-dir /path/to/adoption --pawpularity-dir /path/to/pawpularity --models-dir /tmp/shelterboost/real-models --artifacts-dir /tmp/shelterboost/real-artifacts
```

The CPU pipeline trains tabular baselines and exports a student. The [notebook](notebooks/shelterboost_validation_and_onnx.ipynb) distinguishes fresh runs from the saved multimodal evaluation. The full `verify.sh` also uses a configured SSH training host and **replaces local model files** with remote self-test outputs.

Code is [MIT](LICENSE). Documentation is CC BY 4.0. See [attribution](web/assets/ATTRIBUTION.md) for model, dataset and demo asset licenses.
