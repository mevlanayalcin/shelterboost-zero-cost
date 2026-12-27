# ShelterBoost Zero-Cost

Turn a picture of your pet into a keepsake that also introduces a shelter animal. For a rescuer with a handful of promotion slots, ShelterBoost suggests which listings to feature, compares cover photos, and matches campaign references to a local bank statement.

[Try the demo](https://mevlanayalcin.github.io/shelterboost-zero-cost/) · [Watch the walkthrough](media/shelterboost_walkthrough_v2.mp4) · [Captions](media/walkthrough_v2.srt) · [Kaggle notebook](https://www.kaggle.com/code/mevlanayaln/shelterboost-zero-cost-grouped-cv-int8-onnx)

## Try it without uploading a file

1. In **Lend Your Spotlight**, try the sample pet. Share or download the paired PNG. Open **Support** for a demo reference and optional monthly reminder. All 12 listings are fictional. The demo collects no money.
2. In **Shelter Studio**, try the dim intake photo. Compare the live score before and after Auto-Enhance. A gap under 1.5 points is a tie in the cover picker. Load the sample shelter CSV to try the 80/20 rotation and staff overrides.
3. In **Verification**, load the sample bank CSV. Inspect unmatched rows and export totals without donor names or account numbers.
4. In **Science**, compare the models and try the Zero-Donation scenario. Optional staff time still has a cost.

## Which pets would get a spotlight?

For each rescuer with at least five listings, we ranked the top 20% and checked how many selected pets had no adoption recorded by day 100. We used `RescuerID` as a shelter proxy. Across **507 groups** and **1,569 slots**, browser fusion selected **528** such pets, compared with **426** under oldest-animal-first ranking.

| Ranking policy | Within-shelter Top-20% precision |
|---|---:|
| Random order | 19.54% |
| Oldest animal first | 27.15% |
| Browser fusion with 80/20 rotation | 31.95% |
| Browser fusion by score | **33.65%** |
| Offline multimodal teacher | 37.03% |

The score-only advantage was **+6.50 percentage points** over age order and **+14.12 points** over random, calculated before rounding. These are historical rankings. A [proposed pilot](writeup/SHELTER_PILOT_PROTOCOL.md) would measure what happens after a post goes live.

For the 100-day target, fusion scored ROC AUC **0.7264**, PR-AUC **0.5081** and Brier **0.1747**. The separate 30-day target scored ROC AUC **0.6810**. On the 100-day task, AUC fell to **0.5961** without a photo. The [writeup](writeup/WRITEUP_DRAFT.md) covers all eight rows and the [deployment metadata](web/models/shelterboost_meta.json) contains the scores, calibration coefficients and model hashes.

## What runs where

The exported adoption sigmoid estimates the 100-day target. For the 30-day display, the app shifts tabular log odds by the difference in population log odds before fusion. This is an approximation. The separate 30-day benchmark above comes from held-out evaluation.

The supporter view uses local coefficients and precomputed photo scores. Shelter Studio loads ONNX Runtime Web and two int8 models on demand. The tabular model is **6.7 KB**, the MobileNetV3-Small vision model is **3.89 MB**, and the two files total **3,892,889 bytes**. The browser runs inference in WebAssembly for **$0.00** in server compute. A fallback is labelled separately. Photos and statements stay on the device unless the user explicitly shares an output.

Training groups listings by rescuer and near-duplicate photo before five-fold validation. A LightGBM comparison scored AUC 0.7679 with naive folds and 0.7275 with grouped folds. The offline teacher uses SigLIP and DINOv2 embeddings. The static site contains no raw competition data, API keys or live listing requests.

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
