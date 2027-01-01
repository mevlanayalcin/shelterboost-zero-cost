# ShelterBoost Zero-Cost

Turn a picture of your pet into a matted keepsake card that also introduces a shelter animal. For a rescue with a handful of weekly promotion slots, ShelterBoost ranks which listings risk long waits, compares cover photos locally in WebAssembly, and reconciles campaign references against Malaysian bank or DuitNow CSV statements, with **$0.00** in server hosting or inference cost.

[Try the demo](https://mevlanayalcin.github.io/shelterboost-zero-cost/) · [Kaggle notebook](https://www.kaggle.com/code/mevlanayaln/shelterboost-zero-cost-grouped-cv-int8-onnx) · [5-minute shelter quickstart](writeup/SHELTER_QUICKSTART_5MIN.md) · [Pilot protocol](writeup/SHELTER_PILOT_PROTOCOL.md) · [2:33 walkthrough](media/shelterboost_walkthrough_v2.mp4) · [timed captions](media/walkthrough_v2.srt)

The [v2.3.0 evaluation](artifacts/deployed_stack_report.json) below covers our shipped zero-proxy INT8 `MicroTabM-K6` tabular student (`16.8 KB`) and Apache-2.0 INT8 `ConvNeXt-Pico` vision student (`9.29 MB`, Ironwood job 9401).

## Try it without uploading a file

1. In **Lend Your Spotlight**, click **Try Sample Pet**. Swap paired shelter pets with **Next shelter pet** or **Pair card**, download the EXIF-stripped 1080×1350 PNG, copy the caption, and open **Support** for a demo reference QR and optional monthly `.ics` reminder. All 12 listings are fictional and the demo collects no money.
2. In **Shelter Studio**, click **Try Dim Intake Photo**. Compare the live ConvNeXt-Pico score before and after **Auto-Enhance**. Differences under 1.5 points are treated as ties in the cover picker. Load the sample shelter CSV to try 80/20 discovery rotation, pin/exclude staff overrides, and formula-safe exports.
3. In **Verification**, load the sample Malaysian bank CSV (supporting Maybank, CIMB, Public Bank, RHB, Hong Leong, and DuitNow merchant formats, preamble rows, UTF-8 BOM, comma/semicolon/tab delimiters, and separate debit/credit columns). Inspect matched receipts, excluded debit rows, and unresolved entries, then export JSON totals with zero donor names, IC numbers, or account numbers.
4. In **Science**, inspect the B0–B7 ladder, the 507-shelter SVG chart, and the **Zero-Donation** scenario (where optional staff time still has a cost while server compute stays `$0.00`).

## Which pets would get a spotlight?

For each rescuer with at least five listings (`RescuerID` as shelter proxy), we ranked the top 20% and counted selected pets with no adoption recorded by day 100 (`AdoptionSpeed == 4`). Across **507 groups** and **1,569 slots** (7,924 listings), calibrated browser fusion (B5) selected **556** such pets, compared with **426** under oldest-animal-first ranking.

| Ranking policy | Within-shelter Top-20% precision |
|---|---:|
| Random order (B0) | 19.54% |
| Oldest animal first (B1) | 27.15% |
| Shipped tabular INT8 only (B3) | 33.14% |
| Fusion with 80/20 rotation (expected) | 33.33% |
| **Calibrated browser fusion (B5, INT8+INT8)** | **35.44%** |
| Offline intake multimodal v3 (B6) | 36.71% |

The score-only gain was **+8.29 percentage points** over oldest-animal-first (95% paired cluster-bootstrap CI **+5.09 to +12.26**, winning in **74.24%** of non-tied groups) and **+15.90 points** over random (**+12.64 to +19.38**), calculated before rounding. Under tighter 10% budgets (892 slots), B5 reached **38.90%** (**347/892**, +12.33 pp over age). These are historical rankings; the [14-day pilot protocol](writeup/SHELTER_PILOT_PROTOCOL.md) tests what happens after posts go live.

For the 100-day target, calibrated browser fusion (**B5**) achieved ROC AUC **0.7657**, PR-AUC **0.5600**, Brier **0.1644**, and 10-bin ECE **0.0107**. S4 AUC reached **0.8012** on shelters with 20+ listings and fell to **0.6581** on the 341 listings without photos. The 30-day target scored ROC AUC **0.7101** (Brier **0.2164**, ECE **0.0095**). The offline intake stacker (**B6**) reached strict nested QWK **0.4523** (S4 AUC **0.7893**) across all five speed classes, outperforming the full-listing reference (**0.4507**) using intake-only fields.

Both **B3** (S4 AUC **0.7394**, Brier **0.1733**) and **B5** evaluate exported fold-specific INT8 ONNX graphs (five outer + five inner models) with **zero tabular proxy**. The [writeup](writeup/WRITEUP_DRAFT.md) covers all eight benchmark rows. The [deployment metadata](web/models/shelterboost_meta.json) stores the metrics, fusion coefficients, subgroup analysis, and SHA-256 hashes.

## What the photo tells us

ConvNeXt-Pico predicts Pawpularity (1–100) and 100-day visual wait risk (0–1). Five-fold Spearman correlation was **0.4751** (RMSE 17.76, MAE 12.74) on 9,912 Pawpularity photos. Across the 14,652 photographed adoption listings, 100-day ROC AUC was **0.7249**; B4 adds 341 listings without photos using the training fold’s missing-photo rate (**0.7305**). On 200 held-out samples, FP32 and INT8 agreed closely: Spearman **0.99996** (max diff 0.0110) for `MicroTabM-K6`, and **0.9995** (Pawpularity) / **0.9991** (visual risk) for ConvNeXt-Pico.

Photo scores can still reward poor edits. Blurring 200 real test photos increased average Pawpularity by **+1.1687** points, while enhancing dimmed copies lowered it by **−0.6308** points (versus +0.1287 on 14 synthetic demo portraits). Volunteers inspect both images side by side and choose the cover themselves.

## What runs where

The exported `MicroTabM-K6` student estimates the 100-day target (`AdoptionSpeed == 4`). For the 30-day browser display, tabular log odds shift by the training prevalence offset before fusion, and 100-day risk is capped at 30-day risk. The separate 30-day benchmark above comes from held-out evaluation.

Supporters view precomputed photo scores so a cold load stays **under 500 KB** gzipped. The offline service worker precaches the static shell, preview listings, 12 demo portraits, 12 reference QR SVGs, and the **16,845-byte** (`16.8 KB`, `11.5 KB` gzipped) `MicroTabM-K6` tabular ONNX (under **500 KB** gzipped total) so shelter volunteers stay productive on flaky mobile networks. Only Shelter Studio downloads ONNX Runtime Web and the **9.29 MB** (`9,285,585`-byte) Apache-2.0 ConvNeXt-Pico model on demand; both ONNX files total **9,302,430 bytes** (**9.30 MB**). Browser WebAssembly inference costs **$0.00** in server compute. Photos and bank statements never leave the device.

In local Chrome tests (`onnxruntime-web 1.20.1`), `MicroTabM-K6` ran at **5.74 ms/pet** across all 12 demo listings, and warmed ConvNeXt-Pico measured 274.65 ms median / 442.0 ms max at 1440×900 and 263.4 ms median / 466.2 ms max at 390×844 on one computer (phones may take longer).

We grouped listings by `RescuerID` and 64-bit perceptual hash (Hamming ≤ 8) before splitting both datasets into five folds. The audit found 118 near-duplicate pairs within adoption, 28 within Pawpularity, and 1,688 across datasets, with **zero** rescuer overlaps or cross-fold photo leaks in all three checks. A 29-feature LightGBM check scored 0.7679 AUC on naive folds versus 0.7275 on grouped folds. The static site contains no raw competition data, API keys, or live `petfinder.my` requests.

## Run and verify

From the repository root, start a static server and visit [localhost](http://localhost:8000/):

```bash
python3 -m http.server -d web 8000
```

Run the local hygiene, JavaScript unit test, and notebook AST checks with Python 3 and Node.js 22:

```bash
bash verify.sh --local
```

In an environment with the ML dependencies, use separate output directories for the synthetic self-test, or supply your own authorized dataset paths for a real run:

```bash
python -m pytest -q tests/test_shelterboost.py
python src/shelterboost_pipeline.py --self-test --models-dir /tmp/shelterboost/models --artifacts-dir /tmp/shelterboost/artifacts
python src/shelterboost_pipeline.py --data-dir /path/to/adoption --pawpularity-dir /path/to/pawpularity --models-dir /tmp/shelterboost/real-models --artifacts-dir /tmp/shelterboost/real-artifacts
```

The CPU pipeline trains tabular baselines and exports a lightweight student. The [validation notebook](notebooks/shelterboost_validation_and_onnx.ipynb) distinguishes fresh CPU diagnostics from the saved `v2.3.0` multimodal evaluation and generates benchmark, parity, lift, and cost figures. The full `verify.sh` uses a configured SSH training host and **replaces local model files** with remote self-test outputs.

Code is [MIT](LICENSE). Documentation is CC BY 4.0. See [attribution](web/assets/ATTRIBUTION.md) for model, dataset, and demo asset licenses.
