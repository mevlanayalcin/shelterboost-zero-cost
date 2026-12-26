# Jan 10 Sprint Plan — ShelterBoost Zero-Cost

Status at Hour-0 freeze (2026-12-22): the static app ships and verifies end to end
with `bash verify.sh`. Modelling is deliberately paused until Jan 10 to protect the
zero-cost budget; this file is the contract for what happens when it resumes.

## 1. Official Kaggle data & rules verification

Verified 2026-12-22 against the competition `petfinder-ai-fur-good/data` description
and the official `/rules` page.

| Item | Verdict | What it means for this repo |
| --- | --- | --- |
| `/data` allows PetFinder.my's two earlier Kaggle starter datasets | Allowed | `petfinder-adoption-prediction` (14,993 rows) and `petfinder-pawpularity-score` (9,912 rows) are legitimate training inputs for the `intake_only` and Pawpularity pipelines. |
| `/data` allows public external data and documented synthetic data | Allowed | Supplements must be public, documented, and licence-compatible; synthetic data must state its generator and seed. |
| `/data` forbids scraping live `petfinder.my` | Forbidden | No `requests`/`urlopen`/`fetch`/`curl` call may target the live site. `verify.sh` and `tests/test_shelterboost.py` both grep for it and fail the build. |
| Rules B.4(a-b): non-commercial, competition, or academic use only | Binding | The app must stay a free, non-commercial benchmark artefact; no paid inference, no ad-tech, no resale of derived data. |
| Rules B.4(a-b): raw Competition Data must not be redistributed | Binding | No CSV, image, or archive from either competition may enter git. Enforced by `.gitignore` (`data/`, `*.zip`, `artifacts/`, `/models/`) and by `web/data/demo_listings.json`, which is 100% synthetic. `tests/test_shelterboost.py` asserts no dataset artefact exists anywhere in the tree. |
| Rules B.5(a): winning code and the web app under an OSI-approved licence (MIT) | Binding | `LICENSE` is MIT; `web/` and `src/` are MIT. |
| Rules B.5(a): documentation under CC BY 4.0 | Binding | `README.md`, `spec.md`, this plan, the writeup, and the video script are CC BY 4.0. |
| Rules B.5(a): incompatible-licence inputs and pretrained models are exempt from relicensing | Binding | Any external embedding/extractor that cannot be MIT-licensed keeps its own licence, is credited, and is not relicensed by us. |

## 2. Dedicated Nirvana Labs server

| Field | Value |
| --- | --- |
| Host alias | `ssh petfinder-ai-fur-good` |
| IP | `170.23.67.126` |
| Org / region | BedirAI org, `us-sva-2` |
| Machine | `n1-standard-4`, 4 vCPU / 14 GiB RAM / 91 GiB NVMe |
| Network | `petfinder-vpc` `10.128.161.0/25`, UFW allows `22/tcp` only |
| Cost | `$104.32/mo` (dedicated; replaces the shared `antigravity` box for this project) |
| Workspace | `/home/ubuntu/work/petfinder-ai-fur-good` |
| Python | `/home/ubuntu/work/petfinder-ai-fur-good/.venv/bin/python` |
| Pytest | `/home/ubuntu/work/petfinder-ai-fur-good/.venv/bin/pytest` |

`verify.sh` syncs code only (no datasets), runs the pipeline self-test plus pytest on
this host, and pulls back `models/` and `artifacts/baseline_metrics.json` under 15 MB.
`artifacts/real_baseline_metrics.json` is never overwritten: `verify.sh` hashes it
before the pull and asserts the hash after.

Zero GPU and zero Colab spend before Jan 10. CPU-only work on this box is the only
compute allowed during the freeze.

## 3. Jan 10 return order

Work in this order; do not start a step until the previous one has a recorded result
in `artifacts/`.

1. **Text SVD ablation.** Raise `svd_dims_per_fold` from `4` to `64-128` and rerun the
   grouped CV. Add a leak-masking ablation test that proves the SVD basis is fitted
   strictly inside each fold and that the blocklist scrubber runs before vectorisation.
   Held-out folds are formed on `RescuerID` clusters (plus pHash near-duplicates), so
   no rescuer or near-duplicate photo can straddle train and validation.
2. **Frozen vision embeddings.** Run `DINOv2` and `SigLIP` once over the images and
   cache `.npy` matrices. Budget: `<10 CU` total on a GPU host or Vega A100. These are
   frozen features only, never fine-tuned, and are stored outside git.
3. **Multi-family teacher -> browser ONNX students.** Train `CatBoost + LGBM + XGB +
   SVR/AutoM3L`, distill into the `intake_only` student, and re-enable the Pawpularity
   ONNX **only** when the gate clears: `parity_ok: true` **and** CV `Spearman >= 0.25`.
   Until then `src/shelterboost_pipeline.py` keeps `pawpularity_onnx_enabled: false`,
   writes no `shelterboost_pawpularity_int8.onnx` into `web/models/`, and the Photo
   Diagnostic reports the browser-side composition heuristic.
4. **Ship.** Static deploy on Cloudflare Pages or GitHub Pages, then a 20-input Chrome
   E2E QA pass (`WASM ONNX` badge, zero console errors), a writeup of `<=1,500` words,
   a `2m 45s` captioned YouTube video, and `4/4` on `frontier-gate --pre-sieve
   --discover-all`.

## 4. Hard stop-loss

If nested QWK is still `< 0.41` on **2027-01-31**, freeze modelling immediately and
spend 100% of the remaining hours on product UX, anti-abuse, live deployment, the
video, and the writeup. A shipped, honest 0.41 is worth more than an unshipped 0.46.

## 5. Current shipped artifacts (Hour-0)

- `web/models/shelterboost_adoption_int8.onnx` — parity `max_abs_diff 0.028`,
  `parity_ok: true`.
- `web/models/shelterboost_meta.json` — `pawpularity_onnx_enabled: false`, gate reason
  `int8 parity not cleared; CV Spearman 0.0297 < 0.25`.
## 6. Mid-Jan Pre-Focus Additions (5-Council Note, 2026-12-26)

- **Done (Kaggle Notebook v4, free Kaggle CPU):** Per-shelter (`RescuerID`-separated) fixed-budget `top-K` prioritization + 2,000-resample paired cluster-bootstrap 95% CI across `507` held-out shelters (`>= 5` listings, `7,924 / 14,993` rows):
  - `top_20pct_per_shelter` (`1,569` slots): `33.72%` vs Random `19.54%` (`+14.18 pp`, 95% CI `[+11.07, +17.20]`, lift `1.726x`) and vs Oldest-first `27.34%` (`+6.37 pp`, CI `[+3.15, +9.98]`).
  - `top_2_slots_per_shelter` (`1,014` slots): `33.23%` vs Random `22.66%` (`+10.57 pp`, CI `[+8.38, +12.60]`, lift `1.467x`) and vs Oldest-first `28.70%` (`+4.54 pp`, CI `[+2.27, +6.90]`).
  - `top_3_slots_per_shelter` (`1,521` slots): `31.23%` vs Random `22.66%` (`+8.57 pp`, CI `[+6.84, +10.39]`, lift `1.378x`) and vs Oldest-first `28.60%` (`+2.63 pp`, CI `[+0.85, +4.40]`).
- **Pre-registered 1-Shelter Pilot (`writeup/SHELTER_PILOT_PROTOCOL.md`):** Mid-Jan async email outreach to 1 real rescue/shelter (`N >= 20` active listings, 14-day `1:1` within-shelter stratified randomization, Feb 10 onboarding cutoff, verbatim reporting including null/negative outcomes).
- **Mode:** Stay low-quota `autopilot` until `2027-02-01` auto-focus; final submission strictly via `~/.local/bin/compete-submit`.
