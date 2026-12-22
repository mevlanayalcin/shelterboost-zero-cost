# ShelterBoost Zero-Cost

Client-side adoption triage for small rescues, built for the Kaggle
*PetFinder.my — AI Fur Good* benchmark. An int8 ONNX adoption-speed student maps
an unseen listing to `P(wait > 30 days)` **inside the browser**, alongside a
`[1, 100]` photo score. No server inference, no API keys, no scraped listings.

```
src/shelterboost_pipeline.py   zero-leakage training + distillation + ONNX export
web/                           static app (onnxruntime-web, WASM, zero build step)
tests/test_shelterboost.py     pytest suite (leakage, metrics, ONNX, hygiene)
tests/core.test.mjs            node --test suite for the browser core
verify.sh                      the one command that produces every claim below
```

## What it guarantees

**Group isolation.** Pets sharing a `RescuerID` *or* a near-duplicate photo
(`64-bit DCT pHash`, Hamming `<= 8`) are unioned into one connected component,
and `StratifiedGroupKFold` splits on those components. Every fold is audited and
must report `group_leak_folds == 0` and `phash_leak_folds == 0`.

**In-fold text scrubber.** A blocklist regex strips outcome-revealing phrases,
and a `TF-IDF (1,2)-gram` filter drops every n-gram with `|Pearson corr| > 0.15`
against `AdoptionSpeed`. The filter is refit on each training fold only; the
held-out fold never influences the vocabulary.

**Two honest feature sets.** `intake_only` excludes every post-outcome column
(`Quantity`, `Fee`, `VideoAmt`, `PhotoAmt`); `full_offline` adds them back.
Both are reported side by side with raw, full-OOF-optimised, and strict
nested-OOF QWK.

**Nested threshold optimisation.** Four cut-points are fitted with multi-start
Nelder-Mead + Powell on the four training folds and applied to the fifth. The
nested number is the honest one; the full-OOF number is the optimistic one.

**int8 students.** `Pipeline(StandardScaler, MLPRegressor)` students are exported
with `skl2onnx` (opset 17) and quantised with `quantize_dynamic(..., QInt8,
per_channel=True, reduce_range=True)`. Both files are checked with `onnx.checker`;
the shipped adoption student stays around 7 KB and clears fp32 parity
(`max_abs_diff < 0.05` or `Spearman >= 0.99`).

**Gated vision student.** The Pawpularity head ships only when its int8 file
clears that parity check *and* its CV `Spearman >= 0.25`. Until then the pipeline
sets `pawpularity_onnx_enabled: false`, writes no
`models/shelterboost_pawpularity_int8.onnx`, and `verify.sh` refuses to copy one
into `web/models/`. The Photo Diagnostic then reports the browser-side
composition heuristic, labelled as such, plus counterfactual lift tips and the
64-bit DCT pHash duplicate guard.

## Run it

```bash
python3 -m http.server -d web 8000     # then open http://localhost:8000
```

The app reads `web/models/shelterboost_meta.json` and the ONNX files that
metadata enables, which `verify.sh` copies out of the generated `models/`
directory. If the onnxruntime-web CDN is unreachable the header badge switches to
`Offline Fallback` and predictions use the ridge/logistic coefficients stored in
the metadata, so the app still works offline.

Training and evaluation happen on the host that owns the datasets:

```bash
# deterministic synthetic schema, no data required
python src/shelterboost_pipeline.py --self-test

# real Kaggle CSVs (datasets are never copied into this repository)
python src/shelterboost_pipeline.py \
  --data-dir /path/to/adoption --pawpularity-dir /path/to/pawpularity
```

## Verify

```bash
bash verify.sh
```

Steps: static hygiene (no secrets, no `petfinder.my` scraping), code-only sync to
the dedicated `petfinder-ai-fur-good` training host (never the datasets), pipeline
self-test + int8 export, pytest, pull-back of the `< 15 MB` models, a `web/models`
inventory check against the `pawpularity_onnx_enabled` gate, `node --check`, and
`node --test`. `artifacts/real_baseline_metrics.json` is never overwritten: its
hash is asserted after the pull. An exit code of `0` means every claim in this
README was executed.

## Cost model

Static hosting on GitHub Pages or Cloudflare Pages costs `$0.00/month` below
100K monthly active users and is modelled at `$0.45/month` above that tier.
Inference runs on the visitor's CPU through WASM, so GPU and per-request
inference cost are `$0.00`, and there is no database. The cost calculator in the
app recomputes these numbers from the same formula as
`compute_cost_model`.

## Limits worth stating

The synthetic self-test scores are a harness check, not a leaderboard claim: the
synthetic generator injects a rescue-level effect, a leaky token, and
near-duplicate photos so the leakage machinery is actually exercised. Real-data
numbers come from the Kaggle CSVs on the training host and are written to
`artifacts/baseline_metrics.json`.

The demo listings in `web/data/demo_listings.json` are hand-written fiction.
No real pet names, photos, or rescuer records are included, and the app never
calls a network service other than the onnxruntime-web CDN.

## Licence

MIT — see `LICENSE`.
