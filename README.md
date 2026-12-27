# ShelterBoost Zero-Cost v2.0

**Celebrate your pet. Help another get noticed.** A supporter turns a photo of their own pet into a shareable 1080×1350 keepsake card paired with an overlooked shelter animal. Behind it, a zero-server static app scores shelter listings in the browser with int8 ONNX — no API keys, no scraped listings, no raw Competition Data.

```
src/shelterboost_pipeline.py   grouped-CV training, vision distillation, int8 ONNX export
web/                           static app (onnxruntime-web WASM, Canvas, service worker, zero build step)
web/models/                    shelterboost_meta.json + 6.7 KB tabular int8 + 3.89 MB vision int8
tests/test_shelterboost.py     pytest suite (leakage, metrics, ONNX, security hygiene)
tests/core.test.mjs            node --test suite for the browser core
verify.sh                      the one command that reproduces and checks the shipped artifacts
```

## Shipped Numbers (single source: `web/models/shelterboost_meta.json`)

- **Deployed fusion (`3.90 MB`, tabular int8 + MobileNetV3-Small vision int8):** within-shelter Top-20% **33.65%** across 507 held-out shelters — **+6.50 pp (1.24×)** vs oldest-animal-first, **+14.12 pp (1.72×)** vs random. `Speed == 4` AUC **0.7264**, PR-AUC 0.5081, Brier 0.1747; `Speed >= 3` AUC **0.6810**. Shelters with 20+ listings: AUC **0.7711**.
- **Offline multimodal teacher (Ironwood TPU v7x, SigLIP-SO400M-384 + DINOv2-Large):** strict nested QWK **0.4368**, `Speed == 4` AUC **0.7756**, Top-20% **37.03%**.
- **Leakage proof:** Naive K-Fold AUC **0.7679** vs grouped `RescuerID + pHash` **0.7275** — **+0.0404 AUC inflation prevented**; 0 rescuer overlap, 0 cross-fold pHash pairs, 118 near-duplicate pairs resolved, 1,460 / 9.74% rows scrubbed.

Targets are never mixed: `Speed == 4` (>100 days, 28.0% base) and `Speed >= 3` (>30 days, 49.7% base) are reported in separate columns in every table.

## What it guarantees

**Group isolation.** Pets sharing a `RescuerID` or a near-duplicate photo (`64-bit DCT pHash`, Hamming `<= 8`) are unioned into one component; `StratifiedGroupKFold(5)` splits on those components and audits `group_leak_folds == 0`, `phash_leak_folds == 0`, `cross_fold_phash_pairs == 0`.

**In-fold text scrubber.** A blocklist strips outcome-revealing phrases and an in-fold `TF-IDF (1,2)-gram` filter drops n-grams with `|Pearson corr| > 0.15` against `AdoptionSpeed`. The held-out fold never shapes the vocabulary.

**Two honest feature sets.** `intake_only` excludes post-outcome columns (`Quantity`, `Fee`, `VideoAmt`, `PhotoAmt`); `full_offline` adds them back as an upper bound. Nested threshold optimisation is the honest number.

**Two int8 ONNX students.** The 6.7 KB tabular adoption student (`[1, 29] -> [0, 4]`, parity Spearman 0.9992) and the 3.89 MB MobileNetV3-Small vision student (`[1, 3, 224, 224] -> [pawpularity_1_100, visual_wait_risk_0_1]`, parity Spearman 0.9996) both clear parity and ship enabled. No fallback is presented as a live ONNX score.

## The 4-tab product

1. **Lend Your Spotlight** — Keepsake Studio (Upload or sample photo → Canvas 1080×1350 / 1080×1080 PNG → paired overlooked shelter pet → shelter handoff + `.ics` monthly reminder). All demo campaigns read **"Demo campaign · No payment collected."**
2. **Shelter Studio & Photo Coach** — human-readable breed/color/state form, multi-photo cover picker, live WASM vision ONNX with latency, 1-click conservative auto-enhance with honest before/after re-score and `1.5`-point tie threshold, pHash guard, batch CSV triage with 80/20 fair spotlight allocation and formula-safe export.
3. **Verification & Bank Reconciliation** — local bank/DuitNow CSV matching of `SB-<PETID>-<TAG>` codes into confirmed totals with aggregate-only JSON (zero donor PII), 8-threat model matrix, duplicate/bot/human verification harness.
4. **Science, Costs & Pilot** — dual-target benchmark table, 507-shelter SVG bar chart, leakage proof, subgroup error analysis, photo dose-response, honest cost calculator with Zero-Donation scenario, Limitations & Live Pilot.

## Run it

```bash
python3 -m http.server -d web 8000     # open http://localhost:8000
```

The supporter keepsake route cold-loads at 672 KB (live Chrome CDP measured); the 3.89 MB vision ONNX loads lazily in Shelter Studio and is cached by the service worker. If onnxruntime-web is unreachable the badge switches to `Offline Fallback` and ridge/logistic coefficients from metadata keep the app usable.

```bash
python src/shelterboost_pipeline.py --self-test
python src/shelterboost_pipeline.py --data-dir /path/to/adoption --pawpularity-dir /path/to/pawpularity
```

## Verify

```bash
bash verify.sh
```

Steps: static hygiene (no secrets, no `petfinder.my` scraping), code-only sync, pipeline self-test + export, pytest, model pull-back under 15 MB, `web/models` inventory vs metadata, `node --check`, `node --test`. Exit `0` means every claim in this README ran.

## Limits

Observational, non-causal benchmark; no claim of "boosts adoption by X%". 5-class ordinal QWK retains substantial variance (upper bound 0.4507). Client-side anti-abuse is demonstration logic; production payouts need server enforcement. The pre-registered 14-day pilot (`writeup/SHELTER_PILOT_PROTOCOL.md`) publishes null or negative results verbatim.

## Licence

MIT — see `LICENSE`. Docs CC BY 4.0; upstream model weights keep their licenses (`web/assets/ATTRIBUTION.md`).
