# ShelterBoost Zero-Cost — One-Page MVP Scope, Archive Audit & Rubric Traceability

_Verified 2026-12-23 · Competition: [PetFinder.my - AI Fur Good](https://www.kaggle.com/competitions/petfinder-ai-fur-good) (`$50,000` pure cash, 100-point qualitative rubric, NO hidden leaderboard, deadline `2027-02-28 23:59 UTC`)_

## 1. Nirvana Archive Audit (`petfinder_oof_models_20261223.tar.gz`, 283 KB)
Extracted to `artifacts/nirvana-snapshot-2026-12-23/extracted/` and verified with `onnx.checker` + `onnxruntime` CPU + live Chrome `onnxruntime-web@1.20.1` WASM:

| Artifact | Size | ONNX Input / Output Schema | Real Kaggle CV & Status |
|---|---|---|---|
| `models_real/shelterboost_adoption_int8.onnx` | `6,718 B` | `float_input` `float32[None, 29]` → `variable` `float32[unk__0, 1]` (`ai.onnx` 16 + `ai.onnx.ml` 1) | **SHIPPED (`web/models/`)** · `intake_only` nested QWK `0.3761`, `P(wait>30d)` AUC `0.7412`, Brier `0.1713`; int8 parity `max_abs_diff=0.0307`, Spearman `0.9992` (`parity_ok=true`); Chrome WASM **OK** |
| `artifacts_real/adoption_student_fp32.onnx` | `11,807 B` | `float_input` `float32[None, 29]` → `variable` `float32[None, 1]` | Teacher-distilled fp32 reference twin |
| `artifacts_real/pawpularity_student_int8.onnx` | `4,924 B` | `float_input` `float32[None, 18]` → `variable` `float32[unk__0, 1]` | **GATED OFF** (`pawpularity_onnx_enabled: false`) · Tabular-only CV RMSE `20.624`, Spearman `0.0297`, `parity_ok=false` (`max_abs_diff=0.2203`) |
| `artifacts_real/pawpularity_student_fp32.onnx` | `5,741 B` | `float_input` `float32[None, 18]` → `variable` `float32[None, 1]` | Archive reference only |
| `artifacts_real/oof_{intake,full,y,pawpularity}.npy` | `118K×3 + 78K` | `(14993,)` × 3 + `(9912,)`, `0 NaN` | Grouped `RescuerID+pHash` OOF arrays (`0` leak folds, `1,460` blocklist-scrubbed rows) |

## 2. Verbatim Kaggle Prizes, 100-Point Rubric, Deliverables & Licenses
- **Prizes (`$50,000` cash, Main + Category stackable up to `$25,000`):** Main 1st `$20,000` / 2nd `$10,000` / 3rd `$5,000`; Category Awards (`$5,000` each): **Budget Deployment** (*explicitly cites classical ML, browser ONNX/WebGPU, static hosting*), Community Engagement, Premium Feature.
- **Screening Gate:** Demo video (`<=3 min` YouTube) shortlists **Top 100** first, then `0–4` per category:
  - **Data Science & Modeling — 30%:** ML solves a real part of the product; Notebook shows sound validation, baselines, honest error analysis.
  - **Impact & Viability — 30%:** Viable funding path, realistic sponsor/donor motivation, practical bot/abuse safeguards.
  - **Functionality & User Experience — 20%:** Reliable on fresh unseen inputs, intuitive UX, clean link to Notebook.
  - **Operating Cost & Margin — 10%:** Hosting + inference cost per `1,000` active users vs expected funds raised.
  - **Writeup & Demo Video — 10%:** Clear problem, method, costs, validation, **limitations**, + `<=3 min` video (*flashy editing earns no extra points*).
- **Required Attachments:** Media Gallery (cover + screenshots + `<=3 min` YouTube walkthrough), Public Kaggle Notebook (end-to-end reproducible), Public Project Link (live app online through judging + public GitHub repo), Writeup (`<=1,500` words).
- **Hard Bans & Licenses:** NO scraping/querying live `petfinder.my`; NO physical merch/logistics; NO API keys/passwords in Writeup or attached Notebook; NO raw Competition Data redistribution (Rules `B.4`); winners license code/web under **MIT** and docs under **CC BY 4.0** (Rules `B.5(a)`).

## 3. One-Page MVP Scope (Main Track + Budget Deployment = `$25,000` Target)

### KEEP (Every feature maps 1-to-1 to a rubric row)
| MVP Feature | Primary Rubric Target | Judge-Verifiable Proof |
|---|---|---|
| `shelterboost_adoption_int8.onnx` (`6.7 KB`, 29 `intake_only` features) running in `onnxruntime-web` WASM | Data Science & Modeling (`30%`) + Budget Deployment (`$5K`) | Nested QWK `0.3761`, AUC `0.7412`, Brier `0.1713`, `0` RescuerID+pHash leak folds, live `WASM ONNX` badge, calibrated spread `9.2%–80.2%` |
| Priority Queue + anti-Matthew-effect sponsor allocation (`25%` per-pet cap) + simulated pledge (`SIMULATION` labelled) | Impact & Viability (`30%`) | Interactive pool split favouring long-stayers & unmet medical need vs flat split; zero fake card capture |
| Anti-Abuse Trust Ledger (sliding-window rate limiter, velocity burst, 64-bit DCT `pHash <= 8` duplicate guard, daily/pool caps) | Impact & Viability (`30%`) | One-click human/bot/duplicate tests + structured anomaly audit log + explicit production server-enforcement note |
| Intake & Photo Diagnostic (unseen listing form + Malaysian State dropdown + Canvas composition metrics + `pHash` guard + sensitivity tips) | Functionality & UX (`20%`) | Fresh unseen pet scored live in `<50 ms` WASM, leakage phrases stripped & reported, `0` console errors |
| Static hosting (`$0.00` GPU/DB/inference per `1,000` users) + interactive unit-economics calculator | Operating Cost & Margin (`10%`) | Editable conversion/gift assumptions showing `$0.00` inference cost vs modelled funds raised |
| On-page CV ledger + **Limitations & Non-Causal Scope** section + `<=1,500w` Writeup + `2m 45s` video | Writeup & Demo Video (`10%`) | Matches public Kaggle Notebook verbatim |

### CUT (Explicitly Excluded)
- Signal-less Pawpularity ONNX (`Spearman 0.0297`, `parity_ok=false`) — gated OFF until vision embeddings clear `Spearman >= 0.25` & `parity_ok=true`.
- LLM/API story generators, backend servers/DBs, live `petfinder.my` scraping, real payment/card capture, physical merch, and unrelated Community/Premium track bloat.

## 4. Mandatory Non-Causal Framing & Limitations
- **Association, not causal donation lift:** The model estimates historical PetFinder.my adoption-wait risk from 2019 intake profiles; it does **not** claim or prove a causal `+%` increase in donations or adoption speed (proving lift requires a randomized trial).
- **Simulated fundraising math:** Donor conversion (`6%`) and average gift (`$18`) are transparent, editable scenario assumptions—never presented as measured donation revenue.
- **Client-side abuse demo vs production:** Browser-side guards demonstrate zero-cost UX logic and are bypassable; production payouts require server-side enforcement and payment webhooks.
- **Synthetic demo & regional scope:** All 12 demo listings are fictional; historical Malaysia-only training data must never be used to deprioritize animal care.
