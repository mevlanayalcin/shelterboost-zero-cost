# ShelterBoost Zero-Cost — Walkthrough (2m 45s / 165s)

**Format:** single screen capture, no music, plain captions, no flashy editing. Cursor moves deliberately. Dense metrics appear as a clean lower-third graphic; spoken captions stay to one crisp sentence per beat.

---

**0:00–0:05 — Live Demo Cold Open**
- **Screen:** Open directly on the loaded **Priority Queue** at `https://mevlanayalcin.github.io/shelterboost-zero-cost/`. Ranked pets visible from `80.2%` down to `9.2%`.
- **Action:** Cursor rests briefly on the top ranked row; no clicking.
- **Caption:** "ShelterBoost runs entirely in the browser — this is the live tool."

**0:05–0:20 — Title & Problem**
- **Screen:** 2–3s title card "ShelterBoost Zero-Cost". Cut to the PetFinder problem line: 14,993 profiles, 5,595 Rescuers.
- **Action:** Return to the live tab.
- **Caption:** "14,993 adoption profiles and 5,595 rescuers — with no cheap offline triage tool, ShelterBoost scores a listing from 29 intake fields, entirely in the browser."

**0:20–0:50 — Tab 2: Intake & Photo Diagnostic**
- **Screen:** Click **Intake & Photo Diagnostic**.
- **Action:** Fill a synthetic listing. Open StateID dropdown, scroll `41324–41415`, pick one. Upload a sample photo → Canvas metrics appear. Run pHash duplicate check → result shown. Point to what-if tips.
- **Caption:** "29 deployable features, browser Canvas photo metrics, a 64-bit DCT pHash duplicate guard at Hamming ≤ 8, and what-if sensitivity tips."

**0:50–1:20 — Tab 1: Priority Queue + WASM Inference**
- **Screen:** Click **Priority Queue**.
- **Action:** Point to ranked `P(wait > 30d)` column. At **0:58** cut to a 3-second pre-captured static screenshot of the Network panel showing the `shelterboost_adoption_int8.onnx` asset at `6,718` bytes loading. Return to live view. Point to the 25%-per-pet sponsor cap. Click a pledge → `SIMULATION` label.
- **Lower-third graphic (shown during this beat):** `ROC-AUC 0.7412` · `Top-20% lift 2.01x` · `Brier 0.1713` · `strict nested QWK 0.3761` · `int8 parity Spearman 0.9992`
- **Caption:** "Ranked by calibrated `P(wait > 30d)` from a 6,718-byte int8 ONNX model running via onnxruntime-web WASM — zero server, sponsor allocation capped at 25% per pet, pledge flow a labeled simulation."

**1:20–1:55 — Tab 3: Anti-Abuse Trust Ledger**
- **Screen:** Click **Anti-Abuse Trust Ledger**.
- **Action:** Submit twice quickly → rate limiter + velocity burst trigger. Re-upload the same photo → pHash `Hamming ≤ 8` rejection. Show daily cap and pool cap counters.
- **Caption:** "Sliding-window rate limiter, velocity burst detector, pHash duplicate rejection, daily and pool caps — client-side checks are demo logic; production payouts require server-side enforcement."

**1:55–2:25 — Tab 4: Costs & Validation**
- **Screen:** Click **Costs & Validation**.
- **Action:** Scroll cost table: $0.00 GPU/server, $0.00 DB, $0.00/mo static; modeled $0.45/mo at 100K users = $0.0045 per 1K. Then scroll to the validation table (`intake_only` vs `full_offline`) and the Pawpularity gate row.
- **Caption:** "Zero marginal cost per 1,000 users, strict nested QWK 0.3761 on intake-only validation, and the Pawpularity ONNX gated off at CV Spearman 0.0297 because we don't ship noise."

**2:25–2:45 — Limitations & Close**
- **Screen:** Scroll to Limitations block; highlight "not causal" line.
- **Action:** Cut to closing title card showing both live URLs: `https://mevlanayalcin.github.io/shelterboost-zero-cost/` and `https://github.com/mevlanayalcin/shelterboost-zero-cost`.
- **Caption:** "The model measures historical association, not causal donation lift; proving lift requires a randomized trial. Code MIT, docs CC BY 4.0, demo listings 100% synthetic."
