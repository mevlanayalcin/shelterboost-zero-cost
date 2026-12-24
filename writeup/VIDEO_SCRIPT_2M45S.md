# ShelterBoost Zero-Cost — Walkthrough (2m 45s / 165s)

**Format:** single screen capture, no music, plain captions. Cursor moves deliberately.

---

**0:00–0:20 — Title & Problem**
- **Screen:** Title card "ShelterBoost Zero-Cost". Cut to the PetFinder problem line: 14,993 profiles, 5,595 Rescuers.
- **Action:** Open `[LIVE_DEMO_URL]`; land on tab 1.
- **Caption:** "14,993 adoption profiles. 5,595 rescuers. No cheap offline triage tool. ShelterBoost Zero-Cost scores a listing from 29 intake fields — entirely in the browser."

**0:20–0:55 — Tab 2: Intake & Photo Diagnostic**
- **Screen:** Click **Intake & Photo Diagnostic**.
- **Action:** Fill a synthetic listing. Open StateID dropdown, scroll `41324–41415`, pick one. Upload a sample photo → Canvas metrics appear. Run pHash duplicate check → result shown. Point to what-if tips.
- **Caption:** "29 deployable features — no `Fee`, `Quantity`, `PhotoAmt`, or `VideoAmt`. Browser Canvas photo metrics. 64-bit DCT pHash duplicate guard at Hamming ≤ 8. What-if sensitivity tips."

**0:55–1:30 — Tab 1: Priority Queue + WASM Inference**
- **Screen:** Click **Priority Queue**.
- **Action:** Point to ranked `P(wait > 30d)` column. Open DevTools Network once to show the `6,718`-byte int8 ONNX file loading, then close. Point to the 25%-per-pet sponsor cap. Click a pledge → `SIMULATION` label.
- **Caption:** "Ranked by calibrated `P(wait > 30d)`, ROC-AUC 0.7412, Brier 0.1713. Student model: int8 ONNX, 6,718 bytes, opset 16, parity Spearman 0.9992. Runs via onnxruntime-web WASM — zero server. Sponsor allocation capped at 25% per pet. Pledge flow is a labeled simulation."

**1:30–2:05 — Tab 3: Anti-Abuse Trust Ledger**
- **Screen:** Click **Anti-Abuse Trust Ledger**.
- **Action:** Submit twice quickly → rate limiter + velocity burst trigger. Re-upload the same photo → pHash `Hamming ≤ 8` rejection. Show daily cap and pool cap counters.
- **Caption:** "Sliding-window rate limiter, velocity burst detector, pHash duplicate rejection, daily and pool caps. Note: production payouts require server-side enforcement."

**2:05–2:30 — Tab 4: Costs & Validation**
- **Screen:** Click **Costs & Validation**.
- **Action:** Scroll cost table: $0.00 GPU/server, $0.00 DB, $0.00/mo static; modeled $0.45/mo at 100K users = $0.0045 per 1K. Then scroll to the validation table (`intake_only` vs `full_offline`) and the Pawpularity gate row.
- **Caption:** "Zero marginal cost per 1,000 users. Validation: strict nested QWK 0.3761 on intake-only; 0.3897 on the offline benchmark. Pawpularity ONNX gated OFF — CV Spearman 0.0297, no usable signal; we don't ship noise."

**2:30–2:45 — Limitations & Close**
- **Screen:** Scroll to Limitations block; highlight "not causal" line.
- **Action:** Cut to title card with four URLs.
- **Caption:** "The model measures historical association, not causal donation lift. Proving lift requires a randomized trial. Code MIT, docs CC BY 4.0. Demo listings are 100% synthetic."

---
