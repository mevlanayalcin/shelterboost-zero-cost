# ShelterBoost Zero-Cost v2.0 — Live Walkthrough (160s, ≤165s)

**Format:** single screen capture, no music, plain captions, deliberate cursor, dense metrics as clean lower-thirds, one crisp sentence per beat.

---

**0:00–0:15 — Personal Pet Photo → Keepsake Card → Overlooked Pet**
- **Screen:** Open on the live **Lend Your Spotlight** tab.
- **Action:** Drop a personal pet photo → Canvas renders a 1080×1350 Keepsake Card → the card pairs the pet with an overlooked shelter pet spotlight → click the shelter handoff and **Download `.ics` Monthly Reminder**.
- **Caption:** "Celebrate your pet. Help another get noticed — your pet's card pairs with a shelter animal that needs visibility, with a direct handoff and a monthly reminder."

**0:15–0:35 — What It Is**
- **Screen:** Spotlight gallery + switchable Priority Queue table of 12 synthetic pets, each with a real `.webp` portrait, plain frequency wording, concrete RM care goal, and "Demo campaign · No payment collected."
- **Lower-third:** `3.90 MB browser fusion int8` · `within-shelter Top-20% 33.65%` · `+6.50 pp vs oldest-first` · `+14.12 pp vs random (507 shelters)`
- **Caption:** "A zero-server static app that ranks shelter listings from 29 intake fields and a photo, entirely in the browser — this shipped fusion scores 33.65% Top-20% within-shelter precision across 507 held-out shelters."

**0:35–1:15 — Shelter Studio & Live WASM Vision ONNX**
- **Screen:** Click **Shelter Studio & Photo Coach**.
- **Action:** Load the sample dim intake photo → lazy-load `shelterboost_pawpularity_int8.onnx` (3.89 MB) → show live WASM latency in ms → click **1-Click Conservative Auto-Enhance** → show honest Before vs After ONNX re-score with delta and the `1.5`-pt noise-floor indicator → run pHash duplicate guard → open Batch CSV Triage and score the 20-pet sample → show Fair Spotlight `80/20` board and formula-safe CSV export.
- **Caption:** "The 3.89 MB MobileNetV3-Small vision ONNX runs live in WASM, auto-enhance reports the true re-score delta including negative ones, and the 64-bit DCT pHash guard blocks near-duplicates."

**1:15–1:40 — Local Bank-CSV Reconciliation & Abuse Model**
- **Screen:** Click **Verification & Bank Reconciliation**.
- **Action:** Load the sample bank CSV → match `SB-` reference codes strictly on-device → show Shelter-Confirmed Totals versus Unconfirmed Clicks → export aggregate-only JSON (zero donor PII) → scroll the 8-threat matrix.
- **Caption:** "Receipts, not clicks — the local bank-CSV reconciler matches SB- reference codes on-device, exports aggregate-only totals, and untrusted card hashes can never set a payment destination."

**1:40–2:10 — 507-Shelter Proof & Leakage Evidence**
- **Screen:** Click **Science, Costs & Pilot**.
- **Action:** Scroll the dual-target benchmark table (separate `Speed == 4` and `Speed >= 3` columns) → point at the SVG within-shelter bar chart → highlight the leakage proof (`Naive 0.7679` vs `Grouped 0.7275`, `+0.0404` AUC prevented) → show the offline teacher row.
- **Lower-third:** `Teacher QWK 0.4368` · `AUC 0.7756` · `Top-20% 37.03%` · `20+ pet shelters AUC 0.7711`
- **Caption:** "Naive K-Fold inflates AUC by 0.0404; our grouped RescuerID plus pHash folds do not — and the offline multimodal teacher reaches QWK 0.4368 with Top-20% 37.03%."

**2:10–2:30 — $0.00 Budget Deployment Proof**
- **Screen:** Scroll the cost calculator; cut to a short Network-panel capture showing `<600 KB` cold supporter route, lazy `3.89 MB` vision ONNX, service-worker cache hit on reload.
- **Action:** Toggle **Zero-Donation** scenario → show payment fee line and net shelter proceeds → point to `100 GB/month` GitHub Pages tier with Cloudflare Pages mirror.
- **Caption:** "The supporter route loads under 600 KB, vision ONNX loads on demand and caches in the service worker, hosting stays at zero, and payment fees come off the shelter's own rail — even with zero donations, server cost is zero."

**2:30–2:45 — Limitations & Close**
- **Screen:** Scroll the dedicated Limitations & Live Pilot section; cut to closing card with live URL and repo.
- **Action:** Show both links.
- **Caption:** "The benchmark is observational, not causal; a pre-registered 14-day pilot will publish null results verbatim. Code MIT, docs CC BY 4.0, demo listings 100% synthetic."

**Total runtime:** 160 seconds.
