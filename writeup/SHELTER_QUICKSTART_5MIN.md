# ShelterBoost 5-Minute Weekly Quickstart (Shelter Coordinator Guide)

**App URL:** `https://mevlanayalcin.github.io/shelterboost-zero-cost/`
**Cost:** RM 0 / $0.00 (no login, no API key, no subscription, no platform fee)
**Privacy:** Pet photos, shelter CSVs, and bank statements stay on your device. Donations always go straight to your shelter's own official DuitNow QR or bank account.

---

## Before You Start (1 minute, one time)

1. Open `https://mevlanayalcin.github.io/shelterboost-zero-cost/` in Chrome, Edge, or Safari on a laptop or phone. Once loaded, the core app caches offline in your browser.
2. Keep a simple spreadsheet (CSV) of your active unadopted pets with columns such as `id`, `name`, `species`, `age_months`, `breed`, `color`, `state`, and `description`. Human-readable values (`Dog`, `Cat`, `Mixed Breed`, `Selangor`) map automatically — no numeric codes to memorize.
3. Want to practice first? Open **Shelter Studio & Photo Coach** and click **Load 20-Pet Sample Shelter CSV**.

---

## Your 5-Minute Weekly Routine

### Minute 1 — Score your weekly spotlight list locally
1. Open the **Shelter Studio & Photo Coach** tab.
2. Drop your shelter CSV into **Batch CSV Triage & Campaign Publisher**.
3. The on-device int8 ONNX model scores every pet's estimated long-wait outlook (`>100 days` and `>30 days`) locally in seconds.
4. Set **Spotlight slots** (for example, `5` or `10` weekly posts). By default, 80% of slots focus on highest long-wait risk and 20% rotate through other waiting pets so nobody is permanently hidden.
5. Use **Pin** or **Exclude** to keep staff in full control. **Safety rule:** never delay or reduce veterinary care based on a score.

### Minute 2 — Pick a clear cover photo (optional)
1. In **Cover picker**, drop up to 3 photos of a spotlight pet and click **Run Live Vision ONNX**.
   - First use downloads the `9.29 MB` ConvNeXt-Pico vision model once to your browser cache; photos are never uploaded.
2. Compare the scores and duplicate check (`pHash`). Differences under `1.5` points are treated as ties.
3. Click **Auto-Enhance & 4:5 Crop** if the photo is dim, then **check the pet's face and markings yourself** before saving — a higher score is a hint, never an override of your own eyes.

### Minute 3 — Publish WhatsApp / Instagram sponsor cards
1. On the spotlight board, click **Publish** next to each pet you want to feature this week.
2. Click **Download Sponsor Card PNG** (1080×1350, EXIF metadata stripped) and copy the shareable `#card=` preview link or iframe snippet if you post on a website.
3. Include your shelter's **own official DuitNow QR or bank transfer details** in your WhatsApp/Instagram post, and ask supporters to put the short reference code **`SB-<PETID>-<TAG>`** (for example, `SB-M04-W1`) in the DuitNow / instant-transfer recipient reference field.
   - Note: `#card=` links carry display text only and can never inject or change payment links.

### Minutes 4–5 (End of Week) — Reconcile your bank statement privately
1. Download your weekly statement CSV from **Maybank2u / MAE, CIMB Clicks / BizChannel, Public Bank PBe, RHB, Hong Leong, or DuitNow Merchant** (Turkish usability partners can use bank EFT/IBAN CSV exports).
2. Open the **Verification & Bank Reconciliation** tab and drop the CSV into **Local Bank-Statement CSV Reconciler**.
   - The local parser handles bank metadata preamble rows, comma/semicolon/tab delimiters, `Credit`/`Debit` or `Money In`/`Money Out` columns, `RM`/`MYR` thousands formatting, and `CR`/`DR` markers.
   - Debits, withdrawals, zero, and negative rows are automatically excluded so outflows are never counted as gifts.
3. Review the matched `SB-` rows (each shown with date, reference, tag, and amount only) and click **Download Verified Totals (JSON)** if you want an aggregate report.
   - **Zero donor PII:** donor names, IC numbers, and bank account numbers never enter the result object or exported JSON.

---

## Optional: 14-Day Shelter Pilot (Email-Only, Zero Calls)

If your shelter has at least **20 active unadopted listings** and wants to join the pre-registered 14-day pilot ([`SHELTER_PILOT_PROTOCOL.md`](SHELTER_PILOT_PROTOCOL.md)):

- Split active listings `1:1` by species and age band into **Control** (your usual posting order, e.g. tag `-C`) and **Treatment** (ShelterBoost spotlight order with a 25% per-pet sponsor cap, e.g. tag `-T`).
- Post as usual for 14 days using your own official bank/DuitNow link.
- At day 14, email only the **aggregate** counts (featured slot share for >30-day pets, inquiries per featured listing, confirmed `SB-` totals from your local reconciler, minutes spent, and a `1–5` usability score). No calls, no donor PII, and null or negative results are reported honestly.

---

## Privacy & Custody Checklist

| Item | Where it stays | Notes |
|---|---|---|
| Pet photos & shelter CSV | Your browser / device only | Zero server uploads; EXIF stripped from exported PNGs |
| Bank / DuitNow statement CSV | Your browser session only | Parsed in memory; never transmitted |
| Verified Totals JSON export | Saved locally by you | Aggregate counts & RM totals only — zero donor names or account numbers |
| Donation funds | Your shelter's own bank / DuitNow | ShelterBoost collects RM 0 and never holds custody |
