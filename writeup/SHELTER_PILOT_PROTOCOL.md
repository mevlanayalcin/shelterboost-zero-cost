# SHELTER_PILOT_PROTOCOL.md

**Status:** Active async outreach underway (`2026-12-27`: **13 organizations emailed** — 10 Malaysian shelters/rescues as primary in-distribution partners + 3 Turkish rescues as secondary usability partners; as of `2026-12-31`: `0` bounces, `1` automated acknowledgement, `0` human replies during the year-end / New Year public holiday; one polite follow-up queued for `2027-01-02`). An optional **Wave 2** cohort of **20 additional independent organizations** (15 Malaysian rescues across Penang, Perak, Melaka, Kedah, Selangor, Kuala Lumpur, Johor, and Sabah + 5 Turkish rescue associations across Istanbul, Bursa, and Adana) has been verified directly from each organization's own official public website (`20/20` DNS MX checked, `0` Wave 1 overlap) and staged offline (`0` Wave 2 emails sent yet). No pilot outcomes are claimed. All contacts were sourced strictly from each organization's own public website (zero `petfinder.my` scraping). Private email addresses, correspondence, and donor PII are never committed to this repository.

**Coordinator onboarding guide:** Printable 1-page workflow for shelter volunteers — [`writeup/SHELTER_QUICKSTART_5MIN.md`](SHELTER_QUICKSTART_5MIN.md) (5 minutes/week, zero API keys, local DuitNow / Maybank / CIMB / Public Bank / RHB / Hong Leong CSV reconciliation).

## Outreach Log (Aggregate, Public-Safe)
| Wave | Date (UTC) | Cohort | Sent | Human Replies | Approved Campaigns | Confirmed Contributions | Status / Next Step |
|---|---|---|---:|---:|---:|---:|---|
| Wave 1 | `2026-12-27` | Malaysia (10 shelters across Selangor, PJ, Ipoh, Penang, Johor, Negeri Sembilan, Sarawak, Sabah) | 10 | 0 | 0 | 0 | `0` bounces, `1` auto-ack; polite follow-up queued `2027-01-02` |
| Wave 1 | `2026-12-27` | Turkey (3 secondary usability rescue associations) | 3 | 0 | 0 | 0 | `0` bounces; polite follow-up queued `2027-01-02` |
| Wave 2 (Staged) | `—` | Malaysia (15 shelters across Penang, Perak, Melaka, Kedah, Selangor, KL, Johor, Sabah) + Turkey (5 rescue associations across Istanbul, Bursa, Adana) | 0 | 0 | 0 | 0 | `20/20` website + DNS MX verified offline (`0` sent yet); optional Jan 2027 dispatch if needed |

## Scope and timing
Wave 1 async outreach launched `2026-12-27` to 13 organizations (10 Malaysia primary shelters + 3 Turkey secondary usability partners; 0 replies at send time). Polite follow-up scheduled `2027-01-02`; optional Wave 2 mid-January 2027 if needed. We seek 1 real animal shelter or rescue org in Malaysia or Turkey. Onboarding cutoff: Feb 10, 2027. 14-day pilot completed before Feb 28, 2027. Eligibility: `N >= 20` active unadopted listings. If no shelter completes onboarding, stop and report outreach log; do not substitute another site.

## Design and unit of randomization
14-day pilot. Unit: listing. `1:1` stratified randomization within the shelter, matched by species + age band. Fallback if listing-level assignment is infeasible: alternating weekly promotion slots, pre-assigned before start. Control arm: shelter’s usual featured-pet selection / posting order. Treatment arm: ShelterBoost `intake_only` WASM top-K priority + 25%-per-pet sponsor concentration cap. Log assignment before promotion. No re-randomization.

## Zero-cost, privacy-first workflow
Shelter coordinator runs the static browser URL locally: `https://mevlanayalcin.github.io/shelterboost-zero-cost/` (see the 1-page volunteer guide in [`SHELTER_QUICKSTART_5MIN.md`](SHELTER_QUICKSTART_5MIN.md)). Pet photos and PII stay on the shelter’s device. Zero API keys. ShelterBoost captures no payment card data. Donations use the shelter’s existing bank/DuitNow/IBAN link with `SB-<PETID>-<TAG>` transfer reference codes, reconciled locally in the browser against Maybank, CIMB, Public Bank, RHB, Hong Leong, DuitNow Merchant, or bank EFT/IBAN CSV statements with zero donor PII in exported totals.

## Pre-registered outcomes
Primary, measured over 14 days, never extrapolated:
1. Process fidelity: share of featured promotion budget allocated to pets waiting >30 days.
2. Click-through / inquiry count per featured listing.
3. Gross donations tagged to Treatment vs Control campaign refs.

Secondary / safety guardrail:
- Zero deprioritization of veterinary care.
- Staff time-to-triage `<5 min/week`.
- Staff usability rating `1–5`.

## Analysis and honest reporting
Publish exact sample size, arm counts, null or negative results, and wide confidence intervals verbatim in the Kaggle Writeup. Do not infer causality from pilot data. If no shelter completes onboarding by Feb 10, 2027, publish the outreach log alongside the held-out per-shelter OOF `top-K` paired cluster-bootstrap benchmark; label it benchmark-only.

## Async outreach email template (<=90 words)
Subject: 2-week zero-cost ShelterBoost pilot — async reply only

Hello [Name],

I am testing a free, local-browser pet-promotion tool for shelters. It keeps photos/PII on your device, needs no API keys, and uses your existing donation link with a campaign tag. We ask for one 14-day randomized pilot with >=20 active unadopted listings and under 5 minutes/week staff time. No call or meeting required; reply by email if interested. Details: https://mevlanayalcin.github.io/shelterboost-zero-cost/

Thank you,
[Name]
