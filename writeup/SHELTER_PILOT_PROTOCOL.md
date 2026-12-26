# SHELTER_PILOT_PROTOCOL.md

**Status:** Pre-registered. No pilot results yet. This is a non-causal 2-week feasibility and randomized-allocation protocol, not a claimed outcome study.

## Scope and timing
Mid-January 2027 outreach to 1 real animal shelter or rescue org in Malaysia or Turkey. Onboarding cutoff: Feb 10, 2027. 14-day pilot completed before Feb 28, 2027. Eligibility: `N >= 20` active unadopted listings. If no shelter completes onboarding, stop and report outreach log; do not substitute another site.

## Design and unit of randomization
14-day pilot. Unit: listing. `1:1` stratified randomization within the shelter, matched by species + age band. Fallback if listing-level assignment is infeasible: alternating weekly promotion slots, pre-assigned before start. Control arm: shelter’s usual featured-pet selection / posting order. Treatment arm: ShelterBoost `intake_only` WASM top-K priority + 25%-per-pet sponsor concentration cap. Log assignment before promotion. No re-randomization.

## Zero-cost, privacy-first workflow
Shelter coordinator runs the static browser URL locally: `https://mevlanayalcin.github.io/shelterboost-zero-cost/`. Pet photos and PII stay on the shelter’s device. Zero API keys. ShelterBoost captures no payment card data. Donations use the shelter’s existing bank/DuitNow/IBAN link with UTM/campaign ref tag for Treatment vs Control.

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
