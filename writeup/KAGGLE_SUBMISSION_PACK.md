# ShelterBoost submission pack

## Kaggle Writeup

**Title**

ShelterBoost Zero-Cost

**Subtitle**

A keepsake for your pet, a second look for a shelter animal

**Prize tracks**

Main · Budget Deployment · Community Engagement

**Writeup body**

Use [WRITEUP_DRAFT.md](WRITEUP_DRAFT.md) (strictly `<= 1,500` words). Preview the B0–B7 benchmark table and Markdown links after pasting.

**Project links**

- [Live demo](https://mevlanayalcin.github.io/shelterboost-zero-cost/)
- [Source code](https://github.com/mevlanayalcin/shelterboost-zero-cost)
- [Public Kaggle notebook](https://www.kaggle.com/code/mevlanayaln/shelterboost-zero-cost-grouped-cv-int8-onnx)
- [Pilot protocol](https://github.com/mevlanayalcin/shelterboost-zero-cost/blob/master/writeup/SHELTER_PILOT_PROTOCOL.md)
- [5-minute shelter quickstart](https://github.com/mevlanayalcin/shelterboost-zero-cost/blob/master/writeup/SHELTER_QUICKSTART_5MIN.md)
- [v2.3.0 evaluation report](https://github.com/mevlanayalcin/shelterboost-zero-cost/blob/master/artifacts/deployed_stack_report.json)

## Release checks for v2.3.0

Use [artifacts/deployed_stack_report.json](../artifacts/deployed_stack_report.json) (`v2.3.0`, true zero-proxy INT8 `MicroTabM-K6` + INT8 `ConvNeXt-Pico` + `B6` v3 stacker) as the single source of truth for the Writeup, gallery, notebook, and narration.

| Measurement | Result |
|---|---|
| Tabular ONNX (`MicroTabM-K6` UINT8, zero proxy) | 16,845 bytes raw (`11,523` bytes gzipped), SHA-256 `f49ea994f1f73aac…`, `5.74 ms/pet` in Chrome WASM |
| Vision ONNX (`ConvNeXt-Pico` INT8, Apache-2.0) | 9.29 MB (`9,285,585` bytes) on demand in Shelter Studio; SHA-256 `ad1ddc135518f3a1…` |
| Combined ONNX footprint | `9,302,430` bytes (**9.30 MB**, well below the 12 MB cap); cold supporter SW shell `< 500 KB` gzipped |
| Pawpularity, 9,912 images | Spearman `0.4751`, RMSE `17.76`, MAE `12.74` |
| Tabular S4 risk (B3, true exported INT8 ONNX) | ROC AUC `0.7394`, PR-AUC `0.5243`, Brier `0.1733`, S3 AUC `0.6795` |
| 100-day visual risk (B4, INT8 ConvNeXt-Pico) | ROC AUC `0.7249` on 14,652 photos, `0.7305` with missing-photo prior across 14,993 listings |
| Calibrated browser fusion (B5, true INT8+INT8) | S4 ROC AUC `0.7657`, PR-AUC `0.5600`, Brier `0.1644`, ECE `0.0107`; S3 ROC AUC `0.7101`, Brier `0.2164`, ECE `0.0095` |
| Top 20% within 507 rescuer groups (1,569 slots) | `556/1,569` (**35.44%**) vs `426/1,569` (27.15%) oldest-first (**+8.29 pp**, 95% CI `+5.09` to `+12.26`, 74.24% shelter win rate) and `+15.90 pp` vs random (19.54%); 80/20 rotation expected `33.33%` |
| Top 10% within 507 rescuer groups (892 slots) | `347/892` (**38.90%**, **+12.33 pp** vs oldest-first, 95% CI `+8.33` to `+16.71`) |
| Offline intake multimodal v3 (B6) | Strict nested OOF QWK `0.4523`, S4 ROC AUC `0.7893`, Brier `0.1573`, S3 ROC AUC `0.7299` |
| FP32 vs INT8 parity (200 held-out samples) | Tabular Spearman `0.99996` (max diff `0.0110`); Vision Spearman `0.9995` Pawpularity / `0.9991` risk |
| Five-fold zero-leak audit | `0` rescuer overlaps, `0` adoption pHash leaks, `0` Pawpularity pHash leaks, `0` cross-dataset pHash leaks (1,688 pairs pinned) |

Both B3 and B5 are evaluated on exported fold-specific INT8 ONNX graphs with zero tabular proxy. Describe all rankings strictly as historical retrospective evaluations; avoid claims about additional live adoptions or donations.

## Rubric and $5K category track mapping

| Track / Criterion | Evidence in submission |
|---|---|
| Data Science (30%) | Zero-leak `RescuerID` + 64-bit pHash (Hamming ≤ 8) 5-fold CV across both datasets (`0` leaks), true zero-proxy INT8 `MicroTabM-K6` + INT8 `ConvNeXt-Pico` fusion (`0.7657` S4 AUC, `35.44%` WS20, `0.0107` ECE), B6 nested QWK `0.4523`, 200-photo dose-response honesty (`+1.1687` blur warning), subgroup error analysis (`0.8012` on ≥20-pet shelters vs `0.6581` on photo-free listings) |
| Impact & Viability (30%) | Local Malaysian bank/DuitNow CSV reconciler (Maybank, CIMB, Public Bank, RHB, Hong Leong, DuitNow Merchant; preamble rows, credit/debit separation, zero donor PII), 80/20 rotation + pin/exclude staff controls, 5-minute weekly quickstart (`writeup/SHELTER_QUICKSTART_5MIN.md`), Wave 1 async outreach to 13 organizations + 20 verified Wave 2 candidates staged |
| UX & Craft (20%) | Editorial matted Keepsake & Sponsor cards fitting above desktop fold, one-click `Try Sample Pet` + `Pair card` / `Next shelter pet`, mobile `390×844` zero overflow (`>= 44 px` tap targets), dark-mode white QR quiet zone, live WASM score comparison in Shelter Studio, interactive 507-shelter SVG chart |
| **Budget Deployment ($5K)** + Cost/Margin (10%) | `$0.00` hosting and `$0.00` server inference via WebAssembly ONNX (`9.30 MB` combined, `< 500 KB` gzipped offline SW shell, vision model strictly lazy-loaded), `1.13 GB` origin egress per 1,000 visits, transparent RM unit economics including Zero-Donation stress test (`-RM 47.67` optional labor) |
| **Community Engagement ($5K)** + Writeup/Video (10%) | Viral owner-to-shelter keepsake card mechanic (Instagram Stories / WhatsApp 1080×1350 PNG, EXIF stripped, copyable caption, `.ics` monthly reminder, zero login), `<= 1,500`-word zero-slop writeup, 2:33 captioned live walkthrough, reproducible nbformat 4.5 notebook with plots |

## Media gallery and cover image

Use [cover_1600x800.png](../media/cover_1600x800.png) as the Kaggle Writeup cover banner and attach the six refreshed `1600×900` gallery screenshots in order:

| File | Suggested Kaggle gallery caption |
|---|---|
| `media/01_priority_queue_hero.png` | Lend Your Spotlight: matted pet keepsake card paired with a long-waiting shelter animal, fitting above the fold with zero login. |
| `media/02_priority_queue_table.png` | Priority spotlight queue with one-click keepsake pairing, 80/20 discovery rotation, and reference-only support modal. |
| `media/03_intake_diagnostic_results.png` | Shelter Studio: on-demand 9.29 MB ConvNeXt-Pico WASM ONNX scoring and side-by-side Auto-Enhance comparison (1.5-point tie band). |
| `media/04_anti_abuse_ledger.png` | Local Malaysian bank & DuitNow CSV reconciler matching `SB-` references while excluding debits and omitting all donor PII. |
| `media/05_costs_and_validation.png` | Science & Costs: B0–B7 zero-leak benchmark ladder, 507-shelter paired cluster-bootstrap chart, and Zero-Donation unit economics. |
| `media/06_limitations_noncausal.png` | Honest non-causal boundaries, right-censoring disclosure, no-photo subgroup gap, and 14-day pre-registered shelter pilot protocol. |

## YouTube walkthrough (refreshed for v2.3.0)

The [2:33 walkthrough](../media/shelterboost_walkthrough_v2.mp4), [timed English captions](../media/walkthrough_v2.srt), and [recording script](VIDEO_SCRIPT_2M45S.md) are refreshed and synchronized to **v2.3.0** (live Chrome recording of the polished v2.3.0 app + Cartesia Sonic 3.6 Bronwen 1.0× narration, `153.000s`, `1920×1080` H.264 `yuv420p`, `30 fps`, `4,590` frames, `-16.0 LUFS` / `-1.4 dBFS` true peak, `42` synchronized SRT cues).

| Verified cue | v2.3.0 narration and on-screen figures |
|---|---|
| `01:00–01:05` · cue 17 | All 9.29 MB run right here in the browser, using WebAssembly. (`ConvNeXt-Pico` vision ONNX; combined ONNX pair is `9.30 MB` / `9,302,430` bytes) |
| `02:05–02:12` · cues 36–37 | Of those picks, **35.44%** had no adoption recorded by 100 days (`556 of 1,569 slots`). |
| `02:12–02:18` · cue 38 | That’s **8.29 percentage points** above choosing the oldest animals first. |

**Video title**

ShelterBoost Zero-Cost | Give a shelter pet a second look

**Video description and chapters (v2.3.0)**

```text
Bella waits by the door every evening. Her keepsake card introduces another pet who may be waiting months for a home.

Try it with the sample photos. Make a card, compare an intake photo before and after a crop, and match a campaign reference to a sample Malaysian bank statement. Photos and statements stay in your browser. The demo uses fictional listings and collects no money.

With the same 1,569 promotion slots across 507 rescuer groups, our calibrated browser fusion model (true INT8 tabular + INT8 ConvNeXt-Pico) selected 556 pets with no adoption recorded by day 100 (35.44%). Choosing the oldest animals first selected 426 (27.15%), a difference of +8.29 percentage points. This historical comparison cannot tell us whether showing a pet changes adoption or donation outcomes.

00:00 Bella’s story
00:13 Make a keepsake card
00:34 A shelter reference and monthly reminder
00:50 Score a dim intake photo in the browser
01:09 Compare the original and the crop
01:24 Rotate the shelter spotlight
01:34 Match Malaysian bank receipts to campaign references
01:50 Compare rankings across 507 groups
02:19 Zero donations and the proposed pilot

Try ShelterBoost
https://mevlanayalcin.github.io/shelterboost-zero-cost/

See the validation notebook
https://www.kaggle.com/code/mevlanayaln/shelterboost-zero-cost-grouped-cv-int8-onnx

Read the code, 5-minute quickstart, and pilot protocol
https://github.com/mevlanayalcin/shelterboost-zero-cost

English narration generated with Cartesia. Screen recording of the working app.
```

## Coordinator checklist

- [ ] Confirm the intended competition, team, prize tracks (`Main`, `Budget Deployment`, `Community Engagement`), and final Writeup title. Paste [WRITEUP_DRAFT.md](WRITEUP_DRAFT.md) and check word count (`<= 1,500`), links, cover image, gallery screenshots (`01..06`), and table rendering.
- [ ] Upload the refreshed v2.3.0 MP4 (`media/shelterboost_walkthrough_v2.mp4`) and SRT (`media/walkthrough_v2.srt`) to YouTube, confirm playback, sound, chapters, and captions (`35.44%`, `556 of 1,569`, `8.29 percentage points`) in a signed-out window, and paste the watch URL into Kaggle.
- [ ] Push and execute the refreshed `v2.3.0` notebook (`notebooks/shelterboost_validation_and_onnx.ipynb`) on Kaggle, verify all 9 cells + 4 summary plots render cleanly, confirm public access, and verify the matching notebook link.
- [ ] Open the live demo in a fresh desktop (`1440×900`) and mobile (`390×844`) browser. Run both sample photos, the Malaysian bank CSV sample, offline reload, and Zero-Donation. Confirm the demo QR carries only a reference.
- [ ] Verify final commit SHA, GitHub Pages deploy, `bash verify.sh --local`, remote `pytest`, cross-artifact numerical parity, `hackathon-taste-lint` (`0` errors, `0` warnings), `WRITEUP_DRAFT.md <= 1,500` words, and zero competition data or PII in git.
- [ ] Keep pilot outreach separate from pilot results. Verify Wave 1 / Wave 2 counts before publication. The demo collects no money.
- [ ] Freeze the release hash, run the final four-reviewer `frontier-gate` on that release, and submit through `compete-submit` while recording the receipt.
