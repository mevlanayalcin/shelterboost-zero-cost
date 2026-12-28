# ShelterBoost submission pack

## Kaggle Writeup

**Title**

ShelterBoost Zero-Cost

**Subtitle**

A keepsake for your pet, a second look for a shelter animal

**Prize tracks**

Main · Budget Deployment · Community Engagement

**Writeup body**

Use [WRITEUP_DRAFT.md](WRITEUP_DRAFT.md). Preview the benchmark table after pasting.

**Project links**

- [Live demo](https://mevlanayalcin.github.io/shelterboost-zero-cost/)
- [Source code](https://github.com/mevlanayalcin/shelterboost-zero-cost)
- [Public Kaggle notebook](https://www.kaggle.com/code/mevlanayaln/shelterboost-zero-cost-grouped-cv-int8-onnx)
- [Pilot protocol](https://github.com/mevlanayalcin/shelterboost-zero-cost/blob/master/writeup/SHELTER_PILOT_PROTOCOL.md)

## Release checks for v2.2.0

Use [Ironwood job 9401](../artifacts/deployed_stack_report.json) for the figures in the Writeup, gallery and narration.

| Measurement | Result |
|---|---|
| ConvNeXt-Pico INT8, Apache-2.0 | 9.29 MB on demand in Shelter Studio, 9,292,303 bytes together with the adoption model |
| Pawpularity, 9,912 images | Spearman 0.4751, RMSE 17.76, MAE 12.74 |
| 100-day visual risk | ROC AUC 0.7249 on 14,652 photos, 0.7305 with the missing-photo prior across 14,993 listings (B4) |
| Calibrated fusion benchmark (B5) | 100-day ROC AUC 0.7529, PR-AUC 0.5398, Brier 0.1682, 30-day ROC AUC 0.7064 |
| Top 20% within 507 groups | 552/1,569 (35.18%) vs 426/1,569 (27.15%) by age, a gain of 8.03 percentage points |
| Offline intake (B6) | Nested QWK 0.4396 |
| FP32 and INT8 agreement on 200 photos | Spearman 0.9995 for Pawpularity, 0.9991 for risk |
| Five-fold audit | 0 rescuer overlaps and 0 detected pHash leaks within or between datasets |

B5 uses a fold-refitted tabular proxy and INT8 vision. Describe these as historical rankings. Avoid claims about additional adoptions or donations.

## YouTube

**Hold the upload until the video is refreshed.** The [2:33 walkthrough](../media/shelterboost_walkthrough_v2.mp4), [timed English captions](../media/walkthrough_v2.srt) and [recording script](VIDEO_SCRIPT_2M45S.md) still use **v2.1** figures. Before the February 1 submission, record the updated Studio and Science screens, replace the voiceover, then retime the captions and chapters.

| Existing cue | v2.1 narration | v2.2.0 replacement |
|---|---|---|
| 00:59–01:05 · 17 | 3.89 MB | Shelter Studio downloads the 9.29 MB model when I need it. |
| 02:05–02:13 · 36–37 | 33.65% | Of those picks, 35.18% had no adoption recorded by day 100. |
| 02:13–02:18 · 38 | 6.50 percentage points | That’s 8.03 percentage points above choosing the oldest animals first. |

Use [the cover image](../media/cover_1600x800.png) for the Kaggle Writeup. The description below is for the revised recording.

**Video title**

ShelterBoost Zero-Cost | Give a shelter pet a second look

**Video description and chapters**

```text
Bella waits by the door every evening. Her keepsake card introduces another pet who may be waiting months for a home.

Try it with the sample photos. Make a card, compare an intake photo before and after a crop, and match a campaign reference to a sample bank statement. Photos and statements stay in your browser. The demo uses fictional listings and collects no money.

With the same 1,569 promotion slots across 507 rescuer groups, the calibrated fusion benchmark selected 552 pets with no adoption recorded by day 100. Choosing the oldest animals first selected 426. This historical comparison cannot tell us whether showing a pet changes adoption or donation outcomes.

00:00 Bella’s story
00:13 Make a keepsake card
00:34 A shelter reference and monthly reminder
00:50 Score a dim intake photo in the browser
01:09 Compare the original and the crop
01:24 Rotate the shelter spotlight
01:34 Match bank receipts to campaign references
01:50 Compare rankings across 507 groups
02:19 Zero donations and the proposed pilot

Try ShelterBoost
https://mevlanayalcin.github.io/shelterboost-zero-cost/

See the validation notebook
https://www.kaggle.com/code/mevlanayaln/shelterboost-zero-cost-grouped-cv-int8-onnx

Read the code and pilot protocol
https://github.com/mevlanayalcin/shelterboost-zero-cost

English narration generated with Cartesia. Screen recording of the working app.
```

## Coordinator checklist

- [ ] Confirm the intended competition, team, prize tracks and final Writeup title. Paste the body and check the word limit, links, cover and table rendering.
- [ ] Check the refreshed voiceover, on-screen figures and captions against the table above. Upload the revised MP4 and SRT to YouTube. Check playback, sound, chapters, captions and access in a signed-out window. Paste the resulting watch URL into Kaggle.
- [ ] Compare the public notebook with the repository copy. Publish and complete the revised notebook if it is the version being entered. Confirm public access and use the matching notebook link.
- [ ] Open the live demo in a fresh mobile and desktop browser. Run both sample photos, the bank sample and Zero-Donation. Confirm the demo QR carries only a reference.
- [ ] Check the final commit, Pages deployment, local verification, remote Python tests and cross-artifact metrics. Recheck the 1,500-word limit, media duration and competition data exclusions after any edit.
- [ ] Keep pilot outreach separate from pilot results. Verify current status before publication. The demo accepts no payments.
- [ ] Freeze the release hash, run the final four-reviewer frontier gate on that release and retain all four approvals. The coordinator submits through the competition workflow and records the receipt.
