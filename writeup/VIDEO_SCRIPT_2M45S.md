# ShelterBoost Zero-Cost | Walkthrough

> **Archived v2.1 transcript.** This text matches the existing recording. The model size and ranking results changed in v2.2.0. See the [submission pack](KAGGLE_SUBMISSION_PACK.md) for the replacement figures and cues to record before February 1.

The 2:33 screen recording uses the English narration below at its original pace. The cue sheet follows the chapter starts. Exact speech timings are in [the captions](../media/walkthrough_v2.srt).

## 0:00 · Bella’s evening ritual

*Open on the finished Bella and Biscuit card. Switch templates with the keyboard.*

Every evening, Bella waits by the door. I could post this photo of her and tell you that story. With ShelterBoost, the same post can help a shelter pet get a second look.

## 0:13 · Make the card

*Choose Try Sample Pet and type “Every evening, she waits by the door.” Save the PNG and select Copy Caption.*

Watch what happens when I try the sample photo. I type in Bella’s little ritual, and the card updates as I write. Beside her picture is a pet who might be waiting a long time for a home. I can save the image, copy the caption, and share them together. My photo stays on this device until I share it.

## 0:34 · A supporter’s next step

*Open Support / Share for Biscuit. Show the care goal, download the monthly calendar reminder, and point out the reference-only QR.*

Here’s what a supporter sees. A specific care goal, a reference for the shelter, and a monthly reminder I can add to my calendar. The demo QR code contains only that reference. No money changes hands.

## 0:50 · Choose a cover photo

*Open Shelter Studio and select Try Dim Intake Photo. Let the 3.89 MB vision model run. Show the actual WASM timing for this device.*

Now imagine you’re the volunteer choosing tomorrow’s cover photo. This intake shot is a little dark. One click loads the vision model on demand. All three point eight nine megabytes run right here in the browser, using WebAssembly. You can see how long the score took.

## 1:09 · Compare the edit

*Run Auto-Enhance and compare both cover photos. The 1.5-point rule applies to score changes in either direction.*

Let’s try a gentle adjustment and a tighter crop. The model scores the edited image again. Compare those two numbers. A change under one and a half points is too close to call. The volunteer keeps the final say.

## 1:24.5 · Share the spotlight

*Load the sample intake list and change the discovery rotation offset.*

With a whole intake list, you can reserve some spots for rotation, so the same animals don’t always get the attention.

## 1:34.5 · Check the receipts

*Load the synthetic bank statement. Trace a matched reference, show the unmatched row and export the totals.*

And how do we know what reached the shelter? Here’s a sample bank statement. Watch the reference codes match up. Unmatched entries stay separate. The shelter can export totals without sharing donor names or account numbers.

## 1:50 · Test the ranking

*Show the eight benchmark rows, then the chart for 507 rescuer groups. For the 100-day outcome, the browser approach selected 33.65% long-stay cases against 27.15% by age, a difference of 6.50 percentage points.*

How well does the ranking work? We kept each rescuer and near duplicate photos together when we split the data. Now look at the chart. Across five hundred and seven shelter groups, we picked the top fifth of listings in each group. Of those picks, thirty three point six five percent had no adoption recorded by a hundred days. That’s six and a half percentage points above choosing the oldest animals first.

## 2:19.5 · Count the costs and test the idea

*Choose Zero-Donation. Keep the $0.00 inference cost and staff cost visible. Close on the pilot limitations and demo address.*

Even with zero donations, browser inference costs zero dollars. The next question takes a shelter pilot. Does that extra attention actually help? We’ll publish the results either way.
