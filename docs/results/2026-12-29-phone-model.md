# The model for the phone

Date: 2026-12-29. Backlog V-47. The [decision](../decisions/2026-12-29-phone-model.md) says why this model is used. **It is a beta, and no result here is a clean exam:** all speakers are from the training half of speechocean762.

## What is published

Model A of the [second model](2026-12-28-second-model.md), the first of its five trained copies. Of the 125 training-half speakers, 25 were never used for it. The other 100 trained it, except a part that chose the thresholds. The base model is `facebook/wav2vec2-lv-60-espeak-cv-ft`, unchanged, with the weights of its matrix products in 8 bits. `flag_at` is 8.308, `refuse_below` is -5.720.

## Does 8-bit cost quality?

The published files, run by `voishy_scoring.phone.Phone`, next to the same copy in 32 bits. These are 500 recordings of the 25 speakers that this copy never heard.

| # | Check | Mark | 32-bit | 8-bit, published |
|---|---|---|---|---|
| 1 | Whole recording against experts | >= 0.70 | 0.713 | 0.711 |
| 2 | Each word against experts | >= 0.50 | 0.647 | 0.642 |
| 6 | Perfect words flagged | <= 0.10 | 0.014 | 0.014 |
| 7 | Flagged words rated low | >= 0.60 | 0.636 | 0.634 |
| 9 | Bad audio refused | >= 0.95 | 0.945 FAIL | 0.946 FAIL |
| 10 | Fall with noise and compression | <= 0.05 | 0.114 FAIL | 0.113 FAIL |
| 15 | Low-rated words caught | >= 0.50 | 0.486 FAIL | 0.480 FAIL |

**8-bit costs at most 0.006.** The limit was 0.02.

**This copy does worse on its 25 speakers than the five copies together on all 125.** Together they reached 0.807 on check 1, 0.050 on check 10 and 0.616 on check 15. With only 25 speakers for each copy, we cannot tell whether this copy is weaker or its speakers are harder. So no other copy was chosen after reading these numbers. In practice: noise makes the scores less reliable, and about half of the badly said words are not marked.

All five copies, each on the speakers it never heard (2,500 recordings), show the same small cost: check 1 is 0.807 and 0.807, check 2 is 0.677 and 0.678, check 15 is 0.616 and 0.616 in 32 and 8 bits.

Checks 3, 4, 5, 8, 11 and 16 were not measured again with 8 bits.

## On a phone

A vivo V2030 (Snapdragon 665, 8 GB, Android 12), ONNX Runtime 1.32, 4 threads, the listening network only:

| | Limit | Measured |
|---|---|---|
| Both networks | 400 MB with the app | 362 MB |
| Recording of 5 seconds | 10 s | 4.7 to 5.3 s |
| Recording of 10.7 seconds | | 10.7 to 12.1 s |
| Loading | | 3.6 s |
| Peak memory | 1.5 GB | 0.52 GB, 0.63 GB for 10.7 seconds |

The rating network takes 1 to 5 ms on a laptop. It was not measured on the phone yet.
