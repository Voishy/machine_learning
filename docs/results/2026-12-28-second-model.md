# Second model: results (V-15)

**No setting passes every blocking check, and the stop rule ends the work after round 1.** The beta stays the released scorer. The new model is clearly better than the beta at finding badly said words, but it is not released.

The rules were fixed before the first run, see the [decision](../decisions/2026-12-28-second-model.md).

## Round 1

The phoneme model stays unchanged. Only the small network that rates sounds, words and recordings is trained, in three settings:

- **A**: plain training, the comparison.
- **B**: words the experts rated 6 or less count five times as much.
- **C**: B, plus copies of each recording whose text has one wrong sound.

All 125 training-half speakers are scored, each by a model that never trained on them.

| # | Check | Mark | A | B | C |
|---|---|---|---|---|---|
| 1 | Whole recording against experts | >= 0.70 | 0.807 | 0.803 | 0.813 |
| 2 | Each word against experts | >= 0.50 | 0.677 | 0.675 | 0.642 |
| 3 | Each sound against experts | >= 0.45 | 0.639 | 0.661 | 0.657 |
| 4 | Better than matching_2023 | > 0 | 0.355 | 0.354 | 0.365 |
| 5 | Adults only | >= 0.70 | 0.861 | 0.862 | 0.875 |
| 6 | Perfect words flagged | <= 0.10 | 0.036 | 0.037 | 0.038 |
| 7 | Flagged words rated low | >= 0.60 | 0.627 | 0.631 | 0.604 |
| 8 | Planted mistakes caught | >= 0.90 | 0.383 FAIL | 0.412 FAIL | 0.666 FAIL |
| 9 | Bad audio refused | >= 0.95 | 0.948 FAIL | 0.948 FAIL | 0.948 FAIL |
| 10 | Fall with noise and compression | <= 0.05 | 0.050 | 0.054 FAIL | 0.052 FAIL |
| 11 | Same score on three runs | = 1.0 | 1.000 | 0.950 FAIL | 1.000 |
| 15 | Low-rated words caught | >= 0.50 | 0.616 | 0.634 | 0.594 |
| 16 | Spread of scores | >= 0.50 | 0.814 | 0.801 | 0.845 |

Row 4 shows the low end of the 95% range. Check 11 for B is a fault of the code that scored this round, with differences up to 0.000001. The released rating step, on the same stored sounds, repeated exactly on 200 of 200 recordings.

**Why it stops:** the best setting had to beat A by 0.05 on check 15. B beats it by 0.018, and C is 0.023 below it. Round 2 and the L2-ARCTIC exam did not run. Round 1 used about 0.93 of the 12 GPU hours.

## Next to the beta

The same 25 speakers, whom neither model trained on:

| # | Check | Mark | Beta | A |
|---|---|---|---|---|
| 1 | Whole recording against experts | >= 0.70 | 0.812 | 0.843 |
| 2 | Each word against experts | >= 0.50 | 0.601 | 0.690 |
| 6 | Perfect words flagged | <= 0.10 | 0.012 | 0.036 |
| 7 | Flagged words rated low | >= 0.60 | 0.750 | 0.634 |
| 9 | Bad audio refused | >= 0.95 | 0.954 | 0.945 FAIL |
| 15 | Low-rated words caught | >= 0.50 | 0.370 FAIL | 0.658 |

A finds far more badly said words, and is wrong more often when it flags one. **Part of the gain is only that A flags more easily.** With thresholds picked on these speakers so that check 7 is 0.75 for both, check 15 is 0.380 for the beta and 0.532 for A. So about half of the gain is better listening. The stop rule compares with A, not with the beta, so it does not reward this gain.

## Indonesian and Malay speakers

A small extra test, with its rules written before any scorer ran. Eight Indonesian and three Malay speakers of the [Speech Accent Archive](https://accent.gmu.edu/) have a phonetic transcription. A word counts as "said differently" when its transcription is unlike that of all 67 native English speakers used. The same rule marks 3.9% of the native speakers' own words.

| 759 words, 162 said differently | Beta | A, range of its five models |
|---|---|---|
| Correlation of the word score with the transcription | 0.225 | 0.275 to 0.332 |
| Words flagged | 0 | 4 to 24 |
| Flagged words that were said differently | none flagged | 74% to 100% |
| Words said differently that were flagged | 0% | 3% to 12% |

The gap in correlation is 0.073, with a 95% range of 0.019 to 0.106, so **the training of A is better here too**, on average over its five models. Taken apart:

| | Words said differently | Gap | 95% range |
|---|---|---|---|
| Indonesian, 8 speakers | 135 | 0.075 | 0.014 to 0.102 |
| Malay, 3 speakers | 27 | 0.030 | too few speakers |
| Only words with 2 or more changed sounds | 19 | 0.098 | -0.079 to 0.165, no answer |

Both are weak:

- The beta flagged nothing here, and 6 of 966 words in the [earlier test](2026-12-27-beta.md). Most of these users would get a score but no word to practise.
- "Said differently" is not "said badly". An accent that is easy to understand counts too, so low shares are expected.
- All speakers read the same paragraph.
- One mistake was corrected after scoring. The transcriptions of 7 of the first 74 native speakers were matched to the wrong words. Without them 18 labels changed. The gap was 0.086 before, and the conclusion is the same.

## What this does and does not prove

- These 125 speakers were already used to build the beta. The check results are development results, not a clean exam.
- No clean data supports the expert-rating checks for the new model.
- The closed test half was not used.
- The accuracy of the 0 to 10 scores for Indonesian speakers is still unknown, because nobody rated them on that scale.

## What stays open

- V-15 closes without a full release. A new attempt needs new rules, signed by Nabiel.
- Check 8 is the hardest. Only the copies with a wrong sound moved it much, from 0.383 to 0.666.
- Whether A may replace the beta as a new beta is Nabiel's decision. It has no exam of its own, and it is five models, so one must first be chosen or trained.

## Credits

- Base model: [facebook/wav2vec2-lv-60-espeak-cv-ft](https://huggingface.co/facebook/wav2vec2-lv-60-espeak-cv-ft), Apache 2.0.
- Ratings: [speechocean762](https://www.openslr.org/101), CC BY 4.0, Zhang et al., Interspeech 2021.
- Accent recordings and transcriptions: Speech Accent Archive, Weinberger and Kelley, George Mason University, CC BY-NC-SA 4.0. Used only for this test. None is stored here and none was used for training.
