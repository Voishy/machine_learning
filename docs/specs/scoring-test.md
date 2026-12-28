# Spec: scoring test

Backlog item: V-11. Status: approved at gate G1, see [the decision](../decisions/2026-12-27-g1.md).

## Why

The 2023 app compared words from speech-to-text with a fixed paragraph. It did not measure pronunciation. In a check of that matching logic, a perfect reading scored 61% to 69% when the transcript had no punctuation.

This test shows, without a person in the loop, whether a new scoring method agrees with human experts and beats the 2023 method.

## What it does

One command:

1. Downloads the speechocean762 dataset and checks the files. The dataset is never committed to this repo.
2. Scores each recording with the chosen method.
3. Compares the scores with the expert ratings.
4. Applies the pass marks below.
5. Saves a report as Markdown and JSON.
6. Ends with success if every blocking check passes, and with an error if any check fails.

## Scoring methods

Every method has the same interface: a recording and the expected text go in. A score for the recording, each word and each sound comes out. A method may leave out a level that it cannot measure.

| Method | Purpose |
|---|---|
| `fake` | Fixed scores, to test the test itself |
| `matching_2023` | The 2023 word matching, copied exactly. The dataset's all-capitals text is changed to sentence case first |
| `phoneme` | The new method. It is chosen in V-12 and built in V-13 |

The 2023 app used the speech-to-text service on the phone, which cannot run here. An open speech-to-text model takes its place. The report must state this.

## Pass marks

Correlation means Pearson correlation. The marks are stored in one file, `rubric.json`.

| # | Check | Pass mark |
|---|---|---|
| 1 | Whole recording against experts | 0.70 or more |
| 2 | Each word against experts | 0.50 or more |
| 3 | Each sound against experts | 0.45 or more |
| 4 | Better than `matching_2023` on check 1 | 95% confidence range of the difference is above zero, resampled by speaker |
| 5 | Check 1 for adults only | 0.70 or more |
| 6 | Words rated perfect by experts but flagged | 10% or less |
| 7 | Flagged words that also have a low expert rating | 60% or more |
| 8 | Planted one-sound mistakes caught, while the same recordings are accepted with the right word. Each word pair is tested in both directions with equal weight | 90% or more |
| 9 | Silence, noise, cut audio or wrong text refused | 95% or more |
| 10 | Fall in check 1 with noise and compression added | 0.05 or less |
| 11 | Same input gives the same score, three runs | 100% |
| 15 | Words with a low expert rating that are flagged. Words in refused recordings count as missed | 50% or more |
| 16 | Spread of the method's recording scores, divided by the spread of the expert scores | 0.50 or more |

Speed and cost (rubric checks 12 and 13) need the real server. They belong to V-18. The report on Indonesian speakers (check 14) never blocks a release and comes after V-13.

## Rules

- Tune only on the training half. Split it by speaker, so no speaker is in both the tuning and the validation part.
- The test half was used once, for the beta, on 2026-12-27. It is closed. A second model is judged by [other rules](../decisions/2026-12-28-second-model.md).
- Fix the pass marks, and the meaning of "flagged" and "low rating", before the first test-half run. Record any later change with its date and reason.
- Pull requests run a small fixed sample of the training half. The release run of the beta used the full test half.
- A failed release run publishes nothing, with one exception (gate G1, 2026-12-27): a method may be published as a pre-release named beta, together with its full report and its failed checks. `v1.0.0` still needs every blocking check.

## Out of scope

- The phoneme model itself (V-12 and V-13)
- The server and the Android app
- Training on recordings from users

## Done when

- `fake` with scores equal to the expert ratings passes checks 1 to 3, and `fake` with random scores fails them.
- `matching_2023` runs on the fixed sample and gives a report.
- Tests cover every metric with small examples worked out by hand.
- The checks run on GitHub for each pull request, with no manual step.

## Known limits

- The rated speakers all have Mandarin as their first language, and about half are children. A pass does not prove accuracy for Indonesian speakers.
- The dataset holds short read sentences. Voishy uses longer passages.
- Checks 5 to 10, 15 and 16 use our own targets, not published standards.
- Check 8 gives 50% at most to a method that looks at the single word. A method that reads the whole sentence gets more without listening: a simple count of neighbouring words got 51%, a strong language model about 83%, and a list of the dataset's sentences got 100%. A pass is therefore no proof of listening on its own. Check 9 adds to it: a method that ignores the audio treats silence and noise like a good recording, so it cannot pass both check 9 and check 1.
- The word pairs of check 8 are pairs that a simple count of neighbouring words does not give away, such as "he" and "she". They are less common, so a small set of recordings gives "not measured". Learner confusions such as "see" and "she" are left out, because the sentence gives the answer.

## Sources

- Dataset: https://www.arxiv.org/pdf/2104.01378
- Published results used for checks 1 to 3: https://arxiv.org/pdf/2205.03432.pdf
