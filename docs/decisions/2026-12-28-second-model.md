# Rules for a second model

Date: 2026-12-28. Backlog V-15. Nabiel signs by merging this pull request. Nothing is trained or measured for V-15 before that. It ended after round 1, see the [results](../results/2026-12-28-second-model.md).

The beta passes 9 of 13 checks. This file sets, before the first run, how a second model may be made, how it is judged and when the work stops.

## What changes

1. **Training again is allowed, with a limit.** Round 3 of the beta was agreed as the only one of its kind. The new limit is 2 rounds and 12 GPU hours together, on the laptop. Failed runs count.
2. **V-15 is judged without the test half.** All 125 training-half speakers are split into 5 groups. Each group is scored by a model that never trained on its speakers, and the normal checks run on the joined scores. A model that passes every blocking check there takes one exam on L2-ARCTIC.
3. **The test half is closed.** It was used once, for the beta, on 2026-12-27.

The pass marks do not change. `rubric.json` stays as it is.

## When the work stops

| When | Stop if |
|---|---|
| After round 1 | The best setting does not beat the comparison setting by 0.05 or more on check 15, with check 7 at 0.60 or more |
| Before round 2 | No setting fits in 4 GB, or the measured speed needs more than the hours left |
| After round 2 | Any blocking check fails on the 5 groups |
| Any time | 12 GPU hours are used |
| After the exam | Whatever the result: no second exam |

If round 1 already passes every blocking check, round 2 is skipped. At a stop the results are written down, the beta stays, and V-15 closes without a full release.

## The exam

- L2-ARCTIC has 24 speakers with 6 first languages. Experts marked the wrong sounds in part of its recordings.
- It is licensed CC BY-NC 4.0. It is used for the exam only, never for training or tuning, and no file of it is published.
- The new model passes if its flags agree better with the expert marks than the beta's flags do. The low end of the 95% range of the difference, resampled by speaker, must be above zero.

## What a pass will and will not prove

- The 125 speakers were already used to build the beta. Results on them are development results, not a clean exam.
- L2-ARCTIC is clean, but it has marked sound errors and no expert ratings. It cannot test checks 1, 2 and 5.
- So no clean data supports the checks against expert ratings. Every report must say so.

The steps are in the [plan](../superpowers/plans/2026-12-27-v-15-second-model.md).
