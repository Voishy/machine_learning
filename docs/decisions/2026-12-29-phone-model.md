# A second model for the phone

Date: 2026-12-29. Backlog V-47. Nabiel signs by merging this pull request.

The Android app gets a build that scores without a server. The beta cannot run there: it needs two large networks, together 1.8 GB. **Model A** of the [second model](../results/2026-12-28-second-model.md) needs one large network, the unchanged base model, and a small one of 5 MB. So the phone uses model A.

## What changes

The [rules of the second model](2026-12-28-second-model.md) ended without a release, because the best setting did not beat A by enough. That stop still holds for training: nothing is trained again, no setting is chosen again, and no exam is run. This decision changes one thing: A is published as a **pre-release for the phone**.

- The published copy is the first of the five that were trained. It was fixed before its own results were read.
- The server and `voishy-score --method phoneme` keep the first beta.
- The app calls every score a beta.

## What is known about it

- A passes the blocking checks on the 125 training-half speakers except two: it catches 38% of planted mistakes (check 8, mark 90%) and refuses 94.8% of bad audio (check 9, mark 95%).
- The published copy alone also misses check 10: noise makes its scores less reliable. See the [phone results](../results/2026-12-29-phone-model.md).
- These are development results. A has never been judged on data that was kept apart, and the test half stays closed.

## What would stop it

The files are not published if any measured check is more than 0.02 worse than with 32-bit weights.
