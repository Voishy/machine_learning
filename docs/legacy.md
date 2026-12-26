# Legacy: where this revamp starts

Voishy is a pronunciation practice app built as the Bangkit Academy 2023 Batch 2 capstone (team CH2-PS580). This revamp starts from that code.

## The 2023 repos

| Repo | Last 2023 commit | Holds |
|---|---|---|
| [mobile_development](https://github.com/Voishy/mobile_development) | `d299246`, 2023-12-16 | Android app (Kotlin) |
| [cloud_computing](https://github.com/Voishy/cloud_computing) | `e5bb096`, 2023-12-23 | REST API on Firebase |
| [machine_learning](https://github.com/Voishy/machine_learning) | none | This repo, started in the revamp |

## What the 2023 version did

- The app was finished without the ML model integrated.
- It compared words from the phone's speech-to-text with a fixed paragraph. It did not measure pronunciation.
- In a check of that matching logic, a perfect reading scored 61% to 69% when the transcript had no punctuation.
- Each of the two 2023 repos has a single commit.

## The unfinished 2023 ML work

The team's progress report of 6 December 2023 describes it:

- Goal: phoneme recognition.
- Data: the Buckeye speech corpus (40 speakers).
- Done: data cleaning and MFCC features with librosa.
- Reported progress: about 30%.

No training code or finished model from this work is in this repo, and the released app used no model.

## 2023 records

- [Progress report, 6 December 2023](legacy/progress-report-2023-12-06.md) (redacted)
- [Capstone timeline](legacy/timeline-2023.md)

## What the revamp changes first

A scoring test comes before any new model: a method must agree with human experts and beat the 2023 word matching. See the [spec](specs/scoring-test.md) and the [method](methodology.md).
