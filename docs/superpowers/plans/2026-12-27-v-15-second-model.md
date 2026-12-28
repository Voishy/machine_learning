# V-15: A Second Model, with Stop Rules - Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Find out, with at most two training rounds on the laptop, whether a model can pass every blocking check, and stop when it cannot.

**Architecture:** All 125 training-half speakers are split into 5 folds. Each fold is scored by a model that never trained on its speakers, and the normal rubric runs on the joined scores. Only a model that passes there takes one sealed exam on L2-ARCTIC. Training scripts live outside the repos; tested evaluation code goes to `main`.

**Tech Stack:** Python 3.12, PyTorch with CUDA, transformers, numpy, pytest. RTX 3050 Laptop, 4 GB.

**Spec:** `docs/specs/scoring-test.md`, `docs/decisions/2026-12-27-g1.md`, and the decision file of Task 1.

## Global Constraints

- **No training before Nabiel approves this plan and V-59 is merged.**
- The speechocean762 test half is not used at all.
- At most 2 rounds and 12 GPU hours together, counted in `lab/gpu-log.csv`. Failed runs count.
- Pass marks do not change. `rubric.json`, `tests/acceptance/` and `.github/workflows/` do not change.
- Training code, weights, audio and caches stay in `I:\_revamp\bangkit-voishy\lab\`, outside every repo.
- L2-ARCTIC is CC BY-NC 4.0: used for the exam only, never for training or tuning. No file of it is published.
- Rp0. No Colab unless Nabiel says so.
- Branches `<type>/v-15-<slug>`, `Refs: V-15`, 400 lines per PR, ask before each push.

## Stop rules

Fixed before the first run. At a stop: write the results (Task 7), keep the beta, go on to CC.

| When | Stop if |
|---|---|
| After round 1 | The best setting does not beat setting A by 0.05 or more on check 15, with check 7 at 0.60 or more |
| Before round 2 | No setting fits in 4 GB, or the measured speed needs more than the hours left |
| After round 2 | Any blocking check fails on the 5 folds |
| Any time | 12 GPU hours are used |
| After the exam | Whatever the result: no second exam |

If round 1 already passes every blocking check, skip round 2 and go to the exam.

## What a pass will and will not prove

- The 125 speakers were already used to build the beta. Results on them are development results, not a clean exam.
- L2-ARCTIC is clean, but has marked sound errors and no expert ratings. It cannot test checks 1, 2 and 5.
- So no clean data supports the expert-rating checks. Every report must say so.

Order: Task 3 comes before Task 2, because it needs none of that code.

## Review Focus

1. A speaker in both the training and the scoring part of a fold: must be impossible. Pinned in Task 2.
2. Degraded copies of a recording (checks 9 and 10) sent to a model that trained on that speaker: must go to the right fold. Pinned in Task 2.
3. Thresholds chosen on the speakers they are judged on: they come from training folds only. Pinned in Task 4.
4. An L2-ARCTIC file with other tags or no tags: a clear error naming the file, or zero errors, never a skipped word. Pinned in Task 6.
5. A model that flags every word: must not win the exam. Pinned in Task 6.

---

### Task 1: Write the changed rules down

**Files:**
- Create: `docs/decisions/2026-12-28-second-model.md`
- Modify: `docs/specs/scoring-test.md` ("Rules")

- [ ] **Step 1:** Decision file with: the stop rules table, the section "What a pass will and will not prove", and the three changed rules:
  1. "No second GPU round" becomes 2 rounds and 12 GPU hours.
  2. V-15 is met by the 5 folds plus one L2-ARCTIC exam, not by the test half.
  3. The test half stays closed.
- [ ] **Step 2:** In the spec, "Use the test half only for release runs" becomes "The test half was used once, for the beta. It is closed", with the date and a link to the decision.
- [ ] **Step 3:** Commit `docs(scoring): set the rules for a second model`. Own PR. Nabiel signs by merging. **Nothing below starts before that merge.**

### Task 2: Score every speaker with a model that never heard them

**Files:**
- Modify: `src/voishy_scoring/dataset.py`
- Create: `src/voishy_scoring/methods/folds.py`
- Test: `tests/test_dataset.py`, `tests/test_folds.py`

**Interfaces:**
- Produces: `speaker_folds(utts: list[Utterance], k: int = 5, seed: int = 0) -> list[list[Utterance]]`
- Produces: `FoldScorer(folds: list[list[Utterance]], scorers: Sequence[Scorer])` with `name = "folds"`. `scorers[i]` was trained without `folds[i]`.

- [ ] **Step 1: Failing tests**

```python
def test_folds_share_no_speaker(dataset_root):
    folds = speaker_folds(load_split(dataset_root, "train"), k=3)
    speakers = [{u.speaker for u in fold} for fold in folds]
    assert sum(len(s) for s in speakers) == len(set.union(*speakers)) == 3


def test_folds_are_stable(dataset_root):
    utts = load_split(dataset_root, "train")
    assert speaker_folds(utts, 3) == speaker_folds(list(reversed(utts)), 3)


def test_more_folds_than_speakers_is_an_error(dataset_root):
    with pytest.raises(ValueError, match="3 speakers"):
        speaker_folds(load_split(dataset_root, "train"), k=4)


def test_degraded_copies_go_to_the_same_fold():
    # scorers return Scores with total 0.0, 1.0, 2.0; utterance "000200001" is in fold 1
    assert scorer.score(Path("tmp/000200001-worse.wav"), "X").total == 1.0
    assert scorer.score(Path("WAVE/000200001.WAV"), "X").total == 1.0


def test_unknown_recording_is_an_error():
    with pytest.raises(KeyError, match="999"):
        scorer.score(Path("999.wav"), "X")
```

- [ ] **Step 2:** Run them. Expected: import errors.
- [ ] **Step 3:** Implement. `speaker_folds` sorts the speakers, shuffles with `random.Random(seed)`, deals them round-robin and sorts each fold by utterance id. `FoldScorer` finds the utterance id as `wav.stem.split("-")[0]`, which is how `checks.py` names its copies.
- [ ] **Step 4:** All tests, ruff and pyright pass. Commit `feat(scoring): score speakers with a model that never heard them`. Own PR.

### Task 3: Measure without training

**Files (lab only):** `lab/baseline.py`, `lab/results/baseline.md`

- [ ] **Step 1: GPU packages.** `lab/.venv` with Python 3.12, `machine_learning[phoneme,asr]` as an editable install, and the CUDA build of PyTorch that pytorch.org lists for Windows. The default Windows package from PyPI has no CUDA. Check: `python -c "import torch; print(torch.cuda.is_available())"` prints `True`.
- [ ] **Step 2: Which speakers did the beta never train on?** The repo shows 25 of them: `speaker_split(utts)[1]`. Confirm by scoring `fixed_sample(those, 200)`. Expected: check 1 = 0.835, check 2 = 0.654, check 15 = 0.383 (values of PR 5). Other numbers mean another split was used: stop and ask Nabiel for the Colab notebook.
- [ ] **Step 3: Baseline.** Run all checks for the beta on all recordings of those 25 speakers. Save it.
- [ ] **Step 4: Is there a signal left?** On the same speakers, take per word the lowest `Alignment.doubt[:, 1]` (gap to the likeliest sound). Report the best check 15 with check 7 at 0.60 or more for: the beta alone, the gap alone, and flagging when either is below its threshold. Check 8 is "not measured" on 25 speakers, because they hold too few of its word pairs. Rounds 1 and 2 use all 125 speakers and do measure it.

  This picks thresholds on the speakers it is judged on, so it shows the best case. It informs Nabiel and stops nothing.
- [ ] **Step 5:** Show Nabiel the table before round 1.

### Task 4: Round 1 - train the small part

**Files (lab only):** `lab/features.py`, `lab/round1.py`, `lab/results/round1.md`

**Interfaces:**
- Produces: weights in the format `load_network` reads (`sounds`, `flag_at`, `refuse_below` in the metadata), so the released code runs them unchanged.

- [ ] **Step 1: Cache.** Run the unchanged base model once over the training half. Keep per sound the mean of the last encoder layer over its span, and its `doubt` row scaled by `[0.1, 0.1, 1.0]`. Keep the same for 2 changed copies of each text, where one random sound is replaced by another from `IPA` and aligned again. Never change a word that is in `minimal_pairs.json`: check 8 must stay unseen.
- [ ] **Step 2: Settings, fixed now.** The network is `RatingNetwork` without its encoder. AdamW, learning rate 1e-3, batches of 16 recordings, 30 epochs, seed 0. The loss is the sum of the mean squared errors for sounds, words and recordings, on a 0 to 1 scale.

  | Setting | Change |
  |---|---|
  | A | none (the comparison) |
  | B | words with a rating of 6 or less weigh 5 times as much |
  | C | B, plus the changed copies: the changed sound has target 0, its word 0.3, no loss on the recording |

- [ ] **Step 3: Train** each setting on 5 folds. In each fold, 20% of the training speakers choose the epoch (lowest loss), `flag_at` (most low-rated words caught with check 7 at 0.60 or more) and `refuse_below` (lowest value that refuses 95% of their bad audio, made as in check 9). The scored fold chooses nothing: assert that its speakers are absent from both parts.
- [ ] **Step 4: Judge** with `FoldScorer` and `run_checks` on all 125 speakers, `matching_2023` as the baseline. Compute the baseline's scores once and reuse them.
- [ ] **Step 5: Apply the stop rule** and write `round1.md`: all checks for A, B and C, GPU hours used, and the beta next to the new model on the 25 speakers of Task 3. Show Nabiel in every case.

### Task 5: Round 2 - train the top layers

Only if the stop rule after round 1 allows it.

**Files (lab only):** `lab/round2.py`, `lab/results/round2.md`

- [ ] **Step 1: Does it fit?** The best setting of round 1, plus the top 6 encoder layers trainable. Batch 1, gradients summed over 8, 16-bit autocast, gradient checkpointing. The frozen layers run without gradients. Try the longest recording. Out of memory: 4 layers, then 2. None fits: stop.
- [ ] **Step 2: How long?** Time 50 steps. Multiply out for 5 folds and 5 epochs. More than the hours left: stop and show the numbers.
- [ ] **Step 3: Train** 5 folds, encoder layers at 1e-5, the rest at 1e-4 starting from the round 1 weights of the same fold. Epoch and thresholds are chosen as in Task 4.
- [ ] **Step 4: Judge** as in Task 4 and apply the stop rule. Write `round2.md`.

### Task 6: The sealed exam on L2-ARCTIC

Only if every blocking check passes on the 5 folds.

**Files:**
- Create: `src/voishy_scoring/l2arctic.py`
- Test: `tests/test_l2arctic.py`

**Interfaces:**
- Produces: `load(root: Path) -> list[Marked]`, `Marked(speaker: str, wav: Path, text: str, wrong: list[bool])` with one `wrong` per word.

- [ ] **Step 1: Nabiel** reads the licence and fills in the download form himself.
- [ ] **Step 2: Look at one annotated file** to confirm the format before writing the reader. Expected: tiers `words` and `phones`, and errors written as `CORRECT,SAID,s` (or `d`, `a`). If it differs, update the tests below first.
- [ ] **Step 3: Failing tests** on small hand-written TextGrid files:

```python
def test_marks_the_word_that_holds_the_error():
    # words "the sea"; the first sound of "sea" is tagged "S,SH,s"
    assert load(root)[0].wrong == [False, True]


def test_deletion_and_addition_count(): ...  # "T,sil,d" -> True; "sil,AH,a" inside a word -> True
def test_no_tags_means_no_errors(): ...  # -> [False, False]
def test_unknown_tag_names_the_file(): ...  # "S,SH,x" -> ValueError with the file name


def test_flagging_everything_does_not_win():
    with pytest.raises(ValueError, match="not measurable"):
        bootstrap_diff_ci([1, 1, 1, 1], [1, 1, 1, 1], [0, 1, 0, 1], ["a", "a", "b", "b"])
```

  A sound belongs to the word that holds its midpoint. The last test needs no new code: `bootstrap_diff_ci` works on flags too, because Pearson on two yes/no lists is the Matthews correlation. That is why the exam uses it and not F1, which rewards flagging everything.

- [ ] **Step 4:** Implement, run all tests, commit `feat(scoring): read the l2-arctic error marks`. Own PR.
- [ ] **Step 5: Lock.** Train the final model on all 125 speakers with the locked setting; 20% of them choose the epoch and thresholds. Write its SHA-256 in `lab/results/exam.md` before the exam.
- [ ] **Step 6: Run once,** new model and beta, on all annotated recordings. A refused recording counts as no flags. A word that `Lexicon` does not know removes its recording for both models; report how many.

  **Pass:** `bootstrap_diff_ci(new_flags, beta_flags, wrong, speakers)` has a low end above zero. Also report the share of flagged words that are marked wrong and the share of wrong words flagged. Those two are information, not marks.

### Task 7: Write the result, whatever it is

**Files:**
- Create: `docs/results/<date>-second-model.md`
- On a pass only, modify: `src/voishy_scoring/methods/phoneme.py` (`WEIGHTS_URL`, `WEIGHTS_SHA256`), `README.md`

- [ ] **Step 1:** Report: every check for each round, hours used, where it stopped and why, the exam if it ran, and "What a pass will and will not prove".
- [ ] **Step 2, on a stop:** say in the report that the beta stays and V-15 is closed without a full release. Then CC.
- [ ] **Step 3, on a pass:** show Nabiel the report and ask whether to publish the weights, under which version, and whether `release-scoring.yml` may change. That workflow still runs the closed test half and cannot run this method.
- [ ] **Step 4:** Commit `docs(scoring): publish the results of the second model`, gitleaks, ask before the push.
