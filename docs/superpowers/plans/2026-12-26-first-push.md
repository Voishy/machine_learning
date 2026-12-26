# First Push Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Put the scoring test on GitHub with a fair 2023 baseline, two checks that stop a weak method from passing, and green CI.

**Architecture:** The branch `feat/v-11-scoring-test` already holds a working scoring test. This plan cleans its unpushed history, changes one method and adds two checks, rehearses CI from a clean clone, then pushes. Nothing leaves the workspace before Task 5.

**Tech Stack:** Python 3.12, numpy, scipy, faster-whisper with `av<19`, pytest, ruff, pyright, pip-audit, gitleaks, GitHub Actions.

**Spec:** `docs/specs/scoring-test.md` (V-11). Method: `docs/methodology.md`. Backlog: V-56, V-57.

## Global Constraints

- Pass marks live only in `rubric.json`. Code never hard-codes one.
- `match_2023(transcript, expected)` stays an exact copy of the 2023 Kotlin code.
- Only `--split train` is used. The test half stays untouched until gate G1.
- `rubric.json` and `tests/acceptance/` belong to Nabiel. Approving this plan allows only the edits written in Task 3. `.github/workflows/` is not edited.
- Commits: `type(scope): lowercase description`, at most 100 characters, body has `Refs: V-NN`. Author and committer KonekkoNekko <nabiel.setiawan@gmail.com>. No Claude trailer.
- Never force-push. Each push needs Nabiel's yes. One yes covers `main`, this branch and its PR, not later fixes.
- Allowed once: this first PR is over the 400-line limit.

## Review Focus

1. Expected text that is already in normal case, such as the 2023 paragraph: it must reach the matcher unchanged. Pinned in Task 2.
2. A sample with no low-rated words: check 15 reports "not measured" and fails, with no crash. Pinned in Task 3.
3. A sample where every expert total is the same: check 16 reports "not measurable" and fails. Pinned in Task 3.
4. An old `rubric.json` without checks 15 and 16: a clear error names them. Pinned in Task 3.
5. The GitHub repo is no longer empty at push time: stop and ask, never overwrite. Pinned in Task 5.

## Files

| File | Change | Task |
|---|---|---|
| `docs/methodology.md` | Remove the other team's name, in history too | 1 |
| `src/voishy_scoring/methods/matching_2023.py` | Add `sentence_case`, use it in the scorer | 2 |
| `src/voishy_scoring/report.py` | Correct the baseline note | 2 |
| `src/voishy_scoring/checks.py`, `rubric.py`, `rubric.json` | Checks 15 and 16 | 3 |
| `docs/specs/scoring-test.md` | Match both changes | 2, 3 |

---

### Task 1: Remove the other team's name (V-56)

**Files:** Modify `docs/methodology.md` line 3, in every commit after `e4d1fb9`.

- [ ] **Step 1:** Keep a way back: `git branch backup/before-rename`. This branch is never pushed.
- [ ] **Step 2:** In every commit of `e4d1fb9..feat/v-11-scoring-test`, change the first sentence of line 3 to exactly: `Adapted from PVSAD, a small-team method.` Use `git filter-branch --tree-filter` on that range. The commit `e4d1fb9` (the future `main`) does not change.
- [ ] **Step 3:** Check, with `NAME` set to the old team name taken from the backup branch:
  - `git log -i -G"$NAME" --oneline feat/v-11-scoring-test` prints nothing.
  - `git diff --stat backup/before-rename feat/v-11-scoring-test` lists only `docs/methodology.md`, 1 line.
  - `git log --format='%an %ae %cn %ce' e4d1fb9..feat/v-11-scoring-test | sort -u` prints one line, KonekkoNekko.

---

### Task 2: Fair 2023 baseline (V-11)

Evidence, 200 real recordings: capitals give a correlation of -0.01 and 162 zero scores. Sentence case gives 0.33 and 18 zero scores.

**Files:** Modify `methods/matching_2023.py`, `report.py`, `docs/specs/scoring-test.md`. Test `tests/test_matching_2023.py`.

**Interfaces:**
- Produces: `sentence_case(text: str) -> str`

- [ ] **Step 1:** Write the failing tests.

```python
def test_sentence_case_of_capitals():
    assert sentence_case("TOM AND I THINK I'M LATE") == "Tom and I think I'm late"


def test_sentence_case_keeps_normal_text():
    assert sentence_case(PARAGRAPH_2023) == PARAGRAPH_2023
    assert sentence_case("") == ""


def test_scorer_reads_capitals_as_a_sentence():
    scorer = Matching2023(transcriber=lambda wav: "I live here")
    assert scorer.score(Path("x.wav"), "I LIVE HERE").total == 10.0
```

- [ ] **Step 2:** Run `pytest tests/test_matching_2023.py -q`. Expected: import error for `sentence_case`.
- [ ] **Step 3:** Implement `sentence_case`. Text that is not all capitals (`str.isupper()`) returns unchanged. Otherwise lowercase it, then capitalize the first letter, the word `i`, and words that start with `i'`. `Matching2023.score` passes `sentence_case(text)` to `match_2023`. `match_2023` does not change.
- [ ] **Step 4:** In `ASR_NOTE`, replace the last sentence with: `The dataset text is all capitals, so it is changed to sentence case first. Names inside a sentence lose their capital, and punctuation still counts against a word, as in 2023.`
- [ ] **Step 5:** In the spec's method table, the `matching_2023` purpose becomes: `The 2023 word matching, copied exactly. The dataset's all-capitals text is changed to sentence case first`.
- [ ] **Step 6:** Run `pytest -q`. Expected: 51 passed.
- [ ] **Step 7:** Commit `fix(scoring): give the 2023 baseline sentence case text`, `Refs: V-11`.

---

### Task 3: Two checks against weak methods (V-11)

Evidence: a simulated method that caught 1 of 100 bad words passed checks 6 and 7. Scores squeezed into 9-10 still get a correlation of 1.0.

| # | Name | Measure | Mark |
|---|---|---|---|
| 15 | Low-rated words caught | Of the words with expert accuracy ≤ `low_rating_at_most`, the share scored < `flag_below` | ≥ 0.50 |
| 16 | Spread of scores | Standard deviation of the method's totals ÷ that of the expert totals | ≥ 0.50 |

Both marks are our own targets, not published ones. Both are blocking and `"proposed": true`, so the CLI keeps refusing the test half until G1. Numbers 12 to 14 stay reserved for speed, cost and Indonesian speakers.

**Files:** Modify `rubric.json`, `rubric.py`, `checks.py`, the spec, `tests/acceptance/test_scoring_test.py`. Test `tests/test_checks.py`, `tests/test_rubric.py`.

**Interfaces:**
- Consumes: `_words(scores, utts)`, `rate(hits, total)`, `Measure`, test helpers `Scripted`, `results`.
- Produces: `REQUIRED = (*range(1, 12), 15, 16)` in `rubric.py`; `_spread(scores: list[Scores], utts: list[Utterance]) -> Measure` in `checks.py`.

- [ ] **Step 1:** Write the failing tests in `tests/test_checks.py` (add `from dataclasses import replace`).

```python
def test_check_15_counts_low_words_caught(dataset_root):
    utts = dataset.load_split(dataset_root, "train")
    assert results(Scripted(utts, word=0.0), utts)[15].value == 1.0
    missed = results(Scripted(utts, word=10.0), utts)[15]
    assert missed.value == 0.0 and not missed.passed
    # The fixture has 7 low words: four rated 4 and three rated 6. Only 4 is below 6.
    assert results(FakeOracle(utts), utts)[15].value == pytest.approx(4 / 7)


def test_check_15_without_low_words_not_measured(dataset_root):
    utts = [
        replace(u, words=[replace(w, expert_accuracy=10.0) for w in u.words])
        for u in dataset.load_split(dataset_root, "train")
    ]
    got = results(Scripted(utts, word=0.0), utts)[15]
    assert got.value is None and not got.passed and "not measured" in got.note


def test_check_16_catches_squeezed_scores(dataset_root):
    utts = dataset.load_split(dataset_root, "train")
    got = results(Scripted(utts, total=lambda u, wav: 9 + u.expert_total / 10), utts)
    assert got[1].passed
    assert got[16].value == pytest.approx(0.1) and not got[16].passed
    assert results(FakeOracle(utts), utts)[16].value == pytest.approx(1.0)


def test_check_16_same_expert_totals_not_measurable(dataset_root):
    utts = [replace(u, expert_total=5.0) for u in dataset.load_split(dataset_root, "train")]
    got = results(FakeRandom(), utts)[16]
    assert got.value is None and not got.passed and "not measurable" in got.note
```

- [ ] **Step 2:** In `tests/test_rubric.py`, rename the first test to `test_loads_all_checks`, expect `[*range(1, 12), 15, 16]`, and add `assert rubric.proposed`. Parametrize `test_rejects_missing_check` over the removed check `3`, `15`, `16`, matching that number.
- [ ] **Step 3:** Run `pytest tests/test_checks.py tests/test_rubric.py -q`. Expected: failures with `KeyError: 15`, `KeyError: 16` and missing checks.
- [ ] **Step 4:** Add the two rules to `rubric.json` with the names and marks above, `"op": ">="`. Update `REQUIRED`.
- [ ] **Step 5:** Implement both measures in `run_checks`. Check 15 with no word scores: `None, "not measured: no word scores"`; with no low words: `None, "not measured: no low-rated words"`. `_spread` treats refused and missing totals exactly as `_total` does, by sharing one helper, and returns `None, "not measurable"` when the expert totals do not vary. The module docstring becomes `"""Rubric checks 1-11, 15 and 16."""`.
- [ ] **Step 6:** In the two places that expect `list(range(1, 12))`, `test_oracle_passes_1_to_3` and the acceptance test, expect `[*range(1, 12), 15, 16]`. Rename the acceptance test to `test_report_json_has_all_checks`. Change nothing else in `tests/acceptance/`.
- [ ] **Step 7:** In the spec, add rows 15 and 16 to the pass mark table with the text above, and change "Checks 5 to 10 use our own targets" to "Checks 5 to 10, 15 and 16 use our own targets".
- [ ] **Step 8:** Run `pytest -q`. Expected: 57 passed.
- [ ] **Step 9:** Commit `feat(scoring): add checks for missed words and squeezed scores`, `Refs: V-11`.

---

### Task 4: Rehearse CI from a clean clone (V-57)

**Files:** none changed. Output goes outside the repo.

- [ ] **Step 1:** Clone the branch into a new folder, make a `python3.12` environment, and copy in the downloaded `data/` folder.
- [ ] **Step 2:** Run each command of the `checks` job in `ci.yml`, in order. Expected: every exit code is 0. If Docker cannot run here, run the gitleaks v8.28.0 binary with `git . --redact`. If neither runs, tell Nabiel that the secret scan is unproven.
- [ ] **Step 3:** Run both steps of the `scoring` job. Expected:
  - `fake-oracle`: checks 1 to 3 pass, 15 is about 0.99, 16 is 1.00.
  - `matching_2023`: exit code 1, check 1 is about 0.33, and check 15 is not measured.
- [ ] **Step 4:** One fresh reviewer checks the diff `backup/before-rename..feat/v-11-scoring-test` against this plan. Fix critical and important findings test-first, then repeat Steps 2 and 3.

---

### Task 5: Push and open the PR (V-57)

**Files:** none changed.

- [ ] **Step 1:** Show Nabiel the commit list with authors, the rehearsal results and the reviewer's findings. **Stop until he says yes.**
- [ ] **Step 2:** Get push access to `Voishy/machine_learning`, set `origin` to `https://github.com/Voishy/machine_learning.git`, and run `git ls-remote origin`. Expected: no output. If there is any, stop and ask.
- [ ] **Step 3:** `git push origin e4d1fb9:refs/heads/main`. Then check that `main` is the default branch.
- [ ] **Step 4:** `git push origin feat/v-11-scoring-test`. No other branch and no tag.
- [ ] **Step 5:** Open a PR to `main` titled `feat(scoring): add the scoring test`. The body has: what it does, the test output, the real-data results, the size exception, that Claude wrote the code and Nabiel reviews it, what Nabiel must approve (`rubric.json`, `tests/acceptance/`), and `Refs: V-11`. If the PR would show another author than KonekkoNekko, do not open it: give Nabiel the link and the text.
- [ ] **Step 6:** Wait for both CI jobs. If green, compare the uploaded reports with Task 4. If red, find the cause, fix it locally, and ask before pushing the fix.
- [ ] **Step 7:** Update the backlog: V-57 done when CI is green, V-56 done, V-11 stays "In review" until Nabiel merges.

## Not in this plan

- Merging the PR: Nabiel reads it and squash-merges it.
- Making checks required before a merge (V-07). It needs one CI run first.
- The prototype (V-58) and the G1 decisions, including the final marks for checks 15 and 16.
