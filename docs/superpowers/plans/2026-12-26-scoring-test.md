# Scoring Test Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** One command scores speechocean762 with a chosen method, compares the scores with the expert ratings, applies the pass marks in `rubric.json`, writes a Markdown and JSON report, and exits non-zero when any blocking check fails.

**Architecture:** A small Python package, `voishy_scoring`. A dataset module turns the downloaded speechocean762 files into `Utterance` records. Each scoring method implements one `Scorer` protocol. A checks module turns scores and expert ratings into `CheckResult`s by reading `rubric.json`. A CLI ties them together and writes the report. GitHub Actions runs it on every PR with a small fixed sample.

**Tech Stack:** Python 3.12, numpy, scipy, soundfile, faster-whisper (open speech-to-text for `matching_2023`), pytest, ruff, pyright, pip-audit, GitHub Actions.

**Spec:** `docs/specs/scoring-test.md` (V-11). Method: `docs/methodology.md` (written in Task 1).

## Global Constraints

- The dataset is never committed. `data/` is in `.gitignore`.
- Tune only on the training half, split by speaker. The test half is used only when the CLI gets `--split test`, and only the release workflow passes it.
- Pass marks live only in `rubric.json`. Code never hard-codes a pass mark.
- Pass marks from the spec, copied exactly: check 1 ≥ 0.70, check 2 ≥ 0.50, check 3 ≥ 0.45, check 4 lower bound of 95% CI of the difference > 0 (resampled by speaker), check 5 ≥ 0.70 (adults), check 6 ≤ 10%, check 7 ≥ 60%, check 8 ≥ 90%, check 9 ≥ 95%, check 10 drop ≤ 0.05, check 11 = 100% over 3 runs.
- Correlation means Pearson correlation.
- The `matching_2023` report must say that an open speech-to-text model replaced the phone's service.
- A failed release run publishes nothing.
- Commits: `type(scope): lowercase description`, ≤ 100 characters, body has `Refs: V-11`. Author KonekkoNekko <nabiel.setiawan@gmail.com>. No Claude co-author trailer.
- Branches: `^(feat|fix|hotfix|release|chore)/[a-z0-9]+([.-][a-z0-9]+)*$`, named `<type>/v-11-<slug>`.
- `rubric.json`, `tests/acceptance/` and `.github/workflows/` are Ask changes: only Nabiel approves them, and agents may not edit them after Task 2 lands.

## Review Focus

1. A speaker with only one recording, or a level where every score is the same: Pearson is undefined. Expect the check to report "not measurable" and fail, never crash or pass. Pinned in Task 2.
2. A method that leaves out a level (for example `matching_2023` has no sound scores): checks on that level report "not measured" and count as failed for a release, but the run still writes a full report. Pinned in Task 6.
3. A missing or corrupt dataset file: expect a clear error naming the file and a non-zero exit, before any scoring. Pinned in Task 3.
4. Someone passing `--split test` on a PR: the PR workflow must not pass it, and the CLI must print a warning line that names the test half. Pinned in Task 7.
5. Speech-to-text returning empty text or text with punctuation and capitals: `matching_2023` must behave exactly like the 2023 Kotlin code (including its 61–69% on a perfect reading), never "fix" it. Pinned in Task 5.

## Decisions for Nabiel at G1 (needed before the first test-half run)

These are proposals, stored in `rubric.json` and marked `"proposed": true` until you approve them:

- **Score scale:** every method returns scores from 0 to 10, like the expert ratings.
- **Flagged word:** method word score < 6.
- **Low expert rating:** expert word accuracy ≤ 6. **Perfect:** expert word accuracy = 10.
- **Adult:** speaker age ≥ 18, from the dataset's speaker info.
- **Planted one-sound mistake (check 8):** the expected text is changed by one sound using a fixed list of minimal pairs (for example ship → sheep). The method must flag that word.
- **Bad audio (check 9):** 2 s of silence, white noise at 0 dB SNR, the recording cut to its first 20%, and a wrong expected text (a different sentence).
- **Noise and compression (check 10):** white noise at 20 dB SNR, plus resampling to 8 kHz and back.

---

### Task 1: Repo rules and project skeleton

**Files:**
- Create: `docs/methodology.md`, `pyproject.toml`, `.gitignore`, `.claude/settings.json`, `src/voishy_scoring/__init__.py`, `tests/test_smoke.py`, `.github/workflows/ci.yml`, `README.md`
- Modify: commit `fd4e957` message (amend)

**Interfaces:**
- Produces: the package `voishy_scoring`, installable with `pip install -e .[dev]`; a CI job named `checks` that later tasks extend.

- [ ] **Step 1:** Amend the spec commit message to `docs(scoring): add spec for the scoring test` with body `Refs: V-11`. Check: `git log -1 --format='%an <%ae>%n%B'` shows KonekkoNekko and no trailer.
- [ ] **Step 2:** Write `docs/methodology.md`: PVSAD adapted for Voishy (stages and gates G1/G2, Claude writes and Nabiel reviews, acceptance tests owned by Nabiel, Show/Ask lists, branch and commit rules, labels [T]/[D]/[O]). Under 120 lines.
- [ ] **Step 3:** Write `.claude/settings.json` with deny rules for `Edit`/`Write` on `rubric.json`, `tests/acceptance/**` and `.github/workflows/**`.
- [ ] **Step 4:** Write `pyproject.toml` (Python ≥ 3.12; dependencies numpy, scipy, soundfile; extras `asr = [faster-whisper]`, `dev = [pytest, ruff, pyright, pip-audit]`) and `.gitignore` with `data/`, `reports/`, `.venv/`.
- [ ] **Step 5:** Write `tests/test_smoke.py::test_package_imports` asserting `import voishy_scoring` works. Run `pytest -q`. Expected: 1 passed.
- [ ] **Step 6:** Write `.github/workflows/ci.yml`: on pull_request and push to main, job `checks` runs `ruff check`, `ruff format --check`, `pyright`, `pytest -q`, `pip-audit`, and a secret scan (gitleaks action) of new changes.
- [ ] **Step 7:** README: one paragraph on what this repo is, how to run tests, link to the spec.
- [ ] **Step 8:** Commit `chore(ci): add python skeleton, methodology and checks`.

### Task 2: Rubric and metrics

**Files:**
- Create: `rubric.json`, `src/voishy_scoring/metrics.py`, `src/voishy_scoring/rubric.py`, `tests/test_metrics.py`, `tests/test_rubric.py`

**Interfaces:**
- Produces:
  - `pearson(a: Sequence[float], b: Sequence[float]) -> float | None` (None when undefined)
  - `bootstrap_diff_ci(new: Sequence[float], old: Sequence[float], expert: Sequence[float], speakers: Sequence[str], n: int = 2000, seed: int = 0) -> tuple[float, float]` (95% CI of `pearson(new, expert) - pearson(old, expert)`, resampling whole speakers)
  - `rate(hits: int, total: int) -> float | None`
  - `Rubric` dataclass loaded by `load_rubric(path: Path) -> Rubric`; `Rubric.checks: dict[int, CheckRule]` where `CheckRule(id: int, name: str, op: Literal[">=", "<=", ">", "=="], mark: float, blocking: bool, proposed: bool)`; plus `flag_below: float`, `low_rating_at_most: float`, `perfect_rating: float`, `adult_age: int`.

- [ ] **Step 1:** Write `rubric.json` with checks 1–11 from Global Constraints, all `"blocking": true`, and the G1 decisions with `"proposed": true`.
- [ ] **Step 2: Failing tests** in `tests/test_metrics.py`:
  - `test_pearson_perfect`: `pearson([1,2,3],[2,4,6]) == pytest.approx(1.0)`
  - `test_pearson_hand_worked`: `pearson([1,2,3,4],[1,3,2,4]) == pytest.approx(0.8)`
  - `test_pearson_constant_is_none`: `pearson([5,5,5],[1,2,3]) is None`
  - `test_pearson_too_short_is_none`: `pearson([1],[1]) is None`
  - `test_bootstrap_clear_winner`: new = expert, old = reversed expert, 6 speakers × 5 items → CI lower bound > 0
  - `test_bootstrap_resamples_speakers`: a single speaker → raises `ValueError("need at least 2 speakers")`
  - `test_rate`: `rate(9,10) == 0.9`, `rate(0,0) is None`
- [ ] **Step 3:** Run `pytest tests/test_metrics.py -q`. Expected: fail, `metrics` not found.
- [ ] **Step 4:** Implement `metrics.py` (scipy `pearsonr`, guarded; numpy `default_rng(seed)` for the bootstrap).
- [ ] **Step 5:** `tests/test_rubric.py::test_loads_all_eleven_checks` and `test_rejects_missing_check` (a rubric without check 3 raises `ValueError`). Implement `rubric.py`. Run tests: pass.
- [ ] **Step 6:** Commit `feat(scoring): add metrics and rubric file`. Open as an Ask PR (touches `rubric.json`).

### Task 3: Dataset loader

**Files:**
- Create: `src/voishy_scoring/dataset.py`, `tests/fixtures/tiny_so762/` (3 speakers, 6 utterances, 0.5 s generated WAVs, hand-written `scores.json`, `text`, `wav.scp`, `spk2age`), `tests/test_dataset.py`

**Interfaces:**
- Produces:
  - `Word(text: str, phones: list[str], expert_accuracy: float, expert_phone_accuracy: list[float])`
  - `Utterance(id: str, speaker: str, age: int, wav: Path, text: str, expert_total: float, words: list[Word])`
  - `load_split(root: Path, split: Literal["train", "test"]) -> list[Utterance]`
  - `speaker_split(utts: list[Utterance], val_share: float = 0.2, seed: int = 0) -> tuple[list[Utterance], list[Utterance]]`
  - `fixed_sample(utts: list[Utterance], n: int = 200, seed: int = 0) -> list[Utterance]`
  - `download(root: Path) -> None`: fetches the OpenSLR archive, checks its SHA-256 against a value pinned in `dataset.py`, unpacks it into `root`.

- [ ] **Step 1: Failing tests:**
  - `test_loads_fixture`: 6 utterances, first word's `expert_accuracy` equals the fixture value
  - `test_speaker_split_has_no_overlap`: the speaker sets of both parts are disjoint
  - `test_fixed_sample_is_stable`: two calls give the same ids
  - `test_missing_file_names_it`: delete one WAV in a copy of the fixture → `FileNotFoundError` whose message contains that file name
  - `test_bad_checksum_refused`: `download` with a monkeypatched fetch returning wrong bytes → `ValueError` mentioning "checksum"
- [ ] **Step 2:** Run and see the failures. Implement. Pin the real archive's SHA-256 on the first download (record it in the commit body). Run: pass.
- [ ] **Step 3:** Commit `feat(scoring): load speechocean762 with speaker split`.

### Task 4: Scorer interface and `fake`

**Files:**
- Create: `src/voishy_scoring/methods/__init__.py`, `src/voishy_scoring/methods/base.py`, `src/voishy_scoring/methods/fake.py`, `tests/test_fake.py`

**Interfaces:**
- Consumes: `Utterance`, `Word` (Task 3)
- Produces:
  - `Scores(total: float | None, words: list[float] | None, phones: list[list[float]] | None, refused: bool = False)`, all on 0–10
  - `class Scorer(Protocol): name: str; def score(self, wav: Path, text: str) -> Scores`
  - `FakeOracle(utts: list[Utterance])` returns the expert ratings; `FakeRandom(seed: int)` returns uniform 0–10
  - `get_method(name: str, **kw) -> Scorer` registry with `fake-oracle`, `fake-random`, `matching_2023`

- [ ] **Step 1:** Tests `test_oracle_returns_expert_scores` and `test_random_is_seeded` (same seed → same scores). Run: fail. Implement. Run: pass.
- [ ] **Step 2:** Commit `feat(scoring): add scorer interface and fake methods`.

### Task 5: `matching_2023`

**Files:**
- Create: `src/voishy_scoring/methods/matching_2023.py`, `tests/test_matching_2023.py`
- Reference (read only): `mobile_development` repo, `VoiceViewModel.processResults`

**Interfaces:**
- Consumes: `Scorer`, `Scores` (Task 4)
- Produces:
  - `match_2023(transcript: str, expected: str) -> float` — the Kotlin logic ported exactly: `split(" ")` into sets, intersection size ÷ expected set size, × 100, then ÷ 10 for the 0–10 scale
  - `Matching2023(model_size: str = "tiny.en")` whose `score` transcribes with faster-whisper (CPU, `compute_type="int8"`, `beam_size=1`, `temperature=0`) and returns `Scores(total=match_2023(...), words=None, phones=None)`

- [ ] **Step 1: Failing tests** (pure text, no model):
  - `test_word_order_ignored`: reversed words → 10.0
  - `test_punctuation_counts_against`: `match_2023("Hello world", "Hello, world.")` == 0.0 (no shared tokens, as in 2023)
  - `test_case_sensitive`: `match_2023("hello", "Hello")` == 0.0
  - `test_empty_transcript`: `match_2023("", "Hello world")` == 0.0
  - `test_2023_paragraph_baseline`: the 2023 paragraph read perfectly, lowercase and without punctuation → within 0.1 of the 6.1 found earlier
- [ ] **Step 2:** Run: fail. Port the logic; do not fix its bugs. Run: pass.
- [ ] **Step 3:** `test_matching_scorer_uses_transcriber`: inject a fake transcriber that returns the expected text → total 10.0. Implement `Matching2023` with the transcriber injectable. Run: pass.
- [ ] **Step 4:** Commit `feat(scoring): port 2023 word matching as baseline`.

### Task 6: Checks 1–11

**Files:**
- Create: `src/voishy_scoring/checks.py`, `src/voishy_scoring/perturb.py`, `src/voishy_scoring/minimal_pairs.json`, `tests/test_checks.py`, `tests/test_perturb.py`

**Interfaces:**
- Consumes: `Rubric` (Task 2), `Utterance` (Task 3), `Scorer`, `Scores` (Task 4)
- Produces:
  - `CheckResult(id: int, name: str, value: float | None, mark: float, passed: bool, blocking: bool, note: str)` — `value is None` means not measured; `passed` is then False
  - `run_checks(scorer: Scorer, utts: list[Utterance], rubric: Rubric, baseline: Scorer | None) -> list[CheckResult]`
  - `perturb.py`: `silence(sr, secs)`, `white_noise(x, snr_db, seed)`, `cut(x, keep)`, `telephone(x, sr)` (8 kHz and back), all `np.ndarray -> np.ndarray`

- [ ] **Step 1: Failing tests:**
  - `test_oracle_passes_1_to_3` and `test_random_fails_1_to_3` on the fixture (acceptance criterion from the spec)
  - `test_missing_level_not_measured`: a scorer with `phones=None` → check 3 `value is None`, `passed is False`, note says "not measured"
  - `test_constant_scores_not_measurable`: a scorer returning 5 for all → checks 1–3 fail with note "not measurable"
  - `test_check_4_without_baseline_not_measured`
  - `test_check_11_detects_nondeterminism`: a scorer adding random jitter → check 11 fails
  - `test_perturb_snr`: noise at 20 dB has measured SNR within ±0.5 dB
- [ ] **Step 2:** Run: fail. Implement checks 1–5 and 11, then 6–10 (bad audio and planted mistakes built with `perturb.py` and `minimal_pairs.json`). Run: pass.
- [ ] **Step 3:** Commit `feat(scoring): add the eleven rubric checks`.

### Task 7: CLI, report and CI runs

**Files:**
- Create: `src/voishy_scoring/cli.py`, `src/voishy_scoring/report.py`, `tests/acceptance/test_scoring_test.py`, `.github/workflows/release-scoring.yml`
- Modify: `.github/workflows/ci.yml`, `pyproject.toml` (script `voishy-score = "voishy_scoring.cli:main"`), `README.md`

**Interfaces:**
- Consumes: everything above
- Produces: `voishy-score --method <name> --data <dir> --split train|test [--sample N] [--baseline matching_2023] --out reports/<run>` → writes `report.md`, `report.json`; exit 0 only if every blocking check passed.

- [ ] **Step 1: Acceptance tests** (Nabiel approves; agents may not edit afterwards):
  - `test_oracle_run_exits_zero_on_checks_1_to_3` (with a rubric fixture where only checks 1–3 block)
  - `test_random_run_exits_nonzero`
  - `test_report_states_asr_substitute` when the method is `matching_2023`
  - `test_test_split_prints_warning`
  - `test_report_json_has_all_eleven_checks`
- [ ] **Step 2:** Run: fail. Implement `cli.py` and `report.py` (Markdown table of checks, plus method, split, sample size, dataset checksum, git commit, date). Run: pass.
- [ ] **Step 3:** Extend `ci.yml`: cache `data/` and the whisper model; run `voishy-score --method fake-oracle` and `--method matching_2023` on `--split train --sample 200`; upload `reports/` as an artifact. The PR job is informational for `matching_2023` (it is expected to fail the rubric) and blocking for the oracle run.
- [ ] **Step 4:** Write `release-scoring.yml`: manual trigger only, `--split test`, full test half; on failure it uploads the report and stops; it never creates a release.
- [ ] **Step 5:** Open the PR on GitHub and confirm both jobs run with no manual step (spec "done when").
- [ ] **Step 6:** Commit `feat(scoring): add cli, report and ci runs`.
