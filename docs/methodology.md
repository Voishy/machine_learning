# Methodology: PVSAD for Voishy

Adapted from PVSAD, a small-team method. Labels: [T] measured, [D] official documentation, [O] opinion or inference.

Voishy has one person, Nabiel, who works with Claude as a coding agent. Claude writes most of the code. Nabiel decides, reviews and approves. The method keeps PVSAD's core rule: the author of a change never approves it.

## Stages and gates

1. **Shaping.** The backlog (V-01 to V-55) holds the requirements. Each requirement has a "done when" line. The biggest risk gets one throwaway prototype of 1–2 days in `prototype/`, marked THROWAWAY. Prototype code is never copied; it is rewritten test-first [O].
2. **Gate G1, scope locked.** The spec is approved, the scoring model is chosen, and the rubric pass marks are frozen before the first run on the test half. Nabiel signs [O].
3. **Build and test.** Kanban, at most one card in progress. One card is one branch and one PR, one day of work or less. Acceptance tests come first. If an agent fails to fix a test after 3–4 tries, Nabiel takes over [O]. Scope is cut; dates are not moved [D].
4. **Gate G2, release.** Every blocking rubric check passes in an automatic release run, there are no open critical or high bugs, a rollback to the previous tag is tried, and one or two friends do a walkthrough. Then the tag `v1.0.0` is created [O].

## Roles

| Who | Does | Never does |
|---|---|---|
| Nabiel | Decides scope, writes or approves acceptance tests and `rubric.json`, reviews every PR, signs G1 and G2 | Merges a PR without reading it |
| Claude | Writes code, tests and docs on a branch, opens PRs | Edits `rubric.json`, `tests/acceptance/` or `.github/workflows/` after they are approved; pushes without Nabiel's yes |
| GitHub Actions | Runs the checks on every PR | — |

The Voishy repos are public, so GitHub Free enforces rulesets and required status checks on them [D]. A failing check blocks the merge.

## Definition of done for a PR

1. The requirement's "done when" line is covered by a test that the agent did not change.
2. CI is green: for Python, `ruff check`, `ruff format --check`, `pyright`, `pytest`, `pip-audit`; for Kotlin, ktlint, detekt and unit tests; a secret scan of new changes.
3. One part that works on its own, at most about 1,000 new handwritten lines. Deleted lines, generated files and plans do not count. Above 400 lines a separate reviewer reads it before the PR is opened [O].
4. Nabiel reviewed it. A Claude review run locally may help, but it is not the review [O].
5. The PR description holds the test output, screenshots for UI, and a tested rollback for any data migration [O].
6. The spec or backlog is updated in the same PR [O].
7. Squash-merged to `main`, branch deleted [D].

## Conventions

| Topic | Rule |
|---|---|
| Long-lived branch | Only `main`, always releasable |
| Branch name | `^(feat\|fix\|hotfix\|release\|chore)/[a-z0-9]+([.-][a-z0-9]+)*$`, as `<type>/v-NN-<slug>`; docs use `chore/` |
| Commit and PR title | `type(scope): lowercase description`, ≤ 100 characters, Conventional Commits types [D]; scopes `app`, `api`, `ml`, `scoring`, `docs`, `ci`, `tools`; all in English |
| Trailer | `Refs: V-NN` required for `feat` and `fix`; breaking changes use `!` or `BREAKING CHANGE:` [D] |
| Author | KonekkoNekko <nabiel.setiawan@gmail.com>; no AI co-author trailer; AI use is stated in the README |
| Merge | Squash only, auto-delete branch [D] |
| Versions | SemVer `v0.y.z`, `v1.0.0` at G2 [D] |
| Agents | One task, one worktree, one PR [O] |

## Show or Ask

- **Show** (merge after green CI and a quick read): tests outside `tests/acceptance/`, docs, small refactors.
- **Ask** (wait for explicit approval): `rubric.json`, `tests/acceptance/`, `.github/workflows/`, auth and permissions, data deletion, new dependencies, anything touching keys or the dataset split.
- There is no "Ship" (merge without review).

## Left out from PVSAD

Pairing and the weekly team sync need a team, so they are not used.
