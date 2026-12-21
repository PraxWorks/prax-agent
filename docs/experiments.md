# Compare delivery runs on fixed Python tasks

Use `prax score --collect` to ask one model to prepare changes. Use `prax score`
to recheck them locally with separate holdout tests. Only collection contacts
the model. Neither step applies a patch to the source project.

Use a dedicated, trusted suite on macOS with Git and the delivery dependencies
installed (`python -m pip install -e '.[delivery]'` from the source checkout).
The test runner needs the macOS sandbox. Tests and candidate code share an
interpreter inside each restricted copy. Use reviewed inputs and keep credentials
and sensitive data out of the fixtures.

## Create a small suite

Run these commands in one shell. This example demonstrates the file layout.
For a real comparison, choose and freeze the tasks and holdouts before collecting
either batch. Keep the holdouts with the evaluator.

```sh
work=$(mktemp -d)
suite="$work/suite"
mkdir -p "$suite/projects/plus/src" "$suite/checks/plus" "$suite/holdout/plus"
cat > "$suite/inputs.json" <<'JSON'
[{"id":"plus","goal":"Increase the input integer by one."}]
JSON
cat > "$suite/projects/plus/src/plus.py" <<'PY'
def plus(n):
    return n
PY
cat > "$suite/checks/plus/test_positive.py" <<'PY'
from plus import plus

def test_positive():
    assert plus(1) == 2
PY
cat > "$suite/holdout/plus/test_negative.py" <<'PY'
from plus import plus

def test_negative():
    assert plus(-4) == -3
PY
```

- `inputs.json` lists 1–50 unique task IDs and goals. Use short ASCII IDs
  with letters, digits, dots, hyphens or underscores. Avoid leading dots.
- `projects/<id>/` contains only eligible UTF-8 Python and Markdown files,
  including any public tests. Leave out Git metadata, links, configuration,
  vendor trees and private files. Prax tracks the files in a new Git checkout.
- `checks/<id>/` and `holdout/<id>/` each contain 1–32 flat, regular pytest
  modules named `test_*.py` or `*_test.py` up to 256 KiB each. At least one
  public or acceptance test must fail on the original to trigger repair.

## Collect two batches

The following commands make real model requests and may incur charges.
Use the signed-in Codex CLI or replace the Codex flags with `--model NAME`
for a configured, tool-capable Prax alias. Add `--codex-model ID` to pin the
model. Record the Prax revision, Python and pytest versions and model settings
alongside each batch. Change only the variable you intend to compare.

```sh
prax score --collect --suite "$suite" --output "$work/a" --label before \
  --repeat 2 --allow-tests --codex --codex-effort low
prax score --collect --suite "$suite" --output "$work/b" --label after \
  --repeat 2 --allow-tests --codex --codex-effort medium
```

Collection freezes goals, project text and acceptance modules before the first
attempt. It never opens holdouts or reference solutions. The selected provider
can see the goal, public project material, patch, public failures and aggregate
acceptance results. Private checks run in separate copies. Their source stays
local. Keep the output private because it includes project files, model decisions,
test identifiers, diagnostics and temporary acceptance files during a run.

Each batch needs a new directory outside the suite under an existing parent.
Attempts run sequentially, starting at 1, with a fresh Git checkout and a fixed
commit date. Every attempt has 300 active seconds, 12 model calls, 24 tool
calls and up to 3 candidates. Review and a possible single retry share that
budget. The example schedules two attempts per batch. `--repeat` accepts 1–100.

## Keep previously passing cases

An optional `regression/<id>/` directory supplies private tests for behavior
that already works. Use the same module format as `checks/<id>/`. Each
selected directory is frozen before collection. The original implementation
must pass these tests. Failed proposals receive counts and exception categories,
without source or assertion text. Keep `holdout/<id>/` separate. These cases
are only run after collection and cannot influence the candidate.

When a new edge case exposes a regression, retain the original scores.
Recheck the same submissions with a new version of the holdout. If you promote
a case to protection, record this as a different experiment because the agent
now receives feedback about that case.

## Replay and compare

```sh
prax score "$work/a" --suite "$suite" --allow-tests --output "$work/a.json"
prax score "$work/b" --suite "$suite" --allow-tests --output "$work/b.json"
prax score --compare "$work/a.json" "$work/b.json" --output "$work/delta.json"
```

Inspect `summary.independent` over `summary.planned`. An independent success
requires a review-ready final candidate, a passing replay and zero interventions.
Compare the first and final proposals, check `overclaims` for ready candidates
that failed verification, and inspect individual regressions in `pairs` even
when totals tie. Missing attempts and invalid reports still count toward
`planned`. Unknown usage is reported separately. A small sample cannot establish
a general improvement.

The collector atomically updates `submissions.json` after each attempt. Each
`<id>-<repeat>/` holds a `project/` and delivery records in `run/` when available.
A completed loop writes the manifest's SHA-256 to `SEALED`. This checksum
cannot authenticate an operator or prove a test passed. Collection exits with
2 for input errors, attempt exceptions or changed checkouts. A zero exit code
means collection finished and says nothing about the score. An interruption
can leave an unsealed batch. Keep its evidence and use a new output for any
rerun. Never edit a failed slot or silently replace an attempt.
