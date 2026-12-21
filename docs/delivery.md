# Reproduce a failure and review a patch

`prax deliver` prepares a change in a separate, private run directory. It never
automatically stages, commits, pushes or publishes a patch. The original checkout
changes only through a later `--apply` with the full approval digest.

This version targets small, trusted Python projects on macOS with Git, a local
checkout, Python 3.10+ and pytest 8 or newer in the Prax environment. Install
`python -m pip install -e '.[delivery]'` in a virtual environment from the source
root. For the npm launcher, also install `python -m pip install 'pytest>=8'` in
the active Python environment. Use a signed-in Codex CLI with `--codex`, or a
tool-capable model alias with `--model NAME`.

## Try a project with a missing test

The [packing example](../examples/investigation/RULES.md) charges one crate
for every started box of twelve bottles. All its current tests use whole boxes.
Run from the Prax source root with the virtual environment active.

```sh
demo="$(mktemp -d)"
mkdir "$demo/shop"
cp examples/investigation/*.py examples/investigation/*.md "$demo/shop/"
git -C "$demo/shop" init -q --template=
git -C "$demo/shop" add .
git -C "$demo/shop" -c user.name=Demo -c user.email=demo@example.invalid \
  -c commit.gpgsign=false -c core.hooksPath=/dev/null commit -qm "Packing example"

prax deliver '装箱统计加一瓶结果好像不对。有问题就修好，整箱计费别变。' \
  --root "$demo/shop" --output "$demo/review" --codex --allow-tests --discover
```

Look at the reported inputs and the project rule. For example, thirteen bottles
require two boxes. A model may choose different inputs or fail to reach a decision.
A green original suite alone cannot authorize a repair. With `--discover`, the agent
chooses 2–8 distinct examples of one public, directly defined module function taking
positional JSON arguments and returning JSON. It must quote a Markdown rule. A fresh
reader receives the document and inputs without the code, previous predictions or
measured answers. Both predictions must agree exactly before measurement. Each
example runs in a fresh interpreter. An unsupported interface, inconsistent evidence
or failed measurement cannot establish a defect.

If the status is `ready_for_review`, inspect all proposed code, its scope, the review
and the test outcomes. Verification reruns the original and changed project without
a model. The two commands below leave the original files intact.

```sh
cat "$demo/review/candidate.patch"
prax deliver --verify "$demo/review" --root "$demo/shop" --allow-tests --discover
```

For an intentional local write, copy the full `approval` value you reviewed in
`report.json`. Repeat the permission flags used for verification. The example
requires you to replace a placeholder so that inspection remains a separate step.

```sh
prax deliver --apply "$demo/review" --root "$demo/shop" --allow-tests --discover \
  --approve 'REPLACE_WITH_THE_REVIEWED_DIGEST'
git -C "$demo/shop" diff
```

## Use existing or independent tests

By default Prax selects all tracked `test_*.py` and `*_test.py` files. Narrow the
selection with repeated `--test` arguments. Give `--scope` once per editable file
to narrow the write limit. Prax skips dirty implementation files for edits and
protects test/configuration paths. A proposal can edit up to six clean, tracked
Python implementation files. It cannot add files, rename them, edit the test
selection or supply a shell command.

```sh
prax deliver 'Fix the blank invoice rows. Keep the old file format working.' \
  --root ./shop --test tests/test_invoice.py --scope src/invoice.py \
  --acceptance ./invoice-checks --output ./invoice-review --allow-tests --model NAME
```

An external `--acceptance` directory must be outside the project and contain only
1–32 plain, unlinked test modules. The agent sees aggregate results for these
checks. The run record includes case identifiers and outcomes. Supply the same
directory when verifying and applying. Use either this mode or `--discover`.
For an unbiased estimate, keep a further set of [held-out checks](experiments.md)
out of the entire development run.

The default budget is 12 model calls, 24 tool requests, three proposals and 300
active seconds. Author and reviewer share those limits. One recovery on a timed-out
or malformed response is available unless disabled by `--no-retry`. An explicit
`--fallback-model NAME` permits sharing the same authorized material with that
additional tool-capable provider when the primary connection is unavailable.
Project-local model configuration cannot select an endpoint here. There is no
automatic provider switch for an invalid action, a test failure or a missing
execution environment.

## Check progress or recover

- Use `prax deliver --status RUN` for the latest receipt. Use
  `prax deliver --cancel RUN` to request a stop at the next checkpoint.
- Pass `--pause-after-baseline` to pause once the failing baseline is recorded.
  Repeat the original preparation command with `--resume` in place of that flag.
  Keep the same goal, checkout, tests, model settings, permissions and budget.
  A completed action is replayed from its saved result without another dispatch.
- `awaiting_receipt` means that a dispatched operation has no confirmed outcome.
  Inspect `state.json` or `writeback.json` and reconcile the project manually.
  There is no automatic replay of an unknown operation. A cancelled run stays stopped.
- `not_reproduced` means the selected checks did not show a failure.
  `expectation_disputed` means the independent readers disagreed. Review the
  specification. `checks_blocked` means the environment or collection was incomplete.
  `waiting_for_device` records a test raising the OS error `ENODEV` or `ENXIO`.
  Check the environment before a new run. This runner has no live device bridge.
  `model_blocked` can indicate an invalid response or a rejected native tool request.
  None of these states provides a write approval.

Only a reproduced failure with the same test identities, no skips or regressions,
all-green results and an affirmative independent review gets an approval digest.
A separate review uses a fresh context, usually on the same provider and model.
The operator still decides whether the result matches the real requirement.

## Boundary checks and disputed reviews

With `--allow-tests`, a green proposal also gets a bounded check derived from
selected public tests. Prax reads literal arguments to functions imported with
`from module import function` from changed modules. It compares up to 64 variants
in restricted copies of the original and the candidate. Supported variations
include decimal runs at and just beyond Python's conversion limit and naive
datetimes near the end of the supported calendar. A new interpreter limit
that did not occur on the original blocks the proposal unless a fresh reader
cites an explicit rule in the original files excluding every affected input
and a separate reviewer accepts that rule and the patch. Ordinary input
validation errors do not by themselves prove a regression. A zero count
means no supported variation was found. The check does not establish the
domain of legal inputs. Use explicit protection tests for project-specific limits.

For a rejected patch with a Markdown rule, a selected public test and enough
remaining calls, a fresh reader sees the objection, rules and selected tests
without implementation bodies. It can propose one literal example with a
quoted rule. The host restricts execution to a public function already called
by a selected test in a changed module. It compares scalar and container
types as well as values. Expressions, arbitrary code, and method calls are
unsupported. No raw return value or additional private test data is sent back.

Only a matching example can trigger another review. The reviewer must confirm
the same input, rule and output, and the entire patch. A mismatch, unsupported
example or missing approval leaves the rejection in force. The saved journal
retains each decision. Both `--verify` and `--apply` repeat the checks without
calling a model. Completed older records remain readable. Start a new run to
replace a paused record made with an older protocol.

## Protect behavior that already works

When a previous repair broke an edge case, save that case in a dedicated
directory outside the target project. Pass `--regression PATH` on the initial
run, resume, verification and approval. The directory follows the same file
rules as `--acceptance`. Use separate directories for the two sets.

Every protection test must pass on the original. A red protection test blocks
the run before repair. Put checks for known defects in `--acceptance` instead.
Prax runs the protection tests in fresh copies before and after each proposed
change. A regression prevents approval and can trigger another attempt within
the original budget. The author gets aggregate counts and a limited set of
exception class names. The test code, inputs, tracebacks and messages stay
out of the model request. Missing or changed checks invalidate the review.
Use genuinely new holdout tests for a separate assessment of the result.

## Projects that read data files

A missing data file can silently change application defaults. For instance, a
warehouse may use 12 units per carton in `packing.json` and default to 10 when
the file is absent. In that case an isolated test could give the opposite result.

For tracked JSON, JSONL, CSV, TSV, TXT, YAML and YML files in eligible paths,
delivery asks you to choose the inputs before running any checks. Pass
`--fixture packing.json` for each required file. Add `--omit-other-data` only
if you have checked that all remaining eligible data files are irrelevant.
Repeat this selection on resume, verification and application. A change to the
selected contents invalidates the snapshot even when Git HEAD is unchanged.

Selected data is read-only in the restricted test and discovery copies.
Prax keeps its contents out of the project reader and review packet. The model
can still see values returned by a function, tests or the application.
Only use non-sensitive fixtures. Select up to 32 regular tracked UTF-8 files,
each at most 1 MiB, within the overall project limit of 32 MiB.

Hidden, ignored, untracked and excluded paths and other file formats are
outside this check. Missing files, unavailable imports or denied file access
that raise an unhandled error during a test block verification. Silent
fallbacks for intentionally omitted or unsupported inputs may go undetected.
Check the real project separately before relying on a result.

## Trust, privacy and limits

Only select projects and goals you can share with the chosen model. The model
can receive paths and contents of eligible tracked Python and Markdown files,
including local changes, plus test summaries and opted-in observations. A basic
credential screen cannot identify every sensitive value. Keep confidential content
outside the selected checkout. Protect the run directory. It contains prompts,
evidence, proposed source and test metadata.

Prax uses a bounded snapshot of regular UTF-8 files and starts tests in fresh
macOS `sandbox-exec` copies with a restricted environment. Only scratch storage is
writable. There is no unrestricted execution fallback. The runner supports the
standard library, pytest and a limited set of imports including PyYAML. It disables
project conftests and external plugins. Fixtures depending on services, extra
packages or files beyond the snapshot may block. Choose explicit test modules in
large repositories. Reading is bounded, and review of a large project uses selected
files with a 64 KiB total limit.

This is intended for trusted projects. Python tests and the candidate share an
interpreter. The runner cannot attest to deliberately hostile code. Review digests
detect mismatches but are not signatures. Local locks coordinate cooperating Prax
processes. Each file replacement is atomic, with best-effort rollback if a later
replacement fails. Keep a clean recovery point before approving changes.
