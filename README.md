# Prax Agent

**Ask your coding agent to prove the fix.**

Prax Agent is an open-source harness for coding agents. Run `prax work` in a Git repository and describe your goal and permissions. Prax uses project history to plan the task, delegates implementation to Codex, then independently checks **which tests cover each requirement**. It can request another pass within budget or report what's still unresolved and why.

[简体中文](README.zh-CN.md) · [Workflow](#how-it-works) · [Quick start](#quick-start) · [Results](#evaluation) · [MIT](LICENSE)

> **2.1.0 is the stable release. Version 1.0 is in maintenance.** You can still call models directly with `prax prompt` and `prax repl`. Prax Shift, one-shot verification, scheduling, notifications, skills, custom agents, MCP tools, memory, and writing workflows are also available in 2.1.
>
> [1.0 docs](docs/v1/README.md) · [1.0 中文文档](docs/v1/README.zh-CN.md) · [Model setup](docs/v1/getting-started.md)

## How it works

In this `prax work` example, you authorize code changes, offline verification, and follow-up fixes. Prax plans and verifies the work. Codex edits the code and runs its own tests.

![Prax Agent architecture. You set the goal and permissions. Prax plans, Codex implements, and Prax independently reviews and retests in an isolated copy. Evidence, scope and budget determine whether to deliver, retry or pause.](docs/assets/work-architecture.svg)

**What makes the review independent?** Planning, execution, and review have separate contexts, even when they use the same model. The reviewer sees the goal and current code without the executor's self-assessment. Prax runs selected tests in an isolated copy and checks their assertions and results. If it detects that no tests ran or all were skipped, it cannot accept the run.

**What happens when a check fails?** When a baseline snapshot is available, Prax can run the same case before and after the change. It can retry failures attributable to the patch within scope and budget. It reports pre-existing failures, unclear ownership, and missing evidence separately so you can decide what to do next.

<details>
<summary><strong>Models, permissions, and recovery</strong></summary>

- **Models and history.** `prax work` currently uses Codex for execution. Set `PRAX_PLANNER_MODEL` and `PRAX_REVIEW_MODEL` to select planning and review models separately. Prax can search accessible local records from Prax, Codex, Claude Code, Gemini CLI, and some CodeBuddy projects, then check them against current code. [Session handoff](docs/conversation-handoff.md) depends on readable records. Prax cannot access a model's private memory.
- **Projects and network.** Previous sessions grant no new permissions. Other projects are read-only and consulted only on explicit request. `--allow-network` affects the executor's access to the network for project work. The model still needs a connection.
- **Test isolation.** Offline verification uses a macOS sandbox with a separate working copy, home directory, and temporary directory. It blocks network access and writes to the original project. If the sandbox is unavailable, verification stops. This isolation covers the verification step only. Use trusted projects.
- **Time and recovery.** For offline repairs with independent verification, `PRAX_TASK_SECONDS=600` sets a shared budget across the task, repairs, and resumes. The range is 1–1800 seconds, default 1800. For other tasks this setting applies only to planning. With a valid checkpoint, `prax work --resume <run-id>` rechecks permissions, the working tree, and time left before continuing.
- **Platforms and privacy.** We verified small Python projects on macOS. Maven projects also need Java, Maven, and cached dependencies. Equivalent offline verification on Linux and Windows remains unverified. Records under `~/.local/share/prax/work/<project-id>/.prax/runs/` can contain code and business data. Redact them before sharing.

The [core principles](docs/CORE-PRINCIPLES.md) describe three layers. The Environment Runtime manages repositories and processes. The Adaptive Autonomy Controller decides when to continue or ask for human input. The Evidence Plane retains test results and delivery records. See also the [repository harness](docs/repository-harness.md) and [design for long-running tasks](docs/7x24-harness-architecture-evolution.md).

</details>

## Quick start

Use **macOS, Git, Python 3.10+, and a signed-in Codex CLI**. We tested this example with Python 3.12 and pytest 9. Run `codex login` if needed. The default setup uses your existing sign-in and requires no separate Prax API key. The CLI currently displays most prompts and reports in Chinese.

### 1. Install Prax Agent 2.1.0

For the npm install, you also need Node.js. In an empty directory, create a Python environment for the launcher and offline tests.

```bash
python3 -m venv .venv-prax
source .venv-prax/bin/activate
npm install --prefix "$VIRTUAL_ENV" --ignore-scripts --no-audit --no-fund praxagent@2.1.0
python -m pip install -r "$VIRTUAL_ENV/node_modules/praxagent/requirements.txt" 'pytest>=9'
export PATH="$VIRTUAL_ENV/node_modules/.bin:$PATH"
prax --version
```

Alternatively, activate a virtual environment in the 2.1.0 source tree and run `python -m pip install '.[delivery]'`, or [install the wheel](docs/work.md#安装) from the GitHub release.

Expect `prax 2.1.0`. Keep this environment active and install your project's test dependencies into it. Offline verification cannot download missing packages.

### 2. Give Prax a task

Choose either path below. Model requests use your account quota and may include relevant code and history. Use trusted projects and keep credentials and personal data out of the task.

**Review your project in read-only mode**

Enter the root of a Git project with at least one commit. First run `--check` to inspect your repository, sign-in, model settings, and test tools without calling a model or running project code. Once you've checked the environment, start a read-only session.

```bash
prax work --check
prax work --read-only
```

If Prax can't detect a Python or Maven test environment, the check will flag independent verification as unavailable. You can still use read-only analysis. At `Prax ›`, paste this request as a single line.

> Review the latest commit without changing any files. What changed for users, which existing tests cover that behavior, and what's still untested?

Prax shows its plan, the files it inspects, and command results. When the status prompt appears, enter `进度` for the current step. Enter `exit` after the task to return to your shell.

**Ask Prax to fix and independently verify a bug**

With permission, a standard `prax work` session edits your working tree directly. Changes remain after an interruption or failed verification. To review and approve a patch before applying it, use [`prax deliver`](docs/delivery.md).

<details>
<summary><strong>Try it in a disposable repository · Why do 13 bottles fit in one crate?</strong></summary>

Return to the Prax Agent source root with your virtual environment active. Run these commands in Bash or Zsh to copy the [packing example](examples/investigation/order.py) to a temporary directory, switch into it, and create a local commit there.

```bash
demo="$(mktemp -d)" &&
cd examples/investigation &&
cp RULES.md order.py packing.py \
    test_packing.py "$demo/" &&
cd "$demo" &&
git init -q --template= &&
git add RULES.md order.py \
    packing.py test_packing.py &&
git -c user.name=Demo \
    -c user.email=demo@example.invalid \
    -c commit.gpgsign=false \
    commit -qm "Packing example"
```

Run the existing test and the sample order.

```bash
python -B -m pytest -q \
    -p no:cacheprovider
python -B order.py
```

The test passes, yet `order.py` reports one crate for both 12 and 13 bottles. The [packing rules](examples/investigation/RULES.md) say a crate holds at most 12 bottles and a partial crate counts as a full one. Start Prax in this temporary repository.

```bash
prax work --check && prax work
```

At `Prax ›`, paste the request as a single line.

> The order for 13 bottles shows one crate. RULES.md says it should take two. Reproduce and fix this. Preserve zero and full-crate behavior. Edit only packing.py and test_packing.py. Keep the existing test and add regression coverage. You may run offline tests, verify independently, and retry within scope. Don't commit or push.

When the task ends, enter `exit` and rerun the order and tests in the temporary directory. Expect one crate for 12 bottles and two for 13. The final command checks five quantities and produces no output on success.

```bash
python -B order.py
python -B -m pytest -q \
    -p no:cacheprovider
python -B - <<'PY'
from packing import crates
counts = [0, 1, 12, 13, 24]
expected = [0, 1, 1, 2, 2]
actual = list(map(crates, counts))
assert actual == expected, actual
PY
```

</details>

### 3. Inspect the result

In the project where you ran Prax, inspect the latest result, execution trace, outstanding findings, and working tree. These commands make no new model requests.

```bash
prax work --result
prax work --trace
prax work --findings
git status --short
git diff
```

Use `git status --short` to spot untracked files whose contents `git diff` omits.

**After an interactive session, read the report from `prax work --result`.** A zero exit code from `exit` means the session closed normally. A zero exit code from a query means it found the record. When you run a repair with `prax work "your request"` or resume it with `--resume`, exit code `3` means Prax could not fully verify delivery.

## Evaluation

**Why would Prax ask for review when the patch passed every hidden check?**

In a `more-itertools` sliding-window repair, all 4 original tests and 3 hidden checks passed, yet 2 tests still failed in Prax's independent verification. After a follow-up request, all 226 retained checks passed on replay. Overlapping changes in the working tree made it unclear which edits belonged to the task, so Prax still returned `3`. The follow-up has its own record. The first result stands.

The two Beta batches below ran on December 21, 2026, with 600 seconds per task. The project defined the external checks in advance and ran them outside Prax. Full delivery required a normal finish within budget, confirmation by both Prax verification and its final report, and passing external checks.

| Measure | Regression | New tasks |
| --- | ---: | ---: |
| Passed external checks | 18/20 | 19/20 |
| Confirmed by Prax | 14/20 | 11/20 |
| **Full delivery** | **13/20** | **11/20** |
| Confirmed but failed external checks | 1/14 | 0/11 |
| Timed out | 1/20 | 0/20 |
| Median time | 295 s | 243 s |

The regression batch included 9 Python and 11 Java tasks. The new tasks replayed historical fixes from 5 open-source Python projects. Prax reported a concrete reproduction before editing on 18 of those 20 tasks. The tasks and criteria differ across batches, so these figures cannot establish a general success rate or a trend. These are summaries of archived local runs. Raw conversations remain private.

In a [`python-dotenv` repair replay](docs/assets/work-replay.svg), all 50 original tests missed a comment parsing bug. Four of the 10 new regression tests reproduced it on the old code. After the fix, all 71 tests passed, including 11 independent checks added by Prax.

Current priorities include finding counterexamples earlier, tracking individual subtests, and distinguishing a resumed task's edits from other work. [Run your own comparison](docs/experiments.md) · [Earlier benchmarks and criteria](docs/BENCHMARKS.md)

## Documentation and contributing

- **2.1.0** · [Setup and first task](docs/work.md) · [Patch approval](docs/delivery.md) · [Read-only investigation](docs/investigation.md) · [Session handoff](docs/conversation-handoff.md) · [Changelog](CHANGELOG.md)
- **1.0 maintenance** · [Original documentation](docs/v1/README.md) · [Prax Shift (Claude or Codex)](docs/prax-shift-spec.md) · [One-shot verification](docs/verification-tasks.md) · [Codex project setup](docs/codex-project-install.md) · [Scheduling](docs/schedule.md) · [Weekly briefs](docs/brief.md)

<details>
<summary><strong>1.0 skill example · How do you verify release notes?</strong></summary>

The [release notes example](https://github.com/PraxWorks/prax-agent/tree/8d1ece5b2513759fc63922334f4dd0678c034156/examples/release-notes-demo) uses `prax prompt` with the `release-notes` skill. Of the 13 commits after `v0.1.0`, one only bumped the development version and should be omitted. Early runs exposed missing tool registration, attempts to edit files that didn't exist, and dropped issue references.

The [acceptance script](https://github.com/PraxWorks/prax-agent/blob/8d1ece5b2513759fc63922334f4dd0678c034156/examples/release-notes-demo/assertions.sh) checks seven groups of conditions. It looks for exactly one `[0.2.0]` entry in `CHANGELOG.md`, a breaking-changes section first, omission of the version bump, all five issue references, and a nonempty announcement. The last two checks require that the `v0.2.0` tag be absent and that Git report changes only to `CHANGELOG.md` and `docs/releases/`, excluding `.prax/`.

The checks inspect the final state. Run `replay.sh` in a disposable copy because it deletes and rebuilds its sibling `sandbox/` directory.

</details>

Reproducible issues and regression tests are welcome. Include the version, environment, expected behavior, and redacted actual result. See the [contributing guide](CONTRIBUTING.md).
