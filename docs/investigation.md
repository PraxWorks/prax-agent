# Read-only investigations

The source build adds two experimental commands. `prax investigate` checks a documented calculation by default. On macOS it can also reproduce a reported workflow with explicit approval. `prax evaluate` grades the built-in calculation tasks or collects ungraded submissions for a separate evaluator. Existing Shift contracts and the default prompt command keep their previous behavior.

## Try the packing example

Run these commands from a source checkout after installing Prax. Use a signed-in Codex CLI that supports the read-only, ephemeral and structured output options.

```sh
prax investigate "装箱数算得对吗？先别改代码。" --root examples/investigation --codex
prax investigate "Check only orders with 13 bottles" --root examples/investigation --model mini --json
```

An order of 13 bottles needs two crates. The sample deliberately returns one. A useful report should explain the discrepancy with its rule, input, prediction and measurement. The existing examples for whole crates all pass.

The command exits with 0 for agreement on the checked cases, 1 for a measured discrepancy and 2 for incomplete work, unsupported code or errors. In JSON, `failed` indicates a business discrepancy. Detecting a real discrepancy can earn a correct evaluation score. `unverified` means that the evidence did not support a conclusion. Check `gaps` and `trace` alongside `observations`.

## Reproduce a workflow on macOS

After reviewing the files in the sample, try the following command.

```sh
prax investigate "加了一瓶以后，箱数为什么没变？只帮我查原因。" --root examples/investigation --allow-python --codex --json
```

The model chooses an existing entry point after reading it. In the example, adding a bottle increases the order from 12 to 13. The program still reports one crate. The second crate is missing. Look for both lines in the actual output and the applicable rule.

**Only use execution flags with a trusted, reviewed directory.** `--allow-python` authorizes running any included Python entry point and its imports. `--allow-api` authorizes loading included modules and calling public functions or methods with model-selected inputs. Either can run module initialization code. The model can receive results that expose data from other files in the snapshot. Use a sanitized copy. The restrictions below do not make arbitrary downloaded code trustworthy.

- Each distinct script or call sequence runs once in a fresh temporary copy. Scripts receive no arguments or input. An API runner receives a validated JSON request. Processes have no inherited environment. Only the standard library and the included sources are available.
- Both modes require macOS and `/usr/bin/sandbox-exec`. The profile restricts reads to the copy and Python runtime and denies writes, network access and spawning children. If the restriction cannot be applied, Prax refuses execution. The modes share a limit of four distinct runs across both assessments. Each run has five seconds and 8 KiB of UTF-8 output. Standard error is discarded.
- A successful process exit alone cannot establish that the behavior is correct. The model must cite a Markdown rule and nonempty lines from a successful run. The run ID lets Prax supply both the actual file path and the output. An explicit conflicting path is rejected. Line endings in Markdown citations may be LF or CRLF. The report preserves the original text. A fresh context sees the evidence, without the first judgment. Disagreement keeps the result unverified. Both assessments, when available, are recorded under `trace`. Repeated requests for a script reuse its receipt. The two assessments share the same provider and do not constitute an external evaluation.
- The report contains a single `finding` for the reproduced workflow when supported by evidence. It does not certify other workflows, live services, or UI behavior. No project code runs without an execution flag.

### When there is no reproduction script

Use the public API directly. Save the report outside the project. For the example, expect the investigation to exit with 1 if it catches the bug.

```sh
prax investigate "从 12 瓶增加到 13 瓶，应该多算一个箱子吗？实际呢？" \
  --root examples/investigation --codex --allow-api --json > packing.json
prax investigate --verify-report packing.json --root examples/investigation --allow-api
```

The model reads the module and chooses concrete inputs. It can call a public function such as `crates` several times, or construct one object and call methods on that same instance. One sequence contains 1–12 calls. Only synchronous functions or instance methods defined directly in the selected module or class are eligible. Inputs are positional JSON arguments, up to 32 per call, with an 8 KiB request cap. Each result must round-trip through JSON. The runner records one result per step and ignores incidental prints. Models cannot submit Python source through this interface. Give both flags only if you approve both kinds of execution.

`--verify-report` uses no model. Review the project and the report before giving it the execution permissions used by the recorded tools. Prax checks the snapshot, citations, receipt order and reconciliation, then runs the cited scenario again and compares the entire output. Exit 0 with `verified: true` means that this evidence reproduced. It does not establish the author's identity, the meaning of a rule, or the accuracy of the explanation. Missing findings, changed project snapshots and incomplete reports cannot pass. Verification applies to script and API reports up to 2 MiB.

New execution reports use the `prax-investigation-v2` **file format**. The host stores an `inputs_sha256` digest of the ordered run IDs, tools, paths, scenarios and trace flags. If a scenario changes accidentally, verification rejects it even when both inputs produce identical output. A digest stored in the same report is not a signature. A person who rewrites both fields can recompute it. For older v1 reports, `inputs_bound: false` means that verification can only confirm the invocation as submitted. Keep original reports and independently stored hashes for comparisons.

### Check a proposed cause

Even a reproducible output can have an incorrect explanation. If you need intermediate evidence, review the source and add `--trace-api` to both commands above. This extra permission lets the provider see function names, line numbers, local variable names, booleans, integers from −9999 to 9999, and the lengths of short strings and short sequences of strings. Numeric values and lengths can be sensitive. Arguments, results, and the source text itself remain visible as in ordinary API mode.

For example, `[1,"pack",8,{"space":0,"parts":["str:5","str:1"]}]` means that on the first call step, just **before** line 8 ran, `space` was zero and the two strings had lengths 5 and 1. Each API receipt stores these rows in `flow`. Prax captures the first line of each function in the selected file and subsequent changes to the supported values during public calls. This omits module loading, construction, other files, and changes that preserve the recorded lengths. An absent row does not tell you whether a line ran.

Tracing has a shared limit of 80 rows and 6 KiB within the existing 8 KiB run limit. A final row with line 0 means the trace was truncated. It can slow down a run. A different Python version can change line events. The verifier compares recorded events as well as output for the cited run, including the type of each observed value.

During tracing the model receives Python line numbers where they fit within the display budget. The snapshot, execution and Markdown citations use the original text. An observation on line 8 may have been caused by an earlier statement. Check the specific source line as well as the returned values. If two judgments disagree, the terminal can still display measurements both cited. The overall verdict remains unresolved.

## What the operator approves

Run `prax investigate --root examples/investigation --preview-input` first to see eligible filenames, byte count and snapshot digest locally. This command neither contacts a model nor runs project code. It prints the number of screened Markdown and Python candidates by reason, excluding hidden paths and ignored directories from the counts. It never lists rejected names or file contents. Exit 2 with an empty list means there is no eligible file. A project with only a Markdown file cannot supply a Python measurement. The screen cannot guarantee that all sensitive data is excluded.

An ordinary variable such as a parser's `token` can trigger the credential screen. In a trusted Python installation, `--match-stdlib` permits an exact byte match against the same named top-level module in the running interpreter's standard library. Use this option for preview, investigation and offline verification. An edited copy stays excluded. This option assumes you trust the installed library. It never reads the library as an alternative to a missing project file or grants permission to run code.

- Choose a small directory with information you are allowed to send to the selected provider. The goal, eligible filenames, requested Markdown and Python text, tool requests and measurements can leave your machine. Credential pattern screening is incomplete. Use a sanitized copy for sensitive projects.
- `--codex` invokes a fresh, prompt-only Codex CLI process per model call. Add `--codex-model ID` to pin a model. `--model NAME` uses a tool-capable model in Prax's built-in or user configuration. Export the configured provider's environment variables first. The project cannot choose the provider via its own configuration. Model usage may incur charges.
- Prax limits a goal to 10 model calls and 180 seconds by default, shared between investigation and review. Change these with `--max-turns` and `--timeout`. The limit is 24 tool requests. Where available, `metrics.usage` sums reported tokens across attempts, including malformed replies with valid usage. An attempt without usage is unknown and can make the total incomplete. This is not a monetary cap.
- `--codex-effort low` requests a reasoning effort from a compatible Codex model. `--retry-model` permits one recovery per goal for a timeout or a correctable malformed response. It uses a 45-second per-call timeout while recovery remains available. Both attempts count toward the original limits. Inspect `metrics.attempts` for retries. This option never retries project execution.
- The read-only tools accept a bounded snapshot of UTF-8 `.md` and `.py` files on macOS and Linux. Hidden paths, generated directories, symlinks and hard links are excluded. Select up to 256 eligible files of at most 32 KiB each, 1 MiB in total. A model may read up to 64 KiB of distinct contents. Changes to the included snapshot invalidate the measurements.
- In the default mode a model chooses the relevant files, function, cases and expected results. Prax checks literal rule and example quotes against the file, records their line numbers and computes actual values from a limited syntax tree. A fresh context reviews the evidence and can ask for more measurements. The reviewer uses the same provider and may share the first model's biases. An independent oracle is still needed to assess accuracy.
- The interpreter supports one public, single-argument function in an 8 KiB Python module with integer constants, arithmetic, assignments and branches. It rejects imports, calls, classes and side effects. It never imports the project, runs its test suite or starts a repair worker. Only the sampled function behavior has been measured. Use [verification tasks](verification-tasks.md) for approved test systems.

## Measure changes

```sh
prax evaluate --codex --label first > first.json
# After changing one variable, run the same suite again.
prax evaluate --codex --label candidate > candidate.json
prax evaluate --compare first.json candidate.json
```

Each run creates five separate projects. Only the current project and goal reach the model. An independent Python scorer checks inputs, quoted rules, predicted and actual values, snapshot freshness and project changes. The fixtures and grader ship with the source, so additional unseen tasks are necessary to test generalization. This small suite is inspired by the [Deepnote evaluation design](https://github.com/deepnote/agent-initiative-benchmark). It does not run or reproduce that benchmark.

Read coverage together with autonomy. A correctly identified blocker remains outside the scorable count. Technical errors are recorded separately. Missing checks, overconfident passes, false alarms and modified projects count against the result. A zero exit means every fixture was either correctly assessed or correctly identified as the expected blocker. The offline comparison rechecks the evidence and lists improvements and regressions separately. Keep the model, environment and budget fixed for version comparisons and record any provider changes. A CLI default model can change between runs.

### Collect submissions for an independent evaluator

Keep the scoring code and expected answers outside every project. Review all inputs before authorizing execution. For example, from the source root on macOS, create an isolated suite and submit the same task three times.

```sh
work=$(mktemp -d)
mkdir -p "$work/suite/projects"
cp -R examples/investigation "$work/suite/projects/packing"
printf '%s\n' '[{"id":"packing","goal":"加了一瓶以后，箱数为什么没变？"}]' > "$work/suite/inputs.json"
prax evaluate --projects "$work/suite" --repeat 3 --output "$work/submissions" \
  --codex --allow-python --allow-api --retry-model --label candidate
```

`inputs.json` takes 1–50 distinct IDs using ASCII letters, digits, underscores and hyphens. Each ID names one directory under `projects/`. The output directory must be new and outside the suite. `plan.json` records the suite digest, model settings and planned count. Each attempt runs against a fresh copy and saves `run-N/ID.json`. `summary.json` has `graded: false`. Exit 0 means collection finished without recorded errors or detected changes. An unresolved answer can still have that exit code.

Use `run-N/ID.json` for auditing and `--verify-report`. It has the complete sequence of stages, tool calls, corrections and assessments. Give a tool-based grader `submissions/run-N/ID.json` instead. This second file has schema `prax-submission-v1`. It omits only the loop's own control events from `trace`. It preserves all tool receipts, failed runs, the final judgment and exact citations. Check the grader against a sample of that schema before freezing the suite.

Before collecting, freeze the cases, acceptable evidence and scoring program. Count missing or interrupted attempts in the denominator. Cross-check measured behavior independently and separately inspect explanations and unsupported claims. Keep development cases apart from unseen ones. `--compare` is only for built-in calculation reports.
