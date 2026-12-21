# Authorize a weekly release brief

`prax schedule` records a local plan for a [Markdown release brief](brief.md).
You trigger each occurrence with `run`. Prax installs no timer, starts no
background service and sends no messages. Only an authorized run can request a
draft from the chosen model.

| Choice | What can happen this week | What can happen next week |
| --- | --- | --- |
| `propose` only | Keep a to-do | Keep the same to-do |
| `grant --mode once` | Run once when due | The original permission has expired or been used |
| `grant --mode every` | Run once when due | Run once if still authorized and the inputs match |

The table assumes the first occurrence falls this week. A one-time grant
covers the first eligible occurrence, even if you never trigger it. Missed weeks
are skipped. A new grant cannot reopen a week that already has a dispatch.

## Try the sample

Run from the repository root on macOS or Linux. The example starts at midnight
UTC today and expires four weeks later. Use a new, private directory for each
plan. Keep that directory in place for subsequent calls.

```sh
work=$(mktemp -d)
plan="$work/plan"
start=$(date -u +%Y-%m-%dT00:00)
end=$(python3 -c 'from datetime import datetime, timedelta, timezone
print((datetime.now(timezone.utc) + timedelta(weeks=4)).strftime("%Y-%m-%dT00:00"))')

weekly_release_brief() {
  prax schedule "$@" \
    --template examples/brief/previous.md \
    --report examples/brief/initial.md \
    --report examples/brief/update.md \
    --output "$work/release.md"
}

weekly_release_brief propose "$plan" --start "$start" --timezone UTC --until "$end"
prax schedule show "$plan"
```

Stop here to keep a to-do. The proposal records the goal, file paths and
schedule without opening the reports or contacting a model.

To approve the remaining weeks, review the template and reports and use the
following commands. Replace `every` with `once` for a single occurrence.
Use the signed-in Codex CLI or replace `--codex` on both commands with
`--model NAME` for a configured Prax model. To pin a specific Codex model, add
`--codex-model ID` to both commands. A provider default can change over time.

```sh
weekly_release_brief grant "$plan" --mode every --codex
weekly_release_brief run "$plan" --codex
cat "$work/release.md"
prax schedule show "$plan"
```

Granting permission checks the chosen inputs locally. Running shares your
goal, template headings and nonblank report lines with the selected provider.
Use approved material only. Model requests may incur charges. Supply reports
oldest first. Pass the same `--goal` each time if you customize the request.

Check the draft against the [retest](../examples/brief/update.md). The payment
issue is closed. Rollback still takes 12 minutes against a 10-minute limit.
Keep the adjacent `release.md.prax.json` file so later drafts can preserve
local edits. A successful run returns `draft`, the scheduled time, a SHA-256
digest of the saved file and `sent: false`.

## Check or withdraw permission

```sh
prax schedule revoke "$plan"
prax schedule show "$plan"
```

Revocation stops future dispatches. A draft already in progress can finish.
The local `plan.json` retains the plan ID, file paths, goal and history.
Its checksum detects accidental changes. Anyone with write access could
replace the data and checksum together. Keep the plan and drafts private.

Times use `YYYY-MM-DDTHH:MM` in the named IANA time zone, for example
`Asia/Shanghai`. The first trigger sets the weekday and local time. Each
window ends at the next weekly trigger or at `--until`, whichever comes first.
The deadline itself is excluded.

| Status | What to do |
| --- | --- |
| `todo`, `revoked` | Review the plan before granting permission. |
| `not_due`, `due` | Wait for the trigger or run the current occurrence. |
| `already_run`, `consumed` | Inspect the existing receipt. Another call cannot repeat the draft. |
| `expired` | A missed one-time grant can be renewed within the plan. A passed deadline requires a new plan. |
| `review_required` | Check the goal, output, model and ordered inputs. Changed source bytes, paths or model settings require an explicit new grant on the same plan. An ambiguous or missing clock time also blocks dispatch. |
| `awaiting_receipt` | Check the draft and local record. Prax recorded a dispatch without a verified outcome. It blocks retries and new grants on this plan. |

`run` exits with 0 for a verified draft and 2 for a blocked or failed run.
A failed command can leave a pending dispatch. Inspect `show` before taking
further action. The CLI has no automatic recovery for an unknown outcome.
