# Draft a weekly release brief

`prax brief` prepares an editable Markdown draft on your machine. It has no delivery
channel. The selected model receives your goal, the meeting headings and the
nonblank lines of the reports you choose. Only use material you may share with
that provider. The previous meeting's body, the draft on disk, local paths and
human edits stay out of those requests.

## Try the synthetic release review

Run these commands from the repository root. Choose a new output path. Use
`--codex` with the signed-in CLI or replace it with `--model NAME` for a
configured Prax model.

```sh
prax brief --codex \
  --goal '按上次周会格式整理上线风险，先不发' \
  --template examples/brief/previous.md \
  --report examples/brief/initial.md \
  --output weekly/draft.md
```

Compare the draft with the [previous outline](../examples/brief/previous.md)
and the [initial checks](../examples/brief/initial.md). The team is holding
the release. Payment retries produced two duplicate charges in 50 attempts.
Rollback took 18 minutes against a 10-minute limit. The sign-off is missing.

Add a meeting note to `weekly/draft.md` and save it. Supply the reports in
chronological order, keeping any earlier evidence that still applies.

```sh
prax brief --codex \
  --goal '按上次周会格式整理上线风险，先不发' \
  --template examples/brief/previous.md \
  --report examples/brief/initial.md \
  --report examples/brief/update.md \
  --output weekly/draft.md
```

The [retest](../examples/brief/update.md) closes the payment issue and confirms
sign-off. The updated open risks should include only rollback. Its latest run took
12 minutes. The next retest date is still unknown. Check that your meeting note
survived and follow the filename and line references to verify the figures.

## What Prax checks

- Use plain UTF-8 Markdown with one `#` title and 1–8 distinct `##` headings
  in the template. Prax keeps their wording and order and fills each section
  with bullets. Tables and arbitrary formatting are outside this format.
- Supply 1–12 reports. Use distinct basenames for all inputs. The combined
  limit is 64 KiB. Files must be regular files without links.
- Prax validates the structure and cited line IDs, including at least one
  reference to the latest report. A fresh model context checks the proposal
  against the full set of selected lines. There are at most four model calls
  including retries. If review fails or the files change during generation,
  the command stops before replacing the draft. Semantic review can miss
  mistakes. Check consequential claims against the reports.
- Keep the adjacent `draft.md.prax.json` file. It holds the previous generated
  text and source digests locally. Treat both files as private. An existing
  draft without its companion is protected from overwrite.
- Local edits on unchanged lines are replayed after review. When a changed
  passage overlaps new evidence, Prax keeps the human wording in a separate
  note for reconciliation. The model has not checked your edits. A changed
  draft discovered before replacement stops the update.
- A successful JSON receipt contains `status: "draft"`, `sent: false`,
  the output SHA-256, the model, usage when known, and counts for generated
  risks, missing information and preserved edits. No recipient or sending
  option is available.
