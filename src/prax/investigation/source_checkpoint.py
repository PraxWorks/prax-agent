"""Find small current-file ranges while Codex is offline. No patch text leaves this module."""

from __future__ import annotations

import os
import subprocess
from collections import Counter
from pathlib import Path

from ..core.console_progress import _source


def _git(root, *args):
    return subprocess.check_output(
        ["git", "--no-optional-locks", "--literal-pathspecs", "-c", "core.fsmonitor=false",
         "diff", "--no-color", "--no-ext-diff", "--no-textconv", "--no-renames",
         "--diff-filter=AM", *args], cwd=root, timeout=5, stderr=subprocess.DEVNULL,
        stdin=subprocess.DEVNULL,
        env={**{k: v for k, v in os.environ.items() if not k.startswith("GIT_")},
             "GIT_NO_LAZY_FETCH": "1", "GIT_TERMINAL_PROMPT": "0"},
    )


def _ranges(patch):
    # Parse only Git hunk headers. Never infer relevance from patch contents.
    for line in patch.split(b"\n"):
        if not line.startswith(b"@@ -"):
            continue
        _, _, new, _ = line.split(b" ", 3)
        start, _, count = new[1:].partition(b",")
        first = int(start)
        end = first + int(count or b"1")
        for pos in range(first, min(end, first + 28 * 5), 28):
            yield pos, min(pos + 27, end - 1)


def changed_excerpts(root, question, leads, read_source):
    """Only files named in the task or already selected as project leads.

    Return advisory data. It can never replace a verified citation. The same
    reader as normal diagnosis checks every path, line and size constraint.
    """
    names = [os.fsdecode(n) for n in _git(root, "--name-only", "-z", "HEAD", "--").split(b"\0") if n]
    counts = Counter(Path(n).name for n in names)
    named = {n for n in names if n in question or (counts[Path(n).name] == 1 and Path(n).name in question)}
    selected = named or {lead["path"] for lead in leads}
    excerpts = []
    remaining = 20000
    for name in sorted(selected.intersection(names))[:6]:
        if not _source(root, root, name) or (root / name).stat().st_size > 2_000_000:
            continue
        patch = _git(root, "--unified=12", "HEAD", "--", name)
        accepted = 0
        for start, end in _ranges(patch):
            if accepted == 7 or len(excerpts) >= 22:
                break
            try:
                item = read_source(root, {"path": name, "start": start, "end": end})
            except (ValueError, OSError, RuntimeError):
                continue
            cost = sum(map(len, item["lines"]))
            if cost <= remaining:
                excerpts.append(item)
                remaining -= cost
                accepted += 1
    return excerpts
