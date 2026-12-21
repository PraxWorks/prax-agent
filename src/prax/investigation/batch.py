"""Collect repeatable, ungraded answers. No answer key or grader enters a model request."""
from __future__ import annotations

import json
import os
from collections import Counter
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from .evidence import snapshot
from .submission import submission


def _projects(suite: Path):
    manifest, projects = suite / "inputs.json", suite / "projects"
    if (suite.is_symlink() or projects.is_symlink() or manifest.is_symlink() or not manifest.is_file()
            or manifest.stat().st_size > 131072):
        raise ValueError("Expected inputs.json and a local projects directory.")
    rows = json.loads(manifest.read_text(encoding="utf-8"))
    if not isinstance(rows, list) or not 1 <= len(rows) <= 50:
        raise ValueError("Expected 1 to 50 projects.")
    ids, tasks = set(), []
    for row in rows:
        if not isinstance(row, dict) or row.keys() != {"id", "goal"}:
            raise ValueError("Each input must contain exactly id and goal.")
        name, goal = row["id"], row["goal"]
        if (not isinstance(name, str) or not 1 <= len(name) <= 64 or not name.isascii()
                or not all(c.isalnum() or c in "_-" for c in name) or name.lower() in ids):
            raise ValueError("Use distinct project IDs with letters, digits, hyphens or underscores.")
        if not isinstance(goal, str) or not goal.strip() or len(goal) > 8000:
            raise ValueError("Invalid project goal.")
        ids.add(name.lower())
        _, digest = snapshot(projects / name)
        tasks.append((name, goal, digest))
    return tasks


def _state(root):
    # Compare copied files and their directories. Do not follow added symlinks.
    state = {}
    for base, dirs, files in os.walk(root, followlinks=False):
        for path in [Path(base), *(Path(base) / n for n in dirs + files)]:
            st = path.lstat()
            state[path] = st.st_ino, st.st_size, st.st_mode, st.st_mtime_ns, st.st_ctime_ns
    return state


async def _collect(run, origin, goal, digest):
    files, current = snapshot(origin)
    if current != digest:
        raise ValueError("Fixture changed since preflight.")
    with TemporaryDirectory(prefix="prax-sample-") as tmp:
        root = Path(tmp)
        for name, data in files.items():
            path = root / name
            path.parent.mkdir(exist_ok=True, parents=True)
            path.write_bytes(data.encode())
        before = _state(root)
        try:
            record = await run(root, goal)
            if record["goal"] != goal or record["snapshot"] != digest:
                raise ValueError
        except Exception as exc:  # noqa: BLE001 - a broken case still consumes its slot
            record = {"goal": goal, "snapshot": digest, "status": "error", "gaps": [type(exc).__name__]}
        try:
            unchanged = before == _state(root) and snapshot(root)[1] == digest and snapshot(origin)[1] == digest
        except (OSError, ValueError):
            unchanged = False
        return {**record, "unchanged": unchanged}


def _save(path, data):
    with path.open("x", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2, allow_nan=False)


async def collect(run, suite: Path, output: Path, *, repeat: int, settings: dict, label: str) -> dict:
    """Preserve each submission separately. The caller supplies an independent scorer."""
    if type(repeat) is not int or not 1 <= repeat <= 10 or output.resolve().is_relative_to(suite.resolve()):
        raise ValueError("Use 1 to 10 repetitions and a new output directory outside the suite.")
    tasks = _projects(suite)
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    plan = {"schema": "prax-samples-v1", "suite": sha256(json.dumps(tasks).encode()).hexdigest(),
            "ids": [t[0] for t in tasks], "repeat": repeat, "planned": repeat * len(tasks),
            "settings": settings, "label": label}
    _save(output / "plan.json", plan)
    submissions = output / "submissions"
    submissions.mkdir()
    counts = Counter()
    elapsed = calls = changed = 0
    for iteration in range(1, repeat + 1):
        folder = output / f"run-{iteration}"
        folder.mkdir()
        (submissions / folder.name).mkdir()
        for name, goal, digest in tasks:
            record = await _collect(run, suite / "projects" / name, goal, digest)
            _save(folder / f"{name}.json", record)
            _save(submissions / folder.name / f"{name}.json", submission(record))
            counts[record["status"]] += 1
            changed += int(not record["unchanged"])
            metrics = record.get("metrics", {})
            elapsed += metrics.get("elapsed_ms", 0)
            calls += metrics.get("iterations", 0)
    result = {**plan, "statuses": dict(counts), "changed": changed, "model_calls": calls,
              "elapsed_ms": elapsed, "graded": False}
    _save(output / "summary.json", result)
    return result
