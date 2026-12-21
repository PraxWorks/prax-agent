"""Recover source coordinates from completed reads. Never evaluate the command."""

from __future__ import annotations

import re
from itertools import chain, islice
from pathlib import Path

from ..core.console_progress import _parts, _search_args, _source

_SED = re.compile(r"([1-9][0-9]{0,5})(?:,([1-9][0-9]{0,5}))?p")
_HIT = re.compile(r"(?:([^:\r\n]{1,300}):)?([1-9][0-9]{0,5}):(.*)")
_MAX_CHECKS = 16


def _relative(name):
    path = Path(name)
    return (0 < len(name) <= 300 and not name.startswith("-") and not path.is_absolute()
            and not any(p.startswith(".") for p in path.parts))


def _search(args, rows, cwd):
    paths, mode = _search_args(args)
    if (mode != "search" or not all(map(_relative, paths))
            or not any(a in {"-n", "--line-number"} for a in args)):
        return
    for row in rows:
        match = _HIT.fullmatch(row)
        if not match:
            break
        name, number, text = match.groups()
        if name is None and len(paths) == 1:
            name = paths[0]
        if (name and _relative(name)
                and (not paths or any(Path(name).is_relative_to(p) for p in paths))):
            yield (cwd / name).as_posix(), int(number), text


def _rows(root, parts, rows):
    # Consult the pinned file reader for EOF in a batch (e.g. cat a.py b.py).
    # Verify every resulting excerpt again with the normal citation policy.
    from .diagnosis import _source_bytes

    cursor = reads = 0
    cwd = Path(".")
    steps = enumerate(parts)
    for index, (words, sep) in steps:
        if sep not in {"", ";", "&&", "|"} or cursor >= len(rows):
            return
        program, *args = words
        if program == "cd" and sep == "&&" and len(args) == 1 and _relative(args[0]):
            cwd /= args[0]
            continue
        numbered = program == "nl" and len(args) == 2 and args[0] == "-ba"
        start, end = 1, 500000
        if sep == "|":
            if not numbered:
                return
            _, (words, sep) = next(steps, (None, ([], "")))
            if len(words) != 3 or words[:2] != ["sed", "-n"] or sep not in {"", ";", "&&"}:
                return
            program, args = "sed", [*words[1:], args[1]]
        if program == "rg":
            # Only numbered lines can unambiguously delimit a following read.
            if index + 1 == len(parts):
                yield from _search(args, rows[cursor:], cwd)
                return
            if parts[index + 1][0][:2] != ["nl", "-ba"]:
                return
            boundary = cursor
            while boundary < len(rows) and _HIT.fullmatch(rows[boundary]):
                boundary += 1
            yield from _search(args, rows[cursor:boundary], cwd)
            cursor = boundary
            continue
        if program == "sed" and len(args) == 3 and args[0] == "-n":
            span = _SED.fullmatch(args[1])
            if not span:
                return
            start, end = int(span[1]), int(span[2] or span[1])
            if not 1 <= start <= end <= 500000:
                return
            names = [args[2]]
        elif program == "cat" and 1 <= len(args) <= 8:
            names = args
        elif numbered:
            names = [args[1]]
        else:
            return
        for name in names:
            reads += 1
            if reads > 8 or not _relative(name) or not (path := _source(root, root / cwd, name)):
                return
            try:
                lines = _source_bytes(root, Path(path), None).decode("utf-8").splitlines()
            except (OSError, ValueError, RuntimeError):
                return
            for number in range(start, min(end, len(lines)) + 1):
                if cursor == len(rows):
                    return
                text = rows[cursor]
                if numbered:
                    prefix, tab, text = text.partition("\t")
                    if not tab or prefix.lstrip(" ") != str(number):
                        return
                if text != lines[number - 1]:
                    return
                yield path, number, text
                cursor += 1


def _chunks(rows):
    path, start, lines, size = None, 0, [], 0
    for name, number, text in rows:
        if lines and (name != path or number != start + len(lines)
                      or len(lines) == 28 or size + len(text) > 3600):
            yield path, start, lines
            lines, size = [], 0
        if not lines:
            path, start = name, number
        lines.append(text)
        size += len(text)
    if lines:
        yield path, start, lines


def _numbered_batches(root, parts, rows):
    """Locate numbered reads after unrelated output in a compound command."""
    if len(parts) < 3 or any(words[0] == "cd" for words, _ in parts):
        return
    for (cmd, sep), (tail, _) in zip(parts, parts[1:]):
        if (cmd[:2] != ["nl", "-ba"] or len(cmd) != 3 or sep != "|" or not _relative(cmd[2])
                or tail[:2] != ["sed", "-n"] or len(tail) != 3):
            continue
        span = _SED.fullmatch(tail[2])
        if not span or not (path := _source(root, root, cmd[2])):
            continue
        start, end = int(span[1]), int(span[2] or span[1])
        if not 1 <= start <= end <= 500000:
            continue
        for i, row in enumerate(rows):
            if not row.lstrip(" ").startswith(str(start) + "\t"):
                continue
            for number, text in enumerate(rows[i:i + end - start + 1], start):
                prefix, tab, value = text.partition("\t")
                if not tab or prefix.lstrip(" ") != str(number):
                    break
                yield path, number, value


def observed_excerpts(root: Path, event: dict) -> list[dict]:
    """Keep the same verified bytes and digest until the post-review freshness check."""
    from .diagnosis import _read_source

    if not isinstance(event, dict) or event.get("type") != "item.completed" or event.get("error"):
        return []
    item = event.get("item")
    if (not isinstance(item, dict) or item.get("type") != "command_execution"
            or type(item.get("exit_code")) is not int or item["exit_code"] != 0
            or item.get("status", "completed") != "completed" or item.get("error")):
        return []
    if any("cwd" in value and value["cwd"] != str(root) for value in (event, item)):
        return []
    command, output = item.get("command"), item.get("aggregated_output")
    if (not isinstance(command, str) or len(command) > 8192 or "#" in command
            or not isinstance(output, str) or not 0 < len(output) <= 256_000 or "\x00" in output):
        return []
    parts = _parts(command)
    if (not parts or len(parts) > 12 or sum(len(words) for words, _ in parts) > 64
            or any(re.fullmatch(r"[<>&()]+", word) for words, _ in parts for word in words)):
        return []
    refs = []
    rows = output.replace("\r\n", "\n").removesuffix("\n").split("\n", 4096)[:4096]
    candidates = _rows(root, parts, rows)
    batches = chain(_chunks(candidates), _chunks(_numbered_batches(root, parts, rows)))
    for name, start, lines in islice(batches, _MAX_CHECKS):
        if not (path := _source(root, root, name)):
            continue
        ref = {"path": path, "start": start, "end": start + len(lines) - 1}
        try:
            item = _read_source(root, ref)
            if item["lines"] == lines and item not in refs:
                refs.append(item)
        except (OSError, ValueError, RuntimeError):
            continue
    return refs


def observed_ranges(root: Path, event: dict) -> list[dict]:
    return [{k: item[k] for k in ("path", "start", "end")} for item in observed_excerpts(root, event)]
