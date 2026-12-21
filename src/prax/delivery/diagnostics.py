"""Extract parser locations from edited sources when test collection fails."""
from __future__ import annotations

import json

from ..investigation.runner import run_python

# Compile only, in a restricted Python process. Neither exception text nor lines
# of source, test output or project-defined reprs are trusted as diagnostics.
_PARSE = """
import json
from pathlib import Path
items = []
for index, name in enumerate(json.loads(Path('files.md').read_text())):
    try:
        compile(Path(name).read_bytes(), name, 'exec')
    except SyntaxError as error:
        items.append([index, type(error).__name__, error.lineno, error.offset])
print(json.dumps(items))
"""


async def diagnose(changes):
    names = sorted(changes)
    sources = {f"source_{i}.py": changes[name] for i, name in enumerate(names)}
    files = {**sources, "files.md": json.dumps(list(sources)), "parse.py": _PARSE}
    try:
        code, output = await run_python(files, "parse.py")
        if code:
            return []
        return [{"path": names[i], "error": kind, "line": line, "column": column}
                for i, kind, line, column in json.loads(output)
                if kind in ("SyntaxError", "IndentationError", "TabError") and type(i) is int
                and type(line) is int and (column is None or type(column) is int)]
    except (IndexError, ValueError, TypeError):
        return []
