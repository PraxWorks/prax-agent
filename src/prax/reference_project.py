"""Bind a named, read-only reference without changing the active project."""

from __future__ import annotations

import os
import stat
import unicodedata
from pathlib import Path


def _fold(text):
    return unicodedata.normalize("NFC", text).casefold()


def _identifier(c):
    return c.isascii() and (c.isalnum() or c in "_-./\\")


def named_in_request(name: str, request: str) -> bool:
    """Validate a literal directory label. Intent and negation belong to the planner."""
    if (not name or len(name) > 128 or name.startswith((".", "-")) or name != name.strip()
            or not all(c.isalnum() or c in " ._-" for c in name)):
        return False
    request, name = _fold(request), _fold(name)
    pos = request.find(name)
    while pos >= 0:
        end = pos + len(name)
        if ((pos == 0 or not _identifier(request[pos - 1]))
                and (end == len(request) or not _identifier(request[end])
                     or request[end] == "." and (end + 1 == len(request) or request[end + 1].isspace()))):
            return True
        pos = request.find(name, pos + 1)
    return False


def resolve_reference(root: Path, name: str, request: str) -> Path:
    """Only look up a supplied project name. Never send a local directory inventory to a model."""
    root = root.resolve(strict=True)
    if not named_in_request(name, request) or _fold(name) == _fold(root.name):
        raise ValueError("请明确指定要只读查阅的另一个项目名。")
    with os.scandir(root.parent) as entries:
        matches = [root.parent / e.name for e in entries if _fold(e.name) == _fold(name)]
    if len(matches) != 1:
        raise ValueError("同级目录中未找到唯一匹配的参考项目。未改查当前项目。")
    target = matches[0]
    try:
        folder, marker = target.lstat(), (target / ".git").lstat() if not target.is_symlink() else None
        if (not stat.S_ISDIR(folder.st_mode) or marker is None or target.resolve(strict=True) != target
                or not stat.S_ISDIR(marker.st_mode) or folder.st_uid != os.getuid()
                or marker.st_uid != os.getuid() or (folder.st_mode | marker.st_mode) & 0o022):
            raise ValueError("参考项目需要是当前用户拥有的独立 Git 目录，不能通过链接访问。")
    except OSError as exc:
        raise ValueError("参考项目缺少可确认的 Git 根目录，未读取其内容。") from exc
    return target
