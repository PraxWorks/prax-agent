"""Bind reviewers' claim-level decisions to immutable tests. Never run test source here."""
from __future__ import annotations

import hashlib
from collections import Counter
from pathlib import Path

from .assertion_sites import index_python
from .local_replay import EvidenceError, _read, test_kind
from .review_context import _public_path


class AssertionIndex:
    """Built for exactly one candidate. Probe sources can be added during review."""

    def __init__(self, root, files, probes):
        self.root, self.files, self.probes = root, files, probes
        self.cache = {}
        self.remaining = 16 << 20

    def methods(self, path):
        if path in self.cache:
            return self.cache[path]
        if (not path.endswith(".py") or not _public_path(path) or Path(path).is_absolute()
                or ".." in Path(path).parts):
            return {}
        if path in self.probes:
            data = self.probes[path].encode()
        elif path in self.files:
            location = self.root / path
            if location.resolve() != location:
                raise EvidenceError("断言文件不在当前候选中")
            data = _read(location, min(self.remaining, 2 << 20))
            if hashlib.sha256(data).hexdigest() != self.files[path].partition("/")[0]:
                raise EvidenceError("验收期间测试文件发生变化")
        else:
            return {}
        self.remaining -= len(data)
        if self.remaining < 0:
            raise EvidenceError("待核实的断言源码超过本轮读取额度")
        self.cache[path] = index_python(data.decode("utf-8"))
        return self.cache[path]

    def sites(self, check):
        name = check["test"]
        matches = [sites for method, sites in self.methods(check["path"]).items()
                   if method == name or ("." not in name and method.rpartition(".")[-1] == name)]
        return matches[0] if len(matches) == 1 else []

    def line_guide(self, paths, limit=6000):
        """Number the assertions of changed tests without duplicating their contents."""
        result = {}
        for path in paths[:12]:
            try:
                if test_kind(path) != "pytest":
                    continue
                methods = self.methods(path)
            except (EvidenceError, UnicodeError, OSError):
                continue  # Optional navigation aid. Selected links still need full validation.
            for name, sites in methods.items():
                if not sites:
                    continue
                lines = [site["line"] for site in sites]
                limit -= len(path) + len(name) + len(str(lines)) + 12
                if limit < 0:
                    return result
                result.setdefault(path, {})[name] = lines
        return result

    def review_items(self, targets):
        """Never provide a preferred answer or the development worker's interpretation."""
        items, room = [], 24000
        for i, target in enumerate(targets, 1):
            for check in target["checks"]:
                sites = self.sites(check)
                choices = []
                for n, site in enumerate(sites, 1):
                    if site.get("inactive"):
                        continue
                    text = site["text"]
                    if room < len(text) or n > 24:
                        break
                    room -= len(text)
                    choices.append([n, site["line"], text])
                items.append({"id": len(items) + 1, "goal": i, "path": check["path"],
                              "test": check["test"], "sites": choices,
                              **({"prior_ordinal": check["assertion"]} if "assertion" in check else {}),
                              "incomplete": len(choices) != len(sites)})
        return items

    def probe_context(self, items, provided=(), limit=16000):
        """Private probes are absent from the checkout. Supply whole files or flag the gap."""
        sources, omitted = {}, []
        for path in dict.fromkeys(item["path"] for item in items):
            if path not in self.probes or path in provided:
                continue
            source = self.probes[path]
            if not _public_path(path) or not source or len(source) > limit:
                omitted.append(path)
                continue
            sources[path] = source
            limit -= len(source)
        return {"prior_probe_sources": sources, "omitted_probe_files": omitted}

    def overlaps(self, left, right):
        """Block short-name aliases, allowing a genuine ambiguous method to be qualified."""
        q, path, name = left
        goal, filename, other = right
        if (q, path) != (goal, filename):
            return False
        if name == other:
            return True
        if "." in name and "." in other:
            return False
        short = name.rpartition(".")[-1]
        if short != other.rpartition(".")[-1]:
            return False
        if "." not in name and "." in other:
            matches = [s for s in self.methods(path) if s.rpartition(".")[-1] == short]
            if len(matches) > 1 and other in matches:
                return False
        return True

    def resolve(self, check):
        """Return a source span only when the named assertion can be identified."""
        sites = self.sites(check)
        n = check.get("assertion", 0)
        if not 1 <= n <= len(sites):
            return None
        site = sites[n - 1]
        return None if site.get("inactive") else site


def reconcile(previous, rows, clean):
    """Revise evidence only. Neither the goals nor the executable suite can shrink."""
    count = sum(len(t["checks"]) for t in previous)
    if Counter(r["id"] for r in rows) != Counter(range(1, count + 1)):
        raise EvidenceError("每条历史关联必须恰好复核一次")
    by_id = {r["id"]: r for r in rows}
    retained, log, removed = [], [], set()
    for target in previous:
        keep = []
        for old in target["checks"]:
            seq = len(log) + 1
            item = by_id[seq]
            action, reason = item["action"], clean(item["reason"])
            if action not in {"keep", "remove", "uncertain"} or not reason:
                raise EvidenceError("缺少原关联的审查依据")
            log.append({"id": seq, "quote": clean(target["quote"]), "path": old["path"],
                        "test": old["test"], "action": action, "reason": reason,
                        "assertion": item["assertion"]})
            if action == "remove":
                removed.add((target["quote"], old["path"], old["test"]))
            else:
                revised = {**old, "assertion": item["assertion"]}
                if revised not in keep:
                    keep.append(revised)
        retained.append({**target, "checks": keep})
    return retained, log, removed


def missing_cases(required, record):
    """Retiring a link must not bypass the identity and multiplicity checks."""
    observed = Counter((record.get("case_files", {}).get(case), case)
                       for case, _ in record.get("cases", ()))
    missing = set()
    for path, methods in required.items():
        for cases in methods.values():
            for case, copies in cases.items():
                if observed[path, case] < copies:
                    missing.add(case)
    return sorted(missing)
