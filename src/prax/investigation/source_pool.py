"""Bounded, local source evidence for an independent review. No prior answers."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from itertools import zip_longest
from pathlib import Path

from .guide_catalog import guide_paths
from .project_memory import reviewed_locations


def reference_budget(plan):
    """Scale the collection envelope with the plan, including independent questions."""
    return min(60, 8 + 6 * len(plan.steps) + 4 * len(plan.questions))


def _interleave(batches):
    for row in zip_longest(*batches):
        yield from (x for x in row if x is not None)


class SourcePool:
    def __init__(self, root, plan, read, read_bytes):
        self.root, self.read, self.read_bytes = root, read, read_bytes
        self.limit = reference_budget(plan)
        registered = set(guide_paths(root)) if plan.guides else set()
        self.guides = tuple(name for name in plan.guides if name in registered)[:3]
        self.current = []
        self.rules = []
        self.changed = []
        self.observed = {}
        self.capacity = min(88000, 24000 + self.limit * 1400)

    def _read(self, ref):
        try:
            return self.read(ref)
        except (OSError, ValueError, RuntimeError):
            return None

    def _guide(self, name):
        # Bound both the read and the prompt. Each chunk still has to pass
        # the normal source reader, including its path and sensitivity checks.
        try:
            raw = self.read_bytes(self.root, Path(name), None)
            if len(raw) > 256000:
                return []
            size = min(len(raw.decode("utf-8").splitlines()), 28 * 24)
        except (OSError, ValueError, RuntimeError):
            return []
        refs = []
        for start in range(1, size + 1, 28):
            ref = {"path": name, "start": start, "end": min(size, start + 27)}
            if item := self._read(ref):
                refs.append(item)
        return refs

    def prepare(self, home, records):
        # Run independent local checks together. No parallel writers or extra LLM turns.
        with ThreadPoolExecutor(max_workers=5) as pool:
            guides = [pool.submit(self._guide, name) for name in self.guides]
            refs = reviewed_locations(home, records, limit=min(96, self.limit * 2))
            for ref, item in zip(refs, pool.map(self._read, refs)):
                if item and item["sha256"] == ref["sha256"]:
                    self.current.append(item)
                elif ref["path"] not in self.changed:
                    self.changed.append(ref["path"])
            self.rules = list(_interleave([job.result() for job in guides]))
        self.current = self._fit(self.current, self.capacity // 2, self.limit + 8)
        self.rules = self._fit(self.rules, self.capacity // 3, 24)

    @staticmethod
    def _fit(candidates, remaining, slots, existing=()):
        selected = []
        seen = {}
        for row in existing:
            if "lines" in row:
                seen.setdefault(row["path"], set()).update(range(row["start"], row["end"] + 1))
        for row in candidates:
            if len(selected) >= slots or remaining <= 0:
                break
            if not row:
                continue
            covered = seen.setdefault(row["path"], set())
            lines = range(row["start"], row["end"] + 1)
            cost = sum(map(len, row["lines"]))
            if covered.issuperset(lines) or cost > remaining:
                continue
            covered.update(lines)
            remaining -= cost
            selected.append(row)
        return selected

    def capture(self, event):
        from .observed_sources import observed_excerpts

        if len(self.observed) >= self.limit * 3:
            return
        for ref in observed_excerpts(self.root, event):
            key = (ref["path"], ref["start"], ref["end"])
            if key not in self.observed:
                self.observed[key] = ref
                if len(self.observed) >= self.limit * 3:
                    break

    def collect(self, requested, existing, first):
        # Give explicit citations priority. Reserve space for the relevant guides
        # and fresh observations before adding previously reviewed source ranges.
        current = list(existing)
        available = self.capacity - sum(sum(map(len, s["lines"])) for s in current if "lines" in s)
        selected = []
        # Ignore navigation boilerplate, favor multi-line implementation reads.
        observed = [r for r in self.observed.values() if Path(r["path"]).name != "AGENTS.md"]
        observed.sort(key=lambda r: (r["path"].endswith(".md"), r["start"] == r["end"]))
        self.observed.clear()
        batches = [(requested, self.capacity // 2)]
        if first:
            batches.extend([(self.rules, self.capacity // 3), (observed, self.capacity // 4),
                            (self.current, self.capacity // 2)])
        batches.append((observed, self.capacity))
        for candidates, quota in batches:
            # Leave room for targeted follow-up citations on subsequent passes.
            ceiling = 84 if first else 112
            reserve = self.capacity // 5 if first else 0
            items = self._fit(candidates, min(quota, available - reserve), ceiling - len(current) - len(selected),
                              (*current, *selected))
            available -= sum(sum(map(len, s["lines"])) for s in items)
            selected.extend(items)
        return selected

    def index(self):
        result = {}
        for item in self.current:
            result.setdefault(item["path"], []).append([item["start"], item["end"]])
        return {"reopened": result, "changed_or_missing": self.changed[:10],
                "applicable_documents": list(self.guides)}
