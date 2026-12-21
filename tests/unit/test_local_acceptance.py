import json
import subprocess
from unittest.mock import AsyncMock, Mock

import pytest

from prax.core.local_acceptance import LocalAcceptance
from prax.core.local_replay import EvidenceError, capture, replay, test_kind as kind
from prax.core.llm_client import LLMResponse
from prax.core.orchestrator_loop import OrchestratorLoop, StepResult, VerifyResult
from prax.core.run_journal import RunJournal
from prax.task_routing import plan_task


@pytest.fixture
def repo(tmp_path):
    root = tmp_path / "work"
    root.mkdir()
    subprocess.run(["git", "init", "-q", str(root)], check=True)
    (root / "lib.py").write_text("def double(n): return n + n\n")
    (root / "test_lib.py").write_text("def test_public(): assert True\n")
    return root


def decision(probe=True):
    return dict(status="ready", evidence=["lib.py"], criterion="保持负数符号",
                tests=["test_lib.py"], assessment="复核了输入边界",
                probe_path="test_other.py" if probe else "",
                probe_source="def test_negative(): assert True" if probe else "")


def report(s, _, case="<testcase classname='test_lib' name='one'/>", code=0):
    s.reports[0].write_text("<testsuite>" + case + "</testsuite>")
    return code


@pytest.mark.parametrize("path", ["../test_bad.py", "x//test_a.py", ".git/test_bad.py",
                                   "tests/test_p.py -k a", "-x/test.py", "/src/test/java/ATest.java",
                                   "module/src/test/java/Foo.java", "test_x.py;echo", "foo/../test_x.py"])
def test_reject_unsafe_path(path):
    with pytest.raises(EvidenceError):
        kind(path)


@pytest.mark.parametrize("case", ["", "<testcase classname='different' name='one'/>",
                                   "<testcase classname='test_lib' name='one'><skipped/></testcase>"])
def test_exit_zero_without_required_evidence_is_not_pass(repo, case):
    with pytest.raises(EvidenceError):
        replay(repo, capture(repo), ["test_lib.py"], {}, run=lambda s,t: report(s, t, case))


def test_replay_copy_originals_and_channel_integrity(repo):
    def check(s, t):
        assert s.cwd != repo
        assert (s.cwd / "test_lib.py").read_bytes() == b"original"
        return report(s, t)
    old = capture(repo)
    result, proof = replay(repo, old, ["test_lib.py"], {}, run=check, originals={"test_lib.py": b"original"})
    assert result.passed and proof["pass"] == 1 and capture(repo) == old
    def tamper(s, t):
        (s.cwd / "lib.py").write_bytes(b"new")
        return report(s, t)
    with pytest.raises(EvidenceError):
        replay(repo, old, ["test_lib.py"], {}, run=tamper)
    (repo / "lib.py").write_text("change")
    with pytest.raises(EvidenceError):
        replay(repo, old, ["test_lib.py"], {}, run=check)


def verifier(repo, mode="repair", **kw):
    return LocalAcceptance(repo, "检查行为", mode, RunJournal(str(repo.parent), "test"), Mock(),
                           kw.pop("guard", lambda: VerifyResult(True)), **kw)


def test_fresh_model_does_not_get_worker_answer_and_failures_are_replayed(repo):
    queries, probes = [], []
    def judge(root, task, progress):
        queries.append(task)
        return decision(task["challenge"])
    def run(root, files, selected, extra):
        probes.append(dict(extra))
        ok = len(probes) == 2
        return VerifyResult(ok, "check"), {"failure": int(not ok), "cases": [("negative", "pass" if ok else "failure")]}
    gate = verifier(repo, judge=judge, runner=run)
    worker = Mock()
    worker.run.return_value = StepResult("developer thinks it passed")
    result = OrchestratorLoop(journal=gate.journal, executor=worker, verifier=gate, compose=gate.compose,
                              max_iterations=3).run("test")
    assert result.verified and result.iterations == 2
    assert "developer thinks" not in str(queries)
    assert probes[0] == probes[1] and "test_other.py" in probes[0]
    assert "test_negative" in worker.run.call_args.args[0]
    assert not (repo / "test_other.py").exists()
    assert gate.journal.result_for("acceptance")["verified"]


@pytest.mark.parametrize("scenario", ["refusal","no_probe","collision","bad_path","incomplete","changed","lost","opinion"])
def test_uncertainty_cannot_become_verified(repo, scenario):
    def judge(root, task, progress):
        if scenario == "refusal":
            raise RuntimeError("do not expose")
        d = decision(scenario != "no_probe")
        if scenario == "collision":
            d["probe_path"] = "test_lib.py"
        if scenario == "bad_path":
            d["evidence"] = ["missing.py"]
        if scenario == "opinion":
            d["status"] = "defect"
        return d
    def run(*args):
        if scenario == "changed":
            (repo / "lib.py").write_text("other")
        if scenario == "incomplete":
            raise EvidenceError("invalid")
        return VerifyResult(True, "ok"), {}
    gate = verifier(repo, judge=judge, runner=run)
    if scenario == "lost":
        (repo / "test_lib.py").unlink()
    assert not gate().passed
    assert not gate.journal.result_for("acceptance")["verified"]


def test_same_failure_does_not_trigger_unbounded_edits(repo):
    gate = verifier(repo, judge=lambda root,q,p: decision(q["challenge"]),
                    runner=lambda *a: (VerifyResult(False,"failed"), {"failure":1,"cases":[("test","failure")]}))
    assert gate().status == "FEATURE-FAIL"
    assert gate().status == "REVIEW-REQUIRED"


def test_replay_refuses_added_probe_or_mutation(repo):
    gate = verifier(repo, mode="replay", judge=lambda *args: decision())
    assert not gate().passed
    (repo / "lib.py").write_text("changed")
    assert gate().status == "REVIEW-REQUIRED"


@pytest.mark.asyncio
@pytest.mark.parametrize("mode,network,requested,expected", [
    ("edit_run",False,"repair","repair"),("run",False,"replay","replay"),
    ("run",False,"repair","none"),("edit_run",True,"repair","none"),("edit",False,"challenge","none")])
async def test_authorization_does_not_expand(mode, network, requested, expected):
    data = dict(mode=mode, diagnosis="none", summary="目标", steps=["检查"], network=network,
                local_acceptance=requested)
    client = AsyncMock()
    client.complete.return_value = LLMResponse([{"type":"text","text":json.dumps(data)}], stop_reason="end_turn")
    route = await plan_task("request", project="repo", client=client, allow_local_acceptance=True)
    assert route.local_acceptance == expected
