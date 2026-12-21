"""Use an isolated synthetic stdio peer. Never invoke Codex or read local history."""

import asyncio
import json
import sys

import pytest

from prax.investigation import codex_history_transport as transport

_PEER = r"""
import json, os, sys, time
mode = sys.argv[1]
def send(payload):
    print(json.dumps(payload), flush=True)
for line in sys.stdin:
    request = json.loads(line)
    with open("requests", "a") as out:
        out.write(line)
    method = request["method"]
    if method == "initialized":
        continue
    seq = request["id"]
    params = request["params"]
    if method == "initialize":
        if mode == "bad-init":
            print("PRIVATE", flush=True)
            continue
        send({"method":"notice","params":{"text":"PRIVATE"}})
        send({"id":seq, "result":{}})
    elif method == "thread/list":
        if mode == "hang":
            time.sleep(30)
        elif mode == "error":
            send({"id":seq,"error":{"message":"PRIVATE"}})
        elif mode == "large":
            send({"id":seq,"result":{"data":["PRIVATE"*30000]}})
        elif mode == "wrong-id":
            send({"id":seq+2,"result":{"data":[]}})
        elif mode == "request":
            send({"id":seq,"method":"command/approval","params":{}})
        elif mode == "duplicate":
            print('{"id":2,"id":2,"result":{"data":[]}}', flush=True)
        elif mode == "eof":
            break
        elif mode == "shape":
            send({"id":seq,"result":{"data":[None]}})
        else:
            base = {"cwd":os.getcwd(),"ephemeral":False,"source":"cli"}
            invalid = [{"cwd":os.getcwd()+"/other"}, {"cwd":"/elsewhere"}, {"source":"exec"},
                       {"source":{"subAgent":{}}}, {"source":"unknown"}, {"parentThreadId":"parent"},
                       {"agentNickname":"child"}, {"agentRole":"role"}, {"ephemeral":True},
                       {"ephemeral":0}, {"ephemeral":None}]
            rows = [dict(base,id="bad"+str(i),**v) for i,v in enumerate(invalid)]
            if params["archived"]:
                rows.append(dict(base,id="archive"))
            else:
                rows += [dict(base,id=s,source=s) for s in ("cli","vscode","appServer")]
            send({"id":seq,"result":{"data":rows}})
    elif method == "thread/turns/list":
        send({"id":seq,"result":{"data":[{"id":"latest","itemsView":params["itemsView"]}]}})
    else:
        raise SystemExit(1)
"""


def _serve(monkeypatch, mode="ok"):
    spawn = asyncio.create_subprocess_exec
    processes = []

    async def fake(*args, **kwargs):
        assert args == ("codex", "app-server", "--listen", "stdio://")
        assert kwargs["stderr"] == asyncio.subprocess.DEVNULL
        proc = await spawn(sys.executable, "-I", "-B", "-c", _PEER, mode, **kwargs)
        processes.append(proc)
        return proc

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake)
    return processes


def _requests(tmp_path):
    return [json.loads(line) for line in (tmp_path / "requests").read_text().splitlines()]


def test_exact_project_and_scoped_ids(tmp_path, monkeypatch):
    processes = _serve(monkeypatch)

    async def run():
        history = transport.CodexHistory(tmp_path)
        async with history:
            with pytest.raises(ValueError):
                await history.turns("cli")
            assert [t["id"] for t in await history.list_threads()] == ["cli", "vscode", "appServer"]
            assert [t["id"] for t in await history.list_threads(archived=True)] == ["archive"]
            for key in ["unknown", *(f"bad{i}" for i in range(11))]:
                with pytest.raises(ValueError):
                    await history.turns(key)
            with pytest.raises(ValueError):
                await history.turns("cli", limit=0)
            assert (await history.turns("archive", summary=True, limit=80))[0]["itemsView"] == "summary"
            assert (await history.turns("cli"))[0]["itemsView"] == "full"
        async with history:
            with pytest.raises(ValueError):
                await history.turns("cli")

    asyncio.run(run())
    assert all(proc.returncode == 0 for proc in processes)
    rows = _requests(tmp_path)
    assert [r["method"] for r in rows] == [
        "initialize", "initialized", "thread/list", "thread/list",
        "thread/turns/list", "thread/turns/list", "initialize", "initialized",
    ]
    for archived, row in enumerate(rows[2:4]):
        assert row["params"] == {
            "cwd": str(tmp_path.resolve()), "currentAccountOnly": True, "useStateDbOnly": True,
            "sourceKinds": ["cli", "vscode", "appServer"], "archived": bool(archived),
            "limit": 100, "sortKey": "updated_at", "sortDirection": "desc",
        }
    assert rows[4]["params"] == {"threadId": "archive", "itemsView": "summary", "limit": 48,
                                 "sortDirection": "desc"}
    assert rows[5]["params"] == {"threadId": "cli", "itemsView": "full", "limit": 12,
                                 "sortDirection": "desc"}


@pytest.mark.parametrize("mode", ["bad-init", "error", "wrong-id", "request", "eof", "duplicate",
                                  "large", "shape", "hang"])
def test_failure_is_private_and_reaped(tmp_path, monkeypatch, capsys, mode):
    processes = _serve(monkeypatch, mode)
    monkeypatch.setattr(transport, "_MAX_REPLY", 4096)

    async def run():
        async with transport.CodexHistory(tmp_path) as history:
            monkeypatch.setattr(transport, "_TIMEOUT", 0.2)
            await history.list_threads()

    with pytest.raises(RuntimeError, match="^Codex history unavailable"):
        asyncio.run(asyncio.wait_for(run(), 4))
    assert processes[0].returncode is not None
    assert "PRIVATE" not in str(capsys.readouterr())
    assert all(r["method"] in {"initialize", "initialized", "thread/list"} for r in _requests(tmp_path))


def test_cancellation_reaps_peer(tmp_path, monkeypatch):
    processes = _serve(monkeypatch, "hang")

    async def run():
        async with transport.CodexHistory(tmp_path) as history:
            pending = asyncio.create_task(history.list_threads())
            while len(_requests(tmp_path)) < 3:
                await asyncio.sleep(0.01)
            pending.cancel()
            with pytest.raises(asyncio.CancelledError):
                await pending

    asyncio.run(asyncio.wait_for(run(), 4))
    assert processes[0].returncode is not None
