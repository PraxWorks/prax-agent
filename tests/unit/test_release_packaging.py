"""Offline release checks. Only the workflow's Node validation block is run."""

import ast
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib

ROOT = Path(__file__).resolve().parents[2]
NODE = shutil.which("node")


def package():
    return json.loads((ROOT / "package.json").read_text(encoding="utf-8"))


def workflow():
    source = (ROOT / ".github/workflows/publish.yml").read_text(encoding="utf-8")
    return yaml.load(source, Loader=yaml.BaseLoader)["jobs"]["publish"]["steps"]


def test_stable_channels_and_delivery_requirements():
    npm = package()
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))[
        "project"
    ]
    assert "Development Status :: 4 - Beta" not in project["classifiers"]
    assert "Development Status :: 5 - Production/Stable" in project["classifiers"]
    module = ast.parse((ROOT / "src/prax/__init__.py").read_text(encoding="utf-8"))
    version = next(
        ast.literal_eval(stmt.value)
        for stmt in module.body
        if isinstance(stmt, ast.Assign)
        and isinstance(stmt.targets[0], ast.Name)
        and stmt.targets[0].id == "__version__"
    )
    assert project["version"] == npm["version"] == version
    assert "pytest>=9.0" in project["optional-dependencies"]["delivery"]
    assert {
        "docs/work.md",
        "docs/conversation-handoff.md",
        "docs/assets/work-architecture.svg",
        "docs/assets/work-architecture.zh-CN.svg",
    } <= set(npm["files"])
    assert npm["publishConfig"]["tag"] == "latest"
    commands = [step["run"] for step in workflow() if "run" in step]
    assert [cmd for cmd in commands if "npm publish" in cmd] == [
        "npm publish --tag latest"
    ]
    assert commands[-1] == "npm publish --tag latest"


@pytest.mark.skipif(not NODE, reason="Requires Node.js")
@pytest.mark.parametrize(
    "event,ref,flag,channel,suffix,accept",
    [
        ("release", "refs/tags/v{}", "false", "latest", "", True),
        ("workflow_dispatch", "refs/tags/v{}", "", "latest", "", True),
        ("release", "refs/tags/v{}", "true", "latest", "", False),
        ("release", "refs/tags/v1.0.0", "false", "latest", "", False),
        ("workflow_dispatch", "refs/heads/main", "", "latest", "", False),
        ("release", "refs/tags/v{}", "false", "beta", "", False),
        ("release", "refs/tags/v{}", "false", "latest", "-beta.1", False),
        ("workflow_dispatch", "refs/tags/v{}", "", "latest", "-rc.1", False),
    ],
)
def test_tag_guard(tmp_path, event, ref, flag, channel, suffix, accept):
    npm = package()
    npm["publishConfig"]["tag"] = channel
    npm["version"] += suffix
    (tmp_path / "package.json").write_text(json.dumps(npm), encoding="utf-8")
    (step,) = [s for s in workflow() if s.get("name") == "Check stable release"]
    command, *source, end = step["run"].strip().splitlines()
    assert command == "node <<'JS'" and end == "JS"
    result = subprocess.run(
        [NODE, "-"],
        input="\n".join(source),
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
        env={
            **os.environ,
            "GITHUB_EVENT_NAME": event,
            "GITHUB_REF": ref.format(npm["version"]),
            "IS_PRERELEASE": flag,
        },
    )
    if accept:
        assert result.returncode == 0, result.stderr
    else:
        assert result.returncode != 0 and "AssertionError" in result.stderr


@pytest.mark.skipif(os.name != "posix" or not NODE, reason="Requires Node.js and POSIX")
@pytest.mark.parametrize("command,need_pytest", [("work", True), ("--version", False)])
def test_missing_dependencies_show_install_hint_for_selected_command(
    tmp_path, command, need_pytest
):
    python = tmp_path / "python3"
    python.write_text("#!/bin/sh\nexit 2\n", encoding="utf-8")
    python.chmod(0o755)
    result = subprocess.run(
        [NODE, str(ROOT / "bin/prax.js"), command],
        cwd=tmp_path,
        env={**os.environ, "PATH": str(tmp_path)},
        text=True,
        capture_output=True,
        timeout=15,
        check=False,
    )
    assert result.returncode == 1
    assert "pip install" in result.stderr and "requirements.txt" in result.stderr
    assert ('"pytest>=9.0"' in result.stderr) == need_pytest
