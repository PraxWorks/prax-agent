"""OS-enforced isolation for approved offline test copies."""
from __future__ import annotations

import os
import shlex
import shutil
import sys
from pathlib import Path

_SANDBOX = "/usr/bin/sandbox-exec"

# As in investigation.runner, paths are parameters, never profile source.
# Test runners need subprocesses (in particular the Surefire JVM). Descendants
# inherit the restrictions. No network or IPC services are granted.
_PROFILE = """
(version 1)
(deny default)
(allow process-fork sysctl-read file-read-metadata)
(allow signal (target self))
(allow file-read* process-exec
       (literal "/") (literal "/dev/null") (literal "/dev/urandom") (literal "/dev/random")
       (subpath "/System") (subpath "/usr") (subpath "/bin") (subpath "/sbin")
       (subpath (param "WORK")) (subpath (param "PYTHON")) (subpath (param "BASE")))
(allow file-write* (subpath (param "WORK")))
(allow file-write-data (literal "/dev/null"))
"""
_APPLE_GIT = (
    Path("/Applications/Xcode.app/Contents/Developer/usr/bin/git"),
    Path("/Library/Developer/CommandLineTools/usr/bin/git"),
)
_GIT = """
(allow file-read* process-exec (literal (param "GIT")))
"""

_MAVEN = """
(allow file-read* process-exec (subpath (param "JAVA")) (subpath (param "MAVEN")))
(allow file-read* (subpath (param "CACHE")) (literal (param "SETTINGS")))
"""


def command(work: Path, tmp: Path, runner: str, argv: list[str]) -> tuple[list[str], dict[str, str]]:
    """Prepare only a sandboxed command. Never retry an unsupported host unconfined."""
    if sys.platform != "darwin" or not os.access(_SANDBOX, os.X_OK):
        raise OSError("Offline sandbox unavailable")
    env = {k: os.environ[k] for k in ("PATH", "LANG", "LC_ALL") if k in os.environ}
    env.update(HOME=str(tmp), TMPDIR=str(tmp), TMP=str(tmp), TEMP=str(tmp))
    params = {"WORK": work, "PYTHON": Path(sys.prefix).resolve(), "BASE": Path(sys.base_prefix).resolve()}
    profile = _PROFILE
    if runner == "pytest":
        env.update(PYTHONPATH=str(work / "src"), PYTHONDONTWRITEBYTECODE="1",
                   PATH=str(Path(sys.executable).parent) + os.pathsep + env.get("PATH", ""))
        # /usr/bin/git is an xcrun launcher on macOS. Use just the installed
        # Git executable for scratch repositories, without granting Xcode, the
        # real home directory, host configuration or template hooks.
        if shutil.which("git") == "/usr/bin/git":
            git = next((p for p in _APPLE_GIT if p.is_file() and p.resolve() == p
                        and os.access(p, os.X_OK)), None)
            if git is not None:
                params["GIT"] = git
                profile += _GIT
                env.update(PATH=str(git.parent) + os.pathsep + env["PATH"],
                           GIT_CONFIG_NOSYSTEM="1", GIT_TEMPLATE_DIR="")
    elif runner == "maven":
        binary = shutil.which("mvn")
        if not binary:
            raise FileNotFoundError("Maven unavailable")
        mvn = Path(binary).resolve(strict=True)
        java = Path(os.environ.get("JAVA_HOME") or "/Library/Java/JavaVirtualMachines").resolve()
        if os.environ.get("JAVA_HOME"):
            env["JAVA_HOME"] = str(java)
        # HOME is disposable. Bind only the existing offline cache and any
        # host-selected settings file, without granting access to all of ~/.m2.
        cache = (Path.home() / ".m2/repository").resolve()
        settings = work / "pom.xml"
        if argv[1:2] == ["-s"]:
            settings = Path(argv[2])
        elif os.environ.get("MAVEN_ARGS"):
            env["MAVEN_ARGS"] = os.environ["MAVEN_ARGS"]
            args = shlex.split(env["MAVEN_ARGS"])
            for flag, value in zip(args, args[1:]):
                if flag in ("-s", "--settings"):
                    settings = Path(value).resolve()
        params.update(JAVA=java, MAVEN=mvn.parent.parent if mvn.parent.name == "bin" else mvn,
                      CACHE=cache, SETTINGS=settings)
        env["JAVA_TOOL_OPTIONS"] = f'"-Djava.io.tmpdir={tmp}" "-Duser.home={tmp}"'
        argv = [str(mvn), f"-Dmaven.repo.local={cache}", *argv[1:]]
        profile += _MAVEN
    else:
        raise ValueError("Unsupported runner")
    # A fixed marker distinguishes a failed sandbox startup from a runner
    # failure. Test names and paths are positional arguments, never shell code.
    return [_SANDBOX, *(f"-D{k}={v}" for k, v in params.items()), "-p", profile,
            "/bin/sh", "-c", r'printf "\000" && exec "$@"', "prax-replay", *argv], env
