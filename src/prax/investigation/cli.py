"""Explicit provider selection for read-only investigations and evaluations."""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

from ..core.config_files import load_models_config
from ..core.llm_client import LLMClient, ModelConfig
from .codex import CodexClient
from .evaluation import compare, evaluate
from .runtime import investigate


def _parser():
    parser = argparse.ArgumentParser(prog="prax")
    commands = parser.add_subparsers(dest="command", required=True)
    check = commands.add_parser(
        "investigate", description="Inspect a small Python project. Script execution is off by default. "
        "The selected provider receives your goal, eligible paths and requested .md/.py contents.")
    check.add_argument("goal", nargs="?")
    check.add_argument("--root", type=Path, required=True, help="Directory approved for model access")
    check.add_argument("--json", action="store_true")
    check.add_argument("--match-stdlib", action="store_true",
                       help="Permit screened .py modules only if byte-identical to the installed standard library.")
    suite = commands.add_parser(
        "evaluate", description="Run synthetic investigations and independently score the evidence. "
        "Print a JSON report to stdout. Comparing reports is offline.")
    suite.add_argument("--label", default="candidate", help="Build or policy label for this run")
    suite.add_argument("--projects", type=Path, help="Trusted fixture folder with inputs.json and projects/")
    suite.add_argument("--repeat", type=int, help="Collect each project 1 to 10 times, including failures")
    suite.add_argument("--output", type=Path, help="New directory for ungraded submissions")
    for cmd in (check, suite):
        cmd.add_argument("--allow-python", action="store_true",
                         help="macOS only. Authorize existing Python scripts from the trusted input projects "
                              "in restricted copies. The model can see their output.")
        cmd.add_argument("--allow-api", action="store_true",
                         help="macOS only. Authorize imports and public calls with model-selected JSON inputs "
                              "in restricted copies of trusted Python projects. Results may reach the model.")
        cmd.add_argument("--trace-api", action="store_true",
                         help="Also share limited line traces, local integers, booleans and string lengths "
                              "from the selected module. Requires --allow-api.")
        provider = cmd.add_mutually_exclusive_group(required=True)
        provider.add_argument("--codex", action="store_true", help="Use the signed-in local Codex CLI")
        provider.add_argument("--model", help="Prax tool-capable model alias (built-in or user config)")
        cmd.add_argument("--codex-model", metavar="ID", help="Pin a model for --codex")
        cmd.add_argument("--codex-effort", choices=("low", "medium", "high"),
                         help="Request a supported reasoning effort with --codex")
        cmd.add_argument("--retry-model", action="store_true",
                         help="Allow one additional model attempt on timeout or malformed reply "
                              "within the same budget. Never repeat a project execution.")
        if cmd is suite:
            provider.add_argument("--compare", nargs=2, type=Path, metavar=("OLD", "NEW"))
        else:
            provider.add_argument("--preview-input", action="store_true",
                                  help="Show eligible paths and exclusion counts locally. "
                                       "No model, file contents or execution.")
            provider.add_argument("--verify-report", type=Path, metavar="FILE",
                                  help="Check a saved finding and reproduce its cited run without a model")
        cmd.add_argument("--max-turns", type=int, default=10, help="Combined calls per goal including review")
        cmd.add_argument("--timeout", type=int, default=180, help="Wall seconds per goal")
    return parser


async def _execute(args):
    if args.command == "investigate" and args.preview_input:
        from .evidence import preview_input
        result = preview_input(args.root, match_stdlib=args.match_stdlib)
        return result, 0 if result["files"] else 2
    if args.command == "investigate" and args.verify_report:
        from .verify import verify_report
        if args.verify_report.stat().st_size > 2097152:
            raise ValueError("Report exceeds 2 MiB.")
        report = json.loads(args.verify_report.read_text(encoding="utf-8"))
        result = await verify_report(args.root, report, allow_python=args.allow_python, allow_api=args.allow_api,
                                     trace_api=args.trace_api, match_stdlib=args.match_stdlib)
        return result, 0 if result["verified"] else 2
    if args.command == "evaluate" and args.compare:
        old, new = (json.loads(p.read_text(encoding="utf-8")) for p in args.compare)
        result = compare(old, new)
        result["settings_changed"] = old.get("settings") != new.get("settings")
        return result, int(bool(result["regressions"]))

    client = CodexClient() if args.codex else LLMClient()
    try:
        if args.codex:
            config = ModelConfig("codex", args.codex_model or "default", "", "", "openai",
                                 default_reasoning_effort=args.codex_effort)
        else:
            # A target repository must never pick the endpoint for its contents.
            config = client.resolve_model(args.model, load_models_config(include_project=False))
            if not config.supports_tools:
                raise ValueError("This model does not support tool calls.")

        async def run(root, goal):
            return await investigate(root, goal, client=client, model_config=config,
                                     allow_python=args.allow_python, allow_api=args.allow_api, retry_model=args.retry_model,
                                     max_turns=args.max_turns, timeout=args.timeout, trace_api=args.trace_api,
                                     match_stdlib=getattr(args, "match_stdlib", False))

        if args.command == "investigate":
            result = await run(args.root, args.goal)
            return result, {"passed": 0, "failed": 1}.get(result["status"], 2)
        settings = {"provider": config.provider, "model": config.model, "effort": args.codex_effort,
                    "retry_model": args.retry_model, "max_turns": args.max_turns, "timeout": args.timeout}
        if args.projects:
            from .batch import collect
            settings.update(allow_python=args.allow_python, allow_api=args.allow_api)
            if args.trace_api:
                settings["trace_api"] = True
            result = await collect(run, args.projects, args.output, repeat=args.repeat, settings=settings,
                                   label=args.label)
            return result, 2 if result["changed"] or result["statuses"].get("error") else 0
        result = await evaluate(run, label=args.label)
        result["settings"] = settings
        return result, int(any(row["verdict"] not in {"correct", "blocked"} for row in result["cases"]))
    finally:
        if not args.codex:
            await client.close()


def _shared_observations(report):
    """In a dispute, show only receipt lines both assessments actually cited."""
    findings = [r["assessment"]["finding"] for r in report.get("trace", []) if "assessment" in r]
    if len(findings) != 2 or not all(findings) or findings[0]["run_id"] != findings[1]["run_id"]:
        return
    first, second = findings
    for n, line in zip(first["lines"], first["output"], strict=True):
        if n in second["lines"]:
            print(f'共同实测 {first["run_id"]} · {first["path"]} · stdout #{n}  {line}')


def _render(report):
    labels = {"failed": "发现与规则不符的结果", "passed": "已测场景符合规则",
              "unverified": "证据不足", "error": "模型调用或协议异常", "blocked": "验证受阻"}
    mode = "Python 项目复现" if "finding" in report else "Python 整数函数只读验证"
    print(f'{labels[report["status"]]} · {mode}')
    if finding := report.get("finding"):
        print(finding["explanation"])
        where = str(finding["line"])
        if "\n" in finding["quote"]:
            where += "-" + str(finding["line"] + finding["quote"].count("\n"))
        print(f'依据 {finding["source"]}#{where}  {finding["quote"]}')
        entry = next(r for r in report["trace"] if r.get("run_id") == finding["run_id"])
        if "scenario" in entry:
            scenario = entry["scenario"]
            print(f'调用 {entry["run_id"]}  {entry["path"]}')
            if scenario["class_name"]:
                print(f'  {scenario["class_name"]}  {json.dumps(scenario["args"], ensure_ascii=False)}')
            for index, step in enumerate(scenario["steps"], 1):
                print(f'  #{index}  {step["method"]}  {json.dumps(step["args"], ensure_ascii=False)}')
            if "flow" in entry:
                partial = bool(entry["flow"] and entry["flow"][-1][2] == 0)
                print(f'  代码追踪  {len(entry["flow"]) - int(partial)} 条' + ('（已截断）' if partial else ''))
        for n, line in zip(finding["lines"], finding["output"], strict=True):
            print(f'实测 {finding["path"]} · stdout #{n}  {line}')
    elif report["status"] == "unverified":
        _shared_observations(report)
    for row in report["observations"]:
        delta = row["actual"] - row["expected"]
        print(f'{row["path"]}  {row["function"]}({row["input"]})'
              f'  预期 {row["expected"]}，实测 {row["actual"]}，差额 {delta:+d}'
              f'  [{row["source"]}#{row["line"]}]')
        if row["quote"] != row["rule"]:
            print(f'    {row["quote"]}')
    for path, line, rule in dict.fromkeys((r["source"], r["rule_line"], r["rule"])
                                         for r in report["observations"]):
        print(f'依据 {path}#{line}  {rule}')
    # Both judgments may raise a similar concern. Keep their provenance without
    # trying to merge distinct requirements by text similarity.
    assessments = [r["assessment"] for r in report.get("trace", []) if "assessment" in r]
    for gap in report["gaps"]:
        label = "未验证"
        if len(assessments) == 2:
            a, b = (gap in r["gaps"] for r in assessments)
            if a != b:
                label = "初查缺口" if a else "复核缺口"
        message = {"Conclusions disagree.": "初查与复核结论不一致，无法确定是否符合规则。",
                   "Cited observations disagree.": "初查与复核引用的证据不一致，无法确认。"}
        print(f'{label}  {message.get(gap, gap)}')


def main(argv):
    parser = _parser()
    args = parser.parse_args(argv)
    if args.trace_api and not args.allow_api:
        parser.error("--trace-api requires --allow-api")
    if args.codex_model and not args.codex:
        parser.error("--codex-model requires --codex")
    if args.codex_effort and not args.codex:
        parser.error("--codex-effort requires --codex")
    if args.command == "investigate":
        if (args.goal is not None) == bool(args.verify_report or args.preview_input):
            parser.error("supply a goal, --preview-input or --verify-report")
        if args.preview_input and (args.allow_python or args.allow_api or args.retry_model):
            parser.error("--preview-input cannot execute code or call a model")
    elif args.projects:
        if not args.output or args.compare:
            parser.error("--projects requires --output and a model")
        if args.repeat is None:
            args.repeat = 1
    elif args.output or args.repeat is not None or args.allow_python or args.allow_api:
        parser.error("custom collection options require --projects")
    if not 1 <= args.max_turns <= 24 or not 1 <= args.timeout <= 900:
        parser.error("--max-turns must be 1..24 and --timeout must be 1..900")
    try:
        result, code = asyncio.run(_execute(args))
    except (ValueError, OSError, RecursionError) as exc:
        print(f"prax {args.command}: {exc}", file=sys.stderr)
        return 2
    if args.command == "evaluate" or args.json or args.verify_report or args.preview_input:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        _render(result)
    return code
