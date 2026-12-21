"""Model access chosen by the operator, never by the target project."""
from contextlib import asynccontextmanager

from ..core.config_files import load_models_config
from ..core.llm_client import LLMClient, ModelConfig
from ..investigation.codex import CodexClient
from .worker import Access


def options(parser, *, required=True):
    group = parser.add_mutually_exclusive_group(required=required)
    group.add_argument("--codex", action="store_true", help="Use the signed-in Codex CLI for decisions")
    group.add_argument("--model", help="Tool-capable Prax model alias from built-ins or user config")
    parser.add_argument("--codex-model", metavar="ID")
    parser.add_argument("--codex-effort", choices=("low", "medium", "high"))


@asynccontextmanager
async def connect(args, *, alias=None):
    if alias is None and args.codex:
        config = ModelConfig("codex", args.codex_model or "default", "", "", "openai",
                             default_reasoning_effort=args.codex_effort)
        yield Access(CodexClient(), config)
        return
    if alias is None and (args.codex_model or args.codex_effort or not args.model):
        raise ValueError("Choose --model NAME or --codex with optional Codex settings.")
    client = LLMClient()
    try:
        try:
            config = client.resolve_model(alias or args.model, load_models_config(include_project=False))
        except ValueError as exc:
            raise ValueError("Check the built-in or user-level model configuration. Project aliases are "
                             "disabled for this operation.") from exc
        if not config.supports_tools:
            raise ValueError("The selected model must support tool calls.")
        yield Access(client, config)
    finally:
        await client.close()
