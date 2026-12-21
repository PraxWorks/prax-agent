"""One structured turn for planning or independent review.

The operator picks a role's model, never the checkout or a model response.
Only the explicit Codex adapter can use an independent read-only workspace.
"""
from __future__ import annotations

import asyncio
import json
import os

import httpx
from jsonschema import Draft202012Validator

from .core.config_files import load_models_config
from .core.llm_client import LLMClient, ModelConfig


class DecisionTransportError(ValueError):
    """A provider connection failed before a complete form was available."""


def _object(**properties):
    return {"type": "object", "properties": properties, "required": list(properties),
            "additionalProperties": False}


def _json(raw):
    def object_fields(pairs):
        fields = dict(pairs)
        if len(fields) != len(pairs):
            raise ValueError("Duplicate decision field")
        return fields

    def nonfinite(_):
        raise ValueError("Nonfinite decision value")

    return json.loads(raw, object_pairs_hook=object_fields, parse_constant=nonfinite)


def model_for(role):
    key = {"plan": "PRAX_PLANNER_MODEL", "review": "PRAX_REVIEW_MODEL"}[role]
    name = os.environ.get(key, "codex").strip()
    if not name or len(name) > 128 or not name.isprintable():
        raise ValueError(f"Invalid {key}")
    return name


def can_read_checkout(name):
    return name == "codex"


async def _api_turn(name, prompt, payload, schema):
    """The generic client expects chat messages, unlike the form transport."""
    model = LLMClient()
    try:
        config = model.resolve_model(name, load_models_config(include_project=False))
        return await model.complete(
            messages=[{"role": "user", "content": json.dumps(payload, ensure_ascii=False)}],
            system_prompt=prompt + "\nReturn only a JSON object matching this schema. "
                          "No markdown, tool calls or commentary.\n" + json.dumps(schema, ensure_ascii=False),
            model_config=config, tools=[],
        )
    except (httpx.TimeoutException, httpx.NetworkError, httpx.RemoteProtocolError) as exc:
        raise DecisionTransportError(f"Model transport unavailable ({type(exc).__name__})") from None
    except (httpx.HTTPError, RuntimeError, ValueError, TypeError, KeyError, IndexError, AttributeError) as exc:
        raise ValueError(f"Model decision unavailable ({type(exc).__name__})") from None
    finally:
        await model.close()


async def decide(role, schema, prompt, payload, *, timeout, client=None, name=None, checkout=None, legacy=None):
    """Return only a complete, schema-valid form. No implicit provider retries."""
    async def turn():
        if client is not None:
            # Preserve the existing injectable form-client contract.
            return await client.complete(system_prompt=prompt, messages=[payload], tools=[],
                                         model_config=ModelConfig("injected", "default", "", "", "openai"))
        selected = name if name is not None else model_for(role)
        if selected != "codex":
            return await _api_turn(selected, prompt, payload, schema)
        from .investigation.codex import CodexClient, review_checkout
        if checkout is not None:
            return await review_checkout(*checkout, schema=schema, prompt=prompt, payload=payload)
        return await CodexClient(decision_schema=schema).complete(
            system_prompt=prompt, messages=[payload], tools=[],
            model_config=ModelConfig("codex", "default", "", "", "openai", default_reasoning_effort="low"),
        )

    reply = await asyncio.wait_for(turn(), timeout=timeout)
    try:
        complete = reply.stop_reason in ("end_turn", "stop", "completed")
        requested_tool = getattr(reply, "has_tool_calls", False) is True
        raw = reply.text
    except (AttributeError, TypeError, KeyError) as exc:
        raise ValueError("Invalid decision response") from exc
    if not complete or requested_tool or not isinstance(raw, str):
        raise ValueError("Incomplete decision")
    data = _json(raw)
    if not Draft202012Validator(schema).is_valid(data):
        if legacy is None or not Draft202012Validator(legacy).is_valid(data):
            raise ValueError("Invalid decision")
    return data
