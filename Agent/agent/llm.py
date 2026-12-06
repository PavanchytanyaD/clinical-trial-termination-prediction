"""Calls to Claude through the Claude Agent SDK.

The SDK runs the Claude Code engine that ships inside the Python package and
uses whatever login that engine finds:

  * on a developer Mac: the Claude Code login of the user (no API key);
  * in a container: the CLAUDE_CODE_OAUTH_TOKEN environment variable (a
    long-lived token made once with `claude setup-token`) or
    ANTHROPIC_API_KEY.

Every call here is one structured answer: no tools, no project settings,
a JSON schema for the reply. Tests replace `complete_json` with a stub.
"""

import asyncio
import logging
import os
import tempfile

from agent import config

logger = logging.getLogger(__name__)


class LLMError(RuntimeError):
    pass


def enabled():
    """AGENT_LLM=off turns the writer off (code-only reports)."""
    return os.environ.get("AGENT_LLM", "on").lower() not in ("off", "0",
                                                             "false")


def _is_auth_error(exc):
    text = str(exc).lower()
    return any(k in text for k in ("not logged in", "/login",
                                   "invalid api key", "authentication"))


async def complete_json(system, prompt, schema, model=None, effort="medium",
                        retries=2):
    """Claude's reply to `prompt` as a dict matching `schema`."""
    from claude_agent_sdk import ClaudeAgentOptions, ResultMessage, query

    options = ClaudeAgentOptions(
        model=model or config.CLAUDE_MODEL,
        system_prompt=system,
        tools=[],
        max_turns=3,
        setting_sources=[],
        output_format={"type": "json_schema", "schema": schema},
        effort=effort,
        cwd=tempfile.gettempdir(),
    )
    last = None
    for attempt in range(retries + 1):
        try:
            result = None
            async for message in query(prompt=prompt, options=options):
                if isinstance(message, ResultMessage):
                    result = message
            if result is None or result.is_error:
                raise LLMError(f"no result ({getattr(result, 'subtype', None)}"
                               f": {getattr(result, 'result', None)})")
            out = result.structured_output
            if not isinstance(out, dict):
                raise LLMError("reply is not a JSON object")
            return out
        except Exception as exc:          # noqa: BLE001 (retry any failure)
            last = exc
            if _is_auth_error(exc):
                raise LLMError(f"Claude is not logged in: {exc}") from exc
            logger.warning("Claude call failed (attempt %d): %s",
                           attempt + 1, exc)
            await asyncio.sleep(5 * (attempt + 1))
    raise LLMError(f"Claude call failed: {last}")
