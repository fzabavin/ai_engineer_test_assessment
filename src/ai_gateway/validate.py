"""Free answer checks (no LLM) used to decide whether to escalate.

A cheap model answers first; its reply is checked with plain code. Only a
reply that is demonstrably broken is re-asked one tier up, so the strong
model is paid for exactly when the cheap one failed.

Checks (each returns a short reason string, or ``None`` when fine):

* the reply has content or tool calls;
* it was not cut off (``finish_reason == "length"``);
* JSON mode: content parses as a JSON object (fences tolerated) and holds
  every top-level key of the JSON template shown in the last user message;
* tools: every tool call names a declared function and carries JSON
  arguments; ``tool_choice`` "required"/named function produced a call.
"""

from __future__ import annotations

import json
import re
from typing import Any

_FENCE_RE = re.compile(r'^\s*```(?:json)?\s*|\s*```\s*$', re.I)
_TEMPLATE_RE = re.compile(r'\{\s*"[^{}"]+"\s*:')
_KEY_RE = re.compile(r'"([^"\\]+)"\s*:')


def _last_user_text(body: dict[str, Any]) -> str:
    for message in reversed(body.get('messages') or []):
        if isinstance(message, dict) and message.get('role') == 'user':
            content = message.get('content')
            return content if isinstance(content, str) else ''
    return ''


def parse_json_object(text: str) -> dict[str, Any] | None:
    """Parse a JSON object, tolerating code fences around it."""
    try:
        value = json.loads(_FENCE_RE.sub('', text or ''))
    except ValueError:
        return None
    return value if isinstance(value, dict) else None


def template_keys(prompt: str) -> set[str]:
    """Top-level keys of the first JSON-looking template in the prompt.

    ``{"items": [{"sku": str}]}`` -> ``{"items"}``; templates are often not
    valid JSON (``"..."``, ``int``), so the braces are scanned by depth.
    """
    match = _TEMPLATE_RE.search(prompt)
    if not match:
        return set()
    start = match.start()
    depth = 0
    top_level: list[str] = []
    i = start
    while i < len(prompt):
        ch = prompt[i]
        if ch in '{[':
            depth += 1
        elif ch in '}]':
            depth -= 1
            if depth == 0:
                break
        elif ch == '"' and depth == 1:
            key = _KEY_RE.match(prompt, i)
            if key:
                top_level.append(key.group(1))
                i = key.end()
                continue
            end = prompt.find('"', i + 1)
            i = end if end > i else i
        i += 1
    # "..." placeholders like {"de": "...", "es": "..."} are keys, keep them;
    # drop obvious non-keys.
    return {k for k in top_level if k and k != '...'}


def check_response(body: dict[str, Any], payload: dict[str, Any]) -> str | None:
    """Return why ``payload`` is not an acceptable answer to ``body``."""
    choices = payload.get('choices') if isinstance(payload, dict) else None
    if not choices:
        return 'no choices'
    choice = choices[0] or {}
    message = choice.get('message') or {}
    content = message.get('content')
    tool_calls = message.get('tool_calls') or []
    if choice.get('finish_reason') == 'length':
        return 'truncated (finish_reason=length)'
    if not tool_calls and not (isinstance(content, str) and content.strip()):
        return 'empty answer'

    tools = body.get('tools') or []
    if tools:
        declared = {
            t.get('function', {}).get('name') for t in tools if isinstance(t, dict)
        }
        for call in tool_calls:
            fn = call.get('function') or {}
            if fn.get('name') not in declared:
                return f'unknown tool {fn.get("name")!r}'
            try:
                json.loads(fn.get('arguments') or '{}')
            except ValueError:
                return 'tool arguments are not JSON'
        choice_cfg = body.get('tool_choice')
        if not tool_calls and (choice_cfg == 'required' or isinstance(choice_cfg, dict)):
            return 'tool call required but none made'

    response_format = body.get('response_format')
    if (isinstance(response_format, dict)
            and response_format.get('type') in ('json_object', 'json_schema')
            and not tool_calls):
        parsed = parse_json_object(content or '')
        if parsed is None:
            return 'invalid JSON'
        missing = template_keys(_last_user_text(body)) - parsed.keys()
        if missing:
            return f'missing keys {sorted(missing)}'
    return None
