"""Tier -> model table for the cost/quality router.

Three tiers, cheapest first. Each tier lists an ordered model chain: the
first model answers, the rest are fallbacks used only when OpenRouter
returns a non-2xx for the previous one. ``params`` are merged into the
upstream body (never overriding what the client sent).

The table can be replaced at runtime without rebuilding the image:

* ``ROUTER_CONFIG=/path/to/config.json`` - a JSON file with the same
  shape as :data:`DEFAULT_CONFIG` (used by the calibration scripts);
* ``ROUTER_FORCE_MODEL=<openrouter id>`` - every tier uses this model
  (tier ``params`` are kept), handy for per-model calibration runs that
  still go through the gateway.
"""

from __future__ import annotations

import json
import os
from functools import lru_cache
from typing import Any

SIMPLE = 'simple'
STANDARD = 'standard'
HARD = 'hard'
TIERS = (SIMPLE, STANDARD, HARD)

# Chosen from measured runs on the sample set (tools/calibrate.sh,
# tools/grade.py, tools/judge.py), see NOTES.md for the table.
_CONCISE_SIMPLE = (
    'Answer exactly what is asked, in the requested format, with no preamble, '
    'explanations or closing remarks unless the user asks for them.'
)
# Measured: on standard/hard it cut cost 18 % but lowered the judge score
# 8.25 -> 7.75, so it is kept only for the simple tier. Kept here for A/B.
_CONCISE_DEEP = (
    'Be precise and concise. Lead with the direct answer, then give only the '
    'reasoning or code needed to support it. No preamble, no restating the '
    'question, no generic advice, no repetition. Stay under ~350 words of prose '
    'unless the user asks for more; code may be as long as it must be. '
    "The user's own format instructions always take precedence."
)

DEFAULT_CONFIG: dict[str, Any] = {
    'tiers': {
        SIMPLE: {
            # Extraction, formatting, short factual answers, tool calls.
            # haiku-5.5: 23/23 exact-answer turns, judge 7.5, ~$0.001/turn.
            'models': [
                'anthropic/claude-haiku-5.5',
                'openai/gpt-6-luna',
                'qwen/qwen4-35b-a3b',
            ],
            'params': {'reasoning': {'effort': 'low'}},
            'system_prompt': _CONCISE_SIMPLE,
        },
        STANDARD: {
            # Short math / logic with an exact answer, long-context extraction.
            # gpt-6.1-terra: all exact answers right once JSON-mode is fixed,
            # judge 8.4; a different vendor than the simple tier, so an
            # escalation really gets a second opinion.
            'models': [
                'openai/gpt-6.1-terra',
                'anthropic/claude-haiku-5.5',
                'deepseek/deepseek-v4-pro',
            ],
            'params': {'reasoning': {'effort': 'medium'}},
        },
        HARD: {
            # Deep explanations, audits, design, non-trivial code.
            # gpt-6.2-sol: judge 8.6 at $0.09 per 8 hard turns vs
            # claude-sonnet-5.5 9.1 at $0.44 (5x the price for +0.5).
            'models': [
                'openai/gpt-6.2-sol',
                'anthropic/claude-sonnet-5.5',
                'openai/gpt-6.1-terra',
            ],
            'params': {'reasoning': {'effort': 'medium'}},
        },
    },
    # Applied to every routed request. Deliberately NOT
    # provider.require_parameters: clients send temperature=0, which
    # reasoning models (OpenAI, Anthropic) do not accept, so that flag makes
    # OpenRouter reject every endpoint with 404. Without it the unsupported
    # temperature is dropped and the request succeeds (measured).
    'common_params': {},
}


@lru_cache(maxsize=1)
def load_config() -> dict[str, Any]:
    """Return the active routing table (env overrides applied)."""
    path = os.environ.get('ROUTER_CONFIG')
    if path:
        with open(path, encoding='utf-8') as handle:
            config = json.load(handle)
    else:
        config = json.loads(json.dumps(DEFAULT_CONFIG))
    if os.environ.get('ROUTER_NO_STYLE'):  # A/B switch for the style prompts
        for tier in config['tiers'].values():
            tier.pop('system_prompt', None)
    forced = os.environ.get('ROUTER_FORCE_MODEL')
    if forced:
        for tier in config['tiers'].values():
            tier['models'] = [forced]
    return config
