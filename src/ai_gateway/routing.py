"""Cost/quality router.

The router costs nothing per request: it is a rule-based classifier over
the request body (no LLM call, so no extra OpenRouter spend). Each request
is put into one of three tiers and answered by that tier's model:

* ``simple``   - extraction, conversion, classification, translation,
  short factual answers, tool calls and tool-result follow-ups;
* ``standard`` - short math/logic with an exact answer, extraction from a
  very long context;
* ``hard``     - explanations of mechanisms, audits, design, debugging,
  non-trivial code generation.

Routing is per turn: a cheap follow-up in a long expert conversation
("list the IDs as JSON") goes back to the cheap tier, because the
answer it needs is already in the history.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Any

from ai_gateway.router_config import HARD, SIMPLE, STANDARD, TIERS, load_config

logger = logging.getLogger('ai_gateway.routing')

# --- signals ---------------------------------------------------------------

_HARD_PATTERNS = [
    r'\bexplain\b', r'\bwhy\b', r'\bhow (?:do|does|would|can|to)\b',
    r'\bshow how\b', r'\bdesign\b', r'\barchitect', r'\baudit\b',
    r'\broot cause', r'\brace\b', r'\brace condition', r'\btrace\b',
    r'\bprove\b', r'\bproof\b', r'\bderive\b', r'\bmechanism\b',
    r'\btrade-?offs?\b', r'\bdebug', r'\bvulnerab', r'\bsecurity\b',
    r'\bconcurren', r'\bdeadlock', r'\bsplit-brain\b', r'\bstep[- ]by[- ]step\b',
    r'\bimplement', r'\brefactor', r'\balgorithm', r'\boptimi[sz]',
    r'\bcomplexity\b', r'\banaly[sz]e\b', r'\bcompare\b',
    r'\bfix\b', r'\bbug\b',
    # problem reports without the words "explain"/"why"
    r"\bwhat'?s wrong\b", r'\bwhat is wrong\b', r"\bdoesn'?t work\b",
    r'\bnot working\b', r'\bbroken\b', r'\bwhat does it print\b',
    r'\breturns? (?:the same|duplicates?|duplicated)\b', r'\bcorrected\b',
    r'\brecommend', r'\bpitfalls?\b',
    # Russian
    r'почему', r'объясни', r'зачем', r'как (?:сделать|реализовать|работает|устроен)',
    r'спроектируй', r'архитектур', r'реализуй', r'напиши (?:код|функци|класс|скрипт|программ|сервис|запрос)',
    r'найди (?:ошибк|баг)', r'что не так', r'не работает', r'сравни', r'подводн', r'оптимизир',
    r'докажи', r'проанализируй',
    # "write a ... script / class / function ..." (not "write a commit subject")
    r'\bwrite\b[^.\n]{0,60}\b(?:script|function|class|program|module|service|'
    r'code|python|sql|lua|bash|typescript|javascript|go|rust|java|test|'
    r'implementation|query|regex)\b',
]
_MATH_PATTERNS = [
    r'\bprobabilit', r'\bexpected value\b', r'\bfraction\b', r'\bcompute\b',
    r'\bcalculate\b', r'\bsum\b', r'\bhow many\b', r'\bformula\b',
    r'\bdrift\b', r'\bpercent', r'\bppm\b', r'\bratio\b', r'\bexact\b',
    r'\blowest\b', r'\bhighest\b', r'\bminimum\b', r'\bmaximum\b',
    r'\bequation\b', r'\bsolve\b', r'\bcombinator', r'\binteger\b',
    r'\brounding\b', r'\bround_half',
    r'вероятност', r'посчитай', r'вычисли', r'сколько', r'сумм', r'формул',
]
_SIMPLE_PATTERNS = [
    r'\bextract', r'\bconvert\b', r'\blist\b', r'\btranslat', r'\bclassify\b',
    r'\bparse\b', r'\bformat\b', r'\breply with just\b', r'\boutput only\b',
    r'\bonly the\b', r'\bone-line\b', r'\brename\b', r'\bsummari[sz]e\b',
    r'\breturn (?:strict )?json\b', r'\bas json\b', r'\bcommit (?:subject|message)\b',
    r'\badd\b', r'\bsentiment\b',
    r'извлеки', r'преобразуй', r'конвертируй', r'переведи', r'перечисли', r'список',
    r'классифицируй', r'верни (?:json|только)', r'только (?:число|ответ)', r'отформатируй',
]

_HARD_RE = [re.compile(p, re.I) for p in _HARD_PATTERNS]
_MATH_RE = [re.compile(p, re.I) for p in _MATH_PATTERNS]
_SIMPLE_RE = [re.compile(p, re.I) for p in _SIMPLE_PATTERNS]

# Code in the question: fenced block, or an inline statement of a common language.
_CODE_RE = re.compile(
    r'```|\bSELECT\b.+\bFROM\b|\bdef \w+\(|\bfunc \w+\(|\bfunction \w+\(|'
    r'\bclass \w+[:(]|^\s*(?:FROM|RUN|COPY) \S', re.S | re.M,
)
_OPEN_QUESTION_CHARS = 150
_LONG_QUESTION_CHARS = 400
_VERY_LONG_CONTEXT_CHARS = 12_000


@dataclass(frozen=True)
class Features:
    """What the router looks at for one request."""

    last_user_text: str
    context_chars: int
    json_mode: bool
    has_tools: bool
    after_tool_result: bool
    hard_hits: int
    math_hits: int
    simple_hits: int
    has_code: bool = False


@dataclass
class RoutePlan:
    """The routing decision for one request."""

    tier: str
    models: list[str]
    params: dict[str, Any] = field(default_factory=dict)
    reason: str = ''
    # One step up, used only when the free answer check fails.
    system_prompt: str | None = None
    escalation_model: str | None = None
    escalation_params: dict[str, Any] = field(default_factory=dict)


def _text_of(message: dict[str, Any]) -> str:
    content = message.get('content')
    if isinstance(content, str):
        return content
    if isinstance(content, list):  # multimodal parts
        return ' '.join(
            part.get('text', '') for part in content if isinstance(part, dict)
        )
    return ''


def _hits(regexes: list[re.Pattern[str]], text: str) -> int:
    return sum(1 for rx in regexes if rx.search(text))


def extract_features(body: dict[str, Any]) -> Features:
    """Compute the routing signals of a chat-completions body."""
    messages = [m for m in body.get('messages') or [] if isinstance(m, dict)]
    last_user = next(
        (_text_of(m) for m in reversed(messages) if m.get('role') == 'user'),
        '',
    )
    # Input size the user supplied (system/user/tool), not our own replies:
    # that is what a cheap model has to read carefully.
    context_chars = sum(
        len(_text_of(m)) for m in messages if m.get('role') != 'assistant'
    )
    response_format = body.get('response_format') or {}
    json_mode = isinstance(response_format, dict) and response_format.get(
        'type',
    ) in ('json_object', 'json_schema')
    return Features(
        last_user_text=last_user,
        context_chars=context_chars,
        json_mode=json_mode,
        has_tools=bool(body.get('tools')),
        after_tool_result=bool(messages) and messages[-1].get('role') == 'tool',
        hard_hits=_hits(_HARD_RE, last_user),
        math_hits=_hits(_MATH_RE, last_user),
        simple_hits=_hits(_SIMPLE_RE, last_user),
        has_code=bool(_CODE_RE.search(last_user)),
    )


def classify(features: Features) -> tuple[str, str]:
    """Map features to a tier. Returns ``(tier, reason)``."""
    if features.after_tool_result:
        return SIMPLE, 'tool result follow-up'
    if features.has_tools and features.hard_hits == 0:
        return SIMPLE, 'tool call'

    f = features
    long_question = len(f.last_user_text) > _LONG_QUESTION_CHARS
    reasons = [
        f'hard={f.hard_hits}', f'math={f.math_hits}', f'simple={f.simple_hits}',
    ]
    if long_question:
        reasons.append('long question')

    if f.hard_hits >= 2 or (f.hard_hits == 1 and (not f.simple_hits or long_question)):
        tier = HARD
    elif f.hard_hits == 1:
        # One weak "hard" word inside an obviously mechanical request.
        tier = STANDARD
    elif f.math_hits and not (f.simple_hits and f.math_hits == 1 and not long_question):
        tier = STANDARD
    elif f.has_code and not f.simple_hits and not f.json_mode:
        # Code to look at, no mechanical output format asked: reviewing,
        # debugging or changing code, however the question is phrased.
        tier = HARD
        reasons.append('code, open answer')
    elif long_question and not f.simple_hits:
        tier = STANDARD
    elif (not f.json_mode and not f.simple_hits
          and len(f.last_user_text) > _OPEN_QUESTION_CHARS):
        # An open-ended question of some length with no format constraint.
        tier = STANDARD
        reasons.append('open question')
    else:
        tier = SIMPLE
    # Cheap models get sloppy over very long inputs: floor at standard.
    if tier == SIMPLE and features.context_chars > _VERY_LONG_CONTEXT_CHARS:
        tier = STANDARD
        reasons.append('very long context floor')
    return tier, ', '.join(reasons) or 'default'


def plan_route(body: dict[str, Any], session_id: str | None) -> RoutePlan:
    """Full routing decision: tier, model chain and extra upstream params."""
    features = extract_features(body)
    tier, reason = classify(features)
    config = load_config()
    tier_cfg = config['tiers'][tier]
    params = {**config.get('common_params', {}), **tier_cfg.get('params', {})}
    plan = RoutePlan(
        tier=tier,
        models=list(tier_cfg['models']),
        params=params,
        reason=reason,
        system_prompt=tier_cfg.get('system_prompt'),
    )
    order = list(TIERS)
    if order.index(tier) + 1 < len(order):
        up = config['tiers'][order[order.index(tier) + 1]]
        plan.escalation_model = up['models'][0]
        plan.escalation_params = {
            **config.get('common_params', {}), **up.get('params', {}),
        }
    logger.info(
        f'route session={session_id} tier={tier} model={plan.models[0]} '
        f'ctx={features.context_chars} reason=[{reason}]',
    )
    return plan


_JSON_HINT = 'Respond with a single valid JSON object.'


def ensure_json_hint(body: dict[str, Any]) -> dict[str, Any]:
    """Make ``response_format: json_object`` requests valid for every vendor.

    OpenAI-family models reject JSON mode with HTTP 400 unless the word
    "json" appears somewhere in the messages; several real prompts only
    show the expected shape (``Return {"fraction": "a/b"}``). When that is
    the case a one-line system hint is prepended. Costs ~8 input tokens.
    """
    response_format = body.get('response_format')
    if not (isinstance(response_format, dict)
            and response_format.get('type') == 'json_object'):
        return body
    messages = body.get('messages') or []
    if any('json' in _text_of(m).lower() for m in messages if isinstance(m, dict)):
        return body
    return {**body, 'messages': [{'role': 'system', 'content': _JSON_HINT}, *messages]}


_CACHE_MIN_CHARS = 4_000  # ~1k tokens: below Anthropic's minimum cacheable prefix


def _with_breakpoint(message: dict[str, Any]) -> dict[str, Any]:
    content = message.get('content')
    if isinstance(content, str):
        parts = [{'type': 'text', 'text': content}]
    elif isinstance(content, list) and content:
        parts = [dict(p) for p in content]
    else:
        return message
    parts[-1] = {**parts[-1], 'cache_control': {'type': 'ephemeral'}}
    return {**message, 'content': parts}


def add_cache_breakpoints(body: dict[str, Any], model: str) -> dict[str, Any]:
    """Enable prompt caching where the provider does not do it implicitly.

    OpenAI / DeepSeek / Gemini / Qwen cache repeated prefixes on their own
    (measured 14-55 % cached input on the sample set). Anthropic caches only
    what is marked with ``cache_control`` (measured 0 %). For ``anthropic/*``
    models we mark the system prompt and the last message before the new
    question, so every later turn of a long conversation re-reads the
    history at the cache-read price.
    """
    if not model.startswith('anthropic/'):
        return body
    messages = [m for m in body.get('messages') or [] if isinstance(m, dict)]
    if sum(len(_text_of(m)) for m in messages) < _CACHE_MIN_CHARS:
        return body
    marked = list(messages)
    targets = set()
    for i, m in enumerate(marked):
        if m.get('role') == 'system' and len(_text_of(m)) >= _CACHE_MIN_CHARS:
            targets.add(i)
            break
    if len(marked) >= 2:
        targets.add(len(marked) - 2)
    for i in sorted(targets)[:4]:  # Anthropic allows at most 4 breakpoints
        marked[i] = _with_breakpoint(marked[i])
    return {**body, 'messages': marked}


def apply_system_prompt(body: dict[str, Any], prompt: str | None) -> dict[str, Any]:
    """Prepend the tier's style instruction as the first system message.

    It goes before the client's own system prompt, so the client's
    instructions (later, more specific) win on any conflict.
    """
    if not prompt:
        return body
    messages = body.get('messages') or []
    return {**body, 'messages': [{'role': 'system', 'content': prompt}, *messages]}


def choose_model(body: dict[str, Any], session_id: str | None) -> str:
    """Return the OpenRouter model id for an unpinned request."""
    return plan_route(body, session_id).models[0]


__all__ = ['TIERS', 'Features', 'RoutePlan', 'choose_model', 'classify', 'ensure_json_hint', 'add_cache_breakpoints', 'apply_system_prompt',
           'extract_features', 'plan_route']
