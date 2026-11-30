"""Replaying dataset conversations against the gateway.

The runner is the client: for each conversation it sends the dataset's
turns sequentially, building the message history one of two ways. In
pinned mode an earlier turn's reference assistant reply / tool calls are
reused verbatim (ids included). In live mode the gateway's own previous
assistant message is replayed, and the dataset's ``tool_call_id`` values
are rewritten to the ids the gateway actually returned, paired by
function-name order.

Every turn gets exactly one attempt; any failure — timeout, transport
error, non-2xx status, unparseable body, missing ``choices`` — becomes an
unsuccessful :class:`TurnOutcome` with the cause recorded. No exception
escapes, nothing is retried, and the gateway is never sent a ``model`` key.
"""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass, replace
from typing import Any

import httpx

from evaluation.dataset import Conversation, Turn
from evaluation.sse import SseResult, parse_sse

_LOGGER = logging.getLogger(__name__)

_COMPLETIONS_PATH = '/v1/chat/completions'
_SESSION_HEADER = 'x-session-id'
_MODEL_USED_HEADER = 'x-model-used'
_CONTENT_TYPE = 'application/json'
_STREAM_KEY = 'stream'
_COPIED_REQUEST_KEYS = (
    'stream',
    'temperature',
    'response_format',
    'tools',
    'tool_choice',
)


@dataclass(frozen=True)
class TransportMeta:
    """Transport-side facts of one replay attempt.

    Attributes
    ----------
    http_status : int or None
        Gateway HTTP status, when a response arrived.
    model_used : str or None
        Value of the gateway's ``x-model-used`` response header.
    latency_ms : int
        Wall-clock time of the attempt in milliseconds.
    """

    http_status: int | None
    model_used: str | None
    latency_ms: int


@dataclass(frozen=True)
class TurnOutcome:
    """What one replayed turn produced.

    Attributes
    ----------
    turn_index : int
        Dataset turn number of the replayed turn.
    error : str or None
        Failure cause, ``None`` when the attempt succeeded.
    meta : TransportMeta
        HTTP status, ``x-model-used`` value and latency of the attempt.
    answer_text : str or None
        Assistant text (non-stream ``content`` or joined stream text).
    tool_calls : list of dict
        Assistant tool calls returned by the gateway.
    sse : SseResult or None
        Framing statistics when the turn was streamed.
    usage : dict
        Upstream token usage as reported by the gateway.
    """

    turn_index: int
    error: str | None
    meta: TransportMeta
    answer_text: str | None
    tool_calls: list[dict[str, Any]]
    sse: SseResult | None
    usage: dict[str, Any]

    @property
    def ok(self) -> bool:
        """Report whether the gateway returned a usable response."""
        return self.error is None

    @property
    def http_status(self) -> int | None:
        """Gateway HTTP status, when a response arrived."""
        return self.meta.http_status

    @property
    def model_used(self) -> str | None:
        """Value of the gateway's ``x-model-used`` response header."""
        return self.meta.model_used

    @property
    def latency_ms(self) -> int:
        """Wall-clock time of the attempt in milliseconds."""
        return self.meta.latency_ms


def reference_assistant_message(turn: Turn) -> dict[str, Any] | None:
    """Build the pinned assistant history message for a turn.

    Parameters
    ----------
    turn : Turn
        A dataset turn carrying optional reference fields.

    Returns
    -------
    dict or None
        An assistant message with the reference tool calls (ids verbatim),
        or with the reference reply as content, or None when the turn
        carries no reference at all.
    """
    if turn.reference_tool_calls:
        return {
            'role': 'assistant',
            'content': None,
            'tool_calls': turn.reference_tool_calls,
        }
    if turn.reference_reply is not None:
        return {'role': 'assistant', 'content': turn.reference_reply}
    return None


def live_assistant_message(outcome: TurnOutcome) -> dict[str, Any] | None:
    """Build the assistant history message from a previous gateway reply.

    Parameters
    ----------
    outcome : TurnOutcome
        The previous turn's outcome.

    Returns
    -------
    dict or None
        An assistant message carrying the gateway's tool calls (with
        ``content`` None when only tool calls were returned) or its text;
        None when the outcome carries neither.
    """
    if outcome.tool_calls:
        message: dict[str, Any] = {
            'role': 'assistant',
            'content': outcome.answer_text,
            'tool_calls': outcome.tool_calls,
        }
        return message
    if outcome.answer_text:
        return {'role': 'assistant', 'content': outcome.answer_text}
    return None


def rewrite_tool_call_ids(
    messages: list[dict[str, Any]],
    id_map: dict[str, str],
) -> list[dict[str, Any]]:
    """Rewrite ``tool_call_id`` on tool messages via an id map.

    Parameters
    ----------
    messages : list of dict
        Message list whose tool messages may carry dataset ids.
    id_map : dict of str to str
        Mapping from dataset tool-call ids to the ids the gateway returned.

    Returns
    -------
    list of dict
        New message list; ids absent from the map are left untouched.
    """
    rewritten: list[dict[str, Any]] = []
    for message in messages:
        if _rewritable(message, id_map):
            message = {
                **message,
                'tool_call_id': id_map[message['tool_call_id']],
            }
        rewritten.append(message)
    return rewritten


def _rewritable(message: dict[str, Any], id_map: dict[str, str]) -> bool:
    """Report whether a message's tool_call_id is present in the map."""
    return _is_tool(message) and message.get('tool_call_id') in id_map


def _is_tool(message: dict[str, Any]) -> bool:
    """Report whether a message has the ``tool`` role."""
    return message.get('role') == 'tool'


def build_id_map(
    dataset_tool_calls: list[dict[str, Any]] | None,
    actual_tool_calls: list[dict[str, Any]],
) -> dict[str, str]:
    """Pair dataset reference tool-call ids with the gateway's actual ids.

    Parameters
    ----------
    dataset_tool_calls : list of dict or None
        The previous turn's reference tool calls with dataset ids.
    actual_tool_calls : list of dict
        The tool calls the gateway actually returned on that turn.

    Returns
    -------
    dict of str to str
        Mapping from dataset id to actual id; empty when the two lists
        differ in length, lack ids, or non-null names do not line up in
        order. Entries without a name (dataset tool messages) pair by
        position alone.
    """
    if not dataset_tool_calls or len(
        dataset_tool_calls,
    ) != len(actual_tool_calls):
        return {}
    id_map: dict[str, str] = {}
    for reference, actual in zip(
        dataset_tool_calls,
        actual_tool_calls,
        strict=False,
    ):
        if _pairing_rejected(reference, actual):
            return {}
        id_map[str(reference['id'])] = str(actual['id'])
    return id_map


def _pairing_rejected(
    reference: dict[str, Any],
    actual: dict[str, Any],
) -> bool:
    """Report whether a reference/actual tool-call pair cannot be mapped.

    A pair is rejected when either side lacks an id, or when both names
    are known and differ; entries without a name (dataset tool messages)
    always pair by position.
    """
    reference_name = _function_name(reference)
    actual_name = _function_name(actual)
    names_agree = reference_name is None or reference_name == actual_name
    has_ids = reference.get('id') is not None and actual.get('id') is not None
    return not has_ids or not names_agree


def build_request_body(
    turn: Turn,
    history: list[dict[str, Any]],
) -> dict[str, Any]:
    """Assemble the gateway request body for a turn.

    Parameters
    ----------
    turn : Turn
        The dataset turn being replayed.
    history : list of dict
        Built history; placed before the turn's own ``new_messages``.

    Returns
    -------
    dict of str to Any
        The request body: ``messages`` plus the optional sampling and
        tool keys copied only when present; never a ``model`` key.
    """
    messages = [*history, *turn.request.get('new_messages', [])]
    body: dict[str, Any] = {'messages': messages}
    for key in _COPIED_REQUEST_KEYS:
        if key in turn.request:
            body[key] = turn.request[key]
    return body


async def send_turn(
    client: httpx.AsyncClient,
    gateway_url: str,
    session_id: str,
    body: dict[str, Any],
    timeout: float,
) -> TurnOutcome:
    """Send one request body to the gateway and record what came back.

    Parameters
    ----------
    client : httpx.AsyncClient
        Shared HTTP client.
    gateway_url : str
        Gateway base URL.
    session_id : str
        Conversation session id, sent as ``x-session-id``.
    body : dict of str to Any
        Request body from :func:`build_request_body`.
    timeout : float
        Seconds allowed for the whole exchange; the stream, when any, is
        read to completion within it.

    Returns
    -------
    TurnOutcome
        The outcome of the single attempt; failures are recorded, never
        raised, and nothing is retried.
    """
    url = gateway_url.rstrip('/') + _COMPLETIONS_PATH
    headers = {_SESSION_HEADER: session_id, 'Content-Type': _CONTENT_TYPE}
    started = time.monotonic()
    try:
        response = await client.post(url, json=body, headers=headers, timeout=timeout)
    except httpx.TimeoutException as exc:
        return transport_failure('timeout', exc, started)
    except httpx.HTTPError as exc:
        return transport_failure('transport error', exc, started)
    return outcome_from_response(response, body, started)


def outcome_from_response(
    response: httpx.Response,
    body: dict[str, Any],
    started: float,
    pin_model: str | None = None,
) -> TurnOutcome:
    """Interpret one completion response into a :class:`TurnOutcome`.

    Shared by the gateway path (:func:`send_turn`) and the pinned-model
    direct path, so both record identical outcomes for identical
    responses.

    Parameters
    ----------
    response : httpx.Response
        The completed response, read to its full body.
    body : dict of str to Any
        The request body that produced the response; its ``stream`` key
        selects stream vs JSON interpretation.
    started : float
        ``time.monotonic()`` stamp taken before the request was sent.
    pin_model : str or None
        The pinned model id on the direct-OpenRouter path. OpenRouter
        sends no ``x-model-used`` header, so in pin mode ``model_used``
        falls back to the model OpenRouter served — the response body's
        ``model`` field (non-stream) or the first SSE frame's ``model``
        (stream) — and finally to the pinned id. The header still wins
        when present; the gateway path (``None``) records the header only.

    Returns
    -------
    TurnOutcome
        The outcome; non-2xx, unparseable and missing-``choices``
        responses become unsuccessful outcomes with the cause recorded.
    """
    model_used = response.headers.get(_MODEL_USED_HEADER)
    if not response.is_success:
        return _failure(
            f'HTTP {response.status_code}',
            response.status_code,
            model_used,
            _elapsed_ms(started),
            None,
        )
    if body.get(_STREAM_KEY):
        return _stream_outcome(response, model_used, started, pin_model)
    return _json_outcome(response, model_used, started, pin_model)


def transport_failure(
    cause: str,
    exc: Exception,
    started: float,
) -> TurnOutcome:
    """Build an unsuccessful outcome for an attempt with no response.

    Parameters
    ----------
    cause : str
        Failure label (``timeout`` or ``transport error``).
    exc : Exception
        The raised exception, appended to the recorded cause.
    started : float
        ``time.monotonic()`` stamp taken before the request was sent.

    Returns
    -------
    TurnOutcome
        An unsuccessful outcome with no HTTP status.
    """
    return _failure(cause, None, None, _elapsed_ms(started), exc)


def build_turn_request(
    conversation: Conversation,
    position: int,
    outcomes: list[TurnOutcome],
) -> dict[str, Any]:
    """Build the request body for the turn at ``position``.

    Assembles the history (reference assistant messages when pinned,
    otherwise the recorded gateway replies), rewrites the turn's dataset
    ``tool_call_id`` values in live mode, and applies
    :func:`build_request_body`.

    Parameters
    ----------
    conversation : Conversation
        The conversation being replayed.
    position : int
        Index of the turn within ``conversation.turns``.
    outcomes : list of TurnOutcome
        Outcomes of the turns before ``position``.

    Returns
    -------
    dict of str to Any
        The request body; never a ``model`` key.
    """
    turn = conversation.turns[position]
    history = _build_history(conversation, position, outcomes)
    id_map = _live_id_map(conversation, position, outcomes)
    new_messages = turn.request.get('new_messages', [])
    if id_map:
        new_messages = rewrite_tool_call_ids(new_messages, id_map)
    replayed = replace(
        turn,
        request={
            **turn.request,
            'new_messages': new_messages,
        },
    )
    return build_request_body(replayed, history)


async def replay_conversation(
    client: httpx.AsyncClient,
    gateway_url: str,
    conversation: Conversation,
    timeout: float,
    turn_delay: float = 0.0,
) -> list[TurnOutcome]:
    """Replay a conversation's turns sequentially against the gateway.

    Parameters
    ----------
    client : httpx.AsyncClient
        Shared HTTP client.
    gateway_url : str
        Gateway base URL.
    conversation : Conversation
        The dataset conversation to replay.
    timeout : float
        Seconds allowed per turn.
    turn_delay : float
        Seconds to wait before each turn (rate-limit pacing; 0 disables).

    Returns
    -------
    list of TurnOutcome
        One outcome per turn, in dataset order; a failed turn never stops
        the conversation.
    """
    outcomes: list[TurnOutcome] = []
    for position, turn in enumerate(conversation.turns):
        if turn_delay > 0:
            await asyncio.sleep(turn_delay)
        body = build_turn_request(conversation, position, outcomes)
        outcome = await send_turn(
            client,
            gateway_url,
            conversation.session_id,
            body,
            timeout,
        )
        outcome = replace(outcome, turn_index=turn.turn_index)
        outcomes.append(outcome)
        replay_status = 'ok' if outcome.ok else 'error'
        _LOGGER.info(
            f'conv={conversation.conversation_id} turn={outcome.turn_index} '
            f'status={replay_status} model={outcome.model_used} '
            f'latency_ms={outcome.latency_ms}',
        )
    return outcomes


def _build_history(
    conversation: Conversation,
    position: int,
    outcomes: list[TurnOutcome],
) -> list[dict[str, Any]]:
    """Assemble the history for the turn at ``position``.

    Each earlier turn contributes its ``new_messages`` plus an assistant
    message: the dataset's reference when present, otherwise the gateway's
    own reply from the recorded outcome.
    """
    history: list[dict[str, Any]] = []
    for index in range(position):
        turn = conversation.turns[index]
        history.extend(turn.request.get('new_messages', []))
        assistant = reference_assistant_message(turn)
        if assistant is None and index < len(outcomes):
            assistant = live_assistant_message(outcomes[index])
        if assistant is not None:
            history.append(assistant)
    return history


def _live_id_map(
    conversation: Conversation,
    position: int,
    outcomes: list[TurnOutcome],
) -> dict[str, str]:
    """Build the id map rewriting a turn's dataset tool-call ids.

    Pinned turns reuse the reference ids verbatim, so no map is built. In
    live mode the dataset side is the reference tool calls of the previous
    turn when present, otherwise the current turn's own ``tool`` messages;
    the actual side is the previous outcome's tool calls.
    """
    if position == 0:
        return {}
    previous_turn = conversation.turns[position - 1]
    if previous_turn.reference_tool_calls:
        return {}
    dataset_calls = previous_turn.reference_tool_calls
    if dataset_calls is None:
        dataset_calls = _tool_message_calls(
            conversation.turns[position].request.get('new_messages', []),
        )
    return build_id_map(dataset_calls, outcomes[position - 1].tool_calls)


def _tool_message_calls(
    messages: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Extract dataset tool messages as nameless tool-call records."""
    return [
        {'id': message['tool_call_id']}
        for message in messages
        if message.get('role') == 'tool' and message.get('tool_call_id') is not None
    ]


def _is_success(status_code: int) -> bool:
    """Report whether an HTTP status counts as a gateway success."""
    return 200 <= status_code < 300


def _elapsed_ms(started: float) -> int:
    """Return milliseconds elapsed since ``started``."""
    return int((time.monotonic() - started) * 1000)


def _failure(
    cause: str,
    http_status: int | None,
    model_used: str | None,
    latency_ms: int,
    exc: Exception | None,
) -> TurnOutcome:
    """Build an unsuccessful outcome, naming the cause."""
    error = f'{cause}: {exc}' if exc is not None else cause
    return TurnOutcome(
        turn_index=0,
        error=error,
        meta=TransportMeta(
            http_status=http_status,
            model_used=model_used,
            latency_ms=latency_ms,
        ),
        answer_text=None,
        tool_calls=[],
        sse=None,
        usage={},
    )


def _json_outcome(
    response: httpx.Response,
    model_used: str | None,
    started: float,
    pin_model: str | None = None,
) -> TurnOutcome:
    """Build the outcome of a non-streamed response."""
    try:
        payload = response.json()
    except ValueError as exc:
        return _failure(
            'invalid JSON body',
            response.status_code,
            model_used,
            _elapsed_ms(started),
            exc,
        )
    served = (
        payload.get('model')
        if isinstance(payload, dict) and isinstance(payload.get('model'), str)
        else None
    )
    return _payload_outcome(
        payload,
        response.status_code,
        _resolve_model_used(model_used, served, pin_model),
        started,
    )


def _payload_outcome(
    payload: Any,
    http_status: int,
    model_used: str | None,
    started: float,
) -> TurnOutcome:
    """Interpret a parsed completion payload into a successful outcome."""
    choices = payload.get('choices') if isinstance(payload, dict) else None
    if not isinstance(choices, list) or not choices:
        return _failure(
            'response missing choices',
            http_status,
            model_used,
            _elapsed_ms(started),
            None,
        )
    message = choices[0].get('message') or {}
    content = message.get('content')
    tool_calls = message.get('tool_calls')
    usage = payload.get('usage')
    return TurnOutcome(
        turn_index=0,
        error=None,
        meta=TransportMeta(
            http_status=http_status,
            model_used=model_used,
            latency_ms=_elapsed_ms(started),
        ),
        answer_text=content if isinstance(content, str) else None,
        tool_calls=list(tool_calls) if isinstance(tool_calls, list) else [],
        sse=None,
        usage=dict(usage) if isinstance(usage, dict) else {},
    )


def _stream_outcome(
    response: httpx.Response,
    model_used: str | None,
    started: float,
    pin_model: str | None = None,
) -> TurnOutcome:
    """Build the outcome of a streamed response read to completion."""
    try:
        text = response.text
    except httpx.HTTPError as exc:
        return _failure(
            'stream read failed',
            response.status_code,
            model_used,
            _elapsed_ms(started),
            exc,
        )
    sse = parse_sse(text)
    return TurnOutcome(
        turn_index=0,
        error=None,
        meta=TransportMeta(
            http_status=response.status_code,
            model_used=_resolve_model_used(model_used, sse.model, pin_model),
            latency_ms=_elapsed_ms(started),
        ),
        answer_text=sse.text,
        tool_calls=[],
        sse=sse,
        usage={},
    )


def _resolve_model_used(
    header: str | None,
    served: str | None,
    pin_model: str | None,
) -> str | None:
    """Resolve ``model_used`` from header, served model and pinned id.

    The header always wins. In pin mode the model OpenRouter served comes
    next and the pinned id is the last fallback; on the gateway path the
    header alone is recorded.
    """
    if pin_model is None:
        return header
    return header or served or pin_model


def _function_name(tool_call: dict[str, Any]) -> str | None:
    """Return a tool call's function name, or None when absent."""
    function = tool_call.get('function')
    name = function.get('name') if isinstance(function, dict) else None
    return str(name) if name is not None else None
