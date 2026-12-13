"""FastAPI gateway application: health check and chat-completions proxy.

An ``async`` lifespan builds the shared ``httpx.AsyncClient`` used for all
upstream OpenRouter traffic, publishes it on ``app.state`` — the contract
the route handler reads — and closes it on shutdown. ``GET /health`` serves
liveness checks. ``POST /v1/chat/completions`` parses the JSON body, asks
:func:`ai_gateway.routing.choose_model` for the model, and relays the
OpenRouter response verbatim: raw SSE bytes for ``"stream": true`` bodies,
upstream status and body otherwise. A body carrying a non-empty string
``model`` pins that model and skips the router; without it
:func:`ai_gateway.routing.choose_model` decides — the skeleton's stub
answers ``501`` until the candidate replaces it. Upstream non-2xx
responses are passed through untouched; transport failures become
``502``.
"""

from __future__ import annotations

import json
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse

from ai_gateway import openrouter, routing, validate

logger = logging.getLogger('ai_gateway')

_UPSTREAM_TIMEOUT_SECONDS = 600.0
_UPSTREAM_CONNECT_TIMEOUT_SECONDS = 15.0
_STREAM_READ_TIMEOUT_SECONDS: float | None = None
_INVALID_JSON_BODY = {'detail': 'invalid JSON body'}
_UPSTREAM_UNREACHABLE = {'detail': 'upstream unreachable'}
_ROUTER_NOT_IMPLEMENTED = {
    'detail': (
        'no model pinned and routing.choose_model is not implemented; '
        'pin "model" in the request body'
    ),
}


def _configure_logging() -> None:
    """Attach an INFO console handler to the ``ai_gateway`` logger once."""
    if logger.handlers:
        return
    handler = logging.StreamHandler()
    handler.setFormatter(
        logging.Formatter('%(asctime)s %(levelname)s %(name)s %(message)s'),
    )
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)


@asynccontextmanager
async def lifespan(application: FastAPI) -> AsyncIterator[None]:
    """Build the shared upstream HTTP client and close it on shutdown.

    The client carries the 600 s / connect 15 s timeout used for regular
    calls; streaming requests override the read timeout per request.
    Shutdown runs in a ``finally`` block so the client is released even
    when the application is cancelled mid-request.

    Parameters
    ----------
    application : FastAPI
        The application whose state is populated with the shared client.

    Yields
    ------
    None
        Control to the running application until shutdown is requested.
    """
    _configure_logging()
    http_client = httpx.AsyncClient(
        timeout=httpx.Timeout(
            _UPSTREAM_TIMEOUT_SECONDS,
            connect=_UPSTREAM_CONNECT_TIMEOUT_SECONDS,
        ),
    )
    application.state.http_client = http_client
    try:
        yield
    finally:
        await http_client.aclose()


app = FastAPI(lifespan=lifespan)


@app.get('/health')
async def health() -> dict[str, str]:
    """Return a fixed liveness payload for health checks.

    Returns
    -------
    dict[str, str]
        ``{"status": "ok"}``.
    """
    return {'status': 'ok'}


def _parse_body(raw: bytes) -> dict[str, Any] | None:
    """Parse the request body as a JSON object.

    Parameters
    ----------
    raw : bytes
        The raw request body bytes.

    Returns
    -------
    dict[str, Any] or None
        The parsed object, or ``None`` when the body is not valid JSON or
        is not a JSON object (array, string, scalar).
    """
    try:
        body = json.loads(raw)
    except ValueError:
        return None
    if not isinstance(body, dict):
        return None
    return body


def _pop_requested_model(body: dict[str, Any]) -> str | None:
    """Pop a client-specified ``model`` override from the body.

    Parameters
    ----------
    body : dict[str, Any]
        The parsed request body.

    Returns
    -------
    str or None
        The override when the body carries a non-empty string ``model``,
        else ``None`` — any other value is discarded and the router
        decides.
    """
    requested = body.pop('model', None)
    if isinstance(requested, str) and requested:
        return requested
    return None


def _extract_session_id(request: Request, body: dict[str, Any]) -> str | None:
    """Resolve the session id from the header or the body.

    Parameters
    ----------
    request : Request
        The incoming client request.
    body : dict[str, Any]
        The parsed request body.

    Returns
    -------
    str or None
        The ``x-session-id`` header value, else the top-level
        ``session_id`` body field when it is a string, else ``None``.
    """
    session_id = request.headers.get('x-session-id') or body.get('session_id')
    if isinstance(session_id, str):
        return session_id
    return None


@asynccontextmanager
async def _opened_upstream(
    upstream: httpx.Response,
) -> AsyncIterator[httpx.Response]:
    """Enter a streaming upstream response and close it on any exit.

    The response is closed both when the body is fully drained and when the
    relay generator is torn down early (client disconnect), so the upstream
    connection is never leaked.

    Parameters
    ----------
    upstream : httpx.Response
        The opened streaming upstream response.

    Yields
    ------
    httpx.Response
        The same response, ready for raw iteration.
    """
    try:
        yield upstream
    finally:
        await upstream.aclose()


async def _relay_raw(upstream: httpx.Response) -> AsyncIterator[bytes]:
    """Yield raw upstream bytes verbatim and close the response at the end.

    Parameters
    ----------
    upstream : httpx.Response
        The opened streaming upstream response.

    Yields
    ------
    bytes
        Raw upstream chunks, unchanged.
    """
    async with _opened_upstream(upstream) as response:
        async for chunk in response.aiter_raw():
            yield chunk


async def _send_upstream(
    client: httpx.AsyncClient,
    url: str,
    headers: dict[str, str],
    body: dict[str, Any],
) -> httpx.Response:
    """POST the re-serialised body to OpenRouter.

    A ``"stream": true`` body is sent with the read timeout disabled so a
    long-lived SSE stream is not cut off, and the response is returned
    opened for raw iteration. Regular bodies use the client's default
    timeout. The response is returned uninterpreted whatever its status.

    Parameters
    ----------
    client : httpx.AsyncClient
        The shared upstream client from ``app.state``.
    url : str
        The absolute OpenRouter chat-completions URL.
    headers : dict[str, str]
        Upstream headers built by :func:`upstream_headers`.
    body : dict[str, Any]
        The request body with the chosen ``model`` injected.

    Returns
    -------
    httpx.Response
        The upstream response, any status included.
    """
    payload = json.dumps(body).encode('utf-8')
    if body.get('stream'):
        upstream_request = client.build_request(
            'POST',
            url,
            headers=headers,
            content=payload,
            timeout=httpx.Timeout(
                _UPSTREAM_TIMEOUT_SECONDS,
                read=_STREAM_READ_TIMEOUT_SECONDS,
            ),
        )
        return await client.send(upstream_request, stream=True)
    return await client.post(url, headers=headers, content=payload)


def _response_headers(model: str) -> dict[str, str]:
    """Return the headers attached to every completion response.

    Both the streaming and the non-streaming response are assembled here,
    so the per-response header contract is a one-line change. The header
    carries the model the gateway routed the request to.

    Parameters
    ----------
    model : str
        The model id chosen for the request.

    Returns
    -------
    dict[str, str]
        The response headers relayed to the client.
    """
    return {'x-model-used': model}


def _upstream_response(upstream: httpx.Response, model: str) -> Response:
    """Relay a buffered upstream response at the upstream status.

    Parameters
    ----------
    upstream : httpx.Response
        The buffered upstream response, non-2xx included.
    model : str
        The model id chosen for the request.

    Returns
    -------
    Response
        The upstream status, body, and content type, unchanged.
    """
    return Response(
        content=upstream.content,
        status_code=upstream.status_code,
        media_type=upstream.headers.get('content-type'),
        headers=_response_headers(model),
    )


def _streaming_response(
    upstream: httpx.Response,
    model: str,
) -> StreamingResponse:
    """Relay an opened upstream SSE stream byte-identically.

    Parameters
    ----------
    upstream : httpx.Response
        The opened streaming upstream response.
    model : str
        The model id chosen for the request.

    Returns
    -------
    StreamingResponse
        Upstream SSE bytes relayed unchanged as ``text/event-stream``.
    """
    return StreamingResponse(
        _relay_raw(upstream),
        status_code=upstream.status_code,
        media_type='text/event-stream',
        headers=_response_headers(model),
    )


async def _escalate_if_broken(
    client: httpx.AsyncClient,
    url: str,
    headers: dict[str, str],
    body: dict[str, Any],
    upstream: httpx.Response,
    model: str,
    escalation_model: str,
    escalation_params: dict[str, Any],
) -> Response | None:
    """Check a buffered answer for free; re-ask one tier up if it is broken.

    Returns the escalated response, or ``None`` to keep the original one
    (answer fine, or the stronger model failed too).
    """
    try:
        payload = upstream.json()
    except ValueError:
        payload = {}
    problem = validate.check_response(body, payload)
    if problem is None:
        return None
    logger.info(f'answer check failed model={model}: {problem}; escalating to {escalation_model}')
    try:
        retry = await _send_upstream(
            client, url, headers,
            {**escalation_params, **routing.add_cache_breakpoints(body, escalation_model),
             'model': escalation_model},
        )
    except httpx.TransportError as exc:
        logger.warning(f'escalation transport error: {exc}')
        return None
    if retry.status_code >= 300:
        return None
    return _upstream_response(retry, escalation_model)


@app.post('/v1/chat/completions')
async def chat_completions(request: Request) -> Response:
    """Forward a chat completion to OpenRouter and relay the response.

    Parses the JSON body (``400`` when the body is not a JSON object),
    resolves the session id, and picks the model: a non-empty string
    ``model`` in the body pins the model and skips the router, otherwise
    :func:`routing.choose_model` decides — a stub that still raises is
    answered ``501``. The re-serialised body is forwarded over the shared
    client. The upstream response is relayed verbatim; transport errors
    become ``502``.

    Parameters
    ----------
    request : Request
        The incoming client request and the shared app state.

    Returns
    -------
    Response
        The upstream response (streaming SSE or JSON) at the upstream
        status, or a gateway error body.
    """
    raw = await request.body()
    body = _parse_body(raw)
    if body is None:
        return JSONResponse(status_code=400, content=_INVALID_JSON_BODY)
    session_id = _extract_session_id(request, body)
    requested = _pop_requested_model(body)
    if requested is not None:
        # Pinned: forward as given, no router, no fallback, no extra params.
        candidates = [requested]
        extra_params: dict[str, Any] = {}
        escalation = None
    else:
        try:
            plan = routing.plan_route(body, session_id)
        except NotImplementedError:
            return JSONResponse(
                status_code=501,
                content=_ROUTER_NOT_IMPLEMENTED,
            )
        candidates = plan.models
        extra_params = plan.params
        body = routing.ensure_json_hint(body)
        body = routing.apply_system_prompt(body, plan.system_prompt)
        escalation = plan.escalation_model
    client: httpx.AsyncClient = request.app.state.http_client
    headers = openrouter.upstream_headers(
        openrouter.get_settings().openrouter_api_key,
    )
    url = openrouter.build_upstream_url()
    last_error: Response | None = None
    for attempt, model in enumerate(candidates):
        # Pinned requests stay untouched; routed ones get cache markers.
        routed_body = body if requested is not None else routing.add_cache_breakpoints(body, model)
        upstream_body = {**extra_params, **routed_body, 'model': model}
        try:
            upstream = await _send_upstream(client, url, headers, upstream_body)
        except httpx.TransportError as exc:
            logger.warning(f'upstream transport error model={model}: {exc}')
            last_error = JSONResponse(
                status_code=502,
                content=_UPSTREAM_UNREACHABLE,
                headers=_response_headers(model),
            )
            continue
        is_last = attempt == len(candidates) - 1
        retryable = upstream.status_code >= 400 and upstream.status_code not in (401, 402)
        if retryable and not is_last:
            # Model/provider unavailable or rejected the params: try the
            # next model of the tier instead of failing the turn.
            if body.get('stream'):
                await upstream.aread()
                await upstream.aclose()
            logger.warning(
                f'upstream {upstream.status_code} for model={model}: '
                f'{upstream.text[:300]!r}; falling back',
            )
            continue
        if body.get('stream'):
            return _streaming_response(upstream, model)
        if escalation and upstream.status_code < 300:
            escalated = await _escalate_if_broken(
                client, url, headers, body, upstream, model,
                escalation, plan.escalation_params,
            )
            if escalated is not None:
                return escalated
        return _upstream_response(upstream, model)
    assert last_error is not None
    return last_error
