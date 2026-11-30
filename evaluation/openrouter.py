"""OpenRouter key usage and pinned-model direct completions.

Spend is measured as the ``GET /key`` ``data.usage`` delta (credits used,
all time) read with the ``.env`` key. ``pinned_completion`` bypasses the
gateway and calls OpenRouter directly with a fixed model — the
calibration path for the evaluator's scorer and the ``--pin-model`` run
mode.
"""

from __future__ import annotations

import os
from typing import Any

import httpx
from dotenv import load_dotenv

OPENROUTER_API_BASE = 'https://openrouter.ai/api/v1'

_API_KEY_ENV = 'OPENROUTER_API_KEY'
_MISSING_KEY_MESSAGE = 'OPENROUTER_API_KEY is not set (copy .env.example to .env)'
_KEY_PATH = '/key'
_COMPLETIONS_PATH = '/chat/completions'
_AUTH_HEADER = 'Authorization'


def load_api_key() -> str:
    """Load the OpenRouter key from the environment via ``.env``.

    Returns
    -------
    str
        The configured key value.

    Raises
    ------
    RuntimeError
        If no key is configured.
    """
    load_dotenv()
    key = os.environ.get(_API_KEY_ENV, '')
    if not key:
        raise RuntimeError(_MISSING_KEY_MESSAGE)
    return key


async def key_usage(client: httpx.AsyncClient, api_key: str) -> float:
    """Read the key's cumulative credit usage from OpenRouter.

    Parameters
    ----------
    client : httpx.AsyncClient
        Shared HTTP client.
    api_key : str
        OpenRouter key sent as the bearer token.

    Returns
    -------
    float
        ``data.usage`` — credits used, all time.

    Raises
    ------
    RuntimeError
        If the endpoint answers with a non-200 status.
    """
    response = await client.get(
        OPENROUTER_API_BASE + _KEY_PATH,
        headers={_AUTH_HEADER: f'Bearer {api_key}'},
    )
    if response.status_code != 200:
        raise RuntimeError(
            f'OpenRouter key usage unavailable: {response.status_code}',
        )
    payload = response.json()
    data = payload.get('data') if isinstance(payload, dict) else None
    usage = data.get('usage') if isinstance(data, dict) else None
    return float(usage or 0.0)


async def pinned_completion(
    client: httpx.AsyncClient,
    api_key: str,
    model: str,
    body: dict[str, Any],
    session_id: str,
    timeout: float,
) -> httpx.Response:
    """POST one completion to OpenRouter directly with a pinned model.

    Parameters
    ----------
    client : httpx.AsyncClient
        Shared HTTP client.
    api_key : str
        OpenRouter key sent as the bearer token.
    model : str
        OpenRouter model id overriding any ``model`` key of ``body``.
    body : dict of str to Any
        Request body from :func:`evaluation.replay.build_request_body`.
    session_id : str
        Conversation session id, added to the body for OpenRouter's
        sticky routing.
    timeout : float
        Seconds allowed for the exchange.

    Returns
    -------
    httpx.Response
        The upstream response; interpretation is the caller's job.
    """
    payload: dict[str, Any] = {
        **body,
        'model': model,
        'session_id': session_id,
    }
    return await client.post(
        OPENROUTER_API_BASE + _COMPLETIONS_PATH,
        json=payload,
        headers={_AUTH_HEADER: f'Bearer {api_key}'},
        timeout=timeout,
    )
