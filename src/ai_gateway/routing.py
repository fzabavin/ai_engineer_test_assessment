"""Model-selection seam — the single place the candidate replaces.

The skeleton's stub refuses to guess: it raises until the candidate
replaces it. The assessment task is to replace :func:`choose_model` with
a real cost/quality router: it sees the full request body and the
session identifier and returns the OpenRouter model id every unpinned
request is forwarded with.
"""

# TODO(assessment): implement cost/quality routing here.
from __future__ import annotations

from typing import Any

_STUB_MESSAGE = (
    'routing.choose_model is not implemented: pin "model" in the request '
    'body, or replace the stub with your router.'
)


def choose_model(body: dict[str, Any], session_id: str | None) -> str:
    """Return the OpenRouter model id for a completion request.

    This is the **only** function the candidate must replace to implement
    cost/quality routing. The stub raises, so a request that does not pin
    ``model`` fails until the router is implemented.

    ``body`` is the parsed JSON request body before the ``model`` key is
    injected. ``session_id`` is the value of the ``x-session-id`` request
    header, or the top-level ``session_id`` body field when the header is
    absent — ``None`` when the client sent neither. Session handling
    (per-session sticky models, tier memory) is entirely the candidate's
    design; the skeleton stores nothing.

    Parameters
    ----------
    body : dict[str, Any]
        The parsed chat-completions request body, without ``model``.
    session_id : str or None
        Session identifier supplied by the client.

    Returns
    -------
    str
        An OpenRouter model id.

    Raises
    ------
    NotImplementedError
        Always, until the candidate replaces the stub.

    The stub deliberately ignores both arguments; the replacement router is
    expected to use them.
    """
    del body, session_id
    raise NotImplementedError(_STUB_MESSAGE)
