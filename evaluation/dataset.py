"""Dataset loading and validation for the assessment runner.

A dataset is a JSON document of the shape
``{"conversations": [{"conversation_id", "session_id", "turns": [...]}]}``.
Every turn carries a ``request`` with at least ``new_messages``; the
optional ``reference_assistant_reply`` / ``reference_assistant_tool_call(s)``
fields pin the replay history, and ``grading`` / ``bucket`` are kept verbatim
for later steps without being interpreted here.

The loader is deliberately tolerant: any key it does not need (``grading``
metadata, evaluator-only annotations, routing hints) is ignored.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class Turn:
    """One replayable turn of a conversation.

    Attributes
    ----------
    turn_index : int
        Dataset turn number, used verbatim in reports.
    request : dict
        Raw request body fields (``new_messages``, ``stream``, ...).
    reference_reply : str or None
        Pinned assistant text for the history, hidden dataset only.
    reference_tool_calls : list of dict or None
        Pinned assistant tool calls for the history, hidden dataset only.
    grading : dict or None
        Grading specification; never interpreted by the runner core.
    bucket : str or None
        Hidden-dataset bucket; never interpreted by the runner core.
    """

    turn_index: int
    request: dict[str, Any]
    reference_reply: str | None = None
    reference_tool_calls: list[dict[str, Any]] | None = None
    grading: dict[str, Any] | None = None
    bucket: str | None = None


@dataclass(frozen=True)
class Conversation:
    """One conversation of the dataset.

    Attributes
    ----------
    conversation_id : str
        Dataset conversation identifier.
    session_id : str
        Session id sent as the ``x-session-id`` header for every turn.
    turns : list of Turn
        Turns in dataset order.
    bucket : str or None
        Hidden-dataset bucket; never interpreted by the runner core.
    """

    conversation_id: str
    session_id: str
    turns: list[Turn]
    bucket: str | None = None


def load_dataset(path: Path) -> tuple[str | None, list[Conversation]]:
    """Load and validate a conversation dataset file.

    Parameters
    ----------
    path : Path
        Path to the dataset JSON document.

    Returns
    -------
    tuple of (str or None, list of Conversation)
        The document's top-level ``version`` (``None`` when absent) and
        the conversations in file order.

    Raises
    ------
    ValueError
        If the document is malformed, a conversation lacks its id, or a
        turn has no ``request.new_messages``; the message always names the
        file and the offending conversation.
    """
    raw = json.loads(path.read_text(encoding='utf-8'))
    version = raw.get('version') if isinstance(raw, dict) else None
    conversations_raw = (
        raw.get(
            'conversations',
        )
        if isinstance(raw, dict)
        else None
    )
    if not isinstance(conversations_raw, list):
        raise ValueError(f'{path}: top-level "conversations" must be a list')
    conversations = [
        _parse_conversation(
            path,
            item,
        )
        for item in conversations_raw
    ]
    return (str(version) if version is not None else None, conversations)


def _parse_conversation(path: Path, item: Any) -> Conversation:
    """Parse one conversation entry, naming ``path`` on any defect."""
    conversation_id = (
        item.get(
            'conversation_id',
        )
        if isinstance(item, dict)
        else None
    )
    if not conversation_id:
        raise ValueError(f'{path}: conversation without "conversation_id"')
    session_id = item.get('session_id')
    turns_raw = item.get('turns')
    if not isinstance(turns_raw, list):
        raise ValueError(
            f'{path}: conversation {conversation_id}: "turns" must be a list',
        )
    turns = [_parse_turn(path, conversation_id, entry) for entry in turns_raw]
    bucket = item.get('bucket')
    return Conversation(
        conversation_id=str(conversation_id),
        session_id=str(session_id) if session_id else '',
        turns=turns,
        bucket=str(bucket) if bucket is not None else None,
    )


def _parse_turn(path: Path, conversation_id: str, entry: Any) -> Turn:
    """Parse one turn entry, naming ``path`` and ``conversation_id`` on defects."""
    label = f'{path}: conversation {conversation_id}'
    if not isinstance(entry, dict):
        raise ValueError(f'{label}: turn must be an object')
    turn_index = entry.get('turn_index')
    request = entry.get('request')
    if not isinstance(request, dict):
        raise ValueError(
            f'{label}: turn {turn_index}: missing "request" object',
        )
    if not isinstance(request.get('new_messages'), list):
        raise ValueError(
            f'{label}: turn {turn_index}: missing "request.new_messages"',
        )
    return Turn(
        turn_index=int(turn_index) if turn_index is not None else 0,
        request=request,
        reference_reply=entry.get('reference_assistant_reply'),
        reference_tool_calls=_reference_tool_calls(entry),
        grading=entry.get('grading'),
        bucket=(
            str(
                entry['bucket'],
            )
            if entry.get('bucket') is not None
            else None
        ),
    )


def _reference_tool_calls(
    entry: dict[str, Any],
) -> list[dict[str, Any]] | None:
    """Normalize the singular and plural reference tool-call spellings."""
    calls = entry.get('reference_assistant_tool_calls')
    if isinstance(calls, list):
        return calls
    single = entry.get('reference_assistant_tool_call')
    if isinstance(single, dict):
        return [single]
    return None
