"""Server-sent-event parsing for streamed gateway responses.

The gateway relays OpenRouter's Chat Completions SSE stream verbatim; the
runner only needs framing statistics and the concatenated text, so the
parser here is intentionally read-only: it counts ``chat.completion.chunk``
frames, joins every ``choices[*].delta.content`` string, and notes whether
the ``data: [DONE]`` terminator arrived.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

_DATA_PREFIX = 'data:'


@dataclass(frozen=True)
class SseResult:
    """Framing statistics of one streamed response body.

    Attributes
    ----------
    chunks : int
        Number of ``chat.completion.chunk`` frames seen.
    done : bool
        Whether the ``data: [DONE]`` terminator was seen.
    text : str
        All ``choices[*].delta.content`` strings concatenated in order.
    raw_frames : int
        Number of JSON ``data:`` payloads seen, of any ``object`` type.
    model : str or None
        ``model`` of the first JSON frame carrying one (OpenRouter echoes
        the model that actually served a streamed request there).
    """

    chunks: int
    done: bool
    text: str
    raw_frames: int
    model: str | None = None


def parse_sse(body: str) -> SseResult:
    """Parse one SSE response body into framing statistics.

    Parameters
    ----------
    body : str
        The decoded response body.

    Returns
    -------
    SseResult
        Chunk count, ``[DONE]`` flag, concatenated text and raw frame count.
    """
    import json

    chunks = 0
    raw_frames = 0
    done = False
    model: str | None = None
    texts: list[str] = []
    for payload in _iter_data_payloads(body):
        if payload == '[DONE]':
            done = True
            continue
        try:
            frame = json.loads(payload)
        except ValueError:
            continue
        if not isinstance(frame, dict):
            continue
        raw_frames += 1
        if model is None and isinstance(frame.get('model'), str):
            model = frame['model']
        if frame.get('object') != 'chat.completion.chunk':
            continue
        chunks += 1
        texts.extend(_delta_contents(frame))
    return SseResult(
        chunks=chunks,
        done=done,
        text=''.join(texts),
        raw_frames=raw_frames,
        model=model,
    )


def framing_ok(result: SseResult, min_chunks: int) -> bool:
    """Report whether the stream framing is acceptable.

    Parameters
    ----------
    result : SseResult
        Parsed framing statistics of a streamed response.
    min_chunks : int
        Minimum number of chunk frames a well-framed stream must carry.

    Returns
    -------
    bool
        True when ``[DONE]`` was seen and the chunk count reached the minimum.
    """
    return result.done and result.chunks >= min_chunks


def _iter_data_payloads(body: str) -> Iterator[str]:
    """Yield each ``data:`` payload, multi-line payloads joined by newline."""
    current: list[str] = []
    for line in body.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith(':'):
            if current:
                yield '\n'.join(current)
                current = []
            continue
        if not line.startswith(_DATA_PREFIX):
            continue
        value = line[len(_DATA_PREFIX):]
        if value.startswith(' '):
            value = value[1:]
        current.append(value)
    if current:
        yield '\n'.join(current)


def _delta_contents(frame: dict[str, Any]) -> Iterator[str]:
    """Yield every string ``choices[*].delta.content`` of a chunk frame."""
    for choice in frame.get('choices') or []:
        if not isinstance(choice, dict):
            continue
        delta = choice.get('delta')
        if isinstance(delta, dict) and isinstance(delta.get('content'), str):
            yield delta['content']
