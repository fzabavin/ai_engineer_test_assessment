"""Assembling and writing the assessment run report.

A report is a JSON document with a fixed key set: run header (dataset,
gateway or pinned model, timestamps, OpenRouter key spend), ``totals``
over the replay, and per-conversation turn records. Turn records carry
everything the runner learned: the transport facts and the recorded
answer artifacts.

The raw JSON is the machine-readable artifact the evaluator's scorer
consumes; it carries replay facts only — grading is applied later by the
evaluator-side scripts in ``assessment_files/``. :func:`write_table`
renders the same records as a flat per-turn CSV for quick reading.
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

_TIMESTAMP_FORMAT = '%Y%m%dT%H%M%SZ'
_SPEND_DECIMALS = 6

_TABLE_COLUMNS = (
    'conversation_id',
    'session_id',
    'http_status',
    'model_used',
    'latency_ms',
    'error',
    'sse_chunks',
    'sse_done',
)


@dataclass(frozen=True)
class TransportFacts:
    """Transport-side facts of one replayed turn.

    Attributes
    ----------
    http_status : int or None
        HTTP status of the response, when one arrived.
    model_used : str or None
        Value of the ``x-model-used`` response header.
    latency_ms : int
        Wall-clock time of the attempt in milliseconds.
    error : str or None
        Failure cause when the attempt itself failed.
    """

    http_status: int | None
    model_used: str | None
    latency_ms: int
    error: str | None


@dataclass(frozen=True)
class AnswerArtifacts:
    """Recorded answer artifacts of one turn.

    Attributes
    ----------
    answer_text : str or None
        Answer content (concatenated SSE text for streams).
    tool_calls : list of dict
        Tool calls returned by the assistant message.
    sse_chunks : int
        Number of ``chat.completion.chunk`` frames on a streamed turn.
    sse_done : bool
        Whether a ``data: [DONE]`` terminator was seen.
    usage : dict
        Upstream token usage as reported for the turn.
    """

    answer_text: str | None
    tool_calls: list[dict[str, Any]]
    sse_chunks: int
    sse_done: bool
    usage: dict[str, Any]


@dataclass(frozen=True)
class TurnRecord:
    """One replayed turn as it lands in the report.

    The report carries replay facts only. The dataset's ``turn_index``
    and ``bucket`` stay out of it: the evaluator-side scorer pairs turns
    by conversation and replay position and reads the hidden metadata
    from the dataset itself.

    Attributes
    ----------
    conversation_id : str
        Dataset conversation identifier.
    session_id : str
        Session id the turn was replayed with.
    transport : TransportFacts
        The turn's transport-side facts.
    answer : AnswerArtifacts
        The turn's recorded answer artifacts.
    """

    conversation_id: str
    session_id: str
    transport: TransportFacts
    answer: AnswerArtifacts

    def as_record(self) -> dict[str, Any]:
        """Flatten the record into the report's per-turn key set.

        Returns
        -------
        dict of str to Any
            The flat turn record exactly as it appears in the report JSON.
        """
        return {
            'conversation_id': self.conversation_id,
            'session_id': self.session_id,
            'http_status': self.transport.http_status,
            'model_used': self.transport.model_used,
            'latency_ms': self.transport.latency_ms,
            'error': self.transport.error,
            'answer_text': self.answer.answer_text,
            'tool_calls': self.answer.tool_calls,
            'sse_chunks': self.answer.sse_chunks,
            'sse_done': self.answer.sse_done,
            'usage': self.answer.usage,
        }


def build_report(
    dataset: str,
    dataset_version: str | None,
    gateway_url: str,
    pin_model: str | None,
    started_at: str,
    finished_at: str,
    key_usage_before: float,
    key_usage_after: float,
    records: list[TurnRecord],
) -> dict[str, Any]:
    """Assemble the run report from the recorded turns.

    Parameters
    ----------
    dataset : str
        Dataset file stem, used again as the report file name prefix.
    dataset_version : str or None
        Top-level ``version`` of the dataset document.
    gateway_url : str
        Gateway base URL the turns were replayed against.
    pin_model : str or None
        Pinned OpenRouter model in pin mode, ``None`` otherwise.
    started_at : str
        ISO timestamp of the run start.
    finished_at : str
        ISO timestamp of the replay end.
    key_usage_before : float
        Key credit usage before the run.
    key_usage_after : float
        Key credit usage after the settlement wait.
    records : list of TurnRecord
        One record per replayed turn, in replay order.

    Returns
    -------
    dict of str to Any
        The report with exactly the keys ``dataset``, ``dataset_version``,
        ``gateway_url``, ``pin_model``, ``started_at``, ``finished_at``,
        ``key_usage_before``, ``key_usage_after``, ``spend_usd``,
        ``totals`` and ``conversations``.
    """
    return {
        'dataset': dataset,
        'dataset_version': dataset_version,
        'gateway_url': gateway_url,
        'pin_model': pin_model,
        'started_at': started_at,
        'finished_at': finished_at,
        'key_usage_before': key_usage_before,
        'key_usage_after': key_usage_after,
        'spend_usd': round(
            key_usage_after - key_usage_before,
            _SPEND_DECIMALS,
        ),
        'totals': _totals(records),
        'conversations': _conversations(records),
    }


def write_report(report: dict[str, Any], report_dir: Path) -> Path:
    """Write the report JSON under ``report_dir`` and return its path.

    Parameters
    ----------
    report : dict of str to Any
        Report from :func:`build_report`.
    report_dir : Path
        Directory to create the file in.

    Returns
    -------
    Path
        ``<report_dir>/<dataset-stem>_<YYYYMMDDTHHMMSSZ>.json``.
    """
    report_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime(_TIMESTAMP_FORMAT)
    path = report_dir / f"{report['dataset']}_{stamp}.json"
    path.write_text(json.dumps(report, indent=2), encoding='utf-8')
    return path


def write_table(report: dict[str, Any], table_dir: Path) -> Path:
    """Write the per-turn CSV table under ``table_dir`` and return its path.

    The table carries the flat grading and transport fields only; the
    bulky answer artifacts (``answer_text``, ``tool_calls``, ``usage``)
    stay in the raw JSON.

    Parameters
    ----------
    report : dict of str to Any
        Report from :func:`build_report`.
    table_dir : Path
        Directory to create the file in.

    Returns
    -------
    Path
        ``<table_dir>/<dataset-stem>_<YYYYMMDDTHHMMSSZ>.csv``.
    """
    table_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime(_TIMESTAMP_FORMAT)
    path = table_dir / f"{report['dataset']}_{stamp}.csv"
    with path.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(_TABLE_COLUMNS))
        writer.writeheader()
        for conversation in report['conversations']:
            for turn in conversation['turns']:
                writer.writerow(
                    {key: turn.get(key) for key in _TABLE_COLUMNS},
                )
    return path


def summary_lines(report: dict[str, Any]) -> list[str]:
    """Build the console summary block for a finished run.

    Parameters
    ----------
    report : dict of str to Any
        Report from :func:`build_report`.

    Returns
    -------
    list of str
        One line per summary aspect, ready for ``logging``.
    """
    totals = report['totals']
    return [
        f"dataset={
            report['dataset']
        } version={
            report['dataset_version']
        }",
        f"turns={
            totals['turns']
        } transport_errors={
            totals['errors']
        }",
        (f"spend_usd={
            report['spend_usd']
        } " f"(before={
            report['key_usage_before']
        } after={
            report['key_usage_after']
        })"),
    ]


def _totals(records: list[TurnRecord]) -> dict[str, Any]:
    """Count the turns and the transport-level failures over all records."""
    failed = [record for record in records if record.transport.error is not None]
    return {
        'turns': len(records),
        'errors': len(failed),
    }


def _conversations(records: list[TurnRecord]) -> list[dict[str, Any]]:
    """Group the records into conversation entries in replay order."""
    grouped: dict[str, dict[str, Any]] = {}
    for record in records:
        entry = grouped.get(record.conversation_id)
        if entry is None:
            entry = {
                'conversation_id': record.conversation_id,
                'session_id': record.session_id,
                'turns': [],
            }
            grouped[record.conversation_id] = entry
        entry['turns'].append(record.as_record())
    return list(grouped.values())
