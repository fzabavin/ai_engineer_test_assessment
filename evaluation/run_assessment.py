"""The assembled assessment run: replay, grade, spend, report.

Loads the ``.env`` key, measures OpenRouter credit spend around the run,
replays the dataset against the gateway (or directly against OpenRouter
with a pinned model), records the transport facts and answer artifacts
of every turn and writes one raw JSON report plus a per-turn CSV table.
Conversations are replayed concurrently up to ``--concurrency`` at a
time; turns within a conversation stay sequential because each one
builds on the previous reply. Grading is not part of the runner; the
evaluator-side scripts in ``assessment_files/`` apply it afterwards.
Exit codes: 0 success, 1 a transport-level
failure prevented the run from completing, 2 setup errors (missing key,
bad dataset, gateway down).
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import time
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

import httpx

from evaluation.dataset import Conversation, load_dataset
from evaluation.openrouter import key_usage, load_api_key, pinned_completion
from evaluation.replay import (
    TurnOutcome, build_turn_request,
    outcome_from_response, replay_conversation,
    transport_failure,
)
from evaluation.report import (
    AnswerArtifacts, TransportFacts, TurnRecord,
    build_report, summary_lines, write_report,
    write_table,
)

_LOGGER = logging.getLogger(__name__)

SETTLEMENT_SECONDS = 5.0
DEFAULT_CONCURRENCY = 4
_HEALTH_PATH = '/health'
_EXIT_OK = 0
_EXIT_RUN_FAILURE = 1
_EXIT_SETUP = 2


def parse_args(argv: list[str]) -> argparse.Namespace:
    """Parse the runner's command-line arguments.

    Parameters
    ----------
    argv : list of str
        Arguments after the program name.

    Returns
    -------
    argparse.Namespace
        ``dataset``, ``gateway_url``, ``timeout``, ``report_dir``,
        ``table_dir``, ``pin_model``, ``turn_delay`` and ``concurrency``.
    """
    parser = argparse.ArgumentParser(
        prog='evaluation',
        description=(
            'Replay a conversation dataset against the AI Gateway, '
            'grade what can be graded and write a JSON report.'
        ),
    )
    parser.add_argument(
        '--dataset',
        default='candidate_sample_conversations.json',
        help='Path to the dataset JSON document.',
    )
    parser.add_argument(
        '--gateway-url',
        default='http://localhost:30069',
        help='Base URL of the running gateway.',
    )
    parser.add_argument(
        '--timeout',
        type=float,
        default=120.0,
        help='Seconds allowed per turn.',
    )
    parser.add_argument(
        '--report-dir',
        default='results/raw',
        help='Directory the raw JSON report is written to.',
    )
    parser.add_argument(
        '--table-dir',
        default='results',
        help='Directory the per-turn CSV table is written to.',
    )
    parser.add_argument(
        '--pin-model',
        default=None,
        help=(
            'OpenRouter model id: skip the gateway and call OpenRouter '
            'directly with this model (calibration path).'
        ),
    )
    parser.add_argument(
        '--turn-delay',
        type=float,
        default=0.0,
        help=(
            'Seconds to wait before each turn (rate-limit pacing for '
            'fast models; 0 disables).'
        ),
    )
    parser.add_argument(
        '--concurrency',
        type=int,
        default=DEFAULT_CONCURRENCY,
        help='Maximum conversations replayed in parallel (1 is sequential).',
    )
    return parser.parse_args(argv)


async def run(args: argparse.Namespace) -> int:
    """Execute one assessment run.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed CLI arguments from :func:`parse_args`.

    Returns
    -------
    int
        0 on success, 1 when a transport-level failure prevented the run
        from completing, 2 on setup errors.
    """
    try:
        api_key = load_api_key()
    except RuntimeError as exc:
        _LOGGER.error(f'{exc}')
        return _EXIT_SETUP
    dataset_path = Path(args.dataset)
    try:
        dataset_version, conversations = load_dataset(dataset_path)
    except (OSError, ValueError) as exc:
        _LOGGER.error(f'{exc}')
        return _EXIT_SETUP
    async with httpx.AsyncClient() as client:
        try:
            spend_before = await key_usage(client, api_key)
        except (RuntimeError, httpx.HTTPError) as exc:
            _LOGGER.error(f'{exc}')
            return _EXIT_SETUP
        if args.pin_model:
            _LOGGER.info(
                f'pin mode: model={args.pin_model} (gateway skipped)',
            )
        else:
            if not await _check_health(client, args.gateway_url):
                return _EXIT_SETUP
        started_at = _utc_now_iso()
        semaphore = asyncio.Semaphore(max(1, args.concurrency))

        async def _replay_bounded(
            conversation: Conversation,
        ) -> list[TurnRecord]:
            """Replay one conversation under the concurrency bound."""
            async with semaphore:
                return await _replay(client, api_key, args, conversation)

        per_conversation = await asyncio.gather(
            *(_replay_bounded(conversation) for conversation in conversations),
        )
        records: list[TurnRecord] = [
            record
            for conversation_records in per_conversation
            for record in conversation_records
        ]
        finished_at = _utc_now_iso()
        await asyncio.sleep(SETTLEMENT_SECONDS)
        try:
            spend_after = await key_usage(client, api_key)
        except (RuntimeError, httpx.HTTPError) as exc:
            _LOGGER.error(f'{exc}')
            return _EXIT_RUN_FAILURE
    report = build_report(
        dataset_path.stem,
        dataset_version,
        args.gateway_url,
        args.pin_model,
        started_at,
        finished_at,
        spend_before,
        spend_after,
        records,
    )
    report_path = write_report(report, Path(args.report_dir))
    table_path = write_table(report, Path(args.table_dir))
    for line in summary_lines(report):
        _LOGGER.info(line)
    _LOGGER.info(f'report={report_path} table={table_path}')
    return _EXIT_OK


async def _check_health(client: httpx.AsyncClient, gateway_url: str) -> bool:
    """Fail fast unless the gateway answers ``GET /health`` with a 200."""
    url = gateway_url.rstrip('/') + _HEALTH_PATH
    try:
        response = await client.get(url)
    except httpx.HTTPError as exc:
        _LOGGER.error(f'gateway {gateway_url} unreachable: {exc}')
        return False
    if response.status_code != 200:
        _LOGGER.error(
            f'gateway {gateway_url} unhealthy: HTTP {response.status_code}',
        )
        return False
    return True


async def _replay(
    client: httpx.AsyncClient,
    api_key: str,
    args: argparse.Namespace,
    conversation: Conversation,
) -> list[TurnRecord]:
    """Replay one conversation and turn its outcomes into records."""
    if args.pin_model:
        outcomes = await _pin_replay_conversation(
            client,
            api_key,
            args.pin_model,
            conversation,
            args.timeout,
            args.turn_delay,
        )
    else:
        outcomes = await replay_conversation(
            client,
            args.gateway_url,
            conversation,
            args.timeout,
            turn_delay=args.turn_delay,
        )
    records = [_record(conversation, outcome) for outcome in outcomes]
    for turn, record in zip(
        conversation.turns,
        records,
        strict=False,
    ):
        _LOGGER.info(
            f'conv={
                record.conversation_id
            } turn={
                turn.turn_index
            } model={
                record.transport.model_used
            } latency_ms={
                record.transport.latency_ms
            }',
        )
    return records


async def _pin_replay_conversation(
    client: httpx.AsyncClient,
    api_key: str,
    model: str,
    conversation: Conversation,
    timeout: float,
    turn_delay: float = 0.0,
) -> list[TurnOutcome]:
    """Replay one conversation directly against OpenRouter, model pinned.

    Bodies come from :func:`evaluation.replay.build_turn_request` — the
    dataset's reference history when present, the gateway's own replies
    otherwise — and responses are interpreted exactly like the gateway
    path. No ``x-session-id`` header is sent; the session id travels in
    the body for OpenRouter's sticky routing.
    """
    outcomes: list[TurnOutcome] = []
    for position, turn in enumerate(conversation.turns):
        await _pace(turn_delay)
        body = build_turn_request(conversation, position, outcomes)
        started = time.monotonic()
        try:
            response = await pinned_completion(
                client,
                api_key,
                model,
                body,
                conversation.session_id,
                timeout,
            )
        except httpx.TimeoutException as exc:
            outcome = transport_failure('timeout', exc, started)
        except httpx.HTTPError as exc:
            outcome = transport_failure('transport error', exc, started)
        else:
            outcome = outcome_from_response(
                response,
                body,
                started,
                pin_model=model,
            )
        outcomes.append(replace(outcome, turn_index=turn.turn_index))
    return outcomes


def _record(
    conversation: Conversation,
    outcome: TurnOutcome,
) -> TurnRecord:
    """Compose one :class:`TurnRecord` from the replayed outcome."""
    facts = TransportFacts(
        http_status=outcome.http_status,
        model_used=outcome.model_used,
        latency_ms=outcome.latency_ms,
        error=None if outcome.ok else outcome.error,
    )
    artifacts = AnswerArtifacts(
        answer_text=outcome.answer_text,
        tool_calls=outcome.tool_calls,
        sse_chunks=outcome.sse.chunks if outcome.sse else 0,
        sse_done=outcome.sse.done if outcome.sse else False,
        usage=outcome.usage,
    )
    return TurnRecord(
        conversation_id=conversation.conversation_id,
        session_id=conversation.session_id,
        transport=facts,
        answer=artifacts,
    )


def _utc_now_iso() -> str:
    """Return the current UTC time as an ISO timestamp."""
    return datetime.now(UTC).isoformat()


async def _pace(turn_delay: float) -> None:
    """Wait ``turn_delay`` seconds before a turn (rate-limit pacing)."""
    if turn_delay > 0:
        await asyncio.sleep(turn_delay)
