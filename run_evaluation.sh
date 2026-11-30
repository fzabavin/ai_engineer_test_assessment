#!/bin/sh
# Run the assessment runner against a running gateway.
#
# Usage: ./run_evaluation.sh [extra runner arguments]
#
# With no arguments it replays candidate_sample_conversations.json against
# http://localhost:30069 with the documented defaults. Any arguments are
# passed through to ``python -m evaluation``, e.g.:
#
#   ./run_evaluation.sh --dataset my_conversations.json
#   ./run_evaluation.sh --gateway-url http://localhost:8080 --concurrency 1
#   ./run_evaluation.sh --turn-delay 2 --timeout 300
#
# The raw JSON report lands in results/raw/ and the per-turn CSV table in
# results/. Start the gateway first (see README).
set -e
cd "$(dirname "$0")"
exec uv run python -m evaluation "$@"
