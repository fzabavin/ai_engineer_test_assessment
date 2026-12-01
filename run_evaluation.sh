#!/bin/sh
# Run the assessment runner inside Docker.
#
# Usage: ./run_evaluation.sh [extra runner arguments]
#
# With no arguments it replays candidate_sample_conversations.json against
# a gateway on http://localhost:30069 (reached from inside the container as
# host.docker.internal). Any arguments are passed through to
# ``python -m evaluation``, e.g.:
#
#   ./run_evaluation.sh --dataset my_conversations.json
#   ./run_evaluation.sh --gateway-url http://localhost:8080 --concurrency 1
#   ./run_evaluation.sh --turn-delay 2 --timeout 300
#
# The run reuses the gateway image (built by the README's step) and mounts
# this repository into the container. The raw JSON report lands in
# results/raw/ and the per-turn CSV table in results/. Start the gateway
# first (see README).
set -e
cd "$(dirname "$0")"

IMAGE=ai-gateway-assessment
docker image inspect "$IMAGE" >/dev/null 2>&1 || docker build -q -t "$IMAGE" .

ENV_ARGS=""
[ -f .env ] && ENV_ARGS="--env-file .env"

GATEWAY_ARGS="--gateway-url http://host.docker.internal:30069"
for arg in "$@"; do
    [ "$arg" = "--gateway-url" ] && GATEWAY_ARGS=""
done

exec docker run --rm --add-host=host.docker.internal:host-gateway \
    $ENV_ARGS \
    --user "$(id -u):$(id -g)" \
    -v "$(pwd):/work" -w /work \
    "$IMAGE" \
    python -m evaluation $GATEWAY_ARGS "$@"
