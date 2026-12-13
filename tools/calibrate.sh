#!/bin/sh
# Calibration: replay the sample set once per candidate model (pinned,
# straight to OpenRouter), then grade every run with tools/grade.py.
#
# Usage: tools/calibrate.sh [model ...]     (defaults to the list below)
# Needs: .env with OPENROUTER_API_KEY, Docker, gateway image built.
# Rough cost: cheap models ~$0.01-0.05 per run, $2/$10 models ~$0.3-0.6.
set -e
cd "$(dirname "$0")/.."

MODELS="$*"
[ -z "$MODELS" ] && MODELS="
openai/gpt-6-luna
deepseek/deepseek-v4.1-flash
anthropic/claude-haiku-5.5
google/gemini-3.1-flash-lite
qwen/qwen4-35b-a3b
deepseek/deepseek-v4-pro
openai/gpt-6.1-terra
google/gemini-3.7-flash
openai/gpt-6.2-sol
anthropic/claude-sonnet-5.5
"

export $(grep -v '^#' .env | xargs)
balance() {
  curl -s -H "Authorization: Bearer $OPENROUTER_API_KEY" https://openrouter.ai/api/v1/key \
    | python3 -c 'import json,sys;d=json.load(sys.stdin)["data"];print("usage=",d.get("usage"),"limit=",d.get("limit"),"remaining=",d.get("limit_remaining"))'
}

echo "key before: $(balance)"
for m in $MODELS; do
  echo "=== $m"
  ./run_evaluation.sh --pin-model "$m" --concurrency 4 > "results/calib_$(echo "$m" | tr '/:' '__').log" 2>&1 \
    || echo "   run failed, see results/calib_*.log"
  python3 tools/grade.py --latest
  echo "key now: $(balance)"
done
