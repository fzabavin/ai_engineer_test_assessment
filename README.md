# AI Gateway Assessment

This repository is the take-home assessment for the AI Engineer role: you build
the routing brain of a minimal AI Gateway — a small FastAPI service in front
of [OpenRouter](https://openrouter.ai) — and aim for the highest answer
quality per dollar.

## What you receive

- `src/ai_gateway/` — the skeleton gateway: a FastAPI proxy that forwards
  OpenAI Chat Completions requests to OpenRouter. The only stub is
  `choose_model` in `src/ai_gateway/routing.py`.
- `evaluation/` — a runner that replays a set of conversations against your
  gateway the way the assessment client does.
- `candidate_sample_conversations.json` — a small sample set (prompts only)
  you can replay locally.

## Protocol

The gateway speaks **OpenAI Chat Completions only**: `messages`,
`temperature`, `response_format`, `tools`, `tool_choice`, and
`"stream": true` (SSE). Every model OpenRouter lists, across every vendor,
is reachable through that single request shape. There is no Anthropic
`/v1/messages` and no `/v1/responses` — do not add protocol translation.

## Contract

- The only endpoints are `POST /v1/chat/completions` and `GET /health`.
- A request **may** carry a `model` field to pin any model from
  [OpenRouter's model list](https://openrouter.ai/models); the gateway
  forwards with it as given, bypassing your router. Without a pinned
  model, the model returned by `choose_model` is used — the skeleton
  answers `501` until you implement it.
- The client sends a `x-session-id: <session id>` header with each request.
- Every response must carry an `x-model-used: <openrouter model id>` header
  — streaming responses included.
- During a run the runner plays the client **and** the tool: when your
  gateway answers with a tool call, the runner sends the canned tool result
  back on the next turn.

## Your task

Give the gateway its routing brain: every request that arrives without a
pinned `model` must be answered by the OpenRouter model that maximizes
answer quality per dollar. The natural starting point is the `choose_model`
stub in `src/ai_gateway/routing.py` (marked `TODO(assessment)`), which
currently makes the gateway answer `501` — but you are not limited to it.

**You may change, edit, or add any file in this repository** — new modules,
state, caches, configuration, anything — as long as the contract above
holds: unpinned requests go through your routing logic and every response
carries a correct `x-model-used` header.

How you get there is up to you: pre-select a short list of models and route
within it, or route across everything
[OpenRouter's model list](https://openrouter.ai/models) exposes — both are
fine. `candidate_sample_conversations.json` gives you a feel for the kind of
conversations your router will see; replay it as shown below.

This is an MVP exercise, not a production system: we care about your routing
idea and its measured cost/quality results, not about sophisticated
machinery. I understand that you guys have lives to live and the GTA 6 is out
there — take the simplest path that demonstrably improves quality per
dollar.

Rules:

- **All inference goes through OpenRouter** with the provided key. Calling
  any other LLM endpoint disqualifies the submission.
- `openrouter/auto*` models are obviously forbidden :)
- Goal: **the highest answer quality per dollar.** Spend is read from
  OpenRouter billing.
- The assessment runs send no `model` field — every request goes through
  your router. Pinning is for manual experiments only.

## Setup

You need [Docker](https://docs.docker.com/get-docker/).

1. Fork this repository (the fork stays private) and clone it.
2. Create your environment file and paste the company-issued
   `OPENROUTER_API_KEY` into it:

   ```bash
   cp .env.example .env
   ```

   The key is scoped and capped at **$15**. If you need a higher limit or
   have any other questions, contact me at [t.me/fzabavin](https://t.me/fzabavin).
   Check the remaining balance any time with:

   ```bash
   export $(grep -v '^#' .env | xargs) && \
     curl -H "Authorization: Bearer $OPENROUTER_API_KEY" https://openrouter.ai/api/v1/key
   ```

## Run the gateway

```bash
docker build -t ai-gateway-assessment . && docker run -d --name ai-gateway-assessment --rm -p 30069:30069 --env-file .env ai-gateway-assessment
```

The container runs in the background (`-d`); stop it later with
`docker stop ai-gateway-assessment`.

Confirm it is up:

```bash
curl localhost:30069/health
```

Smoke-test a completion by pinning a model from
[OpenRouter's model list](https://openrouter.ai/models):

```bash
curl localhost:30069/v1/chat/completions -H 'content-type: application/json' \
  -d '{"model":"openai/gpt-6.2-astra","messages":[{"role":"user","content":"Say hi"}]}'
```

The response carries an `x-model-used` header with the model that answered.

## Try it on the sample set

With the gateway running (the run reuses the gateway image built in the
previous step):

```bash
./run_evaluation.sh
```

Before your router is implemented every unpinned turn answers `501`, so to
see real answers right away, run the set with a specific pinned model.
Note that `--pin-model` calls OpenRouter directly (it is the calibration
path) and skips the gateway entirely:

```bash
./run_evaluation.sh --pin-model google/gemini-2.5-flash
```

Any arguments are passed through to the runner:

```bash
./run_evaluation.sh --concurrency 1 --turn-delay 2 --timeout 300
```

The runner prints each answer, the model used, token counts, and the spend
for the run. Nothing is assessed locally — the sample set exists so you can
exercise your gateway end to end once your router is implemented.
Conversations are replayed in parallel (`--concurrency`, default 4; turns
within a conversation stay sequential). The raw JSON report lands in
`results/raw/` and a per-turn CSV table in `results/`.

## Submission

- Push your work to your fork and keep the fork private; open a PR back or
  grant the reviewer access (fzabavin on Github)
- Add a short `NOTES.md` describing your routing approach.
