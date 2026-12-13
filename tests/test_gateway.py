"""Offline tests: router tiers on the sample set + gateway contract with a
mocked OpenRouter (no key, no network)."""
from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from ai_gateway import main, routing
from ai_gateway.router_config import DEFAULT_CONFIG, HARD, SIMPLE, STANDARD

ROOT = Path(__file__).resolve().parent.parent
TIER_MODELS = {t: c['models'] for t, c in DEFAULT_CONFIG['tiers'].items()}


@pytest.fixture(autouse=True)
def _key(monkeypatch):
    monkeypatch.setenv('OPENROUTER_API_KEY', 'test-key')


def _sample_bodies():
    data = json.loads((ROOT / 'candidate_sample_conversations.json').read_text())
    for conv in data['conversations']:
        history = []
        for turn in conv['turns']:
            req = turn['request']
            history.extend(req['new_messages'])
            body = {k: v for k, v in req.items() if k != 'new_messages'}
            body['messages'] = list(history)
            yield f"{conv['conversation_id']}/t{turn['turn_index']}", body
            history.append({'role': 'assistant', 'content': 'x' * 1500})


EXPECTED = {
    'sample_01/t1': SIMPLE, 'sample_02/t1': SIMPLE, 'sample_03/t1': HARD,
    'sample_04/t1': HARD, 'sample_04/t2': SIMPLE, 'sample_05/t1': STANDARD,
    'sample_06/t1': SIMPLE, 'sample_06/t3': HARD, 'sample_07/t1': STANDARD,
    'sample_08/t1': SIMPLE, 'sample_08/t2': SIMPLE, 'sample_09/t1': HARD,
    'sample_09/t5': HARD, 'sample_09/t6': SIMPLE, 'sample_09/t7': SIMPLE,
    'sample_10/t1': SIMPLE, 'sample_11/t1': SIMPLE, 'sample_12/t3': HARD,
    'sample_12/t4': STANDARD,
}


@pytest.mark.parametrize('turn_id,body', list(_sample_bodies()))
def test_sample_tiers(turn_id, body):
    plan = routing.plan_route(body, 's')
    assert plan.models == TIER_MODELS[plan.tier]
    if turn_id in EXPECTED:
        assert plan.tier == EXPECTED[turn_id], plan.reason


def _client(handler):
    client = TestClient(main.app)
    client.__enter__()
    main.app.state.http_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return client


OK_JSON = {'choices': [{'message': {'role': 'assistant', 'content': 'hi'}}], 'usage': {}}
SIMPLE_BODY = {'messages': [{'role': 'user', 'content': 'Extract the ports as JSON'}]}


def test_unpinned_routes_and_sets_header():
    seen = []

    def handler(request):
        seen.append(json.loads(request.content))
        return httpx.Response(200, json=OK_JSON)

    c = _client(handler)
    r = c.post('/v1/chat/completions', json=SIMPLE_BODY, headers={'x-session-id': 's1'})
    assert r.status_code == 200
    assert r.headers['x-model-used'] == TIER_MODELS[SIMPLE][0]
    assert seen[0]['model'] == TIER_MODELS[SIMPLE][0]
    assert 'provider' not in seen[0]
    assert 'reasoning' in seen[0]


def test_fallback_on_upstream_error():
    calls = []

    def handler(request):
        model = json.loads(request.content)['model']
        calls.append(model)
        if len(calls) == 1:
            return httpx.Response(503, json={'error': 'down'})
        return httpx.Response(200, json=OK_JSON)

    c = _client(handler)
    r = c.post('/v1/chat/completions', json=SIMPLE_BODY)
    assert r.status_code == 200
    assert calls == TIER_MODELS[SIMPLE][:2]
    assert r.headers['x-model-used'] == TIER_MODELS[SIMPLE][1]


def test_all_fail_returns_last_error_with_header():
    c = _client(lambda request: httpx.Response(429, json={'error': 'rate'}))
    r = c.post('/v1/chat/completions', json=SIMPLE_BODY)
    assert r.status_code == 429
    assert r.headers['x-model-used'] == TIER_MODELS[SIMPLE][-1]


def test_streaming_header_and_bytes():
    sse = b'data: {"choices":[{"delta":{"content":"hi"}}]}\n\ndata: [DONE]\n\n'

    def handler(request):
        assert json.loads(request.content)['stream'] is True
        class _Stream(httpx.AsyncByteStream):
            async def __aiter__(self):
                for part in sse.split(b'\n\n')[:-1]:
                    yield part + b'\n\n'

        return httpx.Response(200, stream=_Stream(), headers={'content-type': 'text/event-stream'})

    c = _client(handler)
    r = c.post('/v1/chat/completions', json={**SIMPLE_BODY, 'stream': True})
    assert r.status_code == 200
    assert r.headers['x-model-used'] == TIER_MODELS[SIMPLE][0]
    assert r.content == sse


def test_pinned_model_is_forwarded_untouched():
    seen = []

    def handler(request):
        seen.append(json.loads(request.content))
        return httpx.Response(200, json=OK_JSON)

    c = _client(handler)
    r = c.post('/v1/chat/completions', json={**SIMPLE_BODY, 'model': 'x/y'})
    assert r.headers['x-model-used'] == 'x/y'
    assert seen[0]['model'] == 'x/y'
    assert 'reasoning' not in seen[0] and 'provider' not in seen[0]


def test_client_params_win_over_tier_params():
    seen = []

    def handler(request):
        seen.append(json.loads(request.content))
        return httpx.Response(200, json=OK_JSON)

    c = _client(handler)
    c.post('/v1/chat/completions', json={**SIMPLE_BODY, 'reasoning': {'effort': 'high'}})
    assert seen[0]['reasoning'] == {'effort': 'high'}


def test_json_hint_added_only_when_missing():
    seen = []

    def handler(request):
        seen.append(json.loads(request.content))
        return httpx.Response(200, json=_answer('{"x": 1}'))

    c = _client(handler)
    rf = {'type': 'json_object'}
    c.post('/v1/chat/completions', json={'response_format': rf, 'messages': [
        {'role': 'user', 'content': 'Return {"x": 1}'}]})
    c.post('/v1/chat/completions', json={'response_format': rf, 'messages': [
        {'role': 'user', 'content': 'Return JSON {"x": 1}'}]})
    assert any('valid JSON object' in m['content'] for m in seen[0]['messages'] if m['role'] == 'system')
    assert not any('valid JSON object' in m['content'] for m in seen[1]['messages'] if m['role'] == 'system')


def _answer(content, finish='stop'):
    return {'choices': [{'finish_reason': finish, 'message': {'role': 'assistant', 'content': content}}]}


JSON_BODY = {'response_format': {'type': 'json_object'}, 'messages': [
    {'role': 'user', 'content': 'Extract ports as JSON `{"host_ports": [...]}`'}]}


def test_escalates_when_cheap_json_is_broken():
    calls = []

    def handler(request):
        model = json.loads(request.content)['model']
        calls.append(model)
        if model == TIER_MODELS[SIMPLE][0]:
            return httpx.Response(200, json=_answer('{"ports": [80]}'))  # wrong key
        return httpx.Response(200, json=_answer('{"host_ports": [80]}'))

    c = _client(handler)
    r = c.post('/v1/chat/completions', json=JSON_BODY)
    assert calls == [TIER_MODELS[SIMPLE][0], TIER_MODELS[STANDARD][0]]
    assert r.headers['x-model-used'] == TIER_MODELS[STANDARD][0]
    assert r.json()['choices'][0]['message']['content'] == '{"host_ports": [80]}'


def test_no_escalation_when_answer_is_fine():
    calls = []

    def handler(request):
        calls.append(json.loads(request.content)['model'])
        return httpx.Response(200, json=_answer('```json\n{"host_ports": [80]}\n```'))

    c = _client(handler)
    r = c.post('/v1/chat/completions', json=JSON_BODY)
    assert calls == [TIER_MODELS[SIMPLE][0]]
    assert r.headers['x-model-used'] == TIER_MODELS[SIMPLE][0]


def test_truncated_answer_escalates_and_failed_escalation_keeps_original():
    def handler(request):
        model = json.loads(request.content)['model']
        if model == TIER_MODELS[SIMPLE][0]:
            return httpx.Response(200, json=_answer('partial', finish='length'))
        return httpx.Response(500, json={'error': 'x'})

    c = _client(handler)
    r = c.post('/v1/chat/completions', json=SIMPLE_BODY)
    assert r.status_code == 200
    assert r.headers['x-model-used'] == TIER_MODELS[SIMPLE][0]


def test_validator_tool_calls():
    from ai_gateway.validate import check_response
    tools = [{'type': 'function', 'function': {'name': 'convert_currency'}}]
    body = {'tools': tools, 'tool_choice': 'required', 'messages': []}
    ok = {'choices': [{'message': {'tool_calls': [{'function': {'name': 'convert_currency', 'arguments': '{"a": 1}'}}]}}]}
    bad_name = {'choices': [{'message': {'tool_calls': [{'function': {'name': 'nope', 'arguments': '{}'}}]}}]}
    no_call = {'choices': [{'message': {'content': 'sure'}}]}
    assert check_response(body, ok) is None
    assert 'unknown tool' in check_response(body, bad_name)
    assert 'required' in check_response(body, no_call)


def test_cache_breakpoints_only_for_anthropic_long_prompts():
    from ai_gateway.routing import add_cache_breakpoints
    long_sys = {'role': 'system', 'content': 'S' * 5000}
    body = {'messages': [long_sys, {'role': 'user', 'content': 'q1'},
                         {'role': 'assistant', 'content': 'a1'}, {'role': 'user', 'content': 'q2'}]}
    out = add_cache_breakpoints(body, 'anthropic/claude-haiku-5.5')
    assert out['messages'][0]['content'][-1]['cache_control'] == {'type': 'ephemeral'}
    assert out['messages'][2]['content'][-1]['cache_control'] == {'type': 'ephemeral'}
    assert out['messages'][3] == {'role': 'user', 'content': 'q2'}
    assert add_cache_breakpoints(body, 'openai/gpt-6-luna') is body
    short = {'messages': [{'role': 'user', 'content': 'hi'}]}
    assert add_cache_breakpoints(short, 'anthropic/claude-haiku-5.5') is short


def test_style_prompt_goes_first_and_client_system_follows():
    seen = []

    def handler(request):
        seen.append(json.loads(request.content))
        return httpx.Response(200, json=OK_JSON)

    c = _client(handler)
    c.post('/v1/chat/completions', json={'messages': [
        {'role': 'system', 'content': 'client rules'}, {'role': 'user', 'content': 'Extract the ids as a list'}]})
    msgs = seen[0]['messages']
    assert msgs[0]['role'] == 'system' and 'exactly what is asked' in msgs[0]['content']
    assert msgs[1] == {'role': 'system', 'content': 'client rules'}
