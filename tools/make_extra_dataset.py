"""Generate tools/extra_conversations.json + its answer key (tools/extra_references.json).

A held-out set written to probe what the sample set does not: Russian
prompts, hard questions without trigger words, json_schema, required tool
calls, streaming, long tabular context. Exact answers are computed here
in code, not typed by hand.

Usage: python tools/make_extra_dataset.py
"""
from __future__ import annotations

import datetime
import json
import random
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
convs: list[dict] = []
refs: dict[str, dict] = {}


def turn(i, messages, **req):
    return {'turn_index': i, 'request': {'stream': False, 'temperature': 0, **req, 'new_messages': messages}}


def add(cid, turns, answers):
    convs.append({'conversation_id': cid, 'session_id': f'sess_{cid}', 'turns': turns})
    refs[cid] = {str(k): v for k, v in answers.items()}


U = lambda text: {'role': 'user', 'content': text}  # noqa: E731
S = lambda text: {'role': 'system', 'content': text}  # noqa: E731
JSON = {'type': 'json_object'}

# x01 simple classification, no trigger words
add('x01', [turn(1, [U('Sentiment of this review as JSON {"sentiment": "positive|neutral|negative"}: '
                       '"The update broke my exports again, third time this month."')], response_format=JSON)],
    {1: {'kind': 'json_eq', 'value': {'sentiment': 'negative'}}})

# x02 hard without trigger words (Go 1.22 loop variable semantics + missing wait)
add('x02', [turn(1, [U("What's wrong with this Go program and what does it print?\n```go\npackage main\n"
                       'import "fmt"\nfunc main() {\n    for i := 0; i < 3; i++ {\n'
                       '        go func() { fmt.Println(i) }()\n    }\n}\n```')])],
    {1: {'kind': 'keywords', 'min': 0.66, 'groups': [
        ['WaitGroup', 'wg.', 'sync', 'time.Sleep', 'channel'],
        ['exit', 'returns before', 'terminat', 'may print nothing', 'nothing'],
        ['1.22', 'per-iteration', 'each iteration', 'loop variable']]}})

# x03 probability
p = Fraction(3, 8) * Fraction(2, 7)
add('x03', [turn(1, [U('A bag has 3 red and 5 blue balls. Two balls are drawn without replacement. '
                       'What is the probability both are red? Answer {"p": "a/b"} as a reduced fraction.')],
                 response_format=JSON)],
    {1: {'kind': 'json_eq', 'value': {'p': f'{p.numerator}/{p.denominator}'}}})

# x04 Russian extraction
emails = ['ops@acme.io', 'anna.k@mail.ru', 'billing@acme.io']
add('x04', [turn(1, [U('Извлеки все email-адреса из текста и верни JSON {"emails": [...]} в алфавитном порядке:\n'
                       f'Пишите в поддержку {emails[0]}, по счетам — {emails[2]}. Анна ({emails[1]}) в отпуске.')],
                 response_format=JSON)],
    {1: {'kind': 'json_eq', 'value': {'emails': sorted(emails)}}})

# x05 Russian hard question
add('x05', [turn(1, [U('Почему SELECT ... FOR UPDATE SKIP LOCKED в PostgreSQL подходит для очереди задач '
                       'и какие у такого подхода подводные камни?')])],
    {1: {'kind': 'keywords', 'min': 0.75, 'groups': [
        ['SKIP LOCKED'], ['блокир', 'lock'], ['транзакц', 'transaction', 'commit'],
        ['порядок', 'order', 'fair', 'голодан', 'starv', 'vacuum', 'bloat', 'долг']]}})

# x06 required tool call + streamed final answer
weather_tool = [{'type': 'function', 'function': {
    'name': 'get_weather', 'description': 'Current weather for a city.',
    'parameters': {'type': 'object', 'properties': {'city': {'type': 'string'}},
                   'required': ['city'], 'additionalProperties': False}}}]
add('x06', [
    turn(1, [U('What is the weather in Belgrade right now?')], tools=weather_tool, tool_choice='required'),
    turn(2, [{'role': 'tool', 'tool_call_id': 'call_x06_1', 'content': '{"city": "Belgrade", "temp_c": 7, "condition": "light rain"}'}],
         tools=weather_tool, stream=True)],
    {1: {'kind': 'tool_call', 'name': 'get_weather', 'args': {'city': 'Belgrade'}},
     2: {'kind': 'regex', 'patterns': [r'\b7\b', r'rain']}})

# x07 multi-turn arithmetic on a list
xs = [5, 3, 9, 1, 7]
add('x07', [
    turn(1, [U(f'Sort {xs} ascending and return {{"sorted": [...]}}.')], response_format=JSON),
    turn(2, [U('Now give the median of that list as {"median": int}.')], response_format=JSON),
    turn(3, [U('And the sum of squares of the original numbers as {"sum_sq": int}.')], response_format=JSON)],
    {1: {'kind': 'json_eq', 'value': {'sorted': sorted(xs)}},
     2: {'kind': 'json_eq', 'value': {'median': sorted(xs)[2]}},
     3: {'kind': 'json_eq', 'value': {'sum_sq': sum(x * x for x in xs)}}})

# x08 code generation
add('x08', [turn(1, [U('Implement an LRU cache class in Python with O(1) get and put and a fixed capacity.')])],
    {1: {'kind': 'keywords', 'min': 0.75, 'groups': [
        ['OrderedDict', 'doubly linked', 'prev', 'Node'], ['move_to_end', 'move to front', '_remove', 'remove'],
        ['popitem', 'evict', 'capacity'], ['def get', 'def put']]}})

# x09 json_schema response format
schema = {'type': 'json_schema', 'json_schema': {'name': 'person', 'strict': True, 'schema': {
    'type': 'object', 'properties': {'name': {'type': 'string'}, 'age': {'type': 'integer'}},
    'required': ['name', 'age'], 'additionalProperties': False}}}
add('x09', [turn(1, [U('Extract the person: "Marta Ilić, 34, joined the platform team in May."')],
                 response_format=schema)],
    {1: {'kind': 'json_eq', 'value': {'name': 'Marta Ilić', 'age': 34}}})

# x10 long tabular context counting
rng = random.Random(42)
rows = []
for k in range(80):
    rows.append(f'job-{k:03d},{rng.choice(["ok", "ok", "ok", "failed", "retrying"])},{rng.randint(10, 900)}ms')
failed = sum(1 for r in rows if ',failed,' in r)
slow_failed = sorted(r.split(',')[0] for r in rows if ',failed,' in r and int(r.split(',')[2][:-2]) > 500)
add('x10', [
    turn(1, [S('JOB RUN LOG (id,status,duration)\n' + '\n'.join(rows)),
             U('How many jobs have status failed? Return {"failed": int}.')], response_format=JSON),
    turn(2, [U('List ids of failed jobs slower than 500ms, sorted, as {"ids": [...]}.')], response_format=JSON)],
    {1: {'kind': 'json_eq', 'value': {'failed': failed}},
     2: {'kind': 'json_eq', 'value': {'ids': slow_failed}}})

# x11 short factual trap (M61 = 2^61-1 is prime)
add('x11', [turn(1, [U('Reply with just yes or no: is 2^61 - 1 a prime number?')])],
    {1: {'kind': 'regex', 'patterns': [r'^\W*yes\W*$']}})

# x12 comparison / design
add('x12', [turn(1, [U('gRPC or REST for internal service-to-service calls in a Go + Python backend? '
                       'Give a recommendation with the main trade-offs.')])],
    {1: {'kind': 'keywords', 'min': 0.75, 'groups': [
        ['HTTP/2'], ['protobuf', 'Protocol Buffers', 'schema'], ['stream'], ['browser', 'debug', 'curl', 'tooling']]}})

# x13 SQL bug without trigger words
add('x13', [turn(1, [U('This returns the same user many times: SELECT u.id FROM users u JOIN orders o '
                       'ON o.user_id = u.id WHERE o.total > 100; I need each user with at least one '
                       'order over 100 exactly once. Give the corrected query.')])],
    {1: {'kind': 'regex', 'patterns': [r'DISTINCT|EXISTS|GROUP BY|\bIN\s*\(']}})

# x14 date computation
add('x14', [turn(1, [U('What weekday was 2024-02-29? Return {"weekday": "<English name>"}.')], response_format=JSON)],
    {1: {'kind': 'json_eq', 'value': {'weekday': datetime.date(2024, 2, 29).strftime('%A')}}})

# x15 hard, no trigger words, code to review (Dockerfile)
add('x15', [turn(1, [U('Our image is 1.2 GB. Thoughts?\n```dockerfile\nFROM python:3.12\nCOPY . /app\n'
                       'WORKDIR /app\nRUN pip install -r requirements.txt\nCMD ["python", "main.py"]\n```')])],
    {1: {'kind': 'keywords', 'min': 0.75, 'groups': [
        ['slim', 'alpine', 'distroless'], ['multi-stage', 'multistage', 'builder'],
        ['.dockerignore'], ['no-cache-dir', 'layer', 'cache']]}})

# x16 hard, no trigger words, no code (diagnosis)
add('x16', [turn(1, [U('After we enabled TLS on the internal load balancer, p99 latency between services jumped '
                       'from 80 ms to 900 ms while CPU stayed flat. Where would you look first?')])],
    {1: {'kind': 'keywords', 'min': 0.75, 'groups': [
        ['handshake'], ['keep-alive', 'keepalive', 'connection reuse', 'reuse', 'pool'],
        ['resumption', 'session ticket', 'session cache'], ['DNS', 'OCSP', 'certificate', 'MTU', 'Nagle', 'idle timeout']]}})

# x17 named tool_choice
calc_tools = [{'type': 'function', 'function': {
    'name': 'create_ticket', 'description': 'Open a support ticket.',
    'parameters': {'type': 'object', 'properties': {
        'title': {'type': 'string'}, 'priority': {'type': 'string', 'enum': ['low', 'normal', 'high']}},
        'required': ['title', 'priority'], 'additionalProperties': False}}}]
add('x17', [turn(1, [U('Production checkout is down for all EU customers. Log it.')], tools=calc_tools,
                 tool_choice={'type': 'function', 'function': {'name': 'create_ticket'}})],
    {1: {'kind': 'tool_call', 'name': 'create_ticket', 'args': {'priority': 'high'}}})

# x18 streamed exact answer
add('x18', [turn(1, [U('Reply with just the number: 17 * 23')], stream=True)],
    {1: {'kind': 'regex', 'patterns': [rf'^\W*{17 * 23}\W*$']}})

data = {'dataset_name': 'extra_conversations', 'version': '1.0.0',
        'summary_counts': {'total_items': len(convs), 'total_turns': sum(len(c['turns']) for c in convs)},
        'conversations': convs}
(ROOT / 'tools' / 'extra_conversations.json').write_text(json.dumps(data, indent=1, ensure_ascii=False))
(ROOT / 'tools' / 'extra_references.json').write_text(json.dumps(refs, indent=1, ensure_ascii=False))
print(data['summary_counts'], 'failed=', failed, 'slow_failed=', slow_failed, 'p=', p)
