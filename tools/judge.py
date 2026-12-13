"""LLM judge for the open-ended sample turns (via OpenRouter, costs money).

Keyword rubrics cannot tell a sharp answer from a mediocre one, so for the
turns marked ``keywords`` in tools/references.json we ask one strong judge
model (not among the routed candidates, to avoid self-preference) to score
all candidates' answers to the same turn side by side, anonymised and
shuffled, 1-10.

Usage:
    python tools/judge.py REPORT.json [REPORT.json ...] [--judge MODEL]
Output: per-label table + results/judge_<stamp>.json
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import time
from pathlib import Path

import httpx
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
REFS = json.loads((ROOT / 'tools' / 'references.json').read_text())
DATA = json.loads((ROOT / 'candidate_sample_conversations.json').read_text())
CONVS = {c['conversation_id']: c for c in DATA['conversations']}

PROMPT = """You are a strict senior engineer grading answers to a technical question.
Score every candidate answer from 1 to 10 for correctness first, then completeness
against everything the question asks, precision and usefulness. Penalise factual
or code errors heavily; do not reward length. Answers are independent.

=== CONTEXT AND QUESTION ===
{context}

=== CANDIDATE ANSWERS ===
{answers}

Return only JSON: {{"scores": {{"<label>": <int 1-10>, ...}}, "notes": "<one line>"}}"""


def _context(cid: str, turn_index: int) -> str:
    parts = []
    for t in CONVS[cid]['turns']:
        if t['turn_index'] > turn_index:
            break
        for m in t['request']['new_messages']:
            tag = 'QUESTION' if t['turn_index'] == turn_index else 'earlier turn'
            parts.append(f"[{m['role']} - {tag}]\n{m.get('content') or ''}")
    return '\n\n'.join(parts)


def _label(report: dict, path: Path) -> str:
    return report.get('pin_model') or f'router:{path.stem[-16:]}'


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('reports', nargs='+')
    ap.add_argument('--judge', default='google/gemini-4-neon')
    a = ap.parse_args()
    load_dotenv(ROOT / '.env')
    key = os.environ['OPENROUTER_API_KEY']

    answers: dict[tuple[str, int], dict[str, str]] = {}
    labels = []
    for p in map(Path, a.reports):
        rep = json.loads(p.read_text())
        label = _label(rep, p)
        labels.append(label)
        for conv in rep['conversations']:
            cid = conv['conversation_id']
            for i, turn in enumerate(conv['turns'], start=1):
                ref = REFS.get(cid, {}).get(str(i))
                if ref and ref['kind'] == 'keywords':
                    answers.setdefault((cid, i), {})[label] = turn.get('answer_text') or '(no answer)'

    rng = random.Random(7)
    totals = {l: [] for l in labels}
    log = []
    spent = 0.0
    with httpx.Client(timeout=600) as client:
        for (cid, ti), by_label in sorted(answers.items()):
            items = list(by_label.items())
            rng.shuffle(items)
            anon = {chr(65 + k): (lab, txt) for k, (lab, txt) in enumerate(items)}
            block = '\n\n'.join(f'--- Answer {k} ---\n{txt[:12000]}' for k, (_, txt) in anon.items())
            body = {
                'model': a.judge,
                'temperature': 0,
                'response_format': {'type': 'json_object'},
                'messages': [{'role': 'user', 'content': PROMPT.format(context=_context(cid, ti), answers=block)}],
            }
            r = client.post('https://openrouter.ai/api/v1/chat/completions',
                            headers={'Authorization': f'Bearer {key}'}, json=body)
            r.raise_for_status()
            out = r.json()
            spent += (out.get('usage') or {}).get('cost') or 0
            text = out['choices'][0]['message']['content']
            m = re.search(r'\{.*\}', text, re.S)
            scores = json.loads(m.group(0))['scores']
            row = {}
            for k, (lab, _) in anon.items():
                s = float(scores.get(k, 0))
                totals[lab].append(s)
                row[lab] = s
            log.append({'turn': f'{cid}/t{ti}', 'scores': row, 'notes': json.loads(m.group(0)).get('notes')})
            print(f'{cid}/t{ti}: ' + ', '.join(f'{l.split("/")[-1]}={s:g}' for l, s in sorted(row.items())), flush=True)

    print(f'\njudge={a.judge} spent=${spent:.4f}')
    for lab, ss in sorted(totals.items(), key=lambda kv: -sum(kv[1]) / max(1, len(kv[1]))):
        print(f'{lab:40} mean={sum(ss) / max(1, len(ss)):.2f} n={len(ss)}')
    out = ROOT / 'results' / f'judge_{time.strftime("%Y%m%dT%H%M%S")}.json'
    out.write_text(json.dumps({'judge': a.judge, 'log': log, 'totals': totals}, indent=2))
    print('saved', out)


if __name__ == '__main__':
    main()
