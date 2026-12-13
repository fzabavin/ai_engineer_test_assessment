"""Blind side-by-side file for a human to grade the open-ended (hard) turns.

For every turn whose reference is a keyword rubric, the answers of the
given reports are shuffled and labelled A, B, C... without model names.
The key (label -> model) is written separately so it can be opened after
grading.

Usage:
    python tools/blind_review.py DATASET.json REPORT.json [REPORT.json ...]
Writes results/blind_review_<dataset>.md and results/blind_review_<dataset>_key.md
"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
from grade import REFS  # noqa: E402


def main() -> None:
    dataset_path = Path(sys.argv[1])
    data = json.loads(dataset_path.read_text())
    reports = [json.loads(Path(p).read_text()) for p in sys.argv[2:]]
    rng = random.Random(2026)
    body = [f'# Слепая проверка сложных вопросов ({dataset_path.stem})', '',
            'Ответы перемешаны и подписаны буквами, названия моделей скрыты (ключ — в отдельном файле *_key.md).',
            'Поставь каждому ответу оценку 1–10: в первую очередь правильность, потом полнота и польза; длину не поощряй.', '']
    key = [f'# Ключ к слепой проверке ({dataset_path.stem})', '']
    for conv in data['conversations']:
        cid = conv['conversation_id']
        for pos, turn in enumerate(conv['turns']):
            ti = turn['turn_index']
            ref = REFS.get(cid, {}).get(str(ti))
            if not ref or ref['kind'] != 'keywords':
                continue
            system = [m['content'] for m in turn['request']['new_messages'] if m['role'] == 'system']
            question = '\n'.join(m['content'] for m in turn['request']['new_messages'] if m['role'] == 'user')
            items = []
            for rep in reports:
                rc = {c['conversation_id']: c for c in rep['conversations']}.get(cid)
                if not rc or pos >= len(rc['turns']):
                    continue
                t = rc['turns'][pos]
                text = t.get('answer_text') or f"(нет ответа: {t.get('error')})"
                cost = (t.get('usage') or {}).get('cost') or 0
                items.append((rep.get('pin_model') or 'ROUTER', text, cost))
            rng.shuffle(items)
            body.append(f'---\n\n## {cid} / ход {ti}\n')
            if system:
                body.append(f'<details><summary>Контекст (system, {len(system[0])} симв.)</summary>\n\n```\n{system[0][:20000]}\n```\n</details>\n')
            if ti > 1:
                body.append('_Это не первый ход диалога: модели видели предыдущие вопросы и свои ответы._\n')
            body.append(f'**Вопрос:**\n\n```\n{question}\n```\n')
            key.append(f'## {cid} / ход {ti}')
            for k, (model, text, cost) in enumerate(items):
                label = chr(65 + k)
                body.append(f'<details><summary><b>Ответ {label}</b> ({len(text)} симв.) — оценка: __/10</summary>\n\n{text}\n\n</details>\n')
                key.append(f'- {label}: {model} — ${cost:.5f}, {len(text)} симв.')
            key.append('')
    stem = dataset_path.stem
    out = ROOT / 'results' / f'blind_review_{stem}.md'
    out.write_text('\n'.join(body))
    (ROOT / 'results' / f'blind_review_{stem}_key.md').write_text('\n'.join(key))
    print(out)


if __name__ == '__main__':
    main()
