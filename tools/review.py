"""Build results/review.md: every sample turn, the expected answer, and each
model's answer with its score and cost - for manual error analysis.

Usage: python tools/review.py REPORT.json [REPORT.json ...]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from grade import REFS, score_turn  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
DATA = json.loads((ROOT / 'candidate_sample_conversations.json').read_text())


def main() -> None:
    reports = [json.loads(Path(p).read_text()) for p in sys.argv[1:]]
    out = ['# Разбор ответов по моделям', '',
           'Для каждого вопроса: эталон и ответы моделей. Сначала идут вопросы, где хоть одна модель ошиблась.', '']
    sections = []
    for conv in DATA['conversations']:
        cid = conv['conversation_id']
        for pos, turn in enumerate(conv['turns']):
            ti = turn['turn_index']
            ref = REFS.get(cid, {}).get(str(ti))
            q = '\n'.join((m.get('content') or '') for m in turn['request']['new_messages'] if m['role'] != 'system')
            lines, worst = [], 1.0
            for rep in reports:
                rc = {c['conversation_id']: c for c in rep['conversations']}[cid]
                t = rc['turns'][pos]
                ok = t.get('http_status') == 200 and not t.get('error')
                s = score_turn(ref, t) if (ref and ok) else 0.0
                worst = min(worst, s)
                cost = (t.get('usage') or {}).get('cost') or 0
                ans = t.get('answer_text') or ''
                if t.get('tool_calls'):
                    ans += '\nTOOL CALLS: ' + json.dumps(t['tool_calls'], ensure_ascii=False)
                if not ok:
                    ans = f"ОШИБКА: {t.get('error')}"
                mark = '✅' if s == 1 else ('⚠️' if s > 0 else '❌')
                lines.append(f"<details><summary>{mark} <b>{rep.get('pin_model')}</b> — score {s}, ${cost:.5f}, {len(ans)} симв.</summary>\n\n```\n{ans[:6000]}\n```\n</details>\n")
            exp = json.dumps(ref.get('value') if ref and 'value' in ref else ref, ensure_ascii=False)
            sections.append((worst, f"## {cid} / ход {ti}\n\n**Вопрос:**\n\n```\n{q[:1500]}\n```\n\n**Эталон/проверка:** `{exp}`\n\n" + '\n'.join(lines)))
    sections.sort(key=lambda x: x[0])
    out += [s for _, s in sections]
    path = ROOT / 'results' / 'review.md'
    path.write_text('\n'.join(out))
    print(path)


if __name__ == '__main__':
    main()
