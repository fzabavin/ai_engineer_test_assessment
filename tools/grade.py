"""Grade runner reports against tools/references.json (offline, free).

Usage:
    python tools/grade.py results/raw/<report>.json [more reports...]
    python tools/grade.py --latest            # newest report in results/raw
    python tools/grade.py --verbose ...       # per-turn lines

Prints, per report: accuracy (mean turn score 0..1), spend, per-turn cost
from usage.cost when present, score-per-dollar and a per-model breakdown.
This is a proxy for the evaluator's hidden grading: exact checks for
deterministic turns, keyword rubrics for open-ended ones.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REFS = json.loads((ROOT / 'tools' / 'references.json').read_text())
_EXTRA = ROOT / 'tools' / 'extra_references.json'
if _EXTRA.exists():
    REFS.update(json.loads(_EXTRA.read_text()))


def _parse_json(text: str):
    if text is None:
        return None
    t = text.strip()
    t = re.sub(r'^```(?:json)?\s*|\s*```$', '', t)
    try:
        return json.loads(t)
    except ValueError:
        m = re.search(r'\{.*\}', t, re.S)
        if m:
            try:
                return json.loads(m.group(0))
            except ValueError:
                return None
    return None


def _norm(v):
    if isinstance(v, dict):
        return {k: _norm(x) for k, x in v.items()}
    if isinstance(v, list):
        return [_norm(x) for x in v]
    if isinstance(v, float) and v.is_integer():
        return int(v)
    return v


def score_turn(ref: dict, turn: dict) -> float:
    text = turn.get('answer_text') or ''
    kind = ref['kind']
    if kind == 'json_eq':
        return float(_norm(_parse_json(text)) == _norm(ref['value']))
    if kind == 'regex':
        return float(all(re.search(p, text, re.I | re.M) for p in ref['patterns']))
    if kind == 'keywords':
        low = text.lower()
        hit = sum(any(a.lower() in low for a in g) for g in ref['groups'])
        frac = hit / len(ref['groups'])
        return 1.0 if frac >= ref['min'] else round(frac, 2)
    if kind == 'tool_call':
        for call in turn.get('tool_calls') or []:
            fn = call.get('function', {})
            if fn.get('name') != ref['name']:
                continue
            args = _parse_json(fn.get('arguments') or '') or {}
            ok = all(
                str(args.get(k)).upper() == str(v).upper()
                or (isinstance(v, float) and abs(float(args.get(k, 0)) - v) < 1e-6)
                for k, v in ref['args'].items()
            )
            return float(ok)
        return 0.0
    raise ValueError(kind)


def grade(path: Path, verbose: bool) -> dict:
    rep = json.loads(path.read_text())
    rows = []
    for conv in rep['conversations']:
        cref = REFS.get(conv['conversation_id'], {})
        for i, turn in enumerate(conv['turns'], start=1):
            idx = str(turn.get('turn_index', i))
            ref = cref.get(idx)
            ok_http = turn.get('http_status') == 200 and not turn.get('error')
            s = score_turn(ref, turn) if (ref and ok_http) else (0.0 if ref else None)
            usage = turn.get('usage') or {}
            rows.append({
                'id': f"{conv['conversation_id']}/t{idx}",
                'model': turn.get('model_used') or rep.get('pin_model'),
                'score': s,
                'cost': usage.get('cost'),
                'tokens_in': usage.get('prompt_tokens'),
                'tokens_out': usage.get('completion_tokens'),
                'err': turn.get('error'),
            })
    scored = [r for r in rows if r['score'] is not None]
    acc = sum(r['score'] for r in scored) / max(1, len(scored))
    spend = rep.get('spend_usd')
    turn_cost = sum(r['cost'] or 0 for r in rows)
    by_model = defaultdict(lambda: [0, 0.0, 0.0])
    for r in scored:
        m = by_model[r['model']]
        m[0] += 1
        m[1] += r['score']
        m[2] += r['cost'] or 0
    print(f'\n== {path.name}  pin={rep.get("pin_model")}')
    print(f'   accuracy={acc:.3f} over {len(scored)} turns, errors={sum(1 for r in rows if r["err"])}')
    print(f'   spend_usd(key delta)={spend}  sum(usage.cost)={turn_cost:.5f}')
    # Per-turn usage.cost is exact per run even when runs overlap; the key
    # delta (spend_usd) mixes concurrent runs, so it is only a fallback.
    cost = turn_cost if turn_cost else spend
    if cost:
        print(f'   accuracy per $: {acc / cost:.1f}')
    for model, (n, s, c) in sorted(by_model.items(), key=lambda kv: str(kv[0])):
        print(f'   {str(model):40} turns={n:2} acc={s / n:.2f} cost=${c:.5f}')
    if verbose:
        for r in rows:
            print(f"   {r['id']:16} {str(r['score']):5} ${r['cost'] or 0:.5f} "
                  f"in={r['tokens_in']} out={r['tokens_out']} {r['model']} {r['err'] or ''}")
    return {'report': path.name, 'pin': rep.get('pin_model'), 'accuracy': acc,
            'cost': cost, 'rows': rows}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('reports', nargs='*')
    ap.add_argument('--latest', action='store_true')
    ap.add_argument('--verbose', '-v', action='store_true')
    a = ap.parse_args()
    paths = [Path(p) for p in a.reports]
    if a.latest:
        paths.append(max((ROOT / 'results' / 'raw').glob('*.json'), key=lambda p: p.stat().st_mtime))
    if not paths:
        sys.exit('no reports given')
    for p in paths:
        grade(p, a.verbose)


if __name__ == '__main__':
    main()
