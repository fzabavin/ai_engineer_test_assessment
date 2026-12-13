"""Offline: show the tier/model the router picks for every turn of a dataset.

Usage: PYTHONPATH=src python tools/route_dataset.py [dataset.json]
No network, no key. History uses placeholder assistant replies of
realistic size so context-length signals behave like a live run.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from ai_gateway.routing import classify, extract_features, plan_route

PLACEHOLDER_REPLY = 'x' * 1500


def main() -> None:
    path = Path(sys.argv[1] if len(sys.argv) > 1 else 'candidate_sample_conversations.json')
    data = json.loads(path.read_text())
    counts: dict[str, int] = {}
    for conv in data['conversations']:
        history: list[dict] = []
        for turn in conv['turns']:
            req = turn['request']
            history.extend(req.get('new_messages', []))
            body = {k: v for k, v in req.items() if k != 'new_messages'}
            body['messages'] = list(history)
            feats = extract_features(body)
            tier, reason = classify(feats)
            plan = plan_route(body, conv['session_id'])
            counts[tier] = counts.get(tier, 0) + 1
            q = feats.last_user_text.replace('\n', ' ')[:70]
            print(f"{conv['conversation_id']} t{turn['turn_index']} {tier:8} {plan.models[0]:32} [{reason}] {q}")
            history.append({'role': 'assistant', 'content': PLACEHOLDER_REPLY})
    print(counts)


if __name__ == '__main__':
    main()
