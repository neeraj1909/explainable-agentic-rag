"""Summarize retained judge records without treating abstentions as answers."""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('files', nargs='+', type=Path)
a = p.parse_args()
for path in a.files:
    records = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    # Keep last successful result if a transient failure was retried.
    unique = {}
    for row in records:
        key = (row['phase'], row['case_id'], row['mode'])
        if key not in unique or row['judge_status'] in ('success', 'not_scored_system_failure'):
            unique[key] = row
    by_mode = defaultdict(list)
    for row in unique.values():
        by_mode[row['mode']].append(row)
    summary = {'file': str(path), 'raw_records': len(records), 'unique_keys': len(unique),
               'status': dict(Counter(r['judge_status'] for r in unique.values())), 'modes': {},
               'usage': {k: sum((r.get('usage') or {}).get(k, 0) for r in records)
                         for k in ('prompt_tokens', 'completion_tokens', 'total_tokens')}}
    for mode, rows in sorted(by_mode.items()):
        scored = [r['judgment'] for r in rows if r['judge_status'] == 'success']
        dimensions = ('response_type', 'reference_quality', 'evidence_support', 'citation_quality', 'abstention_appropriateness')
        summary['modes'][mode] = {'n': len(rows), 'scored': len(scored),
                                  **{key: dict(Counter(item[key] for item in scored)) for key in dimensions}}
    print(json.dumps(summary, ensure_ascii=False, indent=2))
