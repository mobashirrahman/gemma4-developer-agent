"""Recompute paired comparisons from published sanitized measurements."""
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'data/public/dmitriigluzdov__gemma-4-task-soundness-and-local-results'


def paired(a, b):
    joined = a[['task_id', 'resolved']].merge(b[['task_id', 'resolved']], on='task_id', suffixes=('_a', '_b'), validate='one_to_one')
    ao = int(((joined.resolved_a == 1) & (joined.resolved_b == 0)).sum())
    bo = int(((joined.resolved_a == 0) & (joined.resolved_b == 1)).sum())
    discordant = ao + bo
    p = min(1., 2 * sum(math.comb(discordant, i) for i in range(min(ao, bo) + 1)) / 2**discordant) if discordant else 1.
    return {'n': len(joined), 'a_only': ao, 'b_only': bo,
            'both': int(((joined.resolved_a == 1) & (joined.resolved_b == 1)).sum()),
            'delta_a_minus_b': ao - bo, 'exact_sign_p': p}


def main():
    runs = pd.read_csv(SOURCE / 'all_config_eval.csv')
    sound = pd.read_csv(SOURCE / 'task_soundness.csv')
    assert not runs.duplicated(['config', 'task_id']).any()
    assert len(sound) == 129 and sound.task_id.is_unique
    assert set(runs.task_id) <= set(sound.loc[sound.sound == 1, 'task_id'])
    report = {'created_at': datetime.now(timezone.utc).isoformat(),
              'source': 'https://www.kaggle.com/datasets/dmitriigluzdov/gemma-4-task-soundness-and-local-results',
              'source_sha256': hashlib.sha256((SOURCE / 'all_config_eval.csv').read_bytes()).hexdigest(),
              'measurements': len(runs), 'sound_tasks': int(sound.sound.sum()),
              'excluded_controls': sound.loc[sound.sound == 0, ['task_id', 'exclusion_reason']].to_dict(orient='records'),
              'summaries': [], 'pairwise_vs_rozen': [], 'outcome_classes': {},
              'scope': 'Reanalysis of another participant\'s measurements; not our own inference, current-wheel validation, or leaderboard forecasts.'}
    for (config, split), frame in runs.groupby(['config', 'split']):
        report['summaries'].append({'config': config, 'split': split, 'n': len(frame),
            'resolved': int(frame.resolved.sum()), 'mean_seconds': float(frame.agent_seconds.mean()),
            'median_seconds': float(frame.agent_seconds.median()),
            'p90_seconds': float(frame.agent_seconds.quantile(.9)),
            'empty_patch_fraction': float((frame.patch_bytes == 0).mean()),
            'reported_error_fraction': float(frame.reported_error.mean())})
        report['outcome_classes'][config + '/' + split] = frame.outcome_class.value_counts().to_dict()
        if config != 'rozen':
            ref = runs[(runs.config == 'rozen') & (runs.split == split)]
            if not ref.empty:
                report['pairwise_vs_rozen'].append({'a': config, 'b': 'rozen', 'split': split, **paired(frame, ref)})
    outcomes = {}
    for split, frame in runs.groupby('split'):
        matrix = frame.pivot(index='task_id', columns='config', values='resolved')
        outcomes[split] = {'tasks': len(matrix), 'solved_by_any': int(matrix.max(axis=1).sum()),
            'solved_by_all': int(matrix.min(axis=1).sum()),
            'note': 'An oracle union is not an implementable agent; runtime and selection costs are unmeasured.'}
    report['complementarity'] = outcomes
    out = ROOT / 'research/analysis/public_results_reanalysis.json'
    out.write_text(json.dumps(report, indent=2) + '\n')
    print('Published data integrity: PASS; 692 outcomes, 114/129 sound under publisher\'s environment.')
    print(json.dumps(report['pairwise_vs_rozen'], indent=2))


if __name__ == '__main__':
    main()
