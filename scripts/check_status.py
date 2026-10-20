"""Read account quota and competition submission status without using GPU time."""
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo
import json
from kaggle.api.kaggle_api_extended import KaggleApi

ROOT = Path(__file__).resolve().parents[1]
api = KaggleApi()
api.authenticate()
quota = api.quota_view()
report = {'checked_at': datetime.now(timezone.utc).isoformat(),
          'refresh_at': quota.quota_refresh_time.isoformat(),
          'refresh_berlin': quota.quota_refresh_time.replace(tzinfo=timezone.utc).astimezone(ZoneInfo('Europe/Berlin')).isoformat()}
for name in ['gpu', 'tpu']:
    q = getattr(quota, name + '_quota')
    if q is None:
        continue
    # SDK 0.1.37's to_dict duration formatting loses days; use total_seconds explicitly.
    used = q.time_used.total_seconds() / 3600
    reserved = q.time_reserved.total_seconds() / 3600
    total = q.total_time_allowed.total_seconds() / 3600
    remaining = max(0, total - used - reserved)
    report[name] = {'total_hours': total, 'used_hours': used, 'reserved_hours': reserved,
                    'unconsumed_hours': max(0, total - used), 'available_hours': remaining}
    if name == 'gpu':
        report[name]['estimated_l4x4_wall_hours_at_2x_rate'] = remaining / 2
    print(f'{name.upper()}: {remaining:.2f}h available / {total:.2f}h, {used:.2f}h used, {reserved:.2f}h reserved')
print('Resets:', report['refresh_berlin'])
(ROOT / 'research/raw/quota_interpreted.json').write_text(json.dumps(report, indent=2) + '\n')
history = ROOT / 'research/raw/quota_history'
history.mkdir(parents=True, exist_ok=True)
(history / (datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '.json')).write_text(json.dumps(report, indent=2) + '\n')
submissions = api.competition_submissions('gemma-4-developer-agent', page_size=10) or []
rows = [dict(s.to_dict(), status=str(s.status), publicScore=s.public_score, privateScore=s.private_score) for s in submissions]
(ROOT / 'research/raw/own_submissions.json').write_text(json.dumps(rows, indent=2, default=str) + '\n')
for row in rows:
    print({k: v for k, v in row.items() if k in {'ref', 'date', 'description', 'status', 'publicScore', 'errorDescription'}})
