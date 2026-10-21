"""Refresh the archived competition forum: new threads and threads with new comments.

`fetch_research.py --discussions-only` only fetches topics that are missing from
the archive. This script also re-fetches threads whose comment count or last
comment date changed, and writes a diff report under research/raw/.
"""
from datetime import datetime, timezone
from pathlib import Path
import argparse
import json
import time
import requests

from kaggle.api.kaggle_api_extended import KaggleApi

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'research' / 'raw'
COMP = 'gemma-4-developer-agent'
BASE = 'https://www.kaggle.com/api/v1/discussions.DiscussionApiService/'


def plain(obj):
    if hasattr(obj, 'to_dict'):
        return plain(obj.to_dict())
    if isinstance(obj, dict):
        return {k: plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [plain(v) for v in obj]
    if isinstance(obj, datetime):
        return obj.isoformat()
    return obj


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(plain(obj), indent=2, ensure_ascii=False) + '\n')


def read(method, payload):
    time.sleep(1.1)
    response = requests.post(BASE + method, json=payload, timeout=45)
    response.raise_for_status()
    return response.json()


def fetch_thread(topic_id):
    topic = read('GetTopic', {'id': topic_id})['topic']
    comments, token = [], ''
    while True:
        payload = {'topicId': topic_id, 'pageSize': 100}
        if token:
            payload['pageToken'] = token
        response = read('ListComments', payload)
        comments.extend(response.get('comments', []))
        token = response.get('nextPageToken', '')
        if not token:
            break
    save(OUT / 'discussions' / f'{topic_id}.json',
         {'topic': topic, 'comments': comments, 'next_page_token': token})
    return topic, comments


def count_comments(comments):
    return len(comments) + sum(len(c.get('replies', [])) for c in comments)


def parse_ts(value):
    """Parse API timestamps, which come with milli- or nanosecond precision."""
    if not value:
        return None
    head, _, rest = value.partition('.')
    if rest:
        digits, sep, tail = rest.partition('Z')
        value = f'{head}.{digits[:6]}{sep}{tail}'
    return datetime.fromisoformat(value.replace('Z', '+00:00'))


def local_state(topic_id):
    path = OUT / 'discussions' / f'{topic_id}.json'
    if not path.exists():
        return None
    saved = json.loads(path.read_text())
    return saved['topic'], saved.get('comments', [])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--max-fetch', type=int, default=60,
                        help='Safety cap on threads fetched in one run')
    args = parser.parse_args()

    api = KaggleApi()
    api.authenticate()
    topics = {}
    for page in range(1, 100):
        response = api.competition_list_topics(COMP, sort_by='new', page=page)
        batch = response.topics or []
        before = len(topics)
        topics.update({t.id: plain(t) for t in batch})
        if len(topics) == before or (response.total_count and len(topics) >= response.total_count):
            break
    topics = sorted(topics.values(), key=lambda t: t['postDate'])
    save(OUT / 'topics.json', topics)

    new, stale = [], []
    for topic in topics:
        state = local_state(topic['id'])
        if state is None:
            new.append(topic)
        else:
            saved_topic, _ = state
            expected = topic.get('commentCount', 0)
            saved_last = parse_ts(saved_topic.get('lastCommentPostDate'))
            listed_last = parse_ts(topic.get('lastCommentPostDate'))
            # GetTopic omits lastCommentPostDate, so only compare it when present.
            if (saved_topic.get('commentCount', 0) != expected
                    or (saved_last is not None and listed_last is not None
                        and saved_last != listed_last)):
                stale.append(topic)

    stale.sort(key=lambda t: parse_ts(t.get('lastCommentPostDate')) or datetime.min.replace(tzinfo=timezone.utc),
               reverse=True)

    new_ids = {t['id'] for t in new}
    queue = new + stale
    print(f'{len(topics)} topics: {len(new)} new, {len(stale)} updated, '
          f'{len(queue)} to fetch', flush=True)
    fetched, errors = [], []
    for topic in queue[:args.max_fetch]:
        try:
            _, comments = fetch_thread(topic['id'])
            fetched.append({'id': topic['id'], 'title': topic['title'],
                            'comments': count_comments(comments),
                            'kind': 'new' if topic['id'] in new_ids else 'updated'})
            print(f"Fetched {topic['id']}: {topic['title']} "
                  f"({count_comments(comments)} comments)", flush=True)
        except Exception as exc:  # noqa: BLE001 - keep going, report failures
            errors.append({'id': topic['id'], 'title': topic['title'], 'error': str(exc)[:300]})
            print(f"FAILED {topic['id']}: {exc}", flush=True)

    report = {
        'fetched_at': datetime.now(timezone.utc).isoformat(),
        'competition': COMP,
        'total_topics': len(topics),
        'new_topics': [{'id': t['id'], 'title': t['title'], 'post_date': t['postDate'],
                        'votes': t.get('votes', 0), 'comment_count': t.get('commentCount', 0)}
                       for t in new],
        'updated_topics': [{'id': t['id'], 'title': t['title'],
                            'last_comment_post_date': t.get('lastCommentPostDate')} for t in stale],
        'fetched': fetched,
        'errors': errors,
    }
    save(OUT / 'discussions_refresh.json', report)
    print(f'Done: {len(fetched)} fetched, {len(errors)} errors; report at research/raw/discussions_refresh.json',
          flush=True)


if __name__ == '__main__':
    main()
