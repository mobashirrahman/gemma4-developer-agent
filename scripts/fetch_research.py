"""Archive competition pages, all forum threads, notebook listings and leaderboard."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
import json
import argparse
import time
import requests

from kaggle.api.kaggle_api_extended import KaggleApi

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'research' / 'raw'
COMP = 'gemma-4-developer-agent'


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


def client():
    api = KaggleApi()
    api.authenticate()
    return api


def thread(topic_id):
    path = OUT / 'discussions' / f'{topic_id}.json'
    if path.exists():
        return topic_id, len(json.loads(path.read_text()).get('comments', []))
    for attempt in range(8):
        try:
            base = 'https://www.kaggle.com/api/v1/discussions.DiscussionApiService/'
            def read(method, payload):
                time.sleep(1.1)
                response = requests.post(base + method, json=payload, timeout=45)
                response.raise_for_status()
                return response.json()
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
            save(path, {'topic': topic, 'comments': comments, 'next_page_token': token})
            return topic_id, len(comments)
        except Exception:
            if attempt == 7:
                raise
            print(f"Retry thread {topic_id}, attempt {attempt + 1}", flush=True)
            time.sleep(min(60, 10 * 2 ** attempt))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--discussions-only', action='store_true')
    args = parser.parse_args()
    if args.discussions_only:
        topics = json.loads((OUT / 'topics.json').read_text())
        errors = []
        for topic in topics:
            try:
                tid, count = thread(topic['id'])
                print(f'Thread {tid}: {count} top-level comments', flush=True)
            except Exception as exc:
                errors.append({'topic_id': topic['id'], 'error': str(exc)[:300]})
        save(OUT / 'fetch_errors.json', errors)
        print(f'Complete: {len(topics)} topics, {len(errors)} errors', flush=True)
        return
    api = client()
    save(OUT / 'snapshot.json', {'fetched_at': datetime.now(timezone.utc), 'competition': COMP})
    pages = api.competition_list_pages(COMP)
    save(OUT / 'pages.json', pages)
    for p in pages:
        slug = ''.join(c.lower() if c.isalnum() else '-' for c in p.name).strip('-')
        path = ROOT / 'research' / 'competition_pages' / f'{slug}.md'
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(p.content or '')
    files, token = [], None
    while True:
        response = api.competition_list_files(COMP, page_size=200, page_token=token)
        files.extend(response.files or [])
        token = response.next_page_token
        if not token:
            break
    save(OUT / 'files.json', files)
    print(f'Files: {len(files)}', flush=True)
    topics = {}
    for page in range(1, 100):
        response = api.competition_list_topics(COMP, sort_by='new', page=page)
        batch = response.topics or []
        before = len(topics)
        topics.update({t.id: t for t in batch})
        print(f'Topic page {page}: {len(topics)} distinct, total reported {response.total_count}', flush=True)
        if len(topics) == before or (response.total_count and len(topics) >= response.total_count):
            break
    save(OUT / 'topics.json', list(topics.values()))
    save(OUT / 'leaderboard.json', api.competition_leaderboard_view(COMP, page_size=200))
    save(OUT / 'submission_limits.json', api.competition_get_submission_limits(COMP))
    for sort in ['scoreDescending', 'voteCount', 'dateRun']:
        kernels = api.kernels_list(competition=COMP, sort_by=sort, page_size=100)
        save(OUT / f'notebooks_{sort}.json', kernels)
        print(f'Notebook list {sort}: {len(kernels or [])}', flush=True)
    errors = []
    with ThreadPoolExecutor(max_workers=1) as pool:
        futures = {pool.submit(thread, tid): tid for tid in topics}
        for future in as_completed(futures):
            try:
                topic_id, count = future.result()
                print(f'Thread {topic_id}: {count} top-level comments', flush=True)
            except Exception as exc:
                errors.append({'topic_id': futures[future], 'error': str(exc)[:300]})
    save(OUT / 'fetch_errors.json', errors)
    print(f'Complete: {len(topics)} topics, {len(errors)} errors', flush=True)


if __name__ == '__main__':
    main()
