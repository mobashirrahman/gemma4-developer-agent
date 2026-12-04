"""Launch exactly the frozen corrected E4B job after the approved quota reset."""
import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

ROOT = Path(__file__).resolve().parents[2]


def utcnow(): return datetime.now(timezone.utc)


def ready_to_launch(now, not_before, available, required):
    return now >= not_before and available >= required


def load_spec(folder):
    manifest = json.loads((folder/'manifest.json').read_text())
    meta = json.loads((folder/'kernel-metadata.json').read_text())
    actual = hashlib.sha256((folder/meta['code_file']).read_bytes()).hexdigest()
    if actual != manifest['notebook_sha256']:
        raise ValueError('Notebook differs from reviewed manifest')
    if meta['is_private'] is not True or meta['enable_gpu'] is not True:
        raise ValueError('Expected the private GPU experiment')
    return {'kernel':meta['id'], 'notebook_sha256':actual,
        'metadata_sha256':hashlib.sha256((folder/'kernel-metadata.json').read_bytes()).hexdigest(),
        'timeout_seconds':manifest['maximum_job_seconds']}


def terminal_result(status, result):
    if status != 'COMPLETE': return 'failed'
    comparison = result.get('comparison', {})
    target = comparison.get('practice_target_exceeded')
    if target is True: return 'complete_target_met'
    if target is False: return 'complete_below_target'
    return 'complete_without_full_comparison'


def write_state(path, state):
    state['updated_at_utc'] = utcnow().isoformat()
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(state,indent=2)+'\n');os.replace(tmp,path)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--folder',type=Path,default=ROOT/'notebooks/e4b_protocol_repair')
    ap.add_argument('--state',type=Path,default=ROOT/'research/analysis/e4b_protocol_queue.json')
    ap.add_argument('--not-before',default='2026-11-07T00:00:00+00:00')
    ap.add_argument('--min-quota-hours',type=float,default=16.0)
    ap.add_argument('--max-wait-hours',type=float,default=72.0)
    ap.add_argument('--poll-seconds',type=int,default=60)
    ap.add_argument('--dry-run',action='store_true');args=ap.parse_args()
    if not 1 <= args.poll_seconds <= 60: raise ValueError('Poll interval must be 1–60 seconds')
    not_before=datetime.fromisoformat(args.not_before.replace('Z','+00:00')).astimezone(timezone.utc)
    spec=load_spec(args.folder)
    if args.dry_run:
        print(json.dumps(dict(spec,not_before_utc=not_before.isoformat(),minimum_gpu_hours=args.min_quota_hours),indent=2));return
    args.state.parent.mkdir(parents=True,exist_ok=True)
    lock=args.state.with_suffix('.lock').open('a')
    try: fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError: raise SystemExit('This queue is already running')
    old=json.loads(args.state.read_text()) if args.state.exists() else {}
    if old and any(old.get(k)!=v for k,v in spec.items()):
        raise SystemExit('Existing queue has a different manifest; refusing to replace it')
    if old.get('status','').startswith(('complete_','failed','cancelled','expired')):
        raise SystemExit('This frozen queue already finished')
    state=old or dict(spec,status='waiting_for_reset',queued_at_utc=utcnow().isoformat(),
        not_before_utc=not_before.isoformat(),minimum_gpu_hours=args.min_quota_hours)
    state['pid']=os.getpid();write_state(args.state,state)
    from kaggle.api.kaggle_api_extended import KaggleApi
    api=KaggleApi();api.authenticate()
    deadline=time.monotonic()+args.max_wait_hours*3600
    print('QUEUED',json.dumps(state),flush=True)
    while time.monotonic()<deadline:
        if args.state.with_suffix('.stop').exists() and not state.get('submitted_at_utc'):
            state['status']='cancelled_before_launch';write_state(args.state,state);return
        try: unchanged = load_spec(args.folder) == spec
        except (ValueError,OSError): unchanged = False
        if not unchanged:
            state['status']='failed_manifest_changed';write_state(args.state,state);return
        if not state.get('submitted_at_utc'):
            if utcnow()<not_before:
                state['status']='waiting_for_reset';write_state(args.state,state)
                time.sleep(args.poll_seconds);continue
            try:
                quota=api.quota_view().gpu_quota
                available=max(0.0,quota.total_time_allowed.total_seconds()/3600
                    -quota.time_used.total_seconds()/3600-quota.time_reserved.total_seconds()/3600)
            except Exception as error:
                state['last_error_type']=type(error).__name__;write_state(args.state,state)
                time.sleep(args.poll_seconds);continue
            state['available_gpu_hours']=available
            if not ready_to_launch(utcnow(),not_before,available,args.min_quota_hours):
                state['status']='waiting_for_quota';write_state(args.state,state)
                time.sleep(args.poll_seconds);continue
            # One successful push only. The CLI handles authenticated upload; no credentials enter logs.
            command=[str(ROOT/'.venv/bin/kaggle'),'kernels','push','-p',str(args.folder),
                     '--accelerator','NvidiaL4','-t',str(spec['timeout_seconds'])]
            pushed=subprocess.run(command,cwd=ROOT,capture_output=True,text=True,timeout=600)
            if pushed.returncode:
                state['status']='waiting_after_push_error';state['push_returncode']=pushed.returncode
                write_state(args.state,state);time.sleep(args.poll_seconds);continue
            state['submitted_at_utc']=utcnow().isoformat();state['status']='running'
            write_state(args.state,state);print('SUBMITTED',spec['kernel'],flush=True)
        try: status=api.kernels_status(spec['kernel']).to_dict()['status']
        except Exception as error:
            state['last_error_type']=type(error).__name__;write_state(args.state,state)
            time.sleep(args.poll_seconds);continue
        state['kernel_status']=status;write_state(args.state,state)
        if status not in ('COMPLETE','ERROR','CANCELLED','CANCEL_ACKNOWLEDGED'):
            time.sleep(args.poll_seconds);continue
        folder=ROOT/'outputs/e4b_protocol_repair'
        result_path=ROOT/'research/analysis/e4b_protocol_results.json'
        collect=[str(ROOT/'.venv/bin/python'),str(ROOT/'scripts/e4b_repair/collect.py'),
            '--download','--metadata-only','--kernel',spec['kernel'],'--folder',str(folder),'--out',str(result_path)]
        collected = None
        for attempt in range(3):
            try: collected=subprocess.run(collect,cwd=ROOT,capture_output=True,text=True,timeout=1800)
            except subprocess.TimeoutExpired: collected = None
            if collected is not None:
                with (ROOT/'outputs/e4b_protocol_collection.log').open('a') as log:
                    log.write(collected.stdout+collected.stderr)
                if collected.returncode == 0: break
            if attempt < 2: time.sleep(60)
        if collected is None or collected.returncode:
            state['status']='failed_collection';write_state(args.state,state);return
        result=json.loads(result_path.read_text())
        if (folder/'training/candidate/adapter_config.json').exists():
            try:
                fetched=subprocess.run([str(ROOT/'.venv/bin/python'),str(ROOT/'scripts/e4b_repair/download_file.py'),
                    '--kernel',spec['kernel'],'--file','training/candidate/adapter_model.safetensors',
                    '--out',str(folder/'training/candidate/adapter_model.safetensors')],cwd=ROOT,timeout=1800)
                state['adapter_download_returncode']=fetched.returncode
            except subprocess.TimeoutExpired:
                state['adapter_download_returncode']=-1
        state['status']=terminal_result(status,result)
        state['result_path']=str(result_path);state['comparison']=result.get('comparison')
        state['completed_at_utc']=utcnow().isoformat();write_state(args.state,state)
        print('FINISHED',state['status'],flush=True);return
    state['status']='expired_wait';write_state(args.state,state)


if __name__=='__main__': main()
