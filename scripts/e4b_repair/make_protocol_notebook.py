"""Freeze the corrected-mask, protocol-preserving E4B training/evaluation job."""
import base64
import gzip
import hashlib
import json
from pathlib import Path
import sys

import nbformat

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'scripts'), str(Path(__file__).resolve().parent)]
from make_adapter_check_notebook import code
from make_notebook import prepare_data
from protocol import restore_thought_spans


def main():
    original = nbformat.read(ROOT/'notebooks/e4b_weight_repair/experiment.ipynb', as_version=4)
    prior = json.loads((ROOT/'notebooks/e4b_weight_repair/manifest.json').read_text())
    panel = prior['excluded_panel']
    old_raw, manifest = prepare_data(panel)
    assert hashlib.sha256(old_raw).hexdigest() == prior['data_sha256'], 'Training contents changed since the controlled comparison'
    rows = []; restored = 0
    for line in old_raw.splitlines():
        old = json.loads(line); row, count = restore_thought_spans(old)
        assert row['text'] == old['text']
        rows.append(row); restored += count
    assert restored > 0
    raw = ''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows).encode()
    data_hash = hashlib.sha256(raw).hexdigest()
    cfg = json.loads((ROOT/'configs/weight_space_e2b_v2.json').read_text())
    model = 'gemma-4-e4b-it-qat-w4a16-ct'
    agent_files = {k:v.replace(cfg['model'],model) for k,v in cfg['agent_files'].items()}
    names = ['scripts/train_qlora.py','scripts/opus_ws/load_e2b.py','scripts/build_sft_v1.py',
        'scripts/gemma_tools.py','scripts/e4b_repair/train.py','scripts/e4b_repair/protocol.py',
        'scripts/e4b_repair/test_train.py','scripts/e4b_repair/test_protocol.py']
    sources = {n:(ROOT/n).read_text() for n in names}
    manifest.update(data_sha256=data_hash, original_data_sha256=hashlib.sha256(old_raw).hexdigest(),
        restored_continuation_openers=restored, protocol_weight=1.0,
        selection={'gains':[1.0,0.5,0.25], 'mean_boundary_nll_slack':0.05,
            'maximum_boundary_nll_slack':0.25, 'require_response_nll_improvement':True,
            'uses_swe_outcomes':False}, source_sha256={n:hashlib.sha256(s.encode()).hexdigest() for n,s in sources.items()})
    setup = f'''import base64, gzip, hashlib, json, os, subprocess, sys, threading
from pathlib import Path
os.environ['OMP_NUM_THREADS'] = '4'
for name, source in {sources!r}.items():
    p = Path('/kaggle/working') / name
    p.parent.mkdir(parents=True, exist_ok=True); p.write_text(source)
raw = gzip.decompress(base64.b64decode({base64.b64encode(gzip.compress(raw,mtime=0)).decode()!r}))
assert hashlib.sha256(raw).hexdigest() == {data_hash!r}
Path('/kaggle/working/training.jsonl').write_bytes(raw)
Path('/kaggle/working/data_manifest.json').write_text(json.dumps({manifest!r},indent=2))
MODEL_NAME = {model!r}
MODEL_PATH = next(Path('/kaggle/input').glob('**/' + MODEL_NAME + '/**/config.json')).parent
os.environ['E4B_TEST_MODEL'] = str(MODEL_PATH)
AGENT_MODEL = MODEL_NAME
AGENT_FILES = {agent_files!r}
PANEL = {panel!r}
PROBE = None
'''
    train = '''
for test in ('test_train.py','test_protocol.py'):
    subprocess.run([sys.executable,'/kaggle/working/scripts/e4b_repair/'+test],check=True,timeout=240)
with open('/kaggle/working/training.log','w') as log:
    cmd = [sys.executable,'-u','/kaggle/working/scripts/e4b_repair/train.py',
        '--model',str(MODEL_PATH),'--data','/kaggle/working/training.jsonl',
        '--out','/kaggle/working/training','--max-windows','160','--minutes','40',
        '--protocol-weight','1.0','--protocol-select']
    process = subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
    def forward_log():
        for line in process.stdout:
            log.write(line);log.flush();print(line,end='',flush=True)
    reader=threading.Thread(target=forward_log);reader.start()
    try:
        result=process.wait(timeout=3900)
    finally:
        if process.poll() is None: process.kill();process.wait()
        reader.join()
assert result == 0, result
report=json.loads(Path('/kaggle/working/training/report.json').read_text())
print('TRAIN_REPORT',{k:v for k,v in report.items() if k!='log'},flush=True)
assert report['selected_gain'] > 0, 'No nonzero candidate met the validation guard; stop before SWE evaluation'
assert report['validation_mean_after'] < report['validation_mean_before']
sys.path.insert(0,'/kaggle/working/scripts/e4b_repair')
from protocol import boundary_positions,protocol_guard
assert protocol_guard(report['protocol_before']['boundary_nll'],report['protocol_after']['boundary_nll'])
adapter=Path('/kaggle/working/training/candidate')
ENCODED={p.name:base64.b64encode(p.read_bytes()).decode() for p in adapter.iterdir()
    if p.name in ('adapter_config.json','adapter_model.safetensors')}
from transformers import AutoTokenizer
tok=AutoTokenizer.from_pretrained(str(MODEL_PATH))
from importlib.util import spec_from_file_location,module_from_spec
spec=spec_from_file_location('train_helpers','/kaggle/working/scripts/train_qlora.py')
helpers=module_from_spec(spec);spec.loader.exec_module(helpers)
PROTOCOL_CASES=[]
for row in sorted((json.loads(l) for l in Path('/kaggle/working/training.jsonl').open()
        if json.loads(l)['split']=='validation'),key=lambda r:r['id'])[:6]:
    ids,flags,truncated=helpers.build_example(tok,row,8192);assert not truncated
    for pos in boundary_positions(ids,tok.convert_tokens_to_ids('<tool_response|>'),tok.convert_tokens_to_ids('<|channel>')):
        if flags[pos]: PROTOCOL_CASES.append({'id':row['id'],'position':pos,'prompt_ids':ids[:pos],'target_id':ids[pos]})
assert PROTOCOL_CASES
'''
    payload = original.cells[5].source.replace('TIME_CAP = 10500','TIME_CAP = 13800')
    payload = payload.replace('TIME_CAP - 1200','TIME_CAP - 1800')
    guard = '''    # The training-mask correction must survive the official serving path.
    import math
    protocol_rows=[]
    for case in PROTOCOL_CASES:
        row={'id':case['id'],'position':case['position'],'logprob':{}}
        for label,model_id in [('base',str(MODEL_PATH)),('zero','zero'),('edited','edited')]:
            result=post('/v1/completions',{'model':model_id,'prompt':case['prompt_ids'],
                'max_tokens':1,'temperature':0,'logprobs':20,'return_tokens_as_token_ids':True,
                'ignore_eos':True,'skip_special_tokens':False})
            lp=result['choices'][0]['logprobs']['top_logprobs'][0]
            row['logprob'][label]=lp.get('token_id:'+str(case['target_id']),-30.0)
        protocol_rows.append(row)
    base_nll=-sum(r['logprob']['base'] for r in protocol_rows)/len(protocol_rows)
    edited_nll=-sum(r['logprob']['edited'] for r in protocol_rows)/len(protocol_rows)
    zero_error=max(abs(r['logprob']['zero']-r['logprob']['base']) for r in protocol_rows)
    max_regression=max(r['logprob']['base']-r['logprob']['edited'] for r in protocol_rows)
    measured={'base_nll':base_nll,'edited_nll':edited_nll,'zero_max_abs_error':zero_error,
        'maximum_regression':max_regression,'rows':protocol_rows}
    wj(OUT/'protocol_serving_guard.json',measured)
    print('PROTOCOL_SERVING_GUARD',{k:v for k,v in measured.items() if k!='rows'},flush=True)
    assert zero_error < 1e-4, 'Zero adapter changed the protocol distribution'
    assert edited_nll <= base_nll+0.1 and max_regression <= 0.5, 'Protocol preservation failed on official vLLM'
    stage = 'paired'
'''
    assert payload.count("    stage = 'paired'\n") == 1
    payload = payload.replace("    stage = 'paired'\n",guard)
    cells=[nbformat.v4.new_markdown_cell('# E4B protocol-preserving weight repair\n\n'
        'Corrected continuation supervision, auxiliary protocol loss, validation-only strength selection, '
        'official-serving protocol guard, and unchanged/edited paired practice evaluation. No public submission.'),
        original.cells[1],original.cells[2],code(setup),code(train),code(payload)]
    out=ROOT/'notebooks/e4b_protocol_repair';out.mkdir(exist_ok=True)
    nbformat.write(nbformat.v4.new_notebook(cells=cells,metadata=original.metadata),out/'experiment.ipynb')
    meta=json.loads((ROOT/'notebooks/e4b_weight_repair/kernel-metadata.json').read_text())
    meta.update(id='mdmobashirrahman/gemma-4-e4b-protocol-repair',title='Gemma 4 E4B Protocol Repair')
    (out/'kernel-metadata.json').write_text(json.dumps(meta,indent=2)+'\n')
    manifest['notebook_sha256']=hashlib.sha256((out/'experiment.ipynb').read_bytes()).hexdigest()
    manifest['maximum_job_seconds']=14400
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    assert (out/'experiment.ipynb').stat().st_size < 1_000_000
    print(out,'restored openers',restored,'bytes',(out/'experiment.ipynb').stat().st_size)


if __name__ == '__main__': main()
