import copy
import json
import os
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'scripts'), str(Path(__file__).resolve().parent)]
from protocol import THOUGHT_OPEN, restore_thought_spans, boundary_positions, protocol_guard


class ProtocolTest(unittest.TestCase):
    def test_existing_spans_restore_only_missing_prefix(self):
        text = 'context<tool_response|>' + THOUGHT_OPEN + 'Reason<turn|>'
        start = text.index('Reason')
        row = {'id':'x', 'text':text, 'train_spans':[[start,len(text)]]}
        fixed, count = restore_thought_spans(row)
        self.assertEqual(count, 1)
        self.assertEqual(fixed['train_spans'][0][0], text.index(THOUGHT_OPEN))
        self.assertEqual(row['train_spans'][0][0], start)
        again, count2 = restore_thought_spans(fixed)
        self.assertEqual(count2, 0)
        self.assertEqual(again, fixed)

    def test_rejected_unit_stays_masked(self):
        row = {'id':'x','text':'<tool_response|>'+THOUGHT_OPEN+'Bad action', 'train_spans':[]}
        fixed, count = restore_thought_spans(row)
        self.assertEqual(fixed['train_spans'], [])
        self.assertEqual(count, 0)

    def test_guard_rejects_an_average_hidden_by_other_improvements(self):
        self.assertFalse(protocol_guard([0.01]*10, [0.5]+[0.0]*9))
        self.assertTrue(protocol_guard([0.01,0.02], [0.03,0.04]))
        self.assertFalse(protocol_guard([], []))

    def test_boundary_indices_predict_the_channel_token(self):
        self.assertEqual(boundary_positions([2,10,20,7,10,20,1],10,20), [2,5])

    def test_native_template_requires_a_generated_thought_opener(self):
        from transformers import AutoTokenizer
        from build_sft_v1 import train_spans
        model = Path(os.environ.get('E4B_TEST_MODEL', ROOT / 'models/opus_ws/e4b_qat_v2'))
        tok = AutoTokenizer.from_pretrained(model)
        tools = [{'type':'function','function':{'name':'read_file','description':'Read code',
            'parameters':{'type':'object','properties':{'filepath':{'type':'string'},'start_line':{'type':'integer'}},'required':['filepath']}}}]
        messages = [{'role':'system','content':'Fix the issue.'}, {'role':'user','content':'Fix add().'},
            {'role':'assistant','content':'','reasoning_content':'Read the code.',
             'tool_calls':[{'id':'c1','type':'function','function':{'name':'read_file','arguments':{'filepath':'x.py'}}}]},
            {'role':'tool','tool_call_id':'c1','content':json.dumps({'status':'ok','content':'def add(a,b): return a-b'})},
            {'role':'assistant','content':'','reasoning_content':'Check the surrounding code.',
             'tool_calls':[{'id':'c2','type':'function','function':{'name':'read_file','arguments':{'filepath':'x.py','start_line':1}}}]},
            {'role':'tool','tool_call_id':'c2','content':json.dumps({'status':'ok','content':'def add(a,b): return a-b'})},
            {'role':'assistant','content':'Use addition.'}]
        prompt = tok.apply_chat_template(messages[:4], tools=tools, tokenize=False,
            add_generation_prompt=True, enable_thinking=True)
        full = tok.apply_chat_template(messages, tools=tools, tokenize=False, enable_thinking=True)
        self.assertTrue(full.startswith(prompt))
        self.assertTrue(full[len(prompt):].startswith(THOUGHT_OPEN))
        spans = train_spans(full,messages,set())
        self.assertTrue(any(a<=len(prompt)<b for a,b in spans))
        rejected = train_spans(full,messages,{4})
        self.assertFalse(any(a<=len(prompt)<b for a,b in rejected))
        # Migrating saved old spans is identical to rebuilding the corrected spans.
        old = copy.deepcopy(spans)
        for span in old:
            if span[0] == len(prompt): span[0] += len(THOUGHT_OPEN)
        fixed, count = restore_thought_spans({'id':'fixture','text':full,'train_spans':old})
        self.assertEqual(count, 1)
        self.assertEqual(fixed['train_spans'], spans)
        from train_qlora import build_example
        ids, flags, truncated = build_example(tok,{'text':full,'train_spans':spans},8192)
        old_ids, old_flags, _ = build_example(tok,{'text':full,'train_spans':old},8192)
        self.assertFalse(truncated)
        self.assertEqual(ids,old_ids)
        positions=boundary_positions(ids,tok.convert_tokens_to_ids('<tool_response|>'),tok.convert_tokens_to_ids('<|channel>'))
        self.assertTrue(positions)
        self.assertTrue(all(flags[p] and not old_flags[p] for p in positions))


if __name__ == '__main__': unittest.main()
