"""CPU checks for mathematical orientation, real PEFT reload, and evaluation gates.

Run with .venv-train/bin/python -m unittest discover -s scripts -p test_weight_space_e2b.py -v
Tiny random Gemma is a plumbing test, never an E2B performance measurement.
"""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
from safetensors.torch import load_file, save_file
from weight_space_e2b import projection_factors, export_projection, read_qat_linear, paired_summary

torch.set_num_threads(2)


class WeightSpaceTests(unittest.TestCase):
    def test_non_square_mask_and_nonunit_scaling(self):
        g = torch.Generator().manual_seed(19)
        w, u, x = torch.randn(11, 17, generator=g), torch.randn(11, generator=g), torch.randn(4, 17, generator=g)
        mask = torch.arange(17) % 3 == 0
        a, b, unit = projection_factors(w, u, mask, .7, alpha=3)
        expected = -.7 * (x[:, mask] @ w[:, mask].T @ unit)[:, None] * unit[None, :]
        actual = 3 * (x @ a.T) @ b.T
        torch.testing.assert_close(actual, expected, rtol=2e-6, atol=2e-6)
        self.assertEqual(torch.count_nonzero(a[:, ~mask]), 0)
        with self.assertRaises(AssertionError):
            projection_factors(w.T, u, mask, .7)
        with self.assertRaises(AssertionError):
            projection_factors(w, torch.zeros_like(u), mask, .7)

    def test_qat_signed_nibbles_and_group_scales(self):
        # Hand-packed fixture independently specifies values on both sides of zero.
        module = 'model.language_model.layers.0.mlp.down_proj'
        signed = torch.tensor([[-8, -7, -1, 0, 1, 2, 6, 7, 3]], dtype=torch.int64)
        unsigned = torch.nn.functional.pad(signed + 8, (0, 7))
        packed = sum(unsigned[:, i::8] << (4 * i) for i in range(8)).int()
        scales = torch.tensor([[.25, 2., .5]])
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            (p / 'config.json').write_text(json.dumps({'quantization_config': {
                'format': 'pack-quantized', 'config_groups': {'g': {'weights': {
                    'num_bits': 4, 'symmetric': True, 'strategy': 'group', 'group_size': 4}}}}}))
            save_file({module + '.weight_packed': packed, module + '.weight_shape': torch.tensor([1, 9]),
                       module + '.weight_scale': scales}, str(p / 'model.safetensors'))
            actual = read_qat_linear(p, module)
            expected = signed * scales.repeat_interleave(4, dim=1)[:, :9]
            torch.testing.assert_close(actual, expected.float(), rtol=0, atol=0)

    def test_actual_gemma_peft_reload_output_and_reversal(self):
        from transformers import Gemma4Config, Gemma4TextConfig, Gemma4ForConditionalGeneration
        from peft import PeftModel
        torch.manual_seed(42)
        text = Gemma4TextConfig(vocab_size=64, vocab_size_per_layer_input=64, hidden_size=32,
            intermediate_size=48, num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1,
            head_dim=16, global_head_dim=16, hidden_size_per_layer_input=8, num_kv_shared_layers=0,
            layer_types=['sliding_attention', 'full_attention'], max_position_embeddings=128,
            sliding_window=32, use_double_wide_mlp=False)
        model = Gemma4ForConditionalGeneration(Gemma4Config(text_config=text)).eval()
        model.requires_grad_(False)
        module = 'model.language_model.layers.0.mlp.down_proj'
        w = model.get_submodule(module).weight.detach().clone()
        mask = torch.arange(w.shape[1]) % 2 == 0
        u = torch.randn(w.shape[0])
        tokens = torch.tensor([[2, 9, 12, 15]])
        x = torch.randn(3, w.shape[1])
        # This environment pins torchao 0.13 for Torch 2.6/Unsloth. PEFT 0.21
        # probes torchao >=0.16 even for ordinary nn.Linear; bypass only that
        # optional dispatcher in this unquantized CPU fixture. No env mutation.
        with torch.inference_mode(), tempfile.TemporaryDirectory() as td, patch(
                'peft.tuners.lora.torchao.is_torchao_available', return_value=False):
            base_logits = model(tokens).logits.clone()
            base_output = model.get_submodule(module)(x).clone()
            metas = {}
            for name, strength in [('zero', 0), ('edited', 1.5)]:
                metas[name] = export_projection(Path(td) / name, module, w, u, mask, strength,
                    base_id='tiny-random-gemma-plumbing-only', evidence='CPU serialization test', alpha=3,
                    purpose='zero_control' if not strength else 'transport_control')
            zero = PeftModel.from_pretrained(copy.deepcopy(model), Path(td) / 'zero').eval()
            torch.testing.assert_close(zero(tokens).logits, base_logits, rtol=0, atol=0)
            peft = PeftModel.from_pretrained(copy.deepcopy(model), Path(td) / 'edited').eval()
            layer = peft.get_base_model().get_submodule(module)
            a, b, _ = projection_factors(w, u, mask, 1.5, alpha=3)
            expected = base_output + 3 * (x @ a.T) @ b.T
            torch.testing.assert_close(layer(x), expected, rtol=2e-6, atol=2e-6)
            changed = peft(tokens).logits
            self.assertTrue(torch.isfinite(changed).all())
            self.assertGreater(float((changed - base_logits).abs().max()), 1e-6)
            with peft.disable_adapter():
                torch.testing.assert_close(peft(tokens).logits, base_logits, rtol=0, atol=0)
            # Reload through PEFT's own serializer as a second independent check.
            peft.save_pretrained(Path(td) / 'resaved')
            reloaded = PeftModel.from_pretrained(copy.deepcopy(model), Path(td) / 'resaved').eval()
            torch.testing.assert_close(reloaded(tokens).logits, changed, rtol=0, atol=0)
            self.assertLess(metas['edited']['bf16_factor_relative_error'], .01)
            self.assertTrue(torch.equal(model.get_submodule(module).weight, w))
            with self.assertRaises(AssertionError):
                export_projection(Path(td) / 'edited', module, w, u, mask, 1., base_id='x', evidence='x')

    def test_fixed_denominator_errors_and_paired_regressions(self):
        rows = []
        for task, repo, a, b in [('a', 'r1', False, True), ('b', 'r1', True, False), ('c', 'r2', True, True)]:
            rows += [{'kind': 'inference', 'task_id': task, 'repo': repo, 'arm': arm, 'resolved': resolved}
                     for arm, resolved in [('unchanged', a), ('edited', b)]]
        report = paired_summary(rows, ['a', 'b', 'c'])
        self.assertEqual((report['paired_wins'], report['paired_losses']), (1, 1))
        self.assertEqual(report['absolute_difference_pp'], 0)
        self.assertEqual(report['repository_mean_difference_95pct_hoeffding_pp'], [-100, 100])
        rows[-1]['infrastructure_error'] = True
        self.assertIsNone(paired_summary(rows, ['a', 'b', 'c'])['absolute_difference_pp'])
        self.assertIsNone(paired_summary(rows[:-1], ['a', 'b', 'c'])['edited_resolution'])
        with self.assertRaises(AssertionError):
            paired_summary(rows + [rows[0]], ['a', 'b', 'c'])


if __name__ == '__main__':
    unittest.main()
