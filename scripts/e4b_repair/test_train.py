"""Validate exact frozen-head gradients and small-model LoRA training."""
import sys
import unittest
from pathlib import Path
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train import FrozenHeadCE


class FrozenHeadTest(unittest.TestCase):
    def test_loss_and_gradient_match_full_vocab(self):
        for cap in (None, 3.0):
            torch.manual_seed(7)
            h = torch.randn(19, 13, requires_grad=True)
            w = torch.randn(101, 13)
            target = torch.randint(0, 101, (19,))
            z = F.linear(h, w)
            if cap:
                z = torch.tanh(z / cap) * cap
            expected = F.cross_entropy(z, target)
            expected_grad, = torch.autograd.grad(expected, h)
            actual = FrozenHeadCE.apply(h, target, w, cap, 4)
            actual_grad, = torch.autograd.grad(actual, h)
            torch.testing.assert_close(actual, expected)
            torch.testing.assert_close(actual_grad, expected_grad)

    def test_upstream_scaling_and_short_last_chunk(self):
        torch.manual_seed(3)
        h = torch.randn(5, 7, requires_grad=True)
        w = torch.randn(31, 7)
        target = torch.randint(0, 31, (5,))
        expected, = torch.autograd.grad(0.3 * F.cross_entropy(h @ w.T, target), h)
        actual, = torch.autograd.grad(0.3 * FrozenHeadCE.apply(h, target, w, None, 3), h)
        torch.testing.assert_close(actual, expected)

    def test_frozen_head_required(self):
        with self.assertRaises(ValueError):
            FrozenHeadCE.apply(torch.randn(2, 3), torch.tensor([0, 1]),
                               torch.randn(5, 3, requires_grad=True), None, 2)

    def test_protocol_objective_matches_explicit_token_gradients(self):
        from types import SimpleNamespace
        from train import loss_for
        torch.manual_seed(21)
        hidden = torch.randn(1, 7, 9, requires_grad=True)
        head = torch.nn.Linear(9, 41, bias=False)
        head.weight.requires_grad_(False)
        model = SimpleNamespace(model=lambda **kw: SimpleNamespace(last_hidden_state=hidden),
                                lm_head=head, config=SimpleNamespace(final_logit_softcapping=3.0))
        ex = {'ids':[2,4,6,8,10,12,1], 'positions':[2,3,4,5,6], 'protocol_positions':[3,5]}
        actual = loss_for(model,ex,'cpu',protocol_weight=1.0)
        ids = torch.tensor(ex['ids']); positions = torch.tensor(ex['positions']); bp = torch.tensor(ex['protocol_positions'])
        z = torch.tanh(head(hidden[0])/3.0)*3.0
        expected = F.cross_entropy(z[positions-1],ids[positions]) + F.cross_entropy(z[bp-1],ids[bp])
        ga, = torch.autograd.grad(actual,hidden)
        ge, = torch.autograd.grad(expected,hidden)
        torch.testing.assert_close(actual,expected)
        torch.testing.assert_close(ga,ge)

    def test_real_decoder_checkpointed_lora_updates(self):
        from transformers import Gemma4ForCausalLM, Gemma4TextConfig
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        from train_qlora import attach_lora
        from train import loss_for
        cfg = Gemma4TextConfig(vocab_size=101, vocab_size_per_layer_input=101,
            hidden_size=32, intermediate_size=64, num_hidden_layers=6,
            num_attention_heads=2, num_key_value_heads=1, head_dim=16, global_head_dim=16,
            hidden_size_per_layer_input=8, num_kv_shared_layers=2,
            layer_types=['sliding_attention', 'sliding_attention', 'full_attention',
                         'full_attention', 'sliding_attention', 'full_attention'])
        torch.manual_seed(17)
        model = Gemma4ForCausalLM(cfg)
        for param in model.parameters(): param.requires_grad_(False)
        modules = attach_lora(model, 2, 2, 0.0)
        params = [p for m in modules.values() for p in (m.A, m.B)]
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
        model.train()
        example = {'ids': [2, 12, 13, 14, 15, 16, 1], 'positions': [3, 4, 5, 6]}
        opt = torch.optim.SGD(params, lr=0.1)
        before = float(loss_for(model, example, 'cpu').detach())
        loss_for(model, example, 'cpu').backward()
        self.assertTrue(all(p.grad is None or torch.isfinite(p.grad).all() for p in params))
        self.assertTrue(any(m.B.grad is not None and m.B.grad.norm() > 0 for m in modules.values()))
        opt.step()
        after = float(loss_for(model, example, 'cpu').detach())
        self.assertLess(after, before)

    def test_shared_kv_checkpoint_gradients_match_plain_forward(self):
        import copy
        from transformers import Gemma4ForCausalLM, Gemma4TextConfig
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        from train_qlora import attach_lora
        from train import loss_for
        cfg = Gemma4TextConfig(vocab_size=101, vocab_size_per_layer_input=101,
            hidden_size=32, intermediate_size=64, num_hidden_layers=6,
            num_attention_heads=2, num_key_value_heads=1, head_dim=16, global_head_dim=16,
            hidden_size_per_layer_input=8, num_kv_shared_layers=2,
            layer_types=['sliding_attention', 'sliding_attention', 'full_attention',
                         'full_attention', 'sliding_attention', 'full_attention'])
        torch.manual_seed(18)
        plain = Gemma4ForCausalLM(cfg)
        for param in plain.parameters(): param.requires_grad_(False)
        for module in attach_lora(plain, 2, 2, 0.0).values():
            torch.nn.init.normal_(module.B, std=0.01)
        checkpointed = copy.deepcopy(plain)
        checkpointed.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
        plain.train(); checkpointed.train()
        example = {'ids': [2, 12, 13, 14, 15, 16, 1], 'positions': [3, 4, 5, 6]}
        a = loss_for(plain, example, 'cpu'); b = loss_for(checkpointed, example, 'cpu')
        torch.testing.assert_close(a, b)
        a.backward(); b.backward()
        for (name, pa), (name2, pb) in zip(plain.named_parameters(), checkpointed.named_parameters(), strict=True):
            self.assertEqual(name, name2)
            if pa.grad is None:
                self.assertIsNone(pb.grad)
            else:
                torch.testing.assert_close(pa.grad, pb.grad, msg=name)


if __name__ == "__main__":
    unittest.main()
