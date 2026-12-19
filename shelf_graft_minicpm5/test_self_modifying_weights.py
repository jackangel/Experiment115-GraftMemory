"""
CPU-only unit tests for SelfModifyingWeightLayer (no GGUF or GPU required).
Run: python -m unittest shelf_graft_minicpm5.test_self_modifying_weights
"""

import math
import os
import sys
import tempfile
import unittest

import numpy as np
import torch

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_LMSERVER_DIR = os.path.dirname(_THIS_DIR)
if _LMSERVER_DIR not in sys.path:
    sys.path.insert(0, _LMSERVER_DIR)

from shelf_graft_minicpm5.self_modifying_weights import SelfModifyingWeightLayer


class SelfModifyingWeightLayerTests(unittest.TestCase):
    def test_no_lora_attributes(self):
        layer = SelfModifyingWeightLayer(n_embd=32, n_vocab=64, d_fast=16, device="cpu")
        self.assertFalse(hasattr(layer, "lora_A"))
        self.assertFalse(hasattr(layer, "lora_B"))
        for name, _ in layer.named_parameters():
            self.assertNotIn("lora", name.lower())
        for name, _ in layer.named_modules():
            self.assertNotIn("lora", name.lower())

    def test_initial_forward_logit_delta_near_zero_and_bounded(self):
        torch.manual_seed(42)
        layer = SelfModifyingWeightLayer(
            n_embd=32,
            n_vocab=64,
            d_fast=16,
            max_delta_logit=5.0,
            device="cpu",
        )
        h_1d = np.random.default_rng(7).normal(size=(32,)).astype(np.float32)
        delta_1d = layer.forward_logit_delta(h_1d)
        self.assertEqual(tuple(delta_1d.shape), (64,))
        self.assertTrue(torch.all(torch.isfinite(delta_1d)))
        self.assertTrue(torch.all(torch.abs(delta_1d) <= 5.0))
        self.assertLess(float(delta_1d.abs().max().item()), 0.05)

        h_2d = torch.randn(4, 32)
        delta_2d = layer.forward_logit_delta(h_2d)
        self.assertEqual(tuple(delta_2d.shape), (4, 64))
        self.assertTrue(torch.all(torch.abs(delta_2d) <= 5.0))
        self.assertLess(float(delta_2d.abs().max().item()), 0.05)

    def test_train_step_decreases_loss_with_finite_bounded_anchors(self):
        torch.manual_seed(123)
        layer = SelfModifyingWeightLayer(
            n_embd=32,
            n_vocab=64,
            d_fast=16,
            max_delta_logit=5.0,
            kl_weight=0.1,
            l2_weight=1e-3,
            lr=5e-2,
            device="cpu",
        )
        h = torch.randn(1, 32)
        scores_base = torch.zeros(1, 64)
        target_token_id = 7

        m1 = layer.train_step(
            hidden_state=h,
            target_token_id=target_token_id,
            scores_base=scores_base,
            steps=1,
            lr=5e-2,
        )
        m_later = layer.train_step(
            hidden_state=h,
            target_token_id=target_token_id,
            scores_base=scores_base,
            steps=10,
            lr=5e-2,
        )

        self.assertEqual(layer.step_count, 11)
        self.assertLess(m_later["ce_loss"], m1["ce_loss"])
        self.assertLess(m_later["loss"], m1["loss"])

        for key in ("loss", "ce_loss", "kl_loss", "l2_loss"):
            self.assertTrue(math.isfinite(m_later[key]), f"{key} must be finite")
        self.assertGreaterEqual(m_later["kl_loss"], 0.0)
        self.assertGreaterEqual(m_later["l2_loss"], 0.0)
        self.assertLess(m_later["kl_loss"], 10.0)
        self.assertLess(m_later["l2_loss"], 100.0)

        with torch.no_grad():
            delta_after = layer.forward_logit_delta(h)
            self.assertGreater(float(delta_after[0, target_token_id].item()), 0.0)

    def test_save_and_load_round_trip(self):
        torch.manual_seed(99)
        with tempfile.TemporaryDirectory() as tmpdir:
            pt_path = os.path.join(tmpdir, "self_modified_weights.pt")
            layer1 = SelfModifyingWeightLayer(
                n_embd=24, n_vocab=48, d_fast=12, lr=3e-2, device="cpu"
            )
            h = torch.randn(1, 24)
            layer1.train_step(hidden_state=h, target_token_id=5, steps=4, lr=3e-2)
            saved_path = layer1.save(pt_path, metadata={"source": "unit_test"})
            self.assertEqual(saved_path, pt_path)
            self.assertTrue(os.path.exists(pt_path))

            layer2 = SelfModifyingWeightLayer(
                n_embd=24, n_vocab=48, d_fast=12, lr=3e-2, device="cpu"
            )
            self.assertTrue(layer2.load(pt_path))
            self.assertEqual(layer2.step_count, layer1.step_count)

            params2 = dict(layer2.named_parameters())
            for name, p1 in layer1.named_parameters():
                self.assertTrue(
                    torch.allclose(p1, params2[name]),
                    f"Parameter mismatch after load: {name}",
                )

            with torch.no_grad():
                self.assertTrue(
                    torch.allclose(
                        layer1.forward_logit_delta(h),
                        layer2.forward_logit_delta(h),
                    )
                )

    def test_snapshot_train_step_and_rollback_restores_exact_weights(self):
        torch.manual_seed(77)
        with tempfile.TemporaryDirectory() as tmpdir:
            weights_path = os.path.join(tmpdir, "weights.pt")
            snap_dir = os.path.join(tmpdir, "snapshots")
            layer = SelfModifyingWeightLayer(
                n_embd=24,
                n_vocab=48,
                d_fast=12,
                lr=5e-2,
                device="cpu",
                weights_path=weights_path,
                snapshots_dir=snap_dir,
            )
            h = torch.randn(1, 24)
            layer.train_step(hidden_state=h, target_token_id=3, steps=2, lr=5e-2)

            snap_id = layer.create_snapshot(label="pre_step")
            pre_snap = {
                name: param.detach().clone()
                for name, param in layer.named_parameters()
            }

            layer.train_step(hidden_state=h, target_token_id=19, steps=5, lr=5e-2)
            self.assertEqual(layer.step_count, 7)

            any_changed = any(
                not torch.allclose(param, pre_snap[name])
                for name, param in layer.named_parameters()
            )
            self.assertTrue(any_changed, "train_step must modify weights")

            res = layer.rollback(snapshot_id=snap_id)
            self.assertEqual(res["snapshot_id"], snap_id)
            self.assertEqual(res["step_count"], 2)
            self.assertEqual(layer.step_count, 2)

            for name, param in layer.named_parameters():
                self.assertTrue(
                    torch.allclose(param, pre_snap[name]),
                    f"Parameter {name} did not match pre-snapshot weights after rollback",
                )


if __name__ == "__main__":
    unittest.main()
