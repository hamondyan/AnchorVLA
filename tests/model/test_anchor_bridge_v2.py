import unittest

import torch

from InternVLA.model.modules.projector.ContactAnchorBridge import ContactAnchorBridgeV2


def make_targets(batch_size):
    return {
        "phase": torch.tensor([0, 2][:batch_size]),
        "distance_to_event": torch.linspace(0.1, 0.2, batch_size),
        "approach_direction": torch.nn.functional.normalize(torch.randn(batch_size, 3), dim=-1),
        "waypoint_delta": torch.randn(batch_size, 3),
        "phase_valid_mask": torch.ones(batch_size, dtype=torch.bool),
        "distance_valid_mask": torch.ones(batch_size, dtype=torch.bool),
        "approach_valid_mask": torch.ones(batch_size, dtype=torch.bool),
        "waypoint_valid_mask": torch.ones(batch_size, dtype=torch.bool),
    }


class ContactAnchorBridgeV2Test(unittest.TestCase):
    def test_contact_query_bridge_outputs_anchor_tokens_and_aux_predictions(self):
        torch.manual_seed(0)
        bridge = ContactAnchorBridgeV2(
            hidden_dim=32,
            state_dim=8,
            num_anchor_queries=5,
            num_layers=2,
            num_heads=4,
            mlp_ratio=2.0,
            dropout=0.0,
            use_dino_cross_attn=False,
            injection_variant="replace",
        )
        qformer_tokens = torch.randn(2, 7, 32)
        state = torch.randn(2, 1, 8)

        anchor_tokens, predictions = bridge(qformer_tokens, state)

        self.assertEqual(anchor_tokens.shape, (2, 5, 32))
        self.assertEqual(predictions["phase_logits"].shape, (2, 4))
        self.assertEqual(predictions["distance"].shape, (2,))
        self.assertEqual(predictions["approach"].shape, (2, 3))
        self.assertEqual(predictions["waypoint_delta"].shape, (2, 3))
        self.assertTrue(torch.all(predictions["distance"] >= 0))
        torch.testing.assert_close(predictions["approach"].norm(dim=-1), torch.ones(2), atol=1e-5, rtol=1e-5)

    def test_masked_aux_loss_is_scalar_and_keeps_zero_count_losses_differentiable(self):
        torch.manual_seed(0)
        bridge = ContactAnchorBridgeV2(
            hidden_dim=32,
            state_dim=8,
            num_anchor_queries=5,
            num_layers=1,
            num_heads=4,
            mlp_ratio=2.0,
            dropout=0.0,
            use_dino_cross_attn=False,
            injection_variant="replace",
        )
        qformer_tokens = torch.randn(2, 7, 32)
        state = torch.randn(2, 8)
        _, predictions = bridge(qformer_tokens, state)
        targets = make_targets(batch_size=2)
        targets["distance_valid_mask"] = torch.zeros(2, dtype=torch.bool)

        losses = bridge.loss(predictions, targets)
        losses["anchor_loss"].backward()

        self.assertEqual(losses["anchor_loss"].ndim, 0)
        self.assertEqual(losses["anchor_distance_valid_count"].item(), 0)
        self.assertTrue(torch.isfinite(losses["anchor_loss"]))

    def test_bridge_dino_cross_attention_requires_dino_context_when_enabled(self):
        bridge = ContactAnchorBridgeV2(
            hidden_dim=32,
            state_dim=8,
            num_anchor_queries=5,
            num_layers=1,
            num_heads=4,
            mlp_ratio=2.0,
            dropout=0.0,
            use_dino_cross_attn=True,
            injection_variant="replace",
        )
        qformer_tokens = torch.randn(2, 7, 32)
        state = torch.randn(2, 8)

        with self.assertRaisesRegex(ValueError, "dino_context"):
            bridge(qformer_tokens, state)

    def test_invalid_state_width_fails_fast(self):
        bridge = ContactAnchorBridgeV2(
            hidden_dim=32,
            state_dim=8,
            num_anchor_queries=5,
            num_layers=1,
            num_heads=4,
            mlp_ratio=2.0,
            dropout=0.0,
            use_dino_cross_attn=False,
            injection_variant="replace",
        )

        with self.assertRaisesRegex(ValueError, "state_dim=8"):
            bridge(torch.randn(2, 7, 32), torch.randn(2, 9))

    def test_invalid_injection_variant_fails_fast(self):
        with self.assertRaisesRegex(ValueError, "injection_variant"):
            ContactAnchorBridgeV2(
                hidden_dim=32,
                state_dim=8,
                num_anchor_queries=5,
                num_layers=1,
                num_heads=4,
                mlp_ratio=2.0,
                dropout=0.0,
                use_dino_cross_attn=False,
                injection_variant="bad_variant",
            )


if __name__ == "__main__":
    unittest.main()
