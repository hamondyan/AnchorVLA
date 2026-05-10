import unittest

from InternVLA.model.framework.load_plan import build_checkpoint_load_plan


class CheckpointLoadPlanTest(unittest.TestCase):
    def test_without_checkpoint_keeps_base_pretrained_initialization(self):
        plan = build_checkpoint_load_plan(pretrained_checkpoint=None)

        self.assertFalse(plan.skip_qwen_base)
        self.assertFalse(plan.skip_dino_base)

    def test_full_checkpoint_skips_redundant_qwen_and_dino_base_weights(self):
        plan = build_checkpoint_load_plan(
            pretrained_checkpoint="policy.pt",
            reload_modules=None,
            full_checkpoint=True,
        )

        self.assertTrue(plan.skip_qwen_base)
        self.assertTrue(plan.skip_dino_base)

    def test_partial_reload_of_action_modules_does_not_skip_qwen_or_dino(self):
        plan = build_checkpoint_load_plan(
            pretrained_checkpoint="policy.pt",
            reload_modules="action_model,layer_qformer",
        )

        self.assertFalse(plan.skip_qwen_base)
        self.assertFalse(plan.skip_dino_base)

    def test_partial_reload_of_qwen_submodule_does_not_skip_full_qwen(self):
        plan = build_checkpoint_load_plan(
            pretrained_checkpoint="policy.pt",
            reload_modules="qwen_vl_interface.model.visual",
        )

        self.assertFalse(plan.skip_qwen_base)
        self.assertFalse(plan.skip_dino_base)

    def test_partial_reload_skips_only_complete_backbone_modules(self):
        plan = build_checkpoint_load_plan(
            pretrained_checkpoint="policy.pt",
            reload_modules="qwen_vl_interface.model,dino_encoder.body",
        )

        self.assertTrue(plan.skip_qwen_base)
        self.assertTrue(plan.skip_dino_base)


if __name__ == "__main__":
    unittest.main()
