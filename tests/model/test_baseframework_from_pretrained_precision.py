import unittest
from unittest.mock import patch

import torch
from omegaconf import OmegaConf

from InternVLA.model.framework.base_framework import baseframework


class DummyFramework(baseframework):
    def __init__(self, config=None, **kwargs):
        super().__init__()
        self.config = config
        self.qwen_vl_interface = torch.nn.Linear(2, 2)
        self.dino_encoder = torch.nn.Linear(2, 2)
        self.layer_qformer = torch.nn.Linear(2, 2)
        self.action_model = torch.nn.Linear(2, 2)


class BaseFrameworkFromPretrainedPrecisionTest(unittest.TestCase):
    def _run_case(self, mixed_precision):
        cfg = OmegaConf.create({"trainer": {"mixed_precision": mixed_precision}})
        reference_state_dict = DummyFramework(config=cfg).state_dict()

        with (
            patch("InternVLA.model.framework.base_framework.read_mode_config", return_value=({"trainer": {"mixed_precision": mixed_precision}}, {})),
            patch("InternVLA.model.framework.base_framework.load_checkpoint_state_dict", return_value=reference_state_dict),
        ):
            model = DummyFramework.from_pretrained("ignored.pt")

        return model

    def test_from_pretrained_casts_loaded_weights_to_bf16(self):
        model = self._run_case("bf16")

        self.assertEqual({param.dtype for param in model.parameters() if torch.is_floating_point(param)}, {torch.bfloat16})

    def test_from_pretrained_casts_loaded_weights_to_fp32(self):
        model = self._run_case("no")

        self.assertEqual({param.dtype for param in model.parameters() if torch.is_floating_point(param)}, {torch.float32})


if __name__ == "__main__":
    unittest.main()
