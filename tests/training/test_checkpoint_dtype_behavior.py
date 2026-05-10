import unittest

import torch

from InternVLA.training.precision_utils import assert_main_module_dtypes


class ToyM1Like(torch.nn.Module):
    def __init__(self, dtype):
        super().__init__()
        self.qwen_vl_interface = torch.nn.Linear(2, 2).to(dtype=dtype)
        self.dino_encoder = torch.nn.Linear(2, 2).to(dtype=dtype)
        self.layer_qformer = torch.nn.Linear(2, 2).to(dtype=dtype)
        self.action_model = torch.nn.Linear(2, 2).to(dtype=dtype)


class CheckpointDtypeBehaviorTest(unittest.TestCase):
    def test_bf16_main_modules_produce_bf16_state_dict(self):
        model = ToyM1Like(torch.bfloat16)

        assert_main_module_dtypes(model, "bf16")
        dtypes = {tensor.dtype for tensor in model.state_dict().values() if torch.is_floating_point(tensor)}

        self.assertEqual(dtypes, {torch.bfloat16})

    def test_fp32_main_modules_produce_fp32_state_dict(self):
        model = ToyM1Like(torch.float32)

        assert_main_module_dtypes(model, "no")
        dtypes = {tensor.dtype for tensor in model.state_dict().values() if torch.is_floating_point(tensor)}

        self.assertEqual(dtypes, {torch.float32})


if __name__ == "__main__":
    unittest.main()
