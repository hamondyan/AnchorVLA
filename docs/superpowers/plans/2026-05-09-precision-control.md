# Precision Control Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make `trainer.mixed_precision` the single source of truth for Accelerate, DeepSpeed, model dtype checks, autocast, and checkpoint dtype.

**Architecture:** Add one focused precision utility module used by training, model loading, and tests. Let `Accelerator(mixed_precision=cfg.trainer.mixed_precision)` drive DeepSpeedPlugin precision, then verify the final DeepSpeed state and module parameter dtypes after `accelerator.prepare()`.

**Tech Stack:** Python, PyTorch, Accelerate, DeepSpeed config YAML, OmegaConf, shell launch scripts, pytest/unittest.

---

## File Map

- Create `InternVLA/training/precision_utils.py`: precision parsing, dtype mapping, autocast kwargs, DeepSpeed consistency check, module dtype summary, fail-fast module dtype validation.
- Modify `InternVLA/training/accelerator_utils.py`: read `trainer.mixed_precision`, pass it to `Accelerator`, and print the resolved state.
- Modify `InternVLA/training/train_internvla.py`: use precision helpers for training autocast, add post-prepare dtype self-check, log mixed precision.
- Modify `InternVLA/training/train_internvla_cotrain.py`: same as single VLA training script, including both VLA and VLM forward paths.
- Modify `InternVLA/model/framework/M1.py`: remove hardcoded bf16/fp32 autocast in training forward, use fp32 island only for diffusion loss, keep inference autocast helper-derived.
- Modify `InternVLA/model/modules/vlm/QWen2_5.py`: infer dtype from `trainer.mixed_precision`, remove `enable_mixed_precision_training` dependency, fix `generate()`.
- Modify all files under `InternVLA/config/training/*.yaml` and `InternVLA/config/training/phase2/*.yaml`: add `mixed_precision: bf16` and `diffusion_loss_dtype: fp32`.
- Create `InternVLA/config/deepseeds/zero1_bf16.yaml`, `zero2_bf16.yaml`, `zero3_bf16.yaml`, `zero2_fp32.yaml`, and `README.md`.
- Modify old DeepSpeed files under `InternVLA/config/deepseeds/`: mark deprecated without removing them.
- Modify `scripts/run_scripts/run_libero_train.sh`, `run_libero_train_from_rt1_bridge.sh`, and `run_lerobot_datasets_cotrainvl.sh`: use `DS_CONFIG` env var with default `zero2_bf16.yaml`.
- Modify `tests/training/test_gradient_accumulation_config.py`: replace brittle string tests with behavior tests for accelerator precision and config files.
- Create `tests/training/test_precision_utils.py`: unit tests for precision parsing, DeepSpeed consistency, dtype summaries, and fail-fast behavior.
- Create or extend `tests/model/test_qwen_precision.py`: test dtype helper and `generate()` behavior without loading real Qwen weights.
- Create `tests/training/test_run_scripts_precision.py`: dry-run script assertions.
- Update `docs/update/model_loading_optimization.md` if Qwen dtype behavior changes from the current text.
- Update `AGENTS.md` Memory only after verified implementation if there is a durable new rule.

Because `.gitignore` ignores `tests/`, `docs/`, `scripts/`, `InternVLA/config/deepseeds/*`, and `AGENTS.md`, final staging must use `git add -f` for new/modified ignored files that should be versioned.

## Task 1: Precision Utility Tests

**Files:**
- Create: `tests/training/test_precision_utils.py`
- Create later: `InternVLA/training/precision_utils.py`

- [ ] **Step 1: Write failing tests for precision parsing and dtype mapping**

Create `tests/training/test_precision_utils.py` with:

```python
import unittest
from types import SimpleNamespace

import torch

from InternVLA.training.precision_utils import (
    get_autocast_kwargs,
    get_mixed_precision,
    get_precision_dtype,
)


class PrecisionParsingTest(unittest.TestCase):
    def test_default_mixed_precision_is_bf16(self):
        cfg = SimpleNamespace(trainer=SimpleNamespace())

        self.assertEqual(get_mixed_precision(cfg), "bf16")

    def test_supported_precision_maps_to_torch_dtype(self):
        self.assertIs(get_precision_dtype("bf16"), torch.bfloat16)
        self.assertIs(get_precision_dtype("fp16"), torch.float16)
        self.assertIs(get_precision_dtype("no"), torch.float32)

    def test_invalid_precision_fails_fast(self):
        cfg = SimpleNamespace(trainer=SimpleNamespace(mixed_precision="fp8"))

        with self.assertRaisesRegex(ValueError, "trainer.mixed_precision"):
            get_mixed_precision(cfg)

    def test_autocast_kwargs_follow_precision(self):
        self.assertEqual(get_autocast_kwargs("bf16"), {"enabled": True, "dtype": torch.bfloat16})
        self.assertEqual(get_autocast_kwargs("fp16"), {"enabled": True, "dtype": torch.float16})
        self.assertEqual(get_autocast_kwargs("no"), {"enabled": False, "dtype": torch.float32})


if __name__ == "__main__":
    unittest.main()
```

- [ ] **Step 2: Run tests and verify they fail because module is missing**

Run:

```bash
/remote-home/share/chenglong/conda/bin/conda run -n internvla-m1-xformers python -m pytest tests/training/test_precision_utils.py -q
```

Expected: FAIL with `ModuleNotFoundError: No module named 'InternVLA.training.precision_utils'`.

- [ ] **Step 3: Implement minimal parsing helper**

Create `InternVLA/training/precision_utils.py` with:

```python
from collections import Counter
from contextlib import nullcontext
from typing import Iterable

import torch


VALID_MIXED_PRECISIONS = {"bf16", "fp16", "no"}
VALID_DIFFUSION_LOSS_DTYPES = {"fp32", "bf16"}


def get_mixed_precision(cfg) -> str:
    trainer = getattr(cfg, "trainer", None)
    mixed_precision = "bf16"
    if trainer is not None:
        mixed_precision = trainer.get("mixed_precision", "bf16") if hasattr(trainer, "get") else getattr(trainer, "mixed_precision", "bf16")
    mixed_precision = str(mixed_precision).lower()
    if mixed_precision not in VALID_MIXED_PRECISIONS:
        raise ValueError("trainer.mixed_precision must be one of {'bf16', 'fp16', 'no'}")
    return mixed_precision


def get_diffusion_loss_dtype(cfg) -> str:
    trainer = getattr(cfg, "trainer", None)
    loss_dtype = "fp32"
    if trainer is not None:
        loss_dtype = trainer.get("diffusion_loss_dtype", "fp32") if hasattr(trainer, "get") else getattr(trainer, "diffusion_loss_dtype", "fp32")
    loss_dtype = str(loss_dtype).lower()
    if loss_dtype not in VALID_DIFFUSION_LOSS_DTYPES:
        raise ValueError("trainer.diffusion_loss_dtype must be one of {'fp32', 'bf16'}")
    return loss_dtype


def get_precision_dtype(mixed_precision: str) -> torch.dtype:
    mixed_precision = str(mixed_precision).lower()
    if mixed_precision == "bf16":
        return torch.bfloat16
    if mixed_precision == "fp16":
        return torch.float16
    if mixed_precision == "no":
        return torch.float32
    raise ValueError("mixed_precision must be one of {'bf16', 'fp16', 'no'}")


def get_autocast_kwargs(mixed_precision: str) -> dict:
    dtype = get_precision_dtype(mixed_precision)
    return {
        "enabled": mixed_precision != "no",
        "dtype": dtype,
    }
```

- [ ] **Step 4: Run tests and verify they pass**

Run:

```bash
/remote-home/share/chenglong/conda/bin/conda run -n internvla-m1-xformers python -m pytest tests/training/test_precision_utils.py -q
```

Expected: PASS.

## Task 2: DeepSpeed Consistency and Dtype Self-Check Tests

**Files:**
- Modify: `tests/training/test_precision_utils.py`
- Modify later: `InternVLA/training/precision_utils.py`

- [ ] **Step 1: Add failing tests for DeepSpeed precision checks and module dtype summaries**

Append to `tests/training/test_precision_utils.py`:

```python
from InternVLA.training.precision_utils import (
    assert_deepspeed_precision_matches,
    assert_main_module_dtypes,
    summarize_module_parameter_dtypes,
)


class PrecisionSelfCheckTest(unittest.TestCase):
    def test_deepspeed_precision_match_accepts_expected_state(self):
        accelerator = SimpleNamespace(mixed_precision="bf16")
        assert_deepspeed_precision_matches("bf16", accelerator)

    def test_deepspeed_precision_mismatch_fails_fast(self):
        accelerator = SimpleNamespace(mixed_precision="no")

        with self.assertRaisesRegex(RuntimeError, "DeepSpeed precision mismatch"):
            assert_deepspeed_precision_matches("bf16", accelerator)

    def test_summarize_module_parameter_dtypes_counts_parameters(self):
        module = torch.nn.Sequential(
            torch.nn.Linear(2, 2).to(dtype=torch.bfloat16),
            torch.nn.Linear(2, 1).to(dtype=torch.bfloat16),
        )

        summary = summarize_module_parameter_dtypes(module)

        self.assertEqual(summary, {"torch.bfloat16": 4})

    def test_bf16_self_check_rejects_fp32_main_module(self):
        model = SimpleNamespace(
            qwen_vl_interface=torch.nn.Linear(2, 2),
            dino_encoder=torch.nn.Linear(2, 2).to(dtype=torch.bfloat16),
            layer_qformer=torch.nn.Linear(2, 2).to(dtype=torch.bfloat16),
            action_model=torch.nn.Linear(2, 2).to(dtype=torch.bfloat16),
        )

        with self.assertRaisesRegex(RuntimeError, "qwen_vl_interface"):
            assert_main_module_dtypes(model, "bf16")

    def test_fp32_self_check_allows_fp32_main_module(self):
        model = SimpleNamespace(
            qwen_vl_interface=torch.nn.Linear(2, 2),
            dino_encoder=torch.nn.Linear(2, 2),
            layer_qformer=torch.nn.Linear(2, 2),
            action_model=torch.nn.Linear(2, 2),
        )

        assert_main_module_dtypes(model, "no")
```

- [ ] **Step 2: Run tests and verify they fail because functions are missing**

Run:

```bash
/remote-home/share/chenglong/conda/bin/conda run -n internvla-m1-xformers python -m pytest tests/training/test_precision_utils.py -q
```

Expected: FAIL with import errors for the new helper functions.

- [ ] **Step 3: Implement self-check helpers**

Extend `InternVLA/training/precision_utils.py`:

```python
MAIN_MODULE_NAMES = ("qwen_vl_interface", "dino_encoder", "layer_qformer", "action_model")


def _iter_parameters(module) -> Iterable[torch.nn.Parameter]:
    if module is None or not hasattr(module, "parameters"):
        return ()
    return module.parameters()


def summarize_module_parameter_dtypes(module) -> dict[str, int]:
    counter = Counter(str(param.dtype) for param in _iter_parameters(module))
    return dict(sorted(counter.items()))


def assert_deepspeed_precision_matches(expected_mixed_precision: str, accelerator) -> None:
    resolved = str(getattr(accelerator, "mixed_precision", "no")).lower()
    if resolved != expected_mixed_precision:
        raise RuntimeError(
            f"DeepSpeed precision mismatch: trainer.mixed_precision={expected_mixed_precision}, "
            f"accelerator.mixed_precision={resolved}"
        )


def assert_main_module_dtypes(model, mixed_precision: str) -> dict[str, dict[str, int]]:
    expected_dtype = get_precision_dtype(mixed_precision)
    summaries = {}
    bad_modules = []
    for name in MAIN_MODULE_NAMES:
        module = getattr(model, name, None)
        summary = summarize_module_parameter_dtypes(module)
        summaries[name] = summary
        if mixed_precision != "no" and any(param.dtype is torch.float32 for param in _iter_parameters(module)):
            bad_modules.append(f"{name}: {summary}")
        if mixed_precision != "no" and any(param.dtype is not expected_dtype for param in _iter_parameters(module)):
            bad_modules.append(f"{name}: {summary}")
    if bad_modules:
        raise RuntimeError(
            f"Expected main modules to use {expected_dtype} for trainer.mixed_precision={mixed_precision}, "
            f"but found mismatched dtypes: {'; '.join(bad_modules)}"
        )
    return summaries


def autocast_context(mixed_precision: str, device_type: str = "cuda"):
    kwargs = get_autocast_kwargs(mixed_precision)
    if not kwargs["enabled"]:
        return nullcontext()
    return torch.autocast(device_type=device_type, dtype=kwargs["dtype"])
```

- [ ] **Step 4: Run tests and fix duplicate mismatch messages if needed**

Run:

```bash
/remote-home/share/chenglong/conda/bin/conda run -n internvla-m1-xformers python -m pytest tests/training/test_precision_utils.py -q
```

Expected: PASS.

If the fp32 mismatch test fails because `param.dtype is torch.float32` identity does not behave as expected, replace `is` with `==` in dtype comparisons.

## Task 3: Accelerator Construction Uses trainer.mixed_precision

**Files:**
- Modify: `tests/training/test_gradient_accumulation_config.py`
- Modify: `InternVLA/training/accelerator_utils.py`

- [ ] **Step 1: Replace string tests with behavior-focused source tests**

Update `tests/training/test_gradient_accumulation_config.py` to:

```python
from pathlib import Path

import yaml


def test_build_accelerator_uses_cfg_precision_and_gradient_settings():
    source = Path("InternVLA/training/accelerator_utils.py").read_text(encoding="utf-8")

    assert "from InternVLA.training.precision_utils import get_mixed_precision" in source
    assert "mixed_precision = get_mixed_precision(cfg)" in source
    assert "mixed_precision=mixed_precision" in source
    assert "gradient_accumulation_steps = int(cfg.trainer.gradient_accumulation_steps)" in source
    assert "gradient_clipping = getattr(cfg.trainer, \"gradient_clipping\", None)" in source
    assert "DeepSpeedPlugin(" in source
    assert "Accelerator(" in source


def test_train_entrypoints_build_accelerator_after_cfg_is_resolved():
    for path in [
        Path("InternVLA/training/train_internvla.py"),
        Path("InternVLA/training/train_internvla_cotrain.py"),
    ]:
        source = path.read_text(encoding="utf-8")

        assert "from InternVLA.training.accelerator_utils import build_accelerator" in source
        assert "Accelerator(" not in source
        assert "DeepSpeedPlugin(" not in source
        assert "accelerator = build_accelerator(cfg)" in source
        assert "main(cfg, accelerator)" in source


def test_new_deepspeed_configs_do_not_define_top_level_mixed_precision():
    for path in [
        Path("InternVLA/config/deepseeds/zero1_bf16.yaml"),
        Path("InternVLA/config/deepseeds/zero2_bf16.yaml"),
        Path("InternVLA/config/deepseeds/zero3_bf16.yaml"),
        Path("InternVLA/config/deepseeds/zero2_fp32.yaml"),
    ]:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        assert "mixed_precision" not in data
```

- [ ] **Step 2: Run test and verify it fails before implementation/config files exist**

Run:

```bash
/remote-home/share/chenglong/conda/bin/conda run -n internvla-m1-xformers python -m pytest tests/training/test_gradient_accumulation_config.py -q
```

Expected: FAIL because `accelerator_utils.py` does not import `get_mixed_precision` and new DeepSpeed files do not exist.

- [ ] **Step 3: Update accelerator utility**

Modify `InternVLA/training/accelerator_utils.py`:

```python
from accelerate import Accelerator, DeepSpeedPlugin

from InternVLA.training.precision_utils import get_mixed_precision


def build_accelerator(cfg):
    """Build Accelerate state from the resolved training config."""
    gradient_accumulation_steps = int(cfg.trainer.gradient_accumulation_steps)
    if gradient_accumulation_steps < 1:
        raise ValueError("trainer.gradient_accumulation_steps must be >= 1")

    gradient_clipping = getattr(cfg.trainer, "gradient_clipping", None)
    if gradient_clipping is not None:
        gradient_clipping = float(gradient_clipping)

    mixed_precision = get_mixed_precision(cfg)
    deepspeed_plugin = DeepSpeedPlugin(
        gradient_accumulation_steps=gradient_accumulation_steps,
        gradient_clipping=gradient_clipping,
    )
    accelerator = Accelerator(
        deepspeed_plugin=deepspeed_plugin,
        gradient_accumulation_steps=gradient_accumulation_steps,
        mixed_precision=mixed_precision,
    )
    accelerator.print(accelerator.state)
    return accelerator
```

- [ ] **Step 4: Run partial tests**

Run:

```bash
/remote-home/share/chenglong/conda/bin/conda run -n internvla-m1-xformers python -m pytest tests/training/test_precision_utils.py tests/training/test_gradient_accumulation_config.py::test_build_accelerator_uses_cfg_precision_and_gradient_settings -q
```

Expected: PASS.

The full `test_gradient_accumulation_config.py` may still fail until DeepSpeed config files are created in Task 4.

## Task 4: New DeepSpeed Config Files and Docs

**Files:**
- Create: `InternVLA/config/deepseeds/zero1_bf16.yaml`
- Create: `InternVLA/config/deepseeds/zero2_bf16.yaml`
- Create: `InternVLA/config/deepseeds/zero3_bf16.yaml`
- Create: `InternVLA/config/deepseeds/zero2_fp32.yaml`
- Create: `InternVLA/config/deepseeds/README.md`
- Modify: `InternVLA/config/deepseeds/deepspeed_zero2.yaml`
- Modify: `InternVLA/config/deepseeds/ds_config.yaml`
- Modify: `InternVLA/config/deepseeds/zero2.yaml`
- Modify: `InternVLA/config/deepseeds/zero3.json`

- [ ] **Step 1: Create explicit ZeRO-1 bf16 config**

Create `InternVLA/config/deepseeds/zero1_bf16.yaml`:

```yaml
compute_environment: LOCAL_MACHINE
debug: false
deepspeed_config:
  deepspeed_multinode_launcher: standard
  offload_optimizer_device: none
  offload_param_device: none
  zero3_init_flag: false
  zero_stage: 1
distributed_type: DEEPSPEED
downcast_bf16: 'no'
machine_rank: 0
main_training_function: main
num_machines: 1
num_processes: 8
rdzv_backend: static
same_network: true
tpu_env: []
tpu_use_cluster: false
tpu_use_sudo: false
use_cpu: false
```

- [ ] **Step 2: Create explicit ZeRO-2 bf16 config**

Create `InternVLA/config/deepseeds/zero2_bf16.yaml`:

```yaml
compute_environment: LOCAL_MACHINE
debug: false
deepspeed_config:
  deepspeed_multinode_launcher: standard
  offload_optimizer_device: none
  offload_param_device: none
  zero3_init_flag: false
  zero_stage: 2
distributed_type: DEEPSPEED
downcast_bf16: 'no'
machine_rank: 0
main_training_function: main
num_machines: 1
num_processes: 8
rdzv_backend: static
same_network: true
tpu_env: []
tpu_use_cluster: false
tpu_use_sudo: false
use_cpu: false
```

- [ ] **Step 3: Create explicit ZeRO-3 bf16 config**

Create `InternVLA/config/deepseeds/zero3_bf16.yaml`:

```yaml
compute_environment: LOCAL_MACHINE
debug: false
deepspeed_config:
  deepspeed_multinode_launcher: standard
  offload_optimizer_device: none
  offload_param_device: none
  zero3_init_flag: true
  zero3_save_16bit_model: true
  zero_stage: 3
distributed_type: DEEPSPEED
downcast_bf16: 'no'
machine_rank: 0
main_training_function: main
num_machines: 1
num_processes: 8
rdzv_backend: static
same_network: true
tpu_env: []
tpu_use_cluster: false
tpu_use_sudo: false
use_cpu: false
```

- [ ] **Step 4: Create explicit ZeRO-2 fp32 config**

Create `InternVLA/config/deepseeds/zero2_fp32.yaml`:

```yaml
compute_environment: LOCAL_MACHINE
debug: false
deepspeed_config:
  deepspeed_multinode_launcher: standard
  offload_optimizer_device: none
  offload_param_device: none
  zero3_init_flag: false
  zero_stage: 2
distributed_type: DEEPSPEED
downcast_bf16: 'no'
machine_rank: 0
main_training_function: main
num_machines: 1
num_processes: 8
rdzv_backend: static
same_network: true
tpu_env: []
tpu_use_cluster: false
tpu_use_sudo: false
use_cpu: false
```

- [ ] **Step 5: Add DeepSpeed README**

Create `InternVLA/config/deepseeds/README.md`:

```markdown
# DeepSpeed Launch Configs

`trainer.mixed_precision` in the training YAML is the single source of truth for precision.

These files select ZeRO/resource strategy only:

- `zero1_bf16.yaml`: recommended first try on H200 when memory allows.
- `zero2_bf16.yaml`: default formal training config.
- `zero3_bf16.yaml`: use when memory pressure requires ZeRO-3.
- `zero2_fp32.yaml`: fp32 training launcher; requires `trainer.mixed_precision: no` or an explicit CLI override.

Do not rely on top-level Accelerate `mixed_precision` in these launch files. The Python entrypoint passes `Accelerator(mixed_precision=cfg.trainer.mixed_precision)`, then verifies the resolved DeepSpeed state.

Deprecated legacy files kept for compatibility:

- `deepspeed_zero2.yaml`
- `ds_config.yaml`
- `zero2.yaml`
- `zero3.json`
```

- [ ] **Step 6: Mark legacy files deprecated**

For YAML legacy files, add a top comment:

```yaml
# Deprecated: use zero2_bf16.yaml/zero1_bf16.yaml/zero3_bf16.yaml instead.
# trainer.mixed_precision is the single source of truth for precision.
```

For JSON legacy files, add a top-level key:

```json
"_deprecated": "Use zero*_bf16.yaml or zero2_fp32.yaml. trainer.mixed_precision is the single source of truth for precision.",
```

Keep JSON syntactically valid.

- [ ] **Step 7: Run config tests**

Run:

```bash
/remote-home/share/chenglong/conda/bin/conda run -n internvla-m1-xformers python -m pytest tests/training/test_gradient_accumulation_config.py -q
```

Expected: PASS.

## Task 5: Training YAML Precision Fields

**Files:**
- Modify: `InternVLA/config/training/internvla_cotrain_custom.yaml`
- Modify: `InternVLA/config/training/internvla_cotrain_libero.yaml`
- Modify: `InternVLA/config/training/internvla_cotrain_oxe.yaml`
- Modify: `InternVLA/config/training/internvla_cotrain_sim_demo.yaml`
- Modify: `InternVLA/config/training/phase2/libero_goal_B_prefix_dino_xattn.yaml`
- Modify: `InternVLA/config/training/phase2/libero_goal_C_adaln_dino_xattn.yaml`
- Add test coverage in: `tests/training/test_gradient_accumulation_config.py`

- [ ] **Step 1: Add failing test that all training YAML files define precision fields**

Append to `tests/training/test_gradient_accumulation_config.py`:

```python
def test_training_yamls_define_precision_contract():
    paths = sorted(Path("InternVLA/config/training").glob("*.yaml"))
    paths += sorted(Path("InternVLA/config/training/phase2").glob("*.yaml"))

    assert paths
    for path in paths:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        trainer = data["trainer"]
        assert trainer["mixed_precision"] == "bf16", path
        assert trainer["diffusion_loss_dtype"] == "fp32", path
        assert "enable_mixed_precision_training" in trainer, path
```

- [ ] **Step 2: Run test and verify it fails**

Run:

```bash
/remote-home/share/chenglong/conda/bin/conda run -n internvla-m1-xformers python -m pytest tests/training/test_gradient_accumulation_config.py::test_training_yamls_define_precision_contract -q
```

Expected: FAIL because YAML files do not yet define `mixed_precision`.

- [ ] **Step 3: Add fields to every trainer block**

In each listed YAML file, add near `gradient_accumulation_steps`:

```yaml
  mixed_precision: bf16
  diffusion_loss_dtype: fp32
```

Leave `enable_mixed_precision_training: true` present. Add a short comment once near that field:

```yaml
  # Deprecated; precision is controlled by mixed_precision.
  enable_mixed_precision_training: true
```

- [ ] **Step 4: Run YAML contract test**

Run:

```bash
/remote-home/share/chenglong/conda/bin/conda run -n internvla-m1-xformers python -m pytest tests/training/test_gradient_accumulation_config.py::test_training_yamls_define_precision_contract -q
```

Expected: PASS.

## Task 6: Launch Script DS_CONFIG Override and Dry-Run Tests

**Files:**
- Create: `tests/training/test_run_scripts_precision.py`
- Modify: `scripts/run_scripts/run_libero_train.sh`
- Modify: `scripts/run_scripts/run_libero_train_from_rt1_bridge.sh`
- Modify: `scripts/run_scripts/run_lerobot_datasets_cotrainvl.sh`

- [ ] **Step 1: Write failing dry-run tests for scripts**

Create `tests/training/test_run_scripts_precision.py`:

```python
import os
import subprocess
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]


def _run_dry(script, **env_overrides):
    env = os.environ.copy()
    env.update(
        {
            "DRY_RUN": "1",
            "BASE_VLM": str(REPO_ROOT),
            "DATA_ROOT_DIR": str(REPO_ROOT),
            "PRETRAINED_CHECKPOINT": str(REPO_ROOT / "pyproject.toml"),
            "CUDA_VISIBLE_DEVICES": "0",
            "WANDB_MODE": "disabled",
        }
    )
    env.update(env_overrides)
    return subprocess.run(
        ["bash", str(REPO_ROOT / script)],
        cwd=REPO_ROOT,
        env=env,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )


def test_run_libero_train_defaults_to_zero2_bf16():
    result = _run_dry("scripts/run_scripts/run_libero_train.sh")

    assert result.returncode == 0, result.stderr
    assert "--config_file InternVLA/config/deepseeds/zero2_bf16.yaml" in result.stdout


def test_run_libero_train_accepts_ds_config_override():
    result = _run_dry(
        "scripts/run_scripts/run_libero_train.sh",
        DS_CONFIG="InternVLA/config/deepseeds/zero1_bf16.yaml",
    )

    assert result.returncode == 0, result.stderr
    assert "--config_file InternVLA/config/deepseeds/zero1_bf16.yaml" in result.stdout
```

- [ ] **Step 2: Run tests and verify they fail**

Run:

```bash
/remote-home/share/chenglong/conda/bin/conda run -n internvla-m1-xformers python -m pytest tests/training/test_run_scripts_precision.py -q
```

Expected: FAIL because `run_libero_train.sh` still prints old `deepspeed_zero2.yaml`.

- [ ] **Step 3: Update run_libero_train.sh**

In `scripts/run_scripts/run_libero_train.sh`, add:

```bash
ds_config="${DS_CONFIG:-InternVLA/config/deepseeds/zero2_bf16.yaml}"
```

Replace:

```bash
--config_file InternVLA/config/deepseeds/deepspeed_zero2.yaml
```

with:

```bash
--config_file "${ds_config}"
```

- [ ] **Step 4: Add dry-run support to the two older scripts**

In `run_libero_train_from_rt1_bridge.sh`, define:

```bash
ds_config="${DS_CONFIG:-InternVLA/config/deepseeds/zero2_bf16.yaml}"
```

Build a `cmd=(...)` array like `run_libero_train.sh`, print it, and exit before creating output when `DRY_RUN=1`.

In `run_lerobot_datasets_cotrainvl.sh`, add:

```bash
ds_config="${DS_CONFIG:-InternVLA/config/deepseeds/zero2_bf16.yaml}"
```

Use `--config_file "${ds_config}"`. If preserving the current inline command, add:

```bash
if [[ "${DRY_RUN:-0}" == "1" ]]; then
  printf 'Running command:\n'
  printf ' accelerate launch --config_file %q ...\n' "${ds_config}"
  exit 0
fi
```

Prefer converting to a command array for exact dry-run output.

- [ ] **Step 5: Run dry-run tests**

Run:

```bash
/remote-home/share/chenglong/conda/bin/conda run -n internvla-m1-xformers python -m pytest tests/training/test_run_scripts_precision.py -q
```

Expected: PASS.

## Task 7: Qwen Precision Loading and Generate Fix

**Files:**
- Create: `tests/model/test_qwen_precision.py`
- Modify: `InternVLA/model/modules/vlm/QWen2_5.py`

- [ ] **Step 1: Write failing tests for Qwen dtype resolution**

Create `tests/model/test_qwen_precision.py`:

```python
import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from InternVLA.model.modules.vlm.QWen2_5 import _resolve_config_only_dtype, _QWen_VL_Interface


class QwenPrecisionTest(unittest.TestCase):
    def test_config_only_dtype_uses_trainer_mixed_precision(self):
        model_config = SimpleNamespace(torch_dtype="auto")

        self.assertIs(
            _resolve_config_only_dtype(SimpleNamespace(trainer=SimpleNamespace(mixed_precision="bf16")), model_config),
            torch.bfloat16,
        )
        self.assertIs(
            _resolve_config_only_dtype(SimpleNamespace(trainer=SimpleNamespace(mixed_precision="fp16")), model_config),
            torch.float16,
        )
        self.assertIs(
            _resolve_config_only_dtype(SimpleNamespace(trainer=SimpleNamespace(mixed_precision="no")), model_config),
            torch.float32,
        )

    def test_generate_does_not_read_removed_enable_mixed_precision_attribute(self):
        interface = object.__new__(_QWen_VL_Interface)
        interface.config = SimpleNamespace(trainer=SimpleNamespace(mixed_precision="no"))
        interface.model = mock.Mock()
        interface.model.generate.return_value = "generated"

        result = interface.generate(input_ids=torch.ones(1, 1, dtype=torch.long))

        self.assertEqual(result, "generated")
        interface.model.generate.assert_called_once()


if __name__ == "__main__":
    unittest.main()
```

- [ ] **Step 2: Run test and verify it fails**

Run:

```bash
/remote-home/share/chenglong/conda/bin/conda run -n internvla-m1-xformers python -m pytest tests/model/test_qwen_precision.py -q
```

Expected: FAIL because `_resolve_config_only_dtype` still uses `enable_mixed_precision_training`, and `generate()` references missing attribute.

- [ ] **Step 3: Update Qwen dtype resolution and generate**

In `InternVLA/model/modules/vlm/QWen2_5.py`, import helpers:

```python
from InternVLA.training.precision_utils import autocast_context, get_mixed_precision, get_precision_dtype
```

Replace `_resolve_config_only_dtype` trainer logic with:

```python
    if config is not None and getattr(config, "trainer", None) is not None:
        return get_precision_dtype(get_mixed_precision(config))
```

In `from_pretrained`, replace `torch_dtype="auto"` with:

```python
                torch_dtype=get_precision_dtype(get_mixed_precision(config)),
```

Remove the hardcoded autocast in `forward()` or make it helper-driven:

```python
        outputs = self.model(...)
```

For `generate()`, replace the autocast block with:

```python
        mixed_precision = get_mixed_precision(self.config)
        device_type = "cuda" if input_ids.is_cuda else "cpu"
        with autocast_context(mixed_precision, device_type=device_type):
            generation_output = self.model.generate(...)
```

If `mixed_precision == "no"`, `autocast_context` is a no-op.

- [ ] **Step 4: Run Qwen precision tests**

Run:

```bash
/remote-home/share/chenglong/conda/bin/conda run -n internvla-m1-xformers python -m pytest tests/model/test_qwen_precision.py -q
```

Expected: PASS.

## Task 8: M1 Autocast Cleanup and Diffusion Loss fp32 Island

**Files:**
- Modify: `InternVLA/model/framework/M1.py`
- Add coverage in: `tests/model/test_phase2_dit_condition_injection.py` or a new focused test if easier

- [ ] **Step 1: Add source-level regression test for no fp32 autocast**

Append to `tests/model/test_phase2_dit_condition_injection.py`:

```python
from pathlib import Path


def test_m1_does_not_use_fp32_autocast_for_diffusion_loss():
    source = Path("InternVLA/model/framework/M1.py").read_text(encoding="utf-8")

    assert 'torch.autocast("cuda", dtype=torch.float32)' not in source
    assert "diffusion_loss_dtype" in source
```

- [ ] **Step 2: Run test and verify it fails**

Run:

```bash
/remote-home/share/chenglong/conda/bin/conda run -n internvla-m1-xformers python -m pytest tests/model/test_phase2_dit_condition_injection.py::test_m1_does_not_use_fp32_autocast_for_diffusion_loss -q
```

Expected: FAIL because M1 currently has `torch.autocast("cuda", dtype=torch.float32)`.

- [ ] **Step 3: Modify M1 forward**

In `M1.py`, import:

```python
from InternVLA.training.precision_utils import autocast_context, get_diffusion_loss_dtype, get_mixed_precision
```

Remove hardcoded bf16 autocast blocks around Qwen and inference condition construction. In training forward, let the caller's outer autocast own precision:

```python
        qwenvl_outputs = self.qwen_vl_interface(
            **qwen_inputs,
            output_attentions=False,
            output_hidden_states=True,
            return_dict=True,
        )
```

Replace the diffusion loss block with:

```python
        actions = torch.tensor(np.array(actions), device=action_condition.device)
        actions_future = actions[:, -(self.future_action_window_size + 1) :, :]
        repeated_diffusion_steps = (
            self.config.trainer.get("repeated_diffusion_steps", 4) if self.config and self.config.trainer else 4
        )
        actions_repeated = actions_future.repeat(repeated_diffusion_steps, 1, 1)
        action_condition = action_condition.repeat(repeated_diffusion_steps, 1, 1)
        if dino_context is not None:
            dino_context = dino_context.repeat(repeated_diffusion_steps, 1, 1)

        noise_pred, noise, timestep = self.action_model(
            actions_repeated,
            action_condition,
            dino_context=dino_context,
        )

        diffusion_loss_dtype = get_diffusion_loss_dtype(self.config)
        if diffusion_loss_dtype == "fp32":
            with torch.autocast("cuda", enabled=False):
                action_loss = self.action_model.loss(noise_pred.float(), noise.float())
        else:
            action_loss = self.action_model.loss(noise_pred, noise)
```

For `predict_action()`, use helper-derived autocast:

```python
        mixed_precision = get_mixed_precision(self.config)
        with autocast_context(mixed_precision, device_type="cuda"):
            ...
```

If the model can run CPU inference in tests, derive device type from a model parameter:

```python
        device_type = "cuda" if next(self.parameters()).is_cuda else "cpu"
```

- [ ] **Step 4: Run focused model tests**

Run:

```bash
/remote-home/share/chenglong/conda/bin/conda run -n internvla-m1-xformers python -m pytest tests/model/test_phase2_dit_condition_injection.py tests/model/test_qwen_precision.py -q
```

Expected: PASS.

## Task 9: Training Loop Autocast and Prepare-Time Self-Check

**Files:**
- Modify: `InternVLA/training/train_internvla.py`
- Modify: `InternVLA/training/train_internvla_cotrain.py`
- Add source regression coverage in: `tests/training/test_gradient_accumulation_config.py`

- [ ] **Step 1: Add regression test for training scripts using precision helpers**

Append to `tests/training/test_gradient_accumulation_config.py`:

```python
def test_training_loops_use_precision_helpers_not_hardcoded_bf16_autocast():
    for path in [
        Path("InternVLA/training/train_internvla.py"),
        Path("InternVLA/training/train_internvla_cotrain.py"),
    ]:
        source = path.read_text(encoding="utf-8")
        assert "from InternVLA.training.precision_utils import" in source
        assert "autocast_context(" in source
        assert "assert_deepspeed_precision_matches(" in source
        assert "assert_main_module_dtypes(" in source
        assert "dtype=torch.bfloat16" not in source
```

- [ ] **Step 2: Run test and verify it fails**

Run:

```bash
/remote-home/share/chenglong/conda/bin/conda run -n internvla-m1-xformers python -m pytest tests/training/test_gradient_accumulation_config.py::test_training_loops_use_precision_helpers_not_hardcoded_bf16_autocast -q
```

Expected: FAIL because scripts still hardcode bf16 autocast.

- [ ] **Step 3: Update train_internvla.py imports and trainer init**

In `train_internvla.py`, import:

```python
from InternVLA.training.precision_utils import (
    assert_deepspeed_precision_matches,
    assert_main_module_dtypes,
    autocast_context,
    get_mixed_precision,
)
```

In `VLATrainer.__init__`, add:

```python
        self.mixed_precision = get_mixed_precision(cfg)
```

After `setup_distributed_training(...)` in `prepare_training()`, add:

```python
        self._check_precision_state()
```

Add method:

```python
    def _check_precision_state(self):
        assert_deepspeed_precision_matches(self.mixed_precision, self.accelerator)
        unwrapped_model = self.accelerator.unwrap_model(self.model)
        dtype_summary = assert_main_module_dtypes(unwrapped_model, self.mixed_precision)
        if self.accelerator.is_main_process:
            logger.info(f"  Mixed precision type = {self.accelerator.mixed_precision}")
            for module_name, summary in dtype_summary.items():
                logger.info(f"  {module_name} parameter dtypes = {summary}")
```

In `_log_training_config()`, add:

```python
            logger.info(f"  Mixed precision = {self.mixed_precision}")
```

In `_train_step`, replace hardcoded autocast:

```python
            with autocast_context(self.mixed_precision, device_type="cuda"):
                output_dict = self.model.forward(batch_vla)
                action_loss = output_dict["action_loss"]
                total_loss = action_loss
```

- [ ] **Step 4: Update train_internvla_cotrain.py the same way**

Apply the same import, `self.mixed_precision`, `_check_precision_state()`, `_log_training_config()` log, and autocast replacement.

In `_train_step`, wrap both VLA and VLM forward in the same helper-derived autocast:

```python
            with autocast_context(self.mixed_precision, device_type="cuda"):
                output_dict = self.model.forward(batch_vla)
                action_loss = output_dict["action_loss"]
                vlm_output = self.model.qwen_vl_interface(**batch_vlm)
                vlm_loss = vlm_output.loss * self.config.trainer.loss_scale.vlm
                total_loss = action_loss + vlm_loss
```

- [ ] **Step 5: Run source regression test**

Run:

```bash
/remote-home/share/chenglong/conda/bin/conda run -n internvla-m1-xformers python -m pytest tests/training/test_gradient_accumulation_config.py::test_training_loops_use_precision_helpers_not_hardcoded_bf16_autocast -q
```

Expected: PASS.

## Task 10: Checkpoint Dtype Behavior Test with Toy Model

**Files:**
- Create: `tests/training/test_checkpoint_dtype_behavior.py`
- Modify helpers if needed: `InternVLA/training/precision_utils.py`

- [ ] **Step 1: Write toy model dtype tests**

Create `tests/training/test_checkpoint_dtype_behavior.py`:

```python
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
```

- [ ] **Step 2: Run toy dtype tests**

Run:

```bash
/remote-home/share/chenglong/conda/bin/conda run -n internvla-m1-xformers python -m pytest tests/training/test_checkpoint_dtype_behavior.py -q
```

Expected: PASS.

## Task 11: Docs and Memory Updates

**Files:**
- Modify: `docs/update/model_loading_optimization.md`
- Optionally modify: `AGENTS.md`

- [ ] **Step 1: Update model loading doc**

In `docs/update/model_loading_optimization.md`, replace the sentence:

```text
config-only Qwen 会根据 HF config 的 `torch_dtype` 或训练混精开关选择 dtype。
```

with:

```text
config-only Qwen 会根据 HF config 的 `torch_dtype` 或 `trainer.mixed_precision` 选择 dtype；`enable_mixed_precision_training` 已弃用，不再参与 dtype 决策。
```

- [ ] **Step 2: Decide whether AGENTS.md Memory needs an update**

If all verification passes, add one durable memory line:

```text
- 训练精度唯一事实来源是 `trainer.mixed_precision`；DeepSpeed launch config 只选 ZeRO/资源策略，入口通过 `Accelerator(mixed_precision=...)` 注入并在 prepare 后校验 dtype。
```

Do not remove existing user edits from `AGENTS.md`.

## Task 12: Verification

**Files:**
- All touched files

- [ ] **Step 1: Run focused unit tests**

Run:

```bash
/remote-home/share/chenglong/conda/bin/conda run -n internvla-m1-xformers python -m pytest \
  tests/training/test_precision_utils.py \
  tests/training/test_gradient_accumulation_config.py \
  tests/training/test_run_scripts_precision.py \
  tests/training/test_checkpoint_dtype_behavior.py \
  tests/model/test_qwen_precision.py \
  tests/model/test_phase2_dit_condition_injection.py \
  -q
```

Expected: PASS.

- [ ] **Step 2: Run dry-run commands manually**

Run:

```bash
DRY_RUN=1 CUDA_VISIBLE_DEVICES=0 BASE_VLM=. DATA_ROOT_DIR=. bash scripts/run_scripts/run_libero_train.sh
DS_CONFIG=InternVLA/config/deepseeds/zero1_bf16.yaml DRY_RUN=1 CUDA_VISIBLE_DEVICES=0 BASE_VLM=. DATA_ROOT_DIR=. bash scripts/run_scripts/run_libero_train.sh
```

Expected: first output contains `zero2_bf16.yaml`; second output contains `zero1_bf16.yaml`.

- [ ] **Step 3: Compile touched Python files**

Run:

```bash
/remote-home/share/chenglong/conda/bin/conda run -n internvla-m1-xformers python -m py_compile \
  InternVLA/training/precision_utils.py \
  InternVLA/training/accelerator_utils.py \
  InternVLA/training/train_internvla.py \
  InternVLA/training/train_internvla_cotrain.py \
  InternVLA/model/framework/M1.py \
  InternVLA/model/modules/vlm/QWen2_5.py
```

Expected: no output and exit code 0.

- [ ] **Step 4: Check whitespace**

Run:

```bash
git diff --check
```

Expected: no output and exit code 0.

- [ ] **Step 5: Optional real smoke**

Only run this when a GPU is available and the user wants a real training smoke:

```bash
CUDA_VISIBLE_DEVICES=0 \
MAX_TRAIN_STEPS=1 \
SAVE_INTERVAL=1 \
WANDB_MODE=disabled \
bash scripts/run_scripts/run_libero_train.sh
```

Expected: one checkpoint is saved and its floating tensors are not all fp32 under bf16 config.

## Staging Notes

Use forced adds for ignored project files that should be committed:

```bash
git add -f \
  docs/superpowers/specs/2026-05-09-precision-control-design.md \
  docs/superpowers/plans/2026-05-09-precision-control.md \
  tests/training/test_precision_utils.py \
  tests/training/test_gradient_accumulation_config.py \
  tests/training/test_run_scripts_precision.py \
  tests/training/test_checkpoint_dtype_behavior.py \
  tests/model/test_qwen_precision.py \
  tests/model/test_phase2_dit_condition_injection.py \
  InternVLA/config/deepseeds/README.md \
  InternVLA/config/deepseeds/zero1_bf16.yaml \
  InternVLA/config/deepseeds/zero2_bf16.yaml \
  InternVLA/config/deepseeds/zero3_bf16.yaml \
  InternVLA/config/deepseeds/zero2_fp32.yaml
```

Then add non-ignored source/config files normally. Do not stage unrelated existing `AGENTS.md` edits unless the final implementation intentionally updates Memory.
