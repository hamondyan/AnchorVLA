# InternVLA-M1 Precision Control Design

## Goal

Unify training precision control into one explicit path:

```text
training YAML / launch script
  -> trainer.mixed_precision
  -> Accelerate mixed_precision
  -> DeepSpeed bf16/fp16 state
  -> model dtype self-check
  -> checkpoint tensor dtype
```

`trainer.mixed_precision` is the single source of truth. DeepSpeed config files select ZeRO stage and resource strategy; they must not silently override training precision.

Default formal training uses bf16 mixed precision. fp16 remains supported as an interface, but is not the recommended path. fp32 training is expressed as `trainer.mixed_precision: no`.

## Configuration Contract

Every training YAML defines:

```yaml
trainer:
  mixed_precision: bf16        # bf16 | fp16 | no
  diffusion_loss_dtype: fp32   # fp32 | bf16
```

`mixed_precision` controls the training engine precision. `diffusion_loss_dtype` controls only local diffusion/action loss math. It does not mean DiT parameters stay fp32.

The existing `trainer.enable_mixed_precision_training` field is deprecated. It may remain in YAML files for compatibility, but no training, loading, autocast, DeepSpeed, or generation logic should depend on it.

## DeepSpeed Configs

Add explicit launch configs:

```text
InternVLA/config/deepseeds/
├── zero1_bf16.yaml
├── zero2_bf16.yaml
├── zero3_bf16.yaml
├── zero2_fp32.yaml
└── README.md
```

Keep old files temporarily, marked deprecated:

```text
deepspeed_zero2.yaml
ds_config.yaml
zero2.yaml
zero3.json
```

The new configs should not define top-level Accelerate `mixed_precision`. Python passes `Accelerator(mixed_precision=trainer.mixed_precision)`, which lets Accelerate set DeepSpeedPlugin bf16/fp16 state. The resolved runtime state is checked against `trainer.mixed_precision`. A mismatch is a configuration error and must fail fast.

## Launch Scripts

Training scripts default to:

```bash
DS_CONFIG="${DS_CONFIG:-InternVLA/config/deepseeds/zero2_bf16.yaml}"
accelerate launch --config_file "${DS_CONFIG}" ...
```

Users can switch ZeRO stage without changing training precision:

```bash
DS_CONFIG=InternVLA/config/deepseeds/zero1_bf16.yaml bash scripts/run_scripts/run_libero_train.sh
DS_CONFIG=InternVLA/config/deepseeds/zero3_bf16.yaml bash scripts/run_scripts/run_libero_train.sh
```

fp32 training requires `trainer.mixed_precision: no` in YAML or an explicit CLI override. `zero2_fp32.yaml` alone is not allowed to silently change precision.

## Runtime Precision Utilities

Add a small precision utility module for:

- validating `bf16 | fp16 | no`
- mapping mixed precision to `torch.bfloat16`, `torch.float16`, or `torch.float32`
- returning autocast settings
- checking DeepSpeed precision state against `trainer.mixed_precision`
- summarizing module parameter dtypes

`build_accelerator(cfg)` reads:

```python
mixed_precision = cfg.trainer.get("mixed_precision", "bf16")
Accelerator(..., mixed_precision=mixed_precision)
```

Existing gradient accumulation and clipping behavior remains unchanged.

## Autocast Policy

Training scripts own the outer autocast context. Its dtype is derived from `trainer.mixed_precision`.

M1 and Qwen should not hardcode internal bf16/fp16 autocast for training. This prevents hidden precision paths that bypass the single source of truth.

`mixed_precision: no` disables autocast and allows fp32 parameters/checkpoints.

## Diffusion Loss fp32 Island

Do not use `torch.autocast("cuda", dtype=torch.float32)` as a precision control mechanism. It has unclear semantics for CUDA autocast and can confuse model parameter dtype with local numerical precision.

DiT forward follows the training mixed precision. Only numerically sensitive diffusion math is explicitly computed as fp32:

```python
noise_pred, noise, timestep = self.action_model(...)

with torch.autocast("cuda", enabled=False):
    action_loss = ((noise_pred.float() - noise.float()) ** 2).mean()
```

If diffusion noise construction needs fp32, only that local math should be an fp32 island. The implementation must not attempt "DiT fp32 parameters + other modules bf16 parameters" in this work.

## Model Loading and Generation

Qwen pretrained and config-only loading use `trainer.mixed_precision` to infer target dtype:

```text
bf16 -> torch.bfloat16
fp16 -> torch.float16
no   -> torch.float32
```

Fix `QWen2_5.generate()` so it no longer references the undefined `self.enable_mixed_precision_training`. Generation uses the same helper-derived autocast behavior, or no autocast for fp32.

## Prepare-Time Self-Check

After `accelerator.prepare()`, inspect `accelerator.unwrap_model(model)` and print:

- `accelerator.mixed_precision`
- DeepSpeed bf16/fp16 enabled state
- parameter dtype summary for:
  - `qwen_vl_interface`
  - `dino_encoder`
  - `layer_qformer`
  - `action_model`

Fail fast when `trainer.mixed_precision` is `bf16` or `fp16` and any main module remains fp32.

When `trainer.mixed_precision` is `no`, fp32 module parameters are allowed.

## Tests

Prefer behavior tests over string-only checks:

- validate mixed precision parsing and dtype mapping
- validate DeepSpeed precision state consistency checks
- verify `DRY_RUN=1` launch scripts select the expected `DS_CONFIG`
- verify Qwen generation does not depend on `enable_mixed_precision_training`
- verify a toy prepared model saves bf16 tensors under bf16 config
- verify a toy prepared model saves fp32 tensors under fp32 config
- verify bf16 config with fp32 main-module parameters fails self-check

The final smoke test is a one-step minimal training run with checkpoint dtype inspection. bf16 config should not produce an all-fp32 checkpoint.

## Non-Goals

- No mixed parameter policy such as DiT fp32 parameters with bf16 Qwen/DINO/QFormer.
- No optimizer group redesign for dtype-specific parameter sets.
- No silent fallback from bf16/fp16 to fp32.
- No broad refactor of training loops beyond precision ownership and self-checks.
