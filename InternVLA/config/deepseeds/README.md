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
