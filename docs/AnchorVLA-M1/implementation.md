---
title: "AnchorVLA-M1 Implementation Log"
created: 2026-05-22
updated: 2026-05-23
status: "active"
---

# AnchorVLA-M1 Implementation Log

This file records decisions, forced changes, tradeoffs, and operational details that arise while executing the AnchorVLA-traj implementation plan and are not fully specified in the design docs.

## 2026-05-22 | Bridge V2 Inline Execution

- Execution mode is inline in the current `anchorvla-trajectory-targets` branch. No new worktree is created because the project instruction forbids opening worktrees without explicit permission and the user requested inline execution.
- The plan expects `pytest`, but the current default `python3` has no torch/pytest. The `internvla-m1` environment is currently not reliable for local unit tests: `pytest` import fails on missing `pygments.lexers.diff`, and `torch` import fails on missing `torch._functorch.autograd_function` or Python `encodings` in separate attempts.
- The `libero` environment can import torch and pytest, but it lacks `timm`, so tests that import DiT currently fail at collection. Bridge-only tests can use `libero` because they do not import DiT/timm.
- A deep `find` under `/public/home/chenglongyan/apps/miniconda3/envs` triggered EPC small-file blocking. Do not repeat broad environment scans on the management node; use explicit known paths or compute nodes.
- Two plan details need implementation-time correction: M1 shell tests must initialize `torch.nn.Module` before assigning fake module attributes, and anchor cross-attention should expose anchor-specific error messages instead of reusing DINO-specific `dino_context` wording.
- Contact Anchor Bridge V2 uses plain `nn.GELU()` instead of `nn.GELU(approximate="tanh")` so bridge-only unit tests run in the available `libero` environment, whose torch version is 1.11. This is not expected to change the intended bridge interface or supervision behavior.
- `tests/model/test_phase2_dit_condition_injection.py` now installs a minimal local `timm.models.vision_transformer` stub only when real `timm` is unavailable. This keeps local unit tests focused on DiT condition-routing logic in the available `libero` environment; training and compute-node smoke tests still exercise the real dependency stack.
- Local model unit tests currently need `PYTHONNOUSERSITE=1 /public/home/chenglongyan/apps/miniconda3/envs/libero/bin/python -m pytest ...`; without `PYTHONNOUSERSITE=1`, the same env intermittently imports a broken NumPy C-extension from user site state.
- `tests/model/test_anchorvla_m1_anchor_routing.py` uses import-time stubs for Qwen/accelerate/timm-only dependencies because the local `libero` environment lacks `qwen_vl_utils`, `accelerate`, `timm`, and the required Qwen class in `transformers`. The tests do not instantiate M1; they call routing helpers on a shell object.
- M1 Anchor Bridge routing is strict: `replace` requires `num_anchor_queries == action_model.net.num_cond_tokens`, `adaln` requires `use_anchor_adaln=True`, and `cross_attn` requires `use_anchor_cross_attn=True`. This is checked during model initialization and again before bridge application so shell tests and partially constructed models fail early.
- The current M1 DINO context passed to Anchor Bridge is the same projected DINO token stream used by the action model DINO cross-attention path. The first runnable configs keep Anchor Bridge itself on QFormer tokens only (`contact_anchor_bridge.use_dino_cross_attn: false`); bridge-only DINO context without action-model DINO remains a later config/design point.
- The Bridge V2 formal configs use 3 contact-query layers instead of the planned 4 layers because parameter counting showed 4 layers at 52.3% of the replace action expert. The selected 3-layer bridge is 39.4% of the replace action expert; exact JSON outputs are recorded in `implementation_notes.md`.
- Existing AnchorVLA Slurm smoke/probe/overfit/benchmark scripts now accept both `CONFIG_YAML` and `CONFIG`; `CONFIG_YAML` wins if both are provided. This matches the written plan commands without breaking older usage.
- The first parallel smoke submission put two jobs on `server45`; both used accelerate's default port 29500, so `cross_attn` failed before model construction with `EADDRINUSE`. `run_libero_train.sh` now accepts `MAIN_PROCESS_PORT`/`MASTER_PORT`, and AnchorVLA training Slurm scripts derive a per-job port from `SLURM_JOB_ID`.
- The first replace/adaln smoke jobs reached training completion and saved final checkpoints, but their Slurm exit code was 127 because `run_libero_train.sh` was edited while the jobs were still running. Do not count those as clean smoke verification; rerun with a stable script snapshot.
- Clean compute-node verification after the script fixes: smoke jobs `78974`/`78975`/`78973`, overfit jobs `78976`/`78980`/`78981`, 4-suite probe `78987`, and dataloader benchmark `78988` all exited `0:0`. Key metrics are recorded in `implementation_notes.md`.

## 2026-05-22 | InternVLA-M1 Base Checkpoint Scope

- `playground/Pretrained_models/InternVLA-M1/config.json` declares `architectures: ["Qwen2_5_VLForConditionalGeneration"]` and `model_type: "qwen2_5_vl"`.
- `model.safetensors.index.json` contains 824 tensors split only across `model.*` and `visual.*` prefixes; there are no `layer_qformer`, `action_model`, `dino_encoder`, `contact_anchor_bridge`, `projector`, `dit`, or `anchor` weights.
- Current AnchorVLA configs pass this path through `framework.qwenvl.base_vlm`, so it initializes only the Qwen2.5-VL interface. QFormer, DINO encoder, DINO projection, Anchor Bridge, and action expert are constructed by the local InternVLA code and are not restored from that HF checkpoint unless a separate `trainer.pretrained_checkpoint` is configured.
- Therefore, replacing DINOv2 with DINOv3 for first-round AnchorVLA training is not a mismatch against an official pretrained DINO/action expert in this base directory. The remaining risk is architectural/training comparability: DINOv3 changes dense token count and feature distribution relative to the current DINOv2 baseline, so it should still be treated as a controlled ablation rather than mixed into the only mainline experiment.

## 2026-05-22 | CrossAttn Staggered Context Schedule

- The first Bridge V2 `cross_attn` config applied DINO cross-attention and Anchor cross-attention in the same even-numbered DiT layers because both schedules used `start_layer: 0` and `interval: 2`.
- The formal `anchorvla_traj_libero_4suite_cross_attn.yaml` now keeps DINO on even layers and moves Anchor cross-attention to odd layers with `anchor_cross_attn_start_layer: 1`.
- No DiT implementation change was needed; the existing `*_start_layer` and `*_interval` controls already express this schedule. The new behavior is guarded by a config-level unit test.
- Local verification: `tests/model/test_phase2_dit_condition_injection.py::AnchorVLAConfigTest::test_cross_attn_variant_staggers_dino_and_anchor_cross_attention_layers` first failed against the old config, then passed after the config change.
- Compute-node verification: job `79019` on `server31` ran a 1-step `libero_anchor_4suite` smoke for the staggered `cross_attn` config and exited `0:0`. Job `79015` on `server64` was cancelled after slow startup and is not counted as a code failure.

## 2026-05-22 | Transformers 4.56 Probe for DINOv3

- Checked the upgrade path from `transformers==4.52.3` to `4.56.0` on compute nodes without mutating the original `internvla-m1` environment. The successful probe used an overlay directory on `PYTHONPATH` containing only `transformers==4.56.0` and `tokenizers==0.22.2`; the original environment stayed at `numpy==1.26.4` and `pyarrow==14.0.1`.
- A naive overlay/pip install that let dependencies float pulled in `numpy==2.2.6`, which broke `pyarrow` at dataloader time with `_ARRAY_API not found`. Do not upgrade transformers with unconstrained dependencies in this environment.
- With the controlled overlay, Qwen2.5-VL import, local Qwen config load, local AutoProcessor load, DINOv3 ViT class import/config construction, and a 1-step AnchorVLA `replace` smoke all succeeded. Smoke job: `79043` on `server34`, exit `0:0`, `action_loss=2.9786`, `action_dit_loss=0.9768`, `anchor_loss=2.0018`.
- Transformers 4.56 emits a Qwen processor warning: `Qwen2VLImageProcessor` is loaded as a fast processor by default and may produce slightly different outputs. To preserve old behavior, pass `use_fast=False` anywhere `AutoProcessor.from_pretrained(...)` constructs the Qwen processor.
- DINOv3 HF remote config download was not tested because compute nodes cannot reach `huggingface.co`; local class availability was tested instead. Real DINOv3 pretrained loading still needs either pre-downloaded local HF weights or the PyTorch/local repo route.

## 2026-05-23 | InternVLA-M1 Env Upgrade

- Cloned `/public/home/chenglongyan/apps/miniconda3/envs/internvla-m1` to `/public/home/chenglongyan/apps/miniconda3/envs/internvla-m1-backup` on compute node `server34` before mutating the original environment. The backup verifies as `transformers==4.52.3`, `tokenizers==0.21.4`, `numpy==1.26.4`, and `pyarrow==14.0.1`.
- Upgraded the original `internvla-m1` environment with a constrained command: `pip install --upgrade --force-reinstall --no-deps transformers==4.56.0 tokenizers==0.22.2`. The final environment verifies as `transformers==4.56.0`, `tokenizers==0.22.2`, `numpy==1.26.4`, and `pyarrow==14.0.1`.
- The first upgrade job `79826` exposed a real packaging issue: pip left a stale `transformers-4.52.3.dist-info` directory with no `METADATA`. Python imported Transformers 4.56 correctly, but `importlib.metadata.version("transformers")` returned `None`, causing Accelerate/DeepSpeed launch to fail before model construction. The recovery script removes only incomplete stale Transformers dist-info directories after verifying the complete 4.56 metadata exists.
- Dependency diff for the successful job `79941` changed only `transformers` and `tokenizers`; `pyarrow` did not change. This satisfies the intended allowlist (`transformers`, `tokenizers`, optionally `pyarrow`), while keeping the ABI-sensitive `numpy/pyarrow` pair unchanged.
- Qwen processor construction now passes `use_fast=False` in the Qwen interface and VLM dataloader paths, preserving the pre-4.56 image processor behavior. This does not apply to the separate `physical-intelligence/fast` tokenizer calls in training scripts.
- Compute-node verification: job `79941` on `server63` completed with Slurm exit `0:0`. It loaded Qwen2.5-VL, built DINOv3 ViT config/class, verified `metadata.version("transformers") == "4.56.0"`, and ran a 1-step AnchorVLA `replace` smoke. The smoke logged `action_loss=3.8571`, `action_dit_loss=0.9768`, `anchor_loss=2.8803`, all anchor valid counts `1.0`, and saved `playground/Checkpoints/transformers456_env_upgrade_smoke_79941/final_model`.
