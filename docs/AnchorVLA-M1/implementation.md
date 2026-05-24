---
title: "AnchorVLA-M1 Implementation Log"
created: 2026-05-22
updated: 2026-05-24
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

## 2026-05-23 | Transformers-Only DINOv3 Backend

- Implemented DINOv3 as a second backend behind the existing DINO wrapper contract. Downstream M1 code still calls `prepare_dino_input()` and `forward()` and receives patch-only tokens shaped `[B * num_view, num_patch_tokens, hidden_dim]`.
- The first DINOv3 backend is Transformers-only via `DINOv3ViTModel`. It intentionally does not add a Meta torch hub/local-repo DINOv3 path, because the immediate goal is to keep one backend and one failure surface.
- DINOv2 remains the default when `framework.dino.dino_version` is absent. DINOv2 keeps `image_size=224`; DINOv3 defaults to `image_size=256`, and the `dinov3_vitl16` config keeps the expected `256` patch-token count.
- `framework.dino.load_pretrained` is now an explicit optional switch. It defaults to `true`, but can be set to `false` for structure smoke tests when local DINOv3 HF weights are not available. This switch does not silently fall back after a failed pretrained load.
- DINOv3 `forward()` slices the last `num_patch_tokens` positions from `last_hidden_state`, so CLS/register tokens are not exposed to QFormer, Anchor Bridge, or DiT. If the sequence is shorter than the expected patch-token count, the wrapper raises instead of guessing.
- Transformers DINOv3 creates `embeddings.register_tokens` as a zero-sized parameter when `num_register_tokens=0`. This is legal for forward because concatenating a zero-length token block is a no-op, but DeepSpeed ZeRO fails while linking high/low precision optimizer parameters. The wrapper marks zero-sized DINOv3 parameters as non-trainable, and optimizer param group construction now filters non-trainable and zero-sized parameters.
- No-weight DINOv3 construction must still use real architecture metadata. `dinov3_vitl16` is configured as ViT-L/16 with hidden size 1024, 24 layers, 16 heads, intermediate size 4096, and 4 register tokens; using Transformers defaults with only `hidden_size=1024` produces an invalid attention reshape because the default head count is 6.
- Added `InternVLA/config/training/anchorvla_traj_libero_4suite_replace_dinov3.yaml` as a controlled backbone ablation. The main AnchorVLA configs stay on DINOv2.
- Local tests use fake DINOv2/DINOv3 bodies so they do not require network access or real DINOv3 pretrained weights. A compute-node smoke is still required to validate the real upgraded `internvla-m1` environment and training path.
- Compute-node verification: job `80105` on `server46` ran `anchorvla_traj_libero_4suite_replace_dinov3.yaml` with `--framework.dino.load_pretrained false`, completed with Slurm exit `0:0`, logged `action_loss=2.4758`, `action_dit_loss=0.9409`, `anchor_loss=1.5349`, and saved `playground/Checkpoints/anchorvla_traj_replace_dinov3_smoke_80064/final_model`. This verifies the no-weight DINOv3 structure path, not real DINOv3 pretrained loading.

## 2026-05-24 | Real DINOv3 Pretrained Weight Verification

- Compute nodes cannot currently reach `huggingface.co` or `hf-mirror.com` for DINOv3 downloads, but they can reach ModelScope. The real ViT-L/16 DINOv3 weights were downloaded from ModelScope raw file endpoints instead of installing a new `modelscope` Python dependency.
- Added `scripts/anchorvla/slurm_download_dinov3_vitl16.sbatch` to download `facebook/dinov3-vitl16-pretrain-lvd1689m` into `playground/Pretrained_models/dinov3-vitl16-pretrain-lvd1689m`, verify SHA256, and run a CUDA wrapper shape check.
- Verified files:
  - `config.json`: `135ecd23e34a70b6fbed8b083fdecb319b7e3a54e3d849258bbe4ddcf1783bb5`
  - `model.safetensors`: `dcb2e45127cccbf1601e5f42fef165eea275c8e5213197e8dcf3f48822718179`
- Download and wrapper verification job `80129` on `server14` exited `0:0`. The wrapper loaded pretrained weights with `load_pretrained=true`, reported `image_size=256`, `patch_size=16`, `num_patch_tokens=256`, `num_channels=1024`, `zero_param_count=0`, and produced output shape `(2, 256, 1024)`.
- Real-weight 1-step training smoke job `80133` on `server02` exited `0:0` using `anchorvla_traj_libero_4suite_replace_dinov3.yaml` plus the local DINOv3 directory override. It loaded the DINO encoder in bf16, ran forward/loss/backward/save, and logged `action_loss=3.3754`, `action_dit_loss=0.9768`, `anchor_loss=2.3986`.
- Real-weight fixed-sample overfit job `80145` on `server14` exited `0:0` for 50 steps on `libero_goal`. `anchor_loss` decreased from step10 `0.0551` to step50 `4.33e-4`; `action_loss` decreased from step10 `1.1645` to step50 `0.8374`.
- Real-weight 4-suite random probe job `80150` on `server14` exited `0:0` for 20 steps on `libero_anchor_4suite`. This verifies mixed-suite dataloader, state/anchor target return, pretrained DINOv3, QFormer/Anchor/DiT forward, backward, and final checkpoint save in one path. Step20 loss is not a convergence signal because the probe uses random samples and only 20 steps.
- `slurm_overfit_anchorvla_traj_single_sample.sh` and `slurm_probe_anchorvla_traj_loss.sh` now forward extra CLI overrides to `run_libero_train.sh`, matching the smoke script. This was needed to run real DINOv3 weights without editing the YAML default backbone alias.

## 2026-05-24 | Formal Ablation Loss/Batch Prep

- Added `framework.contact_anchor_bridge.anchor_loss_weight`. It scales only the auxiliary Anchor loss when adding it into the training objective: `action_loss = action_dit_loss + anchor_loss_weight * anchor_loss`. The logged `anchor_loss` remains unweighted; `anchor_weighted_loss` and `anchor_loss_weight` are also logged for clarity.
- The first formal ablation setting uses `anchor_loss_weight: 0.5`. This keeps the action diffusion objective primary while still training phase / distance / approach / waypoint heads.
- Updated AnchorVLA four-suite configs to `trainer.gradient_accumulation_steps: 1`. With the planned 4 GPUs and `PER_DEVICE_BATCH_SIZE=32`, the effective global batch is `4 * 32 * 1 = 128`.
- Learning rate remains unchanged at `2.5e-5`; batch-size and architecture ablations should not be mixed with LR scaling in the first comparison.
- Runtime online HF downloads should not be part of formal Slurm jobs. A pre-populated HF cache or an explicit local weight directory is fine; the operational rule is to avoid live network dependency during training. DINOv3 ViT-L/16 is already available locally at `playground/Pretrained_models/dinov3-vitl16-pretrain-lvd1689m`.

## 2026-05-24 | 4-GPU Batch-32 Smoke Before Formal Ablations

- Submitted four short smoke jobs with 4 GPUs, `PER_DEVICE_BATCH_SIZE=32`, `GRADIENT_ACCUMULATION_STEPS=1`, ZeRO-2 bf16, `MAX_TRAIN_STEPS=3`, and `DATA_MIX=libero_anchor_4suite`.
- Jobs `81107` replace, `81108` adaln, `81109` cross_attn, and `81110` replace_dinov3 all completed with Slurm exit `0:0`. Logs showed `Total batch size = 128`, three logged optimizer steps, final checkpoint save, and `anchor_loss_weight: 0.5`.
- Final step metrics:
  - replace: `action_loss=1.9736`, `action_dit_loss=1.0182`, `anchor_loss=1.9108`, `anchor_weighted_loss=0.9554`
  - adaln: `action_loss=1.7568`, `action_dit_loss=1.0182`, `anchor_loss=1.4772`, `anchor_weighted_loss=0.7386`
  - cross_attn: `action_loss=1.9039`, `action_dit_loss=1.0182`, `anchor_loss=1.7714`, `anchor_weighted_loss=0.8857`
  - replace_dinov3: `action_loss=2.0452`, `action_dit_loss=1.0182`, `anchor_loss=2.0540`, `anchor_weighted_loss=1.0270`
- The first submission attempt, jobs `81103`-`81106`, was cancelled because `CUDA_VISIBLE_DEVICES=0,1,2,3` was manually exported and two jobs landed on the same node. Later submissions avoid overriding Slurm GPU allocation; formal jobs should also use `--exclusive` to satisfy the four-node requirement.
- Added `scripts/anchorvla/slurm_anchorvla_4gpu_train.sbatch` for formal ablations. It keeps the formal defaults explicit: ZeRO-2 bf16, batch size 32, grad accumulation 1, 100k steps, save every 10k steps, eval disabled during training, and optional extra CLI overrides for DINOv3 local weights.
- The first formal submission attempt, jobs `81168`-`81171`, was cancelled immediately after logs showed `--exclusive` exposed all 8 GPUs on the node and `run_libero_train.sh` therefore launched 8 processes. The formal launcher now sets `CUDA_VISIBLE_DEVICES=0,1,2,3` internally, preserving one experiment per exclusive node while keeping the intended 4-process/global-batch-128 training contract.

## 2026-05-24 | Packed Two-Experiments-Per-Node Formal Ablations

- Reworked the formal launch strategy after deciding not to leave half of each 8-GPU H200 node idle. Final packing uses two 4-GPU Slurm jobs per node, without `--exclusive`.
- Important Slurm behavior on this cluster:
  - When two `--gres=gpu:4` jobs share one 8-GPU node, each job sees `CUDA_VISIBLE_DEVICES=0,1,2,3` inside its own cgroup, but those logical IDs map to different physical PCI bus IDs.
  - Therefore, do not manually pass `TRAIN_CUDA_VISIBLE_DEVICES=4,5,6,7` inside a 4-GPU Slurm job. That can point outside the job's cgroup and make DeepSpeed fall back to CPU.
  - Also do not put comma-separated GPU lists directly in `sbatch --export=...`; Slurm parses commas as export-field separators and truncates values such as `0,1,2,3`.
- The formal launcher now only overrides `CUDA_VISIBLE_DEVICES` when `TRAIN_CUDA_VISIBLE_DEVICES` is explicitly set; otherwise it requires Slurm to provide `CUDA_VISIBLE_DEVICES`. A short two-job probe on `server33` (`81216`, `81217`) confirmed that cgroup logical IDs were both `0,1,2,3` while physical bus IDs were split across the lower and upper four H200s.
- Final packed formal jobs:
  - `81220` replace on `server33`
  - `81221` adaln on `server33`
  - `81222` cross_attn on `server26`
  - `81223` replace_dinov3 on `server26`
- Each job requests 4 GPUs, 48 CPUs, and 220G memory. Logs confirmed `--num_processes 4`, `Total batch size = 128`, and step-10 logging with `anchor_weighted_loss` for all four jobs.
