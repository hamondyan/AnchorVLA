---
title: "AnchorVLA-M1 Historical Implementation Notes"
created: 2026-05-21
updated: 2026-05-28
status: "historical"
---

# AnchorVLA-M1 Historical Implementation Notes

This file records historical implementation decisions, tradeoffs, job results, and surprises. Current AnchorVLA facts are summarized in `docs/experiments/anchorvla_traj/`.

## Notes

- 2026-05-21 | Dataloader integration is opt-in. Existing VLA training remains unchanged unless `datasets.vla_data.return_state: true` or `datasets.vla_data.return_anchor_targets: true` is set.
- 2026-05-21 | Anchor targets are generated on the fly from raw trajectory `state/action` and returned as sample fields. They are not written back to parquet. If caching is needed later, use sidecar cache files, not mutation of the original dataset.
- 2026-05-21 | The initial event definition is intentionally narrow: first future gripper-state change in an episode. This is only a trajectory-derived interaction proxy, not true contact. Push / stove / non-grasp tasks may expose failure cases; the audit must quantify this before model training.
- 2026-05-21 | `get_trajectory_data()` now updates `curr_traj_id` and `curr_traj_data` after reading parquet. The previous code checked a current-episode cache but did not refresh its key after a read, so repeated accesses could miss the cache.
- 2026-05-21 | Per-worker anchor target caching is in memory and keyed by `trajectory_id` inside each `LeRobotSingleDataset`. This is bounded by the number of episodes per suite and should be small relative to video decoding cost, but memory should be watched in long jobs.
- 2026-05-21 | Dataloader throughput benchmark should run on compute nodes only. The benchmark script refuses `mgmtserver02` unless explicitly overridden.
- 2026-05-21 | Full 4-suite audit showed `event_index_min == event_index_max == 1` for every suite under the initial `abs(diff(state.gripper)) > 1e-6` rule. This is not a usable interaction event. The threshold is too sensitive or the wrong gripper signal is being used. Do not train with this target definition.
- 2026-05-21 | Gripper inspection showed `state.gripper` is a continuous value with tiny frame-to-frame motion from the start, while `action.gripper` is binary 0/1 and its first binary change occurs at plausible interaction times. Event detection now prefers `action.gripper` binary change and only falls back to thresholded `state.gripper` when action is unavailable.
- 2026-05-21 | Revised target audit is summarized in `docs/experiments/anchorvla_traj/anchor_targets.md`. `libero_goal` has 76/428 no-event episodes under action-gripper event detection; event-dependent losses must use valid masks instead of forcing fallback labels.
- 2026-05-21 | Dataloader sample inspection confirmed returned fields have expected shapes: `action [8, 7]`, `state [1, 8]`, finite vector targets. A `libero_goal` no-event sample returned `event_source=0`, false event/distance/approach masks, and true waypoint mask. Raw inspection outputs were pruned during the repository slimming pass.
- 2026-05-21 | First Contact Anchor Bridge implementation keeps the DiT condition token length unchanged. It maps existing QFormer condition tokens to contact-aware tokens with the same `[B, Q, D]` shape, avoiding DiT positional embedding changes in the first pass.
- 2026-05-21 | Contact Bridge inference requires robot state. LIBERO eval already builds `observation.state`; it is now passed through `M1Inference.step(..., state=...)` as `batch_states` for `predict_action()`. Baseline configs ignore the extra payload.
- 2026-05-21 | AnchorVLA 1-step smoke on `server64` was cancelled after hanging past Qwen load, likely at remote DINO torch hub resolution. `InternVLA/model/modules/dino_model/dino.py` now prefers the existing local DINOv2 hub checkout and weights when present, avoiding remote hub calls in training jobs.
- 2026-05-21 | AnchorVLA-traj now has a first-class config at `InternVLA/config/training/anchorvla_traj_libero_4suite.yaml`. It uses `libero_anchor_4suite`, returns `state` and `anchor_targets`, and enables Contact Anchor Bridge.
- 2026-05-21 | Training-loop eval now passes `batch_states` to `predict_action()` when available. If Contact Anchor Bridge is enabled and eval samples lack `state`, it raises immediately instead of silently running with missing bridge input.
- 2026-05-21 | AnchorVLA 1-step smoke job `78278` completed on `server34`: forward, anchor losses, backward, optimizer step, logging, and final checkpoint save all succeeded. Step 1 logged `action_loss=2.4967`, `action_dit_loss=0.8972`, `anchor_loss=1.5995`, and all anchor valid counts were `1.0`. DeepSpeed emitted non-fatal Triton autotune `FileNotFoundError` atexit warnings after training completion.
- 2026-05-22 | LIBERO LeRobot metadata says `observation.state` is `[x, y, z, axis_angle1, axis_angle2, axis_angle3, gripper, gripper]`. The current eval code constructs the same semantic order from `robot0_eef_pos`, `quat2axisangle(robot0_eef_quat)`, and `robot0_gripper_qpos`. `Libero4in1DataConfig` names dims 3-5 as `roll/pitch/yaw` and dim 6 as `pad`; this is an indexing alias convention, not evidence of axis-angle-to-Euler conversion.
- 2026-05-22 | In LIBERO state, `state.pad` is not skipped by dataloader or Contact Anchor Bridge. It indexes `observation.state[6]`, the first gripper qpos dimension; `state.gripper` indexes `observation.state[7]`, the second gripper qpos dimension. The name likely exists because `modality.json` needs unique subkeys for the 8-D unified state layout.
- 2026-05-22 | Anchor target visualization examples and state schema notes are summarized in `docs/experiments/anchorvla_traj/anchor_targets.md`; generated figures were pruned during the repository slimming pass.
- 2026-05-22 | Canonical state/action padding is deferred. Current InternVLA-M1 action training uses fixed `action_dim` without action-channel padding or masked diffusion loss. Future mixed-embodiment training needs canonical layouts, `state_mask/action_mask`, masked losses, and robot-specific adapters; see `future_canonical_padding.md`.
- 2026-05-22 | AnchorVLA-traj 50-step random-sample probe job `78823` completed on `server21` and saved `playground/Checkpoints/anchorvla_traj_probe_78823/final_model`. This confirms the training loop stays stable beyond a one-step smoke and no-event masks produce zero phase/distance/approach valid counts when expected. It is not evidence of overfit or learning because each step sampled different data.
- 2026-05-22 | Added `datasets.vla_data.debug_fixed_sample` as an explicit debug-only dataloader option for single-sample overfit. When enabled, `LeRobotMixtureDataset` validates `dataset_index` and `step_index`, then always returns that trajectory step and reports length `1`. Default behavior is unchanged.
- 2026-05-22 | AnchorVLA-traj single-sample overfit job `78828` completed on `server31` with fixed `libero_goal` sample `trajectory_id=0, base_index=0`. Step 10 logged `anchor_loss=0.1176`, `action_dit_loss=1.1105`; step 300 logged `anchor_loss=2.16e-4`, `action_dit_loss=0.1448`, with all anchor valid counts `1.0`. This satisfies the immediate overfit check for the current auxiliary target heads. The final checkpoint is `playground/Checkpoints/anchorvla_traj_overfit_one_78828/final_model`.
- 2026-05-22 | AnchorVLA-traj 4-suite random-sampling probe job `78841` completed on `server31` with `DATA_MIX=libero_anchor_4suite`, batch size `1`, `200` steps. It verified mixed-suite sampling, forward/backward, anchor loss logging, and final save for the formal 4-suite mixture. Logged valid counts were `1.0` for the sampled steps. This is a stability probe, not a convergence result. Final checkpoint: `playground/Checkpoints/anchorvla_traj_4suite_probe_20260522_155540/final_model`.
- 2026-05-22 | Do not keep a separate frozen AnchorVLA-traj formal config. Current `anchorvla_traj_libero_4suite.yaml` sets `freeze_modules: ''` for cleaner comparison against InternVLA-M1. Previous AnchorVLA smoke/probe jobs were run before this decision under the temporary frozen setting and should be treated as stability checks only.
- 2026-05-22 | Agreed next architecture step: replace the simple Anchor Bridge with a contact-query bridge and compare Anchor-Replace, Anchor-AdaLN, and Anchor-CrossAttn injection variants. Current design details are in `docs/experiments/anchorvla_traj/bridge_v2.md`.
- 2026-05-22 | LIBERO-Pro should be integrated as an evaluation target for checkpoints trained on `libero_anchor_4suite`. Do not mix LIBERO-Pro into the first training mixture; use it to measure transfer / generalization after four-suite training.
- 2026-05-22 | Future parallel agents may use new worktrees for disjoint AnchorVLA model design or LIBERO-Pro adapter work. Keep ownership boundaries explicit; avoid concurrent edits to the same model/action-head files.
- 2026-05-22 | Main Anchor Bridge should target about 40% of action expert parameter count. This is a capacity target, not a guessed YAML value; measure and record actual parameter counts before formal training.
- 2026-05-22 | Contact Anchor Bridge V2 uses QFormer tokens only as semantic input and shares one bridge across `replace`, `adaln`, and `cross_attn` variants. Bridge-side DINO cross-attention remains disabled for first formal comparison. The chosen 3-layer bridge is 39.4% of the replace action expert; AdaLN and cross-attention ratios are lower because those variants add parameters inside the action expert. Parameter-count JSON from `scripts/anchorvla/count_anchorvla_params.py` is recorded below.

```json
{
  "action_model": {
    "total": 100693255,
    "trainable": 100693255
  },
  "bridge_to_action_total_ratio": 0.3937734558287941,
  "bridge_to_action_trainable_ratio": 0.3937734558287941,
  "config": "InternVLA/config/training/anchorvla_traj_libero_4suite_replace.yaml",
  "contact_anchor_bridge": {
    "total": 39650331,
    "trainable": 39650331
  },
  "timm_backend": "parameter_count_stub"
}
```

```json
{
  "action_model": {
    "total": 143216647,
    "trainable": 143216647
  },
  "bridge_to_action_total_ratio": 0.2768556018491342,
  "bridge_to_action_trainable_ratio": 0.2768556018491342,
  "config": "InternVLA/config/training/anchorvla_traj_libero_4suite_adaln.yaml",
  "contact_anchor_bridge": {
    "total": 39650331,
    "trainable": 39650331
  },
  "timm_backend": "parameter_count_stub"
}
```

```json
{
  "action_model": {
    "total": 114868231,
    "trainable": 114868231
  },
  "bridge_to_action_total_ratio": 0.3451810013510176,
  "bridge_to_action_trainable_ratio": 0.3451810013510176,
  "config": "InternVLA/config/training/anchorvla_traj_libero_4suite_cross_attn.yaml",
  "contact_anchor_bridge": {
    "total": 39650331,
    "trainable": 39650331
  },
  "timm_backend": "parameter_count_stub"
}
```

- 2026-05-22 | Anchor Bridge V2 compute-node verification completed cleanly. Smoke jobs: `78974` replace on `server34` (`action_loss=2.6101`, `action_dit_loss=0.9768`, `anchor_loss=1.6333`), `78975` adaln on `server39` (`action_loss=3.6509`, `action_dit_loss=0.9770`, `anchor_loss=2.6738`), and `78973` cross_attn on `server34` (`action_loss=3.3818`, `action_dit_loss=0.9770`, `anchor_loss=2.4048`). All exited `0:0` and saved final models; DeepSpeed still emits non-fatal Triton autotune `FileNotFoundError` atexit warnings.
- 2026-05-22 | The formal V2 `cross_attn` config now staggers DiT context injection: DINO cross-attention uses even layers from 0, Anchor cross-attention uses odd layers from 1. This replaced the earlier same-layer schedule used by smoke job `78973`. Local config test passed, and compute-node smoke job `79019` on `server31` passed with `action_loss=3.4139`, `action_dit_loss=0.9770`, `anchor_loss=2.4369`, all anchor valid counts `1.0`, and exit `0:0`. The first retry job `79015` on `server64` was cancelled after slow startup and is not evidence of a code failure.
- 2026-05-22 | Transformers 4.56 compatibility probe: direct dependency-floating install pulled `numpy==2.2.6` and broke `pyarrow` during dataloader parquet reads (`_ARRAY_API not found`). Controlled overlay with only `transformers==4.56.0` and `tokenizers==0.22.2` kept `numpy==1.26.4`/`pyarrow==14.0.1`; Qwen2.5-VL import/local config/processor, DINOv3 ViT class/config, and AnchorVLA 1-step smoke job `79043` all passed. Qwen AutoProcessor warns that 4.56 defaults to fast image processor; use `use_fast=False` to preserve old processor behavior.
- 2026-05-22 | Fixed-sample overfit passed for all three Bridge V2 variants. Replace job `78976` went from step10 `action_dit_loss=1.1161`, `anchor_loss=0.1116` to step300 `action_dit_loss=0.1440`, `anchor_loss=5.38e-6`. AdaLN short job `78980` went from step10 `action_dit_loss=1.0911`, `anchor_loss=0.1002` to step150 `action_dit_loss=0.0933`, `anchor_loss=9.74e-5`. CrossAttn short job `78981` went from step10 `action_dit_loss=1.1261`, `anchor_loss=0.2042` to step150 `action_dit_loss=0.4046`, `anchor_loss=4.37e-5`.
- 2026-05-22 | Replace 4-suite training probe job `78987` on `server34` completed with `DATA_MIX=libero_anchor_4suite`, batch size `1`, `50` steps, and final save. It verified mixed-suite sampling, state/anchor target loading, forward/backward, and logging for the V2 bridge. Step10 logged `action_loss=1.4177`, `action_dit_loss=1.1189`, `anchor_loss=0.2988`; step50 logged `action_loss=1.2473`, `action_dit_loss=0.9714`, `anchor_loss=0.2759`, with all anchor valid counts `1.0` for the logged steps.
- 2026-05-22 | Dataloader benchmark job `78988` on `server30` completed for `libero_anchor_4suite`, batch size `11`, `8` workers, `100` measured batches. Baseline runs were `263.17` and `265.13` samples/s. `return_state + return_anchor_targets` runs were `263.44` and `258.28` samples/s. The measured anchor-target path is within run-to-run noise of baseline on this node; no dataloader-speed regression is visible in this check.
- 2026-05-23 | `internvla-m1` now uses `transformers==4.56.0` and `tokenizers==0.22.2`; backup env is `/public/home/chenglongyan/apps/miniconda3/envs/internvla-m1-backup` with the old 4.52.3/0.21.4 stack. Upgrade job `79941` completed on `server63` with exit `0:0`; dependency diff changed only Transformers and Tokenizers, while `numpy==1.26.4` and `pyarrow==14.0.1` stayed fixed. Qwen `AutoProcessor` calls in model/VLM dataloader now pass `use_fast=False`. A stale incomplete `transformers-4.52.3.dist-info` from the first failed upgrade attempt had to be removed after validating complete 4.56 metadata; otherwise Accelerate saw `metadata.version("transformers") == None`.
- 2026-05-23 | DINOv3 integration should keep the existing DINO external interface stable: `prepare_dino_input()` returns image tensors and `forward()` returns patch-only tokens `[B * num_view, num_patch_tokens, hidden_dim]`. The first DINOv3 path uses ViT/16 with `image_size=256` so token count stays `256`, matching current DINOv2 ViT/14 at `224`. Current DINOv3 details are in `docs/current/dinov3_backbone.md`.
- 2026-05-23 | First DINOv3 backend is Transformers-only and keeps DINOv2 as the config default. DINOv3 `forward()` extracts only the final expected patch-token block from `last_hidden_state` and raises on ambiguous short sequences; no CLS/register tokens are routed downstream. `framework.dino.load_pretrained` defaults to true but can be set false for no-weight structure smoke tests. Transformers DINOv3 creates a zero-sized `embeddings.register_tokens` parameter when `num_register_tokens=0`; it must be non-trainable and optimizer param groups must filter zero-sized parameters or DeepSpeed ZeRO fails during parameter linkage. No-weight `dinov3_vitl16` must use real ViT-L metadata: hidden 1024, 24 layers, 16 heads, MLP 4096, 4 register tokens. `anchorvla_traj_libero_4suite_replace_dinov3.yaml` is a controlled ablation config, not a replacement for main DINOv2 configs. Structure smoke job `80105` completed on `server46` with exit `0:0`; it used randomly initialized DINOv3 (`load_pretrained=false`) and does not verify pretrained HF weight loading.
- 2026-05-24 | Real DINOv3 ViT-L/16 pretrained weights are now available at `playground/Pretrained_models/dinov3-vitl16-pretrain-lvd1689m`. HF and hf-mirror were unreachable from compute nodes, but ModelScope raw endpoints worked. Download job `80129` verified SHA256 and wrapper CUDA output `(2, 256, 1024)` with `zero_param_count=0`. Real-weight training checks also passed: 1-step smoke `80133`, fixed-sample 50-step overfit `80145`, and 4-suite 20-step probe `80150`, all with Slurm exit `0:0`. The overfit anchor loss went from step10 `0.0551` to step50 `4.33e-4`; the 4-suite probe is only a mixed-path stability check, not a convergence result. Added CLI override forwarding to the overfit/probe Slurm scripts so local DINOv3 weight directories can be passed without editing YAML.
- 2026-05-24 | AnchorVLA-full geometry teacher will use latest VGGT-Omega, not original VGGT, and only at training time. Local checkpoint `playground/Pretrained_models/VGGT-Omega/vggt_omega_1b_512.pt` downloaded successfully with SHA256 `c02da418b18bb01d0392598d3f6147366bcde1bb70fd08a5e3bf7925b0667934`. Real smoke job `81700` loaded it strictly and produced `camera_and_register_tokens (1,2,17,2048)`, with `registers (1,2,16,2048)`, `depth (1,2,448,624,1)`, and peak H200 memory `6282MiB`. First teacher design should prioritize register-token latent distillation over dense depth/contact-point pseudo labels.
- 2026-05-24 | AnchorVLA V2 replace single-GPU `PER_DEVICE_BATCH_SIZE=36`, `GRADIENT_ACCUMULATION_STEPS=1` probe job `80867` failed with CUDA OOM on `server08` during DINOv2 forward at step 2. The 140GB GPU had only 53MiB free, with 137.63GiB allocated by PyTorch. This is a model activation/GPU memory limit, not evidence of dataloader or anchor-target cache failure. Current LIBERO 4-suite size is 1693 episodes / 273465 steps. Current in-memory target cache estimate is about 58 bytes per step for numpy payload, or 15.1MiB per worker if that worker eventually sees all four suites; 8 dataloader workers would be roughly 121MiB payload plus Python dict/array overhead. Cache growth is bounded by number of episodes and does not grow indefinitely with training steps.
- 2026-05-24 | AnchorVLA V2 replace 2-GPU ZeRO-2 global batch 36 probe job `80879` completed on `server14` with exit `0:0`. It used `zero2_bf16.yaml`, `num_processes=2`, `PER_DEVICE_BATCH_SIZE=18`, `GRADIENT_ACCUMULATION_STEPS=1`, effective global batch 36, and ran 20 steps. DeepSpeed confirmed `world_size=2`, `zero_optimization_stage=2`, `train_batch_size=36`, `train_micro_batch_size_per_gpu=18`. Step20 logged `action_loss=2.2811`, `action_dit_loss=0.9228`, `anchor_loss=1.3583`, and saved `playground/Checkpoints/anchorvla_traj_replace_zero2_2gpu_global36_probe_20260524_123344/final_model`. This shows batch 36 is feasible when split across 2 GPUs; keeping 36 per GPU is not expected to help the single-GPU activation OOM.
- 2026-05-24 | GPU memory sampling for the same 2-GPU ZeRO-2 global batch 36 setting was run in job `80897` on `server63` for 5 steps. `nvidia-smi` was sampled once per second. Peak memory was GPU0 `100249MiB / 143771MiB` and GPU1 `100261MiB / 143771MiB`; roughly 100.3GiB used per H200 with about 43GiB headroom. The first attempt job `80892` failed before training due a shell quoting error in an inline `sbatch --wrap`, not due model code.
- 2026-05-24 | AnchorVLA V2 replace 2-GPU ZeRO-2 per-GPU batch 36 / global batch 72 probe job `80909` completed on `server63` with exit `0:0` for 3 steps. DeepSpeed confirmed `train_batch_size=72`, `train_micro_batch_size_per_gpu=36`, `world_size=2`, and `zero_optimization_stage=2`. `nvidia-smi` 1s sampling peaked at GPU0 `142057MiB / 143771MiB` and GPU1 `142067MiB / 143771MiB`. This is runnable on the sampled H200 node but leaves only about 1.7GiB free per GPU, so it is not a robust formal-training setting without further memory margin.
- 2026-05-24 | Formal AnchorVLA ablation configs now use `contact_anchor_bridge.anchor_loss_weight: 0.5` and `trainer.gradient_accumulation_steps: 1`. With 4 GPUs and per-device batch size 32, the intended effective global batch is 128. The loss implementation keeps logged `anchor_loss` unweighted and adds `anchor_weighted_loss` so `action_loss = action_dit_loss + anchor_weighted_loss` is auditable. Online HF downloads should not be relied on inside Slurm jobs; pre-populated cache or explicit local directories are acceptable.
- 2026-05-24 | Four 4-GPU batch-32 smoke jobs passed before formal ablations: `81107` replace, `81108` adaln, `81109` cross_attn, `81110` replace_dinov3, all exit `0:0` with `Total batch size = 128` and three optimizer steps. On this cluster, `--exclusive` can expose all 8 node GPUs even when requesting `--gres=gpu:4`; the formal launcher must set `CUDA_VISIBLE_DEVICES=0,1,2,3` internally to keep `run_libero_train.sh` at 4 processes.
- 2026-05-24 | Final formal ablation packing uses two 4-GPU Slurm jobs per 8-GPU node, not `--exclusive`. In this cgroup setup, each 4-GPU job sees logical `CUDA_VISIBLE_DEVICES=0,1,2,3`; Slurm maps those logical IDs to different physical GPU bus IDs. Do not manually set `4,5,6,7` inside a 4-GPU job. Final jobs are `81220` replace + `81221` adaln on `server33`, and `81222` cross_attn + `81223` replace_dinov3 on `server26`; all reached step 10 with total batch 128.
