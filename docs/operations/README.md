# Operational Notes

This file stores useful but non-essential context migrated out of `AGENTS.md`.
Keep `AGENTS.md` as a short startup index; put longer experiment notes here.

## Local Operation Logs

- AnchorVLA long job history and detailed verification notes:
  `docs/operations/anchorvla_history.md`.
- Pruned result summaries and machine-readable result index:
  `docs/results/phase2_anchorvla_summary.md` and `results/results_index.json`.
- Phase2 has ended; its design, result table, and compressed reproduction pointers are in
  `docs/experiments/phase2/README.md`.

## Environment

- Project conda path: `/remote-home/share/chenglong/conda/bin/conda`.
- Preferred command form for project env:

```bash
/remote-home/share/chenglong/conda/bin/conda run -n internvla-m1 ...
```

## Model Notes

- `layer_qformer.grad_scale` is implemented in `LayerwiseQFormer.forward()`.
  `scale_hook()` reads `config.framework.layer_qformer.grad_scale` and scales
  only gradients flowing back to QFormer inputs. It does not scale QFormer
  parameter gradients.
- In the default prefix concatenation path this scales gradients to both Qwen
  hidden states and DINO/dino_pro input branches.
- Regression coverage: `tests/model/test_layerwise_qformer_grad_scale.py`
  verifies forward output is unchanged, input gradients are 0.5x, and QFormer
  parameter gradients are unchanged.
- This repo ignores `tests/`; use `git add -f` when committing new tests.
- Model loading optimization details are in
  `docs/current/model_loading_optimization.md`. Core rule: use
  `CheckpointLoadPlan` to skip base weights only when a full checkpoint covers
  Qwen/DINO; partial reload with missing keys or incomplete coverage must fail
  fast.
- Training precision control details are in
  `docs/current/precision_control.md`. Core rule: `trainer.mixed_precision` is
  the single source of truth; DeepSpeed launch configs only choose ZeRO/resource
  strategy and the runtime checks resolved precision plus main-module dtypes.

## Phase 2

Phase2 DiT-DINO 条件注入实验已结束；唯一保留说明、结果表和压缩复现入口见 `docs/experiments/phase2/README.md`。

## LIBERO

- Bbox zero-shot visualization script:
  `scripts/eval_scripts/visualize_libero_bbox_zeroshot.py`.
- The prompt must be read from
  `InternVLA/config/training/internvla_cotrain_libero.yaml` at
  `datasets.vla_data.CoT_prompt`.
- Local LIBERO mp4 files failed with decord (`cannot find video stream`), so
  the script uses PyAV decoding.
- 2026-04-27 large-model smoke blocked during `import torch` in a low-level
  `cxiWaitEventWait`; this was unrelated to sampling, prompt construction, or
  video reading.
- Completed visualization output:
  `results/bbox_zeroshot/libero_10_no_noops/index.html`; overview:
  `contact_sheet_overview.jpg`.
- For the completed 2-model x 2-view x 30-sample run, PyTorch initialization
  needed enough time and these env vars:

```bash
NCCL_IB_DISABLE=1 NCCL_P2P_DISABLE=1 FI_PROVIDER=tcp
```

## SimplerEnv

- Policy server can misread `DEBUG=release` as a debugpy request. Start server
  with `env -u DEBUG` and keep:

```bash
NCCL_IB_DISABLE=1 NCCL_P2P_DISABLE=1 FI_PROVIDER=tcp
```

- Loading large checkpoints such as `InternVLA-M1-Pretrain-RT-1-Bridge` can
  take close to 10 minutes. Do not treat a not-yet-open port as a hang too
  early; use a long server-ready timeout and reuse loaded servers where
  possible.
- WidowX mini smoke for `InternVLA-M1-Pretrain-RT-1-Bridge`:
  `results/simpler_env/20260429_mini_widowx_bridge_1ep/steps_50000_pytorch_model.pt/eval_results.json`,
  success rate 3/4 = 0.75.
- Google Robot drawer ray tracing keeps `shader_dir=rt`, but default render
  config sets `rt_use_denoiser=False` to avoid OptiX denoiser failure.
  `--enable-raytracing-denoiser` restores original behavior.
- Single policy server / multi-client Google Robot visual matching launcher:
  `examples/SimplerEnv/run_google_robot_visual_matching_parallel_benchmark.sh`.
  Use `PARALLEL_JOBS` for concurrency; each worker writes under
  `${LOGGING_DIR}/.workers/job_*/`; final summary merges `task_results.jsonl`.
- SimplerEnv evaluator was patched in
  `/remote-home/share/chenglong/Workplace/SimplerEnv/simpler_env/evaluation/maniskill2_evaluator.py`
  to stop the episode loop on `done`, `predicted_terminated`, or `truncated`.
  Regression: `tests/SimplerEnv/test_maniskill2_evaluator.py`.
- `examples/SimplerEnv/result_utils.py` writes `task_summary.md` next to
  `eval_results.json`, with README-style coarse task aggregation.
- Google Robot visual matching scripts should pass
  `--expected-runs 244 --expected-episodes 864`. `result_utils` records
  `eval_results.json["completeness"]` and fails fast on missing runs/episodes,
  zero-episode records, or inconsistent `success_arr` length.
- Parallel benchmark entry points share
  `examples/SimplerEnv/parallel_benchmark_utils.sh`. They must record `$!` PIDs
  and reclaim workers with `kill -0` + `wait "$pid"`; do not use `jobs -pr` to
  infer completion.

## VGGT

- VGGT repo is at `third_party/vggt`, commit
  `44b3afbd1869d8bde4894dd8ea1e293112dd5eba`.
- `third_party/` is ignored and should be treated as read-only unless the user
  explicitly asks otherwise.
- Local VGGT-1B weights:
  `playground/Pretrained_models/VGGT-1B`, containing `config.json` and
  `model.safetensors`.
- Prefer offline load:

```python
VGGT.from_pretrained("playground/Pretrained_models/VGGT-1B")
```

- `internvla-m1-xformers` has editable VGGT plus `opencv-python==4.11.0.86`
  and `xformers==0.0.29.post3` installed with `--no-deps`, keeping
  `torch==2.6.0`, `torchvision==0.21.0`, `transformers==4.52.3`, and
  `triton==3.2.0`.
- VGGT/InternVLA imports and xformers CUDA attention smoke passed.

## RoboInter

- 2026-06-01 download diagnostic: on compute nodes, `clashon` plus
  `https://huggingface.co` failed with SSL EOF across multiple nodes.
  `https://hf-mirror.com` 100MB range speed on `server53` was about 12.9 MB/s.
- Official `hf download --local-dir` writing directly to
  `/public/.../RoboInter-Data` triggered `OSError: [Errno 37] No locks
  available`, even with `--max-workers 1`.
- Do not keep retrying HuggingFace CLI local-dir downloads directly onto
  `/public`; use a method that avoids HuggingFace local-dir locks or first
  solve the filesystem lock issue.
