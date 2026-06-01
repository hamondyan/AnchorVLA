# Operations Notes

This file stores operational context that is useful only when running jobs,
debugging environment issues, or downloading data. It is not part of the default
design context.

## Cluster Rules

- `mgmtserver02` is for code reading, editing, git, and light static checks.
- Data downloads, training, eval, model smoke tests, dataloader benchmarks, and
  real checkpoint validation belong on Slurm compute nodes.
- Slurm top-level logs are ignored and should not be committed.

## Environment

- Main project environment: `internvla-m1`.
- Preferred explicit env path in scripts:

```text
/public/home/chenglongyan/apps/miniconda3/envs/internvla-m1
```

- Qwen `AutoProcessor` must use `use_fast=False` to preserve the old image
  processing behavior.
- Management-node Python/Torch import stalls do not prove the compute-node
  training environment is broken; use job logs and exit codes.

## Eval Notes

- For LIBERO, read `examples/LIBERO/README.md` before testing checkpoints.
  Server/client checkpoint, port, and checkpoint-specific unnormalization stats
  must match. Archived Contact Anchor Bridge checkpoints also need robot state.
- For SimplerEnv, read `examples/SimplerEnv/README.md` before testing
  checkpoints. Choose GPU/port deliberately and keep server/client ports
  consistent.
- SimplerEnv policy server can misread `DEBUG=release`; start with `env -u
  DEBUG` if needed.
- Large checkpoint loading can take several minutes. Do not treat a not-yet-open
  port as a hang too early.

## Download Notes

- Formal training and verification should not rely on live HuggingFace
  downloads inside Slurm jobs. Use local weights under
  `playground/Pretrained_models/` or verified caches.
- RoboInter diagnostic from 2026-06-01: `clashon` plus
  `https://huggingface.co` failed with SSL EOF across multiple compute nodes;
  `https://hf-mirror.com` 100MB range speed on `server53` was about 12.9 MB/s.
- Official `hf download --local-dir` writing directly to
  `/public/.../RoboInter-Data` triggered `OSError: [Errno 37] No locks
  available`, even with `--max-workers 1`. Avoid HuggingFace CLI local-dir
  downloads directly onto `/public` unless the filesystem lock issue is solved.
- Prefer staged downloads on compute-node local `/tmp`, with per-file size
  checks before copying to shared storage and enough free-space checks to avoid
  filling `/tmp`.

## Third-Party Repos

- `third_party/` is ignored and should be treated as read-only unless the user
  explicitly asks otherwise.
- VGGT-Omega is a training-time teacher candidate only. Do not run it at
  inference time.
