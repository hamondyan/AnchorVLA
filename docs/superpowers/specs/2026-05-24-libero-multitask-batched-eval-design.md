# LIBERO Multi-Task Batched Eval Design

## Goal

Extend the LIBERO/LIBERO-Pro batched eval client from one task shard to one suite wave containing multiple tasks. The target pressure mode is:

```text
total_envs = parallel_tasks * parallel_envs
```

For the first production path, `parallel_envs=50` means one complete 50-trial LIBERO task shard, and `parallel_tasks=N` means running `N` full task shards in the same client process.

## Approach

The existing batched client already sends one policy request for many slots, and `BatchedM1Inference.step_many()` supports per-slot instructions. Multi-task eval therefore only needs a scheduler change on the client side:

- Keep one policy server.
- Keep one Python eval client process per suite shard.
- Build fixed waves of up to `parallel_tasks` task ids.
- For each wave, create up to `parallel_envs` env slots per task.
- Give every slot an explicit `task_id`, `episode_idx`, `task_description`, and `max_steps`.
- Save results grouped by task after each wave/batch.

This intentionally avoids dynamic refill. Static waves make pressure-test behavior easier to reason about: `parallel_tasks=2, parallel_envs=50` means exactly 100 MuJoCo envs at the peak.

## CLI Contract

`examples/LIBERO/eval_libero_batched.py` gains:

```text
--args.parallel-envs 50
--args.parallel-tasks 2
--args.task-ids 0,1
```

Runner env vars:

```text
EVAL_CLIENT=batched
PARALLEL_ENVS=50
PARALLEL_TASKS=2
TASK_IDS=0,1
```

If `TASK_IDS` is empty, the suite default is all tasks. `parallel_tasks=1` preserves the current one-task-at-a-time behavior.

## Failure Model

Large waves may native-abort inside MuJoCo or EGL. The client should fail fast; no fallback or silent retry is added. Because a process abort loses all live envs in that wave, the first pressure test should be `parallel_tasks=2` before trying `parallel_tasks=4`.

## Verification

Local verification covers pure scheduler behavior and Python syntax. Cluster verification uses Slurm:

1. Submit `parallel_tasks=2, parallel_envs=50, task_ids=0,1`.
2. If stable, submit `parallel_tasks=4, parallel_envs=50, task_ids=0,1,2,3`.
3. Record node, job id, exit state, total episodes, and success count in `AGENTS.md` Memory.
