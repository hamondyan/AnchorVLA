# LIBERO Multi-Task Batched Eval Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a multi-task mode to the LIBERO batched eval client so a single client process can run `parallel_tasks * parallel_envs` env slots for one suite wave.

**Architecture:** Keep the existing policy server and `BatchedM1Inference` helper. Extend scheduler utilities with task-wave partitioning, then update `eval_libero_batched.py` to build slots from multiple task ids and save per-task summaries. Wire `PARALLEL_TASKS` through the existing shell runner and Slurm wrapper.

**Tech Stack:** Python, tyro, LIBERO OffScreenRenderEnv, AnchorVLA WebSocket policy server, pytest, Slurm shell scripts.

---

### Task 1: Commit Current Single-Task Batched Baseline

**Files:**
- Existing dirty files under `examples/LIBERO/`, `tests/model/`, `scripts/run_scripts/`, `docs/superpowers/plans/`, and `AGENTS.md`.

- [ ] **Step 1: Run baseline verification**

```bash
/public/home/chenglongyan/apps/miniconda3/envs/internvla-m1/bin/python -m pytest tests/model/test_libero_suite_config.py tests/model/test_libero_video_utils.py tests/model/test_libero_batched_inference.py tests/model/test_libero_batched_eval_args.py -q
/public/home/chenglongyan/apps/miniconda3/envs/internvla-m1/bin/python -m py_compile examples/LIBERO/eval_libero.py examples/LIBERO/eval_libero_batched.py examples/LIBERO/model2libero_interface.py examples/LIBERO/batched_eval_utils.py
bash -n scripts/run_scripts/run_libero_pro_eval_matrix.sh scripts/run_scripts/slurm_libero_pro_pretrained_matrix.sbatch
```

Expected: tests pass, compile exits 0, shell syntax exits 0.

- [ ] **Step 2: Commit baseline**

```bash
git add AGENTS.md examples/LIBERO/eval_libero.py examples/LIBERO/model2libero_interface.py examples/LIBERO/suite_config.py examples/LIBERO/batched_eval_utils.py examples/LIBERO/eval_libero_batched.py tests/model/test_libero_suite_config.py tests/model/test_libero_batched_inference.py tests/model/test_libero_batched_eval_args.py docs/superpowers/plans/2026-05-23-libero-batched-eval-client.md
git add -f scripts/run_scripts/run_libero_pro_eval_matrix.sh scripts/run_scripts/slurm_libero_pro_pretrained_matrix.sbatch
git commit -m "feat: add LIBERO batched eval client"
```

Expected: one commit containing the already verified single-task batched client.

### Task 2: Add Scheduler Tests

**Files:**
- Modify: `tests/model/test_libero_batched_eval_args.py`
- Modify: `examples/LIBERO/batched_eval_utils.py`

- [ ] **Step 1: Write failing tests**

Add:

```python
def test_partition_task_ids_batches_by_parallel_tasks():
    assert list(partition_task_ids([0, 1, 2], parallel_tasks=2)) == [[0, 1], [2]]


def test_partition_task_ids_rejects_non_positive_parallel_tasks():
    with pytest.raises(ValueError, match="parallel_tasks"):
        list(partition_task_ids([0, 1], parallel_tasks=0))
```

- [ ] **Step 2: Run test to verify it fails**

```bash
/public/home/chenglongyan/apps/miniconda3/envs/internvla-m1/bin/python -m pytest tests/model/test_libero_batched_eval_args.py -q
```

Expected: fails because `partition_task_ids` does not exist.

- [ ] **Step 3: Implement minimal scheduler helper**

Add to `examples/LIBERO/batched_eval_utils.py`:

```python
def partition_task_ids(task_ids: list[int], parallel_tasks: int):
    if parallel_tasks <= 0:
        raise ValueError(f"parallel_tasks must be positive, got {parallel_tasks}")
    for start in range(0, len(task_ids), parallel_tasks):
        yield task_ids[start : start + parallel_tasks]
```

- [ ] **Step 4: Run test to verify it passes**

```bash
/public/home/chenglongyan/apps/miniconda3/envs/internvla-m1/bin/python -m pytest tests/model/test_libero_batched_eval_args.py -q
```

Expected: pass.

### Task 3: Extend Batched Eval Client

**Files:**
- Modify: `examples/LIBERO/eval_libero_batched.py`
- Modify: `tests/model/test_libero_batched_eval_args.py`

- [ ] **Step 1: Add test for multi-task validation removal**

Replace the single-task validation expectation with coverage that multi-task partitioning accepts multiple ids through `partition_task_ids`. Keep `validate_batched_eval_task_ids` only if needed for backward compatibility.

- [ ] **Step 2: Run focused tests**

```bash
/public/home/chenglongyan/apps/miniconda3/envs/internvla-m1/bin/python -m pytest tests/model/test_libero_batched_eval_args.py -q
```

Expected: pass after scheduler helper exists.

- [ ] **Step 3: Implement multi-task slots**

Update `Args`:

```python
parallel_tasks: int = 1
```

Update `EnvSlot`:

```python
task_id: int
max_steps: int
```

Update the eval loop to:

```python
for task_wave in partition_task_ids(task_ids, args.parallel_tasks):
    for trial_batch in partition_trial_indices(args.num_trials_per_task, args.parallel_envs):
        slots = []
        for task_id in task_wave:
            slots.extend(_create_slots_for_task(...))
        _run_slot_batch(slots=slots, model=model, num_steps_wait=args.num_steps_wait, save_videos=args.save_videos)
```

Update `_run_slot_batch` to use `slot.max_steps` instead of one task-wide `max_steps`.

- [ ] **Step 4: Verify local tests and compile**

```bash
/public/home/chenglongyan/apps/miniconda3/envs/internvla-m1/bin/python -m pytest tests/model/test_libero_batched_eval_args.py tests/model/test_libero_batched_inference.py -q
/public/home/chenglongyan/apps/miniconda3/envs/internvla-m1/bin/python -m py_compile examples/LIBERO/eval_libero_batched.py examples/LIBERO/batched_eval_utils.py
```

Expected: pass.

### Task 4: Runner Wiring

**Files:**
- Modify: `scripts/run_scripts/run_libero_pro_eval_matrix.sh`
- Modify: `scripts/run_scripts/slurm_libero_pro_pretrained_matrix.sbatch`

- [ ] **Step 1: Add `PARALLEL_TASKS` env handling**

In the shell runner:

```bash
parallel_tasks="${PARALLEL_TASKS:-1}"
```

Pass to batched client:

```bash
--args.parallel-tasks "${parallel_tasks}"
```

In the Slurm wrapper, export `PARALLEL_TASKS` in the manifest and child command environment.

- [ ] **Step 2: Verify shell syntax**

```bash
bash -n scripts/run_scripts/run_libero_pro_eval_matrix.sh scripts/run_scripts/slurm_libero_pro_pretrained_matrix.sbatch
```

Expected: pass.

### Task 5: Commit and Pressure Test

**Files:**
- Modify: `AGENTS.md` after Slurm results.

- [ ] **Step 1: Run full local verification**

```bash
/public/home/chenglongyan/apps/miniconda3/envs/internvla-m1/bin/python -m pytest tests/model/test_libero_suite_config.py tests/model/test_libero_video_utils.py tests/model/test_libero_batched_inference.py tests/model/test_libero_batched_eval_args.py -q
/public/home/chenglongyan/apps/miniconda3/envs/internvla-m1/bin/python -m py_compile examples/LIBERO/eval_libero.py examples/LIBERO/eval_libero_batched.py examples/LIBERO/model2libero_interface.py examples/LIBERO/batched_eval_utils.py
bash -n scripts/run_scripts/run_libero_pro_eval_matrix.sh scripts/run_scripts/slurm_libero_pro_pretrained_matrix.sbatch
```

Expected: pass.

- [ ] **Step 2: Commit multi-task implementation**

```bash
git add examples/LIBERO/eval_libero_batched.py examples/LIBERO/batched_eval_utils.py tests/model/test_libero_batched_eval_args.py docs/superpowers/specs/2026-05-24-libero-multitask-batched-eval-design.md docs/superpowers/plans/2026-05-24-libero-multitask-batched-eval.md
git add -f scripts/run_scripts/run_libero_pro_eval_matrix.sh scripts/run_scripts/slurm_libero_pro_pretrained_matrix.sbatch
git commit -m "feat: add LIBERO multitask batched eval"
```

Expected: one commit containing the scheduler and runner changes.

- [ ] **Step 3: Submit Slurm pressure test**

Use `server34` first:

```bash
sbatch -w server34 --export=ALL,EVAL_CLIENT=batched,PARALLEL_ENVS=50,PARALLEL_TASKS=2,SUITES=libero_goal_lan,TASK_IDS=0,1,NUM_TRIALS_PER_TASK=50,SAVE_VIDEOS=0 scripts/run_scripts/slurm_libero_pro_pretrained_matrix.sbatch
```

Expected: job reaches 100 episodes if the node can hold 100 MuJoCo envs.

- [ ] **Step 4: Record reusable conclusion**

Append one `AGENTS.md` Memory bullet with job id, node, env count, episode count, success count, and whether native abort occurred.
