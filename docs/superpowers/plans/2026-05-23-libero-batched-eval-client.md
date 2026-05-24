# LIBERO Batched Eval Client Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a batched LIBERO/LIBERO-Pro evaluation client that runs one task shard with multiple OffScreenRenderEnv instances and one batched policy server request per action chunk.

**Architecture:** Keep the existing single-env `eval_libero.py` intact. Add a focused batch action/cache helper to `examples/LIBERO/model2libero_interface.py`, then add `examples/LIBERO/eval_libero_batched.py` for one-suite/one-task shard execution with configurable `parallel_envs`. Extend `scripts/run_scripts/run_libero_pro_eval_matrix.sh` with `EVAL_CLIENT=single|batched`.

**Tech Stack:** Python, tyro, LIBERO OffScreenRenderEnv, AnchorVLA WebSocket policy server, pytest, Slurm shell scripts.

---

### Task 1: Batch Inference Helper

**Files:**
- Modify: `examples/LIBERO/model2libero_interface.py`
- Create: `tests/model/test_libero_batched_inference.py`

- [ ] **Step 1: Write failing tests**

Add tests that construct a fake WebSocket client returning batched normalized action chunks and verify:

```python
def test_batched_inference_fetches_one_chunk_for_all_slots():
    # Two slots request step 0. The helper should make one client.infer call
    # with two samples and return one raw action per slot.
```

```python
def test_batched_inference_reuses_cached_chunk_until_chunk_boundary():
    # A second step within the same action chunk should not call client.infer
    # again and should return the second cached action for each slot.
```

- [ ] **Step 2: Run tests to verify they fail**

Run:

```bash
/public/home/chenglongyan/apps/miniconda3/envs/internvla-m1/bin/python -m pytest tests/model/test_libero_batched_inference.py -q
```

Expected: fails because the batch helper does not exist.

- [ ] **Step 3: Implement minimal helper**

Add a `BatchedM1Inference` class that:

- Uses the same checkpoint stats and resize logic as `M1Inference`.
- Owns one `WebsocketClientPolicy`.
- Maintains per-slot `raw_actions` caches.
- Exposes `reset_slot(slot_id, task_description)` and `step_many(slot_inputs)`.
- Calls server only for active slots whose `step % action_chunk_size == 0`.

- [ ] **Step 4: Run tests to verify they pass**

Run:

```bash
/public/home/chenglongyan/apps/miniconda3/envs/internvla-m1/bin/python -m pytest tests/model/test_libero_batched_inference.py -q
```

Expected: pass.

### Task 2: Batched Eval Client

**Files:**
- Create: `examples/LIBERO/eval_libero_batched.py`
- Test: `tests/model/test_libero_batched_eval_args.py`

- [ ] **Step 1: Write failing tests**

Add tests for CLI-safe pure helpers:

```python
def test_partition_trial_indices_batches_by_parallel_envs():
    assert list(partition_trial_indices(total_trials=5, parallel_envs=2)) == [[0, 1], [2, 3], [4]]
```

```python
def test_batched_eval_requires_single_task_id():
    with pytest.raises(ValueError):
        validate_batched_eval_task_ids([0, 1])
```

- [ ] **Step 2: Run tests to verify they fail**

Run:

```bash
/public/home/chenglongyan/apps/miniconda3/envs/internvla-m1/bin/python -m pytest tests/model/test_libero_batched_eval_args.py -q
```

Expected: fails because `eval_libero_batched.py` does not exist.

- [ ] **Step 3: Implement batched eval script**

Add `examples/LIBERO/eval_libero_batched.py` with:

- `Args` dataclass matching `eval_libero.py` plus `parallel_envs: int = 1`.
- `partition_trial_indices(total_trials, parallel_envs)`.
- `validate_batched_eval_task_ids(task_ids)` requiring one task.
- Batched shard loop over trial batches.
- One `OffScreenRenderEnv` per active trial.
- Dummy-action warmup for all slots.
- Batched model requests through `BatchedM1Inference`.
- Per-slot success accounting and `save_eval_summary`.

- [ ] **Step 4: Run tests and py_compile**

Run:

```bash
/public/home/chenglongyan/apps/miniconda3/envs/internvla-m1/bin/python -m pytest tests/model/test_libero_batched_eval_args.py tests/model/test_libero_batched_inference.py -q
/public/home/chenglongyan/apps/miniconda3/envs/internvla-m1/bin/python -m py_compile examples/LIBERO/eval_libero_batched.py
```

Expected: pass.

### Task 3: Shell Runner Integration

**Files:**
- Modify: `scripts/run_scripts/run_libero_pro_eval_matrix.sh`

- [ ] **Step 1: Add shell syntax test expectation**

Use existing `bash -n` verification after changes.

- [ ] **Step 2: Implement runner flags**

Add:

```bash
eval_client="${EVAL_CLIENT:-single}"
parallel_envs="${PARALLEL_ENVS:-1}"
```

Manifest should print both. When `eval_client=batched`, call `examples/LIBERO/eval_libero_batched.py` and pass `--args.parallel-envs`.

- [ ] **Step 3: Run shell syntax check**

Run:

```bash
bash -n scripts/run_scripts/run_libero_pro_eval_matrix.sh scripts/run_scripts/slurm_libero_pro_pretrained_matrix.sbatch
```

Expected: pass.

### Task 4: Verification and Smoke

**Files:**
- Modify: `AGENTS.md` if smoke yields a reusable conclusion.

- [ ] **Step 1: Run unit tests**

Run:

```bash
/public/home/chenglongyan/apps/miniconda3/envs/internvla-m1/bin/python -m pytest tests/model/test_libero_suite_config.py tests/model/test_libero_video_utils.py tests/model/test_libero_batched_inference.py tests/model/test_libero_batched_eval_args.py -q
```

Expected: all pass.

- [ ] **Step 2: Submit tiny Slurm smoke**

Submit on `server34` only, with:

```bash
EVAL_CLIENT=batched
PARALLEL_ENVS=2
SUITES=libero_goal_lan
TASK_IDS=0
NUM_TRIALS_PER_TASK=2
SAVE_VIDEOS=0
```

Expected: job completes and result has `total_episodes=2`.

- [ ] **Step 3: Record conclusion**

If smoke passes, append a Memory line to `AGENTS.md` with the job id, node, suite/task, `parallel_envs`, and result.
