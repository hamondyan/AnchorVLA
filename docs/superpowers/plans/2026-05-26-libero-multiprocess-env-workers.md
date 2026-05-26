# LIBERO Multiprocess Env Workers Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add an explicit multiprocess env stepping mode to `examples/LIBERO/eval_libero_batched.py` so LIBERO simulation/render can run in parallel while policy inference remains batched in the main process.

**Architecture:** Keep the existing serial code path as the default. Add small validation helpers, a focused worker module that owns LIBERO env lifecycle inside child processes, and a main-process coordinator that batches policy inference and dispatches one env step per active worker. Worker errors, timeouts, invalid actions, and malformed observations raise immediately.

**Tech Stack:** Python `multiprocessing` with the Linux `fork` start method, `numpy`, existing LIBERO eval helpers, existing `BatchedM1Inference`, pytest unit tests with fake envs.

---

### File Structure

- Modify `examples/LIBERO/batched_eval_utils.py`
  - Add explicit env-worker argument validation.
  - Keep this module import-light so tests do not require LIBERO assets.
- Create `examples/LIBERO/multiprocess_env_worker.py`
  - Define worker request/response message constants.
  - Filter and validate policy observation payloads.
  - Run one child-process worker loop with an injectable env factory for tests.
- Modify `examples/LIBERO/eval_libero_batched.py`
  - Add CLI args.
  - Route `serial` to the current path.
  - Add a multiprocess coordinator for one task shard.
- Modify `tests/model/test_libero_batched_eval_args.py`
  - Cover env-worker validation.
- Create `tests/model/test_libero_multiprocess_env_worker.py`
  - Cover observation filtering and fake-env worker protocol.

### Task 1: Validate Multiprocess Eval Args

**Files:**
- Modify: `examples/LIBERO/batched_eval_utils.py`
- Modify: `tests/model/test_libero_batched_eval_args.py`

- [ ] **Step 1: Write failing tests**

Append these tests to `tests/model/test_libero_batched_eval_args.py`:

```python
from examples.LIBERO.batched_eval_utils import validate_env_worker_config


def test_validate_env_worker_config_accepts_serial_defaults():
    validate_env_worker_config(
        env_step_mode="serial",
        env_workers=1,
        parallel_envs=4,
        task_ids=[0],
        action_source="policy",
    )


def test_validate_env_worker_config_accepts_multiprocess_policy():
    validate_env_worker_config(
        env_step_mode="multiprocess",
        env_workers=2,
        parallel_envs=4,
        task_ids=[0],
        action_source="policy",
    )


@pytest.mark.parametrize("env_workers", [0, -1])
def test_validate_env_worker_config_rejects_non_positive_workers(env_workers):
    with pytest.raises(ValueError, match="env_workers"):
        validate_env_worker_config(
            env_step_mode="multiprocess",
            env_workers=env_workers,
            parallel_envs=4,
            task_ids=[0],
            action_source="policy",
        )


def test_validate_env_worker_config_rejects_too_many_workers():
    with pytest.raises(ValueError, match="env_workers"):
        validate_env_worker_config(
            env_step_mode="multiprocess",
            env_workers=5,
            parallel_envs=4,
            task_ids=[0],
            action_source="policy",
        )


def test_validate_env_worker_config_rejects_replay_multiprocess():
    with pytest.raises(ValueError, match="replay"):
        validate_env_worker_config(
            env_step_mode="multiprocess",
            env_workers=2,
            parallel_envs=4,
            task_ids=[0],
            action_source="replay",
        )


def test_validate_env_worker_config_rejects_multiple_tasks_multiprocess():
    with pytest.raises(ValueError, match="single task"):
        validate_env_worker_config(
            env_step_mode="multiprocess",
            env_workers=2,
            parallel_envs=4,
            task_ids=[0, 1],
            action_source="policy",
        )
```

- [ ] **Step 2: Run the test and verify RED**

Run:

```bash
python3 -m pytest tests/model/test_libero_batched_eval_args.py -q
```

Expected: failure with `ImportError` or `AttributeError` for `validate_env_worker_config`.

- [ ] **Step 3: Implement validation**

Add to `examples/LIBERO/batched_eval_utils.py`:

```python
SUPPORTED_ENV_STEP_MODES = {"serial", "multiprocess"}
SUPPORTED_MULTIPROCESS_ACTION_SOURCES = {"policy", "dummy"}


def validate_env_worker_config(
    env_step_mode: str,
    env_workers: int,
    parallel_envs: int,
    task_ids: list[int],
    action_source: str,
) -> None:
    if env_step_mode not in SUPPORTED_ENV_STEP_MODES:
        raise ValueError(
            f"env_step_mode must be one of {sorted(SUPPORTED_ENV_STEP_MODES)}, got {env_step_mode!r}"
        )
    if env_workers <= 0:
        raise ValueError(f"env_workers must be positive, got {env_workers}")
    if parallel_envs <= 0:
        raise ValueError(f"parallel_envs must be positive, got {parallel_envs}")
    if env_workers > parallel_envs:
        raise ValueError(
            f"env_workers must be <= parallel_envs, got env_workers={env_workers}, parallel_envs={parallel_envs}"
        )
    if env_step_mode == "multiprocess":
        if len(task_ids) != 1:
            raise ValueError(f"multiprocess env stepping expects a single task id, got {task_ids}")
        if action_source not in SUPPORTED_MULTIPROCESS_ACTION_SOURCES:
            raise ValueError(
                "multiprocess env stepping supports action_source='policy' and action_source='dummy'; "
                f"got {action_source!r}"
            )
```

- [ ] **Step 4: Run the test and verify GREEN**

Run:

```bash
python3 -m pytest tests/model/test_libero_batched_eval_args.py -q
```

Expected: all tests in that file pass.

- [ ] **Step 5: Commit**

Run:

```bash
git add examples/LIBERO/batched_eval_utils.py tests/model/test_libero_batched_eval_args.py
git commit -m "test: validate LIBERO batched env worker args"
```

### Task 2: Add Worker Protocol And Fake-Env Tests

**Files:**
- Create: `examples/LIBERO/multiprocess_env_worker.py`
- Create: `tests/model/test_libero_multiprocess_env_worker.py`

- [ ] **Step 1: Write failing tests**

Create `tests/model/test_libero_multiprocess_env_worker.py`:

```python
import multiprocessing as mp

import numpy as np
import pytest

from examples.LIBERO.multiprocess_env_worker import (
    MSG_CLOSE,
    MSG_READY,
    MSG_START_EPISODE,
    MSG_STEP,
    MSG_STEPPED,
    filter_policy_obs,
    libero_env_worker_loop,
)


def make_obs(value=0):
    return {
        "agentview_image": np.zeros((4, 4, 3), dtype=np.uint8) + value,
        "robot0_eye_in_hand_image": np.ones((4, 4, 3), dtype=np.uint8) + value,
        "robot0_eef_pos": np.array([0.1, 0.2, 0.3], dtype=np.float32),
        "robot0_eef_quat": np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
        "robot0_gripper_qpos": np.array([0.0, 0.0], dtype=np.float32),
        "ignored": np.array([9.0], dtype=np.float32),
    }


class FakeEnv:
    def __init__(self):
        self.closed = False
        self.step_count = 0

    def reset(self):
        return make_obs(1)

    def set_init_state(self, init_state):
        assert init_state.shape == (3,)
        return make_obs(2)

    def step(self, action):
        assert len(action) == 7
        self.step_count += 1
        return make_obs(3 + self.step_count), 0.0, False, {"ok": True}

    def close(self):
        self.closed = True


def fake_env_factory(task, resolution, seed):
    return FakeEnv(), "fake task"


def test_filter_policy_obs_keeps_only_policy_fields():
    filtered = filter_policy_obs(make_obs())

    assert sorted(filtered) == [
        "agentview_image",
        "robot0_eef_pos",
        "robot0_eef_quat",
        "robot0_eye_in_hand_image",
        "robot0_gripper_qpos",
    ]
    assert filtered["agentview_image"].dtype == np.uint8


def test_filter_policy_obs_rejects_missing_key():
    obs = make_obs()
    del obs["robot0_eef_pos"]

    with pytest.raises(KeyError, match="robot0_eef_pos"):
        filter_policy_obs(obs)


def test_worker_loop_runs_start_step_close_with_fake_env():
    ctx = mp.get_context("fork")
    request_queue = ctx.Queue()
    response_queue = ctx.Queue()
    process = ctx.Process(
        target=libero_env_worker_loop,
        kwargs={
            "worker_id": 0,
            "request_queue": request_queue,
            "response_queue": response_queue,
            "task": object(),
            "resolution": 256,
            "seed": 7,
            "env_factory": fake_env_factory,
        },
    )
    process.start()
    try:
        request_queue.put(
            {
                "type": MSG_START_EPISODE,
                "episode_idx": 3,
                "slot_id": 0,
                "init_state": np.array([1.0, 2.0, 3.0], dtype=np.float32),
            }
        )
        ready = response_queue.get(timeout=5)
        assert ready["type"] == MSG_READY
        assert ready["worker_id"] == 0
        assert ready["episode_idx"] == 3
        assert ready["slot_id"] == 0
        assert ready["task_description"] == "fake task"
        assert ready["obs"]["agentview_image"].shape == (4, 4, 3)

        request_queue.put(
            {
                "type": MSG_STEP,
                "episode_idx": 3,
                "slot_id": 0,
                "action": np.zeros(7, dtype=np.float32),
            }
        )
        stepped = response_queue.get(timeout=5)
        assert stepped["type"] == MSG_STEPPED
        assert stepped["done"] is False
        assert stepped["step_seconds"] >= 0.0
        assert stepped["obs"]["agentview_image"].shape == (4, 4, 3)

        request_queue.put({"type": MSG_CLOSE})
    finally:
        process.join(timeout=5)
        if process.is_alive():
            process.terminate()
            process.join(timeout=5)

    assert process.exitcode == 0
```

- [ ] **Step 2: Run the test and verify RED**

Run:

```bash
python3 -m pytest tests/model/test_libero_multiprocess_env_worker.py -q
```

Expected: failure because `examples.LIBERO.multiprocess_env_worker` does not exist.

- [ ] **Step 3: Implement the worker module**

Create `examples/LIBERO/multiprocess_env_worker.py`:

```python
import traceback
import time
from typing import Callable

import numpy as np

MSG_START_EPISODE = "START_EPISODE"
MSG_STEP = "STEP"
MSG_CLOSE = "CLOSE"
MSG_READY = "READY"
MSG_STEPPED = "STEPPED"
MSG_FINISHED = "FINISHED"
MSG_ERROR = "ERROR"

POLICY_OBS_KEYS = (
    "agentview_image",
    "robot0_eye_in_hand_image",
    "robot0_eef_pos",
    "robot0_eef_quat",
    "robot0_gripper_qpos",
)


def default_libero_env_factory(task, resolution: int, seed: int):
    from examples.LIBERO.eval_libero import _get_libero_env

    return _get_libero_env(task, resolution, seed)


def filter_policy_obs(obs: dict) -> dict:
    filtered = {}
    for key in POLICY_OBS_KEYS:
        if key not in obs:
            raise KeyError(f"Missing observation key {key!r}")
        value = np.asarray(obs[key])
        if value.size == 0:
            raise ValueError(f"Observation key {key!r} is empty")
        if not np.isfinite(value).all():
            raise ValueError(f"Observation key {key!r} contains non-finite values")
        filtered[key] = np.ascontiguousarray(value)
    return filtered


def libero_env_worker_loop(
    worker_id: int,
    request_queue,
    response_queue,
    task,
    resolution: int,
    seed: int,
    env_factory: Callable = default_libero_env_factory,
) -> None:
    env = None
    episode_idx = None
    slot_id = None
    try:
        while True:
            request = request_queue.get()
            request_type = request.get("type")
            if request_type == MSG_CLOSE:
                _close_env(env)
                return
            if request_type == MSG_START_EPISODE:
                _close_env(env)
                env = None
                episode_idx = int(request["episode_idx"])
                slot_id = int(request["slot_id"])
                env, task_description = env_factory(task, resolution, seed)
                env.reset()
                obs = env.set_init_state(request["init_state"])
                response_queue.put(
                    {
                        "type": MSG_READY,
                        "worker_id": worker_id,
                        "episode_idx": episode_idx,
                        "slot_id": slot_id,
                        "task_description": task_description,
                        "obs": filter_policy_obs(obs),
                    }
                )
                continue
            if request_type == MSG_STEP:
                if env is None:
                    raise RuntimeError("STEP received before START_EPISODE")
                action = np.asarray(request["action"], dtype=np.float32).reshape(-1)
                if action.size != 7 or not np.isfinite(action).all():
                    raise ValueError(f"Invalid action shape or values: shape={action.shape}")
                step_start = time.time()
                obs, reward, done, info = env.step(action.tolist())
                step_seconds = time.time() - step_start
                response_queue.put(
                    {
                        "type": MSG_FINISHED if bool(done) else MSG_STEPPED,
                        "worker_id": worker_id,
                        "episode_idx": episode_idx,
                        "slot_id": slot_id,
                        "obs": filter_policy_obs(obs),
                        "reward": float(reward),
                        "done": bool(done),
                        "success": bool(done),
                        "info": info,
                        "step_seconds": step_seconds,
                    }
                )
                if done:
                    _close_env(env)
                    env = None
                continue
            raise ValueError(f"Unsupported worker request type: {request_type!r}")
    except BaseException:
        _close_env(env)
        response_queue.put(
            {
                "type": MSG_ERROR,
                "worker_id": worker_id,
                "episode_idx": episode_idx,
                "slot_id": slot_id,
                "traceback": traceback.format_exc(),
            }
        )


def _close_env(env) -> None:
    if env is not None:
        env.close()
```

- [ ] **Step 4: Run the worker tests and verify GREEN**

Run:

```bash
python3 -m pytest tests/model/test_libero_multiprocess_env_worker.py -q
```

Expected: all worker tests pass.

- [ ] **Step 5: Commit**

Run:

```bash
git add examples/LIBERO/multiprocess_env_worker.py tests/model/test_libero_multiprocess_env_worker.py
git commit -m "feat: add LIBERO multiprocess env worker protocol"
```

### Task 3: Route CLI Args And Preserve Serial Behavior

**Files:**
- Modify: `examples/LIBERO/eval_libero_batched.py`
- Modify: `tests/model/test_libero_batched_eval_args.py`

- [ ] **Step 1: Write failing tests**

Append to `tests/model/test_libero_batched_eval_args.py`:

```python
from examples.LIBERO.eval_libero_batched import Args


def test_batched_eval_args_default_to_serial_env_stepping():
    args = Args()

    assert args.env_step_mode == "serial"
    assert args.env_workers == 1
    assert args.worker_timeout_sec == 300
```

- [ ] **Step 2: Run the test and verify RED**

Run:

```bash
python3 -m pytest tests/model/test_libero_batched_eval_args.py::test_batched_eval_args_default_to_serial_env_stepping -q
```

Expected: failure because `Args` has no `env_step_mode`.

- [ ] **Step 3: Add CLI args and validation call**

Modify `examples/LIBERO/eval_libero_batched.py`:

```python
from examples.LIBERO.batched_eval_utils import (
    load_replay_actions,
    partition_trial_indices,
    replay_action_for_slot,
    validate_batched_eval_task_ids,
    validate_env_worker_config,
)
```

Add fields to `Args`:

```python
    env_step_mode: Literal["serial", "multiprocess"] = "serial"
    env_workers: int = 1
    worker_timeout_sec: int = 300
```

After parsing `task_ids`, call:

```python
    validate_env_worker_config(
        env_step_mode=args.env_step_mode,
        env_workers=args.env_workers,
        parallel_envs=args.parallel_envs,
        task_ids=task_ids,
        action_source=args.action_source,
    )
```

- [ ] **Step 4: Run focused tests and verify GREEN**

Run:

```bash
python3 -m pytest tests/model/test_libero_batched_eval_args.py -q
```

Expected: all tests in that file pass.

- [ ] **Step 5: Commit**

Run:

```bash
git add examples/LIBERO/eval_libero_batched.py tests/model/test_libero_batched_eval_args.py
git commit -m "feat: add LIBERO batched env worker CLI args"
```

### Task 4: Add Multiprocess Coordinator

**Files:**
- Modify: `examples/LIBERO/eval_libero_batched.py`

- [ ] **Step 1: Add coordinator helpers behind the new mode**

Modify imports in `examples/LIBERO/eval_libero_batched.py`:

```python
import collections
import multiprocessing as mp
import queue
```

Import worker symbols:

```python
from examples.LIBERO.multiprocess_env_worker import (
    MSG_CLOSE,
    MSG_ERROR,
    MSG_FINISHED,
    MSG_READY,
    MSG_START_EPISODE,
    MSG_STEP,
    MSG_STEPPED,
    libero_env_worker_loop,
)
```

Add a no-env slot dataclass next to `EnvSlot`:

```python
@dataclasses.dataclass
class MultiprocessEnvHandle:
    worker_id: int
    request_queue: object
    process: object
```

- [ ] **Step 2: Implement action construction helper**

Extract the action conversion used by serial stepping into:

```python
def _policy_response_to_delta_action(slot_id: int, raw_action: dict) -> np.ndarray:
    world_vector_delta = np.asarray(raw_action.get("world_vector"), dtype=np.float32).reshape(-1)
    rotation_delta = np.asarray(raw_action.get("rotation_delta"), dtype=np.float32).reshape(-1)
    open_gripper = np.asarray(raw_action.get("open_gripper"), dtype=np.float32).reshape(-1)
    if not (world_vector_delta.size == 3 and rotation_delta.size == 3 and open_gripper.size == 1):
        raise ValueError(
            f"Invalid action sizes for slot {slot_id}: "
            f"world_vector={world_vector_delta.shape}, "
            f"rotation_delta={rotation_delta.shape}, open_gripper={open_gripper.shape}"
        )
    gripper = _binarize_gripper_open(open_gripper)
    delta_action = np.concatenate([world_vector_delta, rotation_delta, gripper], axis=0).astype(np.float32)
    if delta_action.shape != (7,) or not np.isfinite(delta_action).all():
        raise ValueError(f"Invalid delta action for slot {slot_id}: shape={delta_action.shape}")
    return delta_action
```

Update the serial path to call this helper so serial and multiprocess share action validation.

- [ ] **Step 3: Implement worker lifecycle helpers**

Add helpers:

```python
def _start_env_workers(num_workers: int, task, seed: int):
    ctx = mp.get_context("fork")
    response_queue = ctx.Queue()
    workers = []
    for worker_id in range(num_workers):
        request_queue = ctx.Queue()
        process = ctx.Process(
            target=libero_env_worker_loop,
            kwargs={
                "worker_id": worker_id,
                "request_queue": request_queue,
                "response_queue": response_queue,
                "task": task,
                "resolution": LIBERO_ENV_RESOLUTION,
                "seed": seed,
            },
        )
        process.start()
        workers.append(MultiprocessEnvHandle(worker_id, request_queue, process))
    return workers, response_queue


def _shutdown_env_workers(workers) -> None:
    for worker in workers:
        if worker.process.is_alive():
            worker.request_queue.put({"type": MSG_CLOSE})
    for worker in workers:
        worker.process.join(timeout=5)
        if worker.process.is_alive():
            worker.process.terminate()
            worker.process.join(timeout=5)
```

- [ ] **Step 4: Implement response collection**

Add:

```python
def _get_worker_response(response_queue, workers_by_id: dict[int, MultiprocessEnvHandle], timeout_sec: int) -> dict:
    try:
        response = response_queue.get(timeout=timeout_sec)
    except queue.Empty as exc:
        alive = {worker_id: handle.process.is_alive() for worker_id, handle in workers_by_id.items()}
        raise TimeoutError(f"Timed out waiting for env worker response after {timeout_sec}s; alive={alive}") from exc
    worker_id = int(response.get("worker_id", -1))
    if worker_id not in workers_by_id:
        raise RuntimeError(f"Received response from unknown worker_id={worker_id}: {response}")
    if response.get("type") == MSG_ERROR:
        raise RuntimeError(f"Env worker {worker_id} failed:\n{response.get('traceback', '')}")
    if not workers_by_id[worker_id].process.is_alive() and response.get("type") not in {MSG_READY, MSG_STEPPED, MSG_FINISHED}:
        raise RuntimeError(f"Env worker {worker_id} exited unexpectedly with response={response}")
    return response
```

- [ ] **Step 5: Implement `_run_slot_batch_multiprocess`**

Add a coordinator function with this shape:

```python
def _run_slot_batch_multiprocess(
    task,
    task_description,
    initial_states,
    trial_batch,
    seed,
    model,
    max_steps,
    num_steps_wait,
    save_videos,
    action_source,
    action_trace_dir,
    env_workers,
    worker_timeout_sec,
):
    if action_source not in {"policy", "dummy"}:
        raise ValueError(f"Unsupported multiprocess action_source: {action_source}")
    if action_source == "policy" and model is None:
        raise ValueError("model is required when action_source='policy'")

    workers, response_queue = _start_env_workers(min(env_workers, len(trial_batch)), task, seed)
    workers_by_id = {worker.worker_id: worker for worker in workers}
    pending_episodes = collections.deque(int(idx) for idx in trial_batch)
    free_workers = collections.deque(worker.worker_id for worker in workers)
    active_slots = {}
    inflight = {}
    completed_slots = []
    env_step_seconds = 0.0
    infer_seconds = 0.0
    infer_calls = 0
    batch_start_time = time.time()
    max_total_steps = max_steps + num_steps_wait

    try:
        while pending_episodes or active_slots or inflight:
            while free_workers and pending_episodes:
                worker_id = free_workers.popleft()
                episode_idx = pending_episodes.popleft()
                slot = EnvSlot(
                    slot_id=worker_id,
                    episode_idx=episode_idx,
                    env=None,
                    task_description=task_description,
                    obs={},
                    action_trace_dir=action_trace_dir,
                )
                if model is not None:
                    model.reset_slot(slot.slot_id, slot.task_description)
                active_slots[worker_id] = slot
                workers_by_id[worker_id].request_queue.put(
                    {
                        "type": MSG_START_EPISODE,
                        "episode_idx": episode_idx,
                        "slot_id": slot.slot_id,
                        "init_state": initial_states[episode_idx],
                    }
                )
                inflight[worker_id] = MSG_START_EPISODE

            while inflight:
                response = _get_worker_response(response_queue, workers_by_id, worker_timeout_sec)
                worker_id = int(response["worker_id"])
                response_type = response["type"]
                if worker_id not in inflight:
                    raise RuntimeError(f"Unexpected response from worker {worker_id}: {response}")
                del inflight[worker_id]
                slot = active_slots[worker_id]
                if response_type == MSG_READY:
                    slot.task_description = response["task_description"]
                    slot.obs = response["obs"]
                    if model is not None:
                        model.reset_slot(slot.slot_id, slot.task_description)
                elif response_type in {MSG_STEPPED, MSG_FINISHED}:
                    slot.obs = response["obs"]
                    slot.t += 1
                    env_step_seconds += float(response["step_seconds"])
                    if slot.t > num_steps_wait:
                        slot.step += 1
                    if response_type == MSG_FINISHED:
                        slot.done = True
                        slot.success = bool(response["success"])
                        completed_slots.append(slot)
                        del active_slots[worker_id]
                        free_workers.append(worker_id)
                    elif slot.t >= max_total_steps:
                        slot.done = True
                        slot.success = False
                        completed_slots.append(slot)
                        del active_slots[worker_id]
                        free_workers.append(worker_id)
                else:
                    raise RuntimeError(f"Unexpected worker response type: {response_type}")

            if not active_slots:
                continue

            slot_inputs = []
            policy_slots = []
            for slot in active_slots.values():
                if slot.done or slot.t >= max_total_steps:
                    continue
                if slot.t >= num_steps_wait and action_source == "policy":
                    img = np.ascontiguousarray(slot.obs["agentview_image"][::-1, ::-1])
                    wrist_img = np.ascontiguousarray(slot.obs["robot0_eye_in_hand_image"][::-1, ::-1])
                    maybe_record_replay_image(slot.replay_images, img, save_videos)
                    state = np.concatenate(
                        (
                            slot.obs["robot0_eef_pos"],
                            _quat2axisangle(slot.obs["robot0_eef_quat"]),
                            slot.obs["robot0_gripper_qpos"],
                        )
                    )
                    slot_inputs.append(
                        {
                            "slot_id": slot.slot_id,
                            "images": [img, wrist_img],
                            "task_description": slot.task_description,
                            "state": state,
                            "step": slot.step,
                        }
                    )
                    policy_slots.append(slot)

            response_by_slot = {}
            if action_source == "policy" and slot_inputs:
                infer_start = time.time()
                responses = model.step_many(slot_inputs)
                infer_seconds += time.time() - infer_start
                infer_calls += 1
                response_by_slot = {response["slot_id"]: response for response in responses}

            for slot in list(active_slots.values()):
                if slot.done or slot.t >= max_total_steps:
                    continue
                if slot.t < num_steps_wait:
                    delta_action = np.asarray(LIBERO_DUMMY_ACTION, dtype=np.float32)
                elif action_source == "policy":
                    delta_action = _policy_response_to_delta_action(
                        slot.slot_id, response_by_slot[slot.slot_id]["raw_action"]
                    )
                    slot.full_actions.append(delta_action)
                    _save_incremental_action_trace(slot)
                else:
                    delta_action = np.asarray(LIBERO_DUMMY_ACTION, dtype=np.float32)
                    slot.full_actions.append(delta_action)
                    _save_incremental_action_trace(slot)
                workers_by_id[slot.slot_id].request_queue.put(
                    {
                        "type": MSG_STEP,
                        "episode_idx": slot.episode_idx,
                        "slot_id": slot.slot_id,
                        "action": delta_action,
                    }
                )
                inflight[slot.slot_id] = MSG_STEP
    finally:
        _shutdown_env_workers(workers)

    completed_slots.sort(key=lambda slot: slot.episode_idx)
    if len(completed_slots) != len(trial_batch):
        raise RuntimeError(f"Completed {len(completed_slots)} episodes, expected {len(trial_batch)}")
    logging.info(
        "Completed multiprocess slot batch size=%s env_workers=%s duration=%.3fs "
        "infer_calls=%s infer_seconds=%.3f env_step_seconds=%.3f",
        len(trial_batch),
        len(workers),
        time.time() - batch_start_time,
        infer_calls,
        infer_seconds,
        env_step_seconds,
    )
    return completed_slots
```

- [ ] **Step 6: Route `eval_libero_batched` to the new coordinator**

In `eval_libero_batched`, replace the current unconditional `_create_slots` block with:

```python
        if args.env_step_mode == "serial":
            slots = _create_slots(
                task=task,
                task_description=task_description,
                initial_states=initial_states,
                trial_batch=trial_batch,
                seed=args.seed,
                model=model,
                action_trace_dir=args.action_trace_dir,
            )
            logging.info("Created %s slots in %.3fs", len(slots), time.time() - batch_start_time)
            try:
                _run_slot_batch(
                    slots=slots,
                    model=model,
                    max_steps=max_steps,
                    num_steps_wait=args.num_steps_wait,
                    save_videos=args.save_videos,
                    action_source=args.action_source,
                    replay_action_dir=args.replay_action_dir,
                )
            finally:
                for slot in slots:
                    slot.env.close()
        else:
            slots = _run_slot_batch_multiprocess(
                task=task,
                task_description=task_description,
                initial_states=initial_states,
                trial_batch=trial_batch,
                seed=args.seed,
                model=model,
                max_steps=max_steps,
                num_steps_wait=args.num_steps_wait,
                save_videos=args.save_videos,
                action_source=args.action_source,
                action_trace_dir=args.action_trace_dir,
                env_workers=args.env_workers,
                worker_timeout_sec=args.worker_timeout_sec,
            )
```

Keep the artifact saving and summary writing after this branch so both modes produce the same files.

- [ ] **Step 7: Run syntax and focused unit checks**

Run:

```bash
python3 -m py_compile examples/LIBERO/batched_eval_utils.py examples/LIBERO/multiprocess_env_worker.py examples/LIBERO/eval_libero_batched.py
python3 -m pytest tests/model/test_libero_batched_eval_args.py tests/model/test_libero_multiprocess_env_worker.py -q
```

Expected: py_compile succeeds and focused tests pass.

- [ ] **Step 8: Commit**

Run:

```bash
git add examples/LIBERO/eval_libero_batched.py
git commit -m "feat: run LIBERO batched eval with env workers"
```

### Task 5: Compute-Node Smoke Validation

**Files:**
- No source changes unless validation exposes a real bug.

- [ ] **Step 1: Verify worktree state**

Run:

```bash
git status --short
```

Expected: clean worktree before launching smoke jobs.

- [ ] **Step 2: Reuse an existing policy server or start one manually**

Use the same server/client split as previous manual validation. The client command shape is:

```bash
CUDA_VISIBLE_DEVICES=1 python examples/LIBERO/eval_libero_batched.py \
  --args.pretrained-path /public/home/chenglongyan/workspace/AnchorVLA/playground/Pretrained_models/LIBERO/InternVLA-M1-LIBERO-Long/checkpoints/steps_30000_pytorch_model.pt \
  --args.host 127.0.0.1 \
  --args.port 15001 \
  --args.task-suite-name libero_10_object \
  --args.num-trials-per-task 5 \
  --args.parallel-envs 5 \
  --args.env-step-mode multiprocess \
  --args.env-workers 2 \
  --args.worker-timeout-sec 300 \
  --args.task-ids 0 \
  --args.no-save-videos \
  --args.video-out-path /public/home/chenglongyan/workspace/AnchorVLA/results/libero_pro/mp_workers_p5_w2 \
  --args.action-trace-dir /public/home/chenglongyan/workspace/AnchorVLA/results/libero_pro/mp_workers_p5_w2/action_traces
```

- [ ] **Step 3: Run staged smoke matrix**

Run these client variants on a compute node:

```bash
# p=5, w=2
--args.num-trials-per-task 5 --args.parallel-envs 5 --args.env-workers 2

# p=5, w=5
--args.num-trials-per-task 5 --args.parallel-envs 5 --args.env-workers 5

# p=50, w=10
--args.num-trials-per-task 50 --args.parallel-envs 50 --args.env-workers 10

# p=50, w=25
--args.num-trials-per-task 50 --args.parallel-envs 50 --args.env-workers 25

# p=50, w=50
--args.num-trials-per-task 50 --args.parallel-envs 50 --args.env-workers 50
```

Expected for each run:

- `eval_results.json` exists.
- `total_episodes` equals requested trials.
- action trace count equals requested trials.
- each trace has shape `(T, 7)`.
- no worker `ERROR`, timeout, or process abort.

- [ ] **Step 4: Record reusable conclusion**

If the staged matrix validates, update `AGENTS.md` Memory with one concise line describing the working multiprocess env-worker command pattern and any measured bottleneck. Commit that note:

```bash
git add AGENTS.md
git commit -m "docs: record LIBERO multiprocess eval worker validation"
```

### Final Verification

Run:

```bash
git status --short
git log --oneline -5
```

Expected: clean worktree and a small sequence of implementation commits after the design/plan commits.
