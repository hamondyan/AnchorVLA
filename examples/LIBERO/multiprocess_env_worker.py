import time
import traceback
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
