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
    ctx = mp.get_context("spawn")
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
