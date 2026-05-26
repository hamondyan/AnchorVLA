import numpy as np

from examples.LIBERO.eval_libero_batched import _run_slot_batch_multiprocess
from examples.LIBERO.multiprocess_env_worker import (
    MSG_CLOSE,
    MSG_READY,
    MSG_START_EPISODE,
    MSG_STEP,
    MSG_STEPPED,
)


def make_obs(value=0):
    return {
        "agentview_image": np.zeros((4, 4, 3), dtype=np.uint8) + value,
        "robot0_eye_in_hand_image": np.ones((4, 4, 3), dtype=np.uint8) + value,
        "robot0_eef_pos": np.array([0.1, 0.2, 0.3], dtype=np.float32),
        "robot0_eef_quat": np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
        "robot0_gripper_qpos": np.array([0.0, 0.0], dtype=np.float32),
    }


def fake_worker_loop(worker_id, request_queue, response_queue, task, resolution, seed):
    episode_idx = None
    slot_id = None
    step_count = 0
    while True:
        request = request_queue.get()
        request_type = request["type"]
        if request_type == MSG_CLOSE:
            return
        if request_type == MSG_START_EPISODE:
            episode_idx = request["episode_idx"]
            slot_id = request["slot_id"]
            step_count = 0
            response_queue.put(
                {
                    "type": MSG_READY,
                    "worker_id": worker_id,
                    "episode_idx": episode_idx,
                    "slot_id": slot_id,
                    "task_description": "fake task",
                    "obs": make_obs(worker_id),
                }
            )
            continue
        if request_type == MSG_STEP:
            step_count += 1
            response_queue.put(
                {
                    "type": MSG_STEPPED,
                    "worker_id": worker_id,
                    "episode_idx": episode_idx,
                    "slot_id": slot_id,
                    "obs": make_obs(worker_id + step_count),
                    "reward": 0.0,
                    "done": False,
                    "success": False,
                    "step_seconds": 0.01,
                }
            )
            continue
        raise RuntimeError(f"Unexpected request: {request}")


class FakeModel:
    def __init__(self):
        self.reset_calls = []
        self.step_many_calls = []

    def reset_slot(self, slot_id, task_description):
        self.reset_calls.append((slot_id, task_description))

    def step_many(self, slot_inputs):
        self.step_many_calls.append(slot_inputs)
        return [
            {
                "slot_id": slot_input["slot_id"],
                "raw_action": {
                    "world_vector": np.array([0.1, 0.2, 0.3], dtype=np.float32),
                    "rotation_delta": np.array([0.0, 0.0, 0.1], dtype=np.float32),
                    "open_gripper": np.array([1.0], dtype=np.float32),
                },
            }
            for slot_input in slot_inputs
        ]


def test_multiprocess_slot_batch_batches_policy_after_wait(monkeypatch):
    monkeypatch.setattr(
        "examples.LIBERO.eval_libero_batched.libero_env_worker_loop",
        fake_worker_loop,
    )
    model = FakeModel()

    slots = _run_slot_batch_multiprocess(
        task=object(),
        task_description="fake task",
        initial_states=[np.zeros(3, dtype=np.float32), np.ones(3, dtype=np.float32)],
        trial_batch=[0, 1],
        seed=7,
        model=model,
        max_steps=1,
        num_steps_wait=1,
        save_videos=False,
        action_source="policy",
        action_trace_dir="",
        env_workers=2,
        worker_timeout_sec=60,
    )

    assert [slot.episode_idx for slot in slots] == [0, 1]
    assert [slot.success for slot in slots] == [False, False]
    assert [len(slot.full_actions) for slot in slots] == [1, 1]
    assert len(model.step_many_calls) == 1
    assert sorted(slot_input["slot_id"] for slot_input in model.step_many_calls[0]) == [0, 1]
