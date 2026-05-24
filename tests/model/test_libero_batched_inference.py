import numpy as np

from examples.LIBERO.model2libero_interface import BatchedM1Inference


class FakeClient:
    def __init__(self):
        self.calls = []

    def infer(self, payload):
        self.calls.append(payload)
        batch_size = len(payload["batch_images"])
        chunks = []
        for batch_idx in range(batch_size):
            base = -0.2 if batch_idx == 0 else 0.2
            second = -0.6 if batch_idx == 0 else 0.6
            chunks.append(
                [
                    [base, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
                    [second, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                ]
            )
        return {"data": {"normalized_actions": chunks}}


def make_inference(fake_client):
    return BatchedM1Inference(
        policy_ckpt_path=None,
        client=fake_client,
        action_norm_stats={
            "min": -np.ones(7, dtype=np.float32),
            "max": np.ones(7, dtype=np.float32),
            "mask": np.ones(7, dtype=bool),
        },
        action_chunk_size=2,
        image_size=[4, 4],
    )


def make_slot(slot_id, step):
    image = np.zeros((8, 8, 3), dtype=np.uint8) + slot_id
    return {
        "slot_id": slot_id,
        "images": [image, image],
        "task_description": "open drawer",
        "state": np.zeros(8, dtype=np.float32),
        "step": step,
    }


def test_batched_inference_fetches_one_chunk_for_all_slots():
    fake_client = FakeClient()
    inference = make_inference(fake_client)
    inference.reset_slot(0, "open drawer")
    inference.reset_slot(1, "open drawer")

    outputs = inference.step_many([make_slot(0, 0), make_slot(1, 0)])

    assert len(fake_client.calls) == 1
    assert len(fake_client.calls[0]["batch_images"]) == 2
    assert fake_client.calls[0]["instructions"] == ["open drawer", "open drawer"]
    assert len(outputs) == 2
    assert outputs[0]["slot_id"] == 0
    assert np.allclose(outputs[0]["raw_action"]["world_vector"], [-0.2, 0.0, 0.0])
    assert outputs[1]["slot_id"] == 1
    assert np.allclose(outputs[1]["raw_action"]["world_vector"], [0.2, 0.0, 0.0])


def test_batched_inference_reuses_cached_chunk_until_chunk_boundary():
    fake_client = FakeClient()
    inference = make_inference(fake_client)
    inference.reset_slot(0, "open drawer")
    inference.reset_slot(1, "open drawer")

    inference.step_many([make_slot(0, 0), make_slot(1, 0)])
    outputs = inference.step_many([make_slot(0, 1), make_slot(1, 1)])

    assert len(fake_client.calls) == 1
    assert np.allclose(outputs[0]["raw_action"]["world_vector"], [-0.6, 0.0, 0.0])
    assert np.allclose(outputs[1]["raw_action"]["world_vector"], [0.6, 0.0, 0.0])
