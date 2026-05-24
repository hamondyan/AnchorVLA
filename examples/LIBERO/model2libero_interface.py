from collections import deque
from typing import Optional, Sequence
import os
import cv2 as cv
import matplotlib.pyplot as plt
import numpy as np

from deployment.model_server.tools.websocket_policy_client import WebsocketClientPolicy

from examples.SimplerEnv.adaptive_ensemble import AdaptiveEnsembler
from typing import Dict
import numpy as np
from pathlib import Path



from InternVLA.model.framework.share_tools import read_mode_config



class M1Inference:
    def __init__(
        self,
        policy_ckpt_path,
        unnorm_key: Optional[str] = None,
        policy_setup: str = "franka",
        horizon: int = 0,
        action_ensemble = True,
        action_ensemble_horizon: Optional[int] = 3, # different cross sim
        image_size: list[int] = [224, 224],
        use_ddim: bool = True,
        num_ddim_steps: int = 10,
        adaptive_ensemble_alpha = 0.1,
        host="0.0.0.0",
        port=10095,
    ) -> None:
        
        # build client to connect server policy
        self.client = WebsocketClientPolicy(host, port)
        self.policy_setup = policy_setup
        self.unnorm_key = unnorm_key

        print(f"*** policy_setup: {policy_setup}, unnorm_key: {unnorm_key} ***")
        self.use_ddim = use_ddim
        self.num_ddim_steps = num_ddim_steps
        self.image_size = image_size
        self.horizon = horizon #0
        self.action_ensemble = action_ensemble
        self.adaptive_ensemble_alpha = adaptive_ensemble_alpha
        self.action_ensemble_horizon = action_ensemble_horizon
        self.sticky_action_is_on = False
        self.gripper_action_repeat = 0
        self.sticky_gripper_action = 0.0
        self.previous_gripper_action = None

        self.task_description = None
        self.image_history = deque(maxlen=self.horizon)
        if self.action_ensemble:
            self.action_ensembler = AdaptiveEnsembler(self.action_ensemble_horizon, self.adaptive_ensemble_alpha)
        else:
            self.action_ensembler = None
        self.num_image_history = 0

        self.action_norm_stats = self.get_action_stats(self.unnorm_key, policy_ckpt_path=policy_ckpt_path)
        self.action_chunk_size = self.get_action_chunk_size(policy_ckpt_path=policy_ckpt_path)
        

    def _add_image_to_history(self, image: np.ndarray) -> None:
        self.image_history.append(image)
        self.num_image_history = min(self.num_image_history + 1, self.horizon)

    def reset(self, task_description: str) -> None:
        self.task_description = task_description
        self.image_history.clear()
        if self.action_ensemble:
            self.action_ensembler.reset()
        self.num_image_history = 0

        self.sticky_action_is_on = False
        self.gripper_action_repeat = 0
        self.sticky_gripper_action = 0.0
        self.previous_gripper_action = None


    def step(
        self, 
        images, 
        task_description: Optional[str] = None,
        state: Optional[np.ndarray] = None,
        step: int = 0,
        **kwargs
    ) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
        """
        Perform one step of inference
        :param image: Input image in the format (H, W, 3), type uint8
        :param task_description: Task description text
        :return: (raw action, processed action)
        """

        if task_description is not None:
            if task_description != self.task_description:
                self.reset(task_description)

        # image: Image.Image = Image.fromarray(image)

        images = [self._resize_image(image) for image in images]
        vla_input = {
            "batch_images": [images],
            "instructions": [self.task_description],
            "unnorm_key": self.unnorm_key,
            "do_sample": False,
            "use_ddim": self.use_ddim,
            "num_ddim_steps": self.num_ddim_steps,
        }
        if state is not None:
            vla_input["batch_states"] = [state]



        
        action_chunk_size = self.action_chunk_size
        if step % action_chunk_size == 0:
            response = self.client.infer(vla_input)
            # unnormalize the action
            # import ipdb; ipdb.set_trace()
            normalized_actions = response["data"]["normalized_actions"] # B, chunk, D        
            normalized_actions = normalized_actions[0]    
            self.raw_actions = self.unnormalize_actions(normalized_actions=normalized_actions, action_norm_stats=self.action_norm_stats)
        
        raw_actions = self.raw_actions[step % action_chunk_size][None]    

        raw_action = {
            "world_vector": np.array(raw_actions[0, :3]),
            "rotation_delta": np.array(raw_actions[0, 3:6]),
            "open_gripper": np.array(raw_actions[0, 6:7]),  # range [0, 1]; 1 = open; 0 = close
        }

        return {"raw_action": raw_action}

    @staticmethod
    def unnormalize_actions(normalized_actions: np.ndarray, action_norm_stats: Dict[str, np.ndarray]) -> np.ndarray:
        mask = action_norm_stats.get("mask", np.ones_like(action_norm_stats["min"], dtype=bool))
        action_high, action_low = np.array(action_norm_stats["max"]), np.array(action_norm_stats["min"])
        normalized_actions = np.clip(normalized_actions, -1, 1)
        normalized_actions[:, 6] = np.where(normalized_actions[:, 6] < 0.5, 0, 1) 
        actions = np.where(
            mask,
            0.5 * (normalized_actions + 1) * (action_high - action_low) + action_low,
            normalized_actions,
        )
        
        return actions

    @staticmethod
    def get_action_stats(unnorm_key: str, policy_ckpt_path) -> dict:
        """
        Duplicate stats accessor (retained for backward compatibility).
        """
        policy_ckpt_path = Path(policy_ckpt_path)
        model_config, norm_stats = read_mode_config(policy_ckpt_path)  # read config and norm_stats

        unnorm_key = M1Inference._check_unnorm_key(norm_stats, unnorm_key)
        return norm_stats[unnorm_key]["action"]

    @staticmethod
    def get_action_chunk_size(policy_ckpt_path):
        model_config, _ = read_mode_config(policy_ckpt_path)  # read config and norm_stats
        # import ipdb; ipdb.set_trace()
        return model_config['framework']['action_model']['future_action_window_size'] + 1


    def _resize_image(self, image: np.ndarray) -> np.ndarray:
        image = cv.resize(image, tuple(self.image_size), interpolation=cv.INTER_AREA)
        return image

    def visualize_epoch(
        self, predicted_raw_actions: Sequence[np.ndarray], images: Sequence[np.ndarray], save_path: str
    ) -> None:
        images = [self._resize_image(image) for image in images]
        ACTION_DIM_LABELS = ["x", "y", "z", "roll", "pitch", "yaw", "grasp"]

        img_strip = np.concatenate(np.array(images[::3]), axis=1)

        # set up plt figure
        figure_layout = [["image"] * len(ACTION_DIM_LABELS), ACTION_DIM_LABELS]
        plt.rcParams.update({"font.size": 12})
        fig, axs = plt.subplot_mosaic(figure_layout)
        fig.set_size_inches([45, 10])

        # plot actions
        pred_actions = np.array(
            [
                np.concatenate([a["world_vector"], a["rotation_delta"], a["open_gripper"]], axis=-1)
                for a in predicted_raw_actions
            ]
        )
        for action_dim, action_label in enumerate(ACTION_DIM_LABELS):
            # actions have batch, horizon, dim, in this example we just take the first action for simplicity
            axs[action_label].plot(pred_actions[:, action_dim], label="predicted action")
            axs[action_label].set_title(action_label)
            axs[action_label].set_xlabel("Time in one episode")

        axs["image"].imshow(img_strip)
        axs["image"].set_xlabel("Time in one episode (subsampled)")
        plt.legend()
        plt.savefig(save_path)
    
    @staticmethod
    def _check_unnorm_key(norm_stats, unnorm_key):
        """
        Duplicate helper (retained for backward compatibility).
        See primary _check_unnorm_key above.
        """
        if unnorm_key is None:
            assert len(norm_stats) == 1, (
                f"Your model was trained on more than one dataset, "
                f"please pass a `unnorm_key` from the following options to choose the statistics "
                f"used for un-normalizing actions: {norm_stats.keys()}"
            )
            unnorm_key = next(iter(norm_stats.keys()))

        assert unnorm_key in norm_stats, (
            f"The `unnorm_key` you chose is not in the set of available dataset statistics, "
            f"please choose from: {norm_stats.keys()}"
        )
        return unnorm_key


class BatchedM1Inference:
    def __init__(
        self,
        policy_ckpt_path,
        unnorm_key: Optional[str] = None,
        image_size: list[int] = [224, 224],
        use_ddim: bool = True,
        num_ddim_steps: int = 10,
        host="0.0.0.0",
        port=10095,
        client=None,
        action_norm_stats: Optional[Dict[str, np.ndarray]] = None,
        action_chunk_size: Optional[int] = None,
    ) -> None:
        self.client = client if client is not None else WebsocketClientPolicy(host, port)
        self.unnorm_key = unnorm_key
        self.image_size = image_size
        self.use_ddim = use_ddim
        self.num_ddim_steps = num_ddim_steps
        self.slot_task_descriptions: dict[int, str] = {}
        self.slot_raw_actions: dict[int, np.ndarray] = {}

        if action_norm_stats is None:
            if policy_ckpt_path is None:
                raise ValueError("policy_ckpt_path is required when action_norm_stats is not provided")
            action_norm_stats = M1Inference.get_action_stats(unnorm_key, policy_ckpt_path=policy_ckpt_path)
        self.action_norm_stats = action_norm_stats

        if action_chunk_size is None:
            if policy_ckpt_path is None:
                raise ValueError("policy_ckpt_path is required when action_chunk_size is not provided")
            action_chunk_size = M1Inference.get_action_chunk_size(policy_ckpt_path=policy_ckpt_path)
        self.action_chunk_size = action_chunk_size

    def reset_slot(self, slot_id: int, task_description: str) -> None:
        self.slot_task_descriptions[slot_id] = task_description
        self.slot_raw_actions.pop(slot_id, None)

    def step_many(self, slot_inputs: Sequence[dict]) -> list[dict]:
        if not slot_inputs:
            return []

        fetch_inputs = []
        for slot_input in slot_inputs:
            slot_id = int(slot_input["slot_id"])
            task_description = slot_input.get("task_description")
            if task_description is not None and self.slot_task_descriptions.get(slot_id) != task_description:
                self.reset_slot(slot_id, task_description)
            if slot_id not in self.slot_task_descriptions:
                raise ValueError(f"Slot {slot_id} has not been reset with a task description")
            if int(slot_input["step"]) % self.action_chunk_size == 0 or slot_id not in self.slot_raw_actions:
                fetch_inputs.append(slot_input)

        if fetch_inputs:
            vla_input = {
                "batch_images": [
                    [self._resize_image(image) for image in slot_input["images"]]
                    for slot_input in fetch_inputs
                ],
                "instructions": [
                    self.slot_task_descriptions[int(slot_input["slot_id"])]
                    for slot_input in fetch_inputs
                ],
                "unnorm_key": self.unnorm_key,
                "do_sample": False,
                "use_ddim": self.use_ddim,
                "num_ddim_steps": self.num_ddim_steps,
            }
            if all(slot_input.get("state") is not None for slot_input in fetch_inputs):
                vla_input["batch_states"] = [slot_input["state"] for slot_input in fetch_inputs]
            response = self.client.infer(vla_input)
            normalized_actions = np.asarray(response["data"]["normalized_actions"], dtype=np.float32)
            if normalized_actions.shape[0] != len(fetch_inputs):
                raise ValueError(
                    f"Server returned {normalized_actions.shape[0]} action batches for {len(fetch_inputs)} inputs"
                )
            for batch_idx, slot_input in enumerate(fetch_inputs):
                slot_id = int(slot_input["slot_id"])
                self.slot_raw_actions[slot_id] = M1Inference.unnormalize_actions(
                    normalized_actions=normalized_actions[batch_idx],
                    action_norm_stats=self.action_norm_stats,
                )

        outputs = []
        for slot_input in slot_inputs:
            slot_id = int(slot_input["slot_id"])
            chunk_step = int(slot_input["step"]) % self.action_chunk_size
            raw_actions = self.slot_raw_actions[slot_id]
            raw_action = raw_actions[chunk_step]
            outputs.append(
                {
                    "slot_id": slot_id,
                    "raw_action": {
                        "world_vector": np.array(raw_action[:3]),
                        "rotation_delta": np.array(raw_action[3:6]),
                        "open_gripper": np.array(raw_action[6:7]),
                    },
                }
            )
        return outputs

    def _resize_image(self, image: np.ndarray) -> np.ndarray:
        return cv.resize(image, tuple(self.image_size), interpolation=cv.INTER_AREA)
