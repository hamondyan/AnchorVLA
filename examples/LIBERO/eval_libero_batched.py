import dataclasses
import json
import logging
import os
import pathlib
from pathlib import Path
import time

import numpy as np
import tqdm
import tyro
from libero.libero import benchmark

os.environ["TOKENIZERS_PARALLELISM"] = "false"

from examples.LIBERO.eval_libero import (  # noqa: E402
    LIBERO_DUMMY_ACTION,
    LIBERO_ENV_RESOLUTION,
    _binarize_gripper_open,
    _get_libero_env,
    _quat2axisangle,
)
from examples.LIBERO.batched_eval_utils import (  # noqa: E402
    partition_trial_indices,
    validate_batched_eval_task_ids,
)
from examples.LIBERO.model2libero_interface import BatchedM1Inference  # noqa: E402
from examples.LIBERO.result_utils import build_eval_summary, save_eval_summary  # noqa: E402
from examples.LIBERO.suite_config import (  # noqa: E402
    ensure_suite_registered,
    get_suite_max_steps,
    parse_task_ids,
)
from examples.LIBERO.video_utils import maybe_record_replay_image, save_replay_video  # noqa: E402


@dataclasses.dataclass
class Args:
    host: str = "127.0.0.1"
    port: int = 10093
    resize_size = [224, 224]
    task_suite_name: str = "libero_goal"
    num_steps_wait: int = 10
    num_trials_per_task: int = 50
    parallel_envs: int = 1
    video_out_path: str = "experiments/libero/logs"
    seed: int = 7
    pretrained_path: str = ""
    post_process_action: bool = True
    job_name: str = "test"
    save_videos: bool = True
    task_ids: str = ""


@dataclasses.dataclass
class EnvSlot:
    slot_id: int
    episode_idx: int
    env: object
    task_description: str
    obs: dict
    t: int = 0
    step: int = 0
    done: bool = False
    success: bool = False
    replay_images: list = dataclasses.field(default_factory=list)
    full_actions: list = dataclasses.field(default_factory=list)


def eval_libero_batched(args: Args) -> None:
    logging.info(f"Arguments: {json.dumps(dataclasses.asdict(args), indent=4)}")
    np.random.seed(args.seed)
    pathlib.Path(args.video_out_path).mkdir(parents=True, exist_ok=True)

    benchmark_dict = benchmark.get_benchmark_dict()
    task_suite_name = ensure_suite_registered(args.task_suite_name, benchmark_dict)
    task_suite = benchmark_dict[task_suite_name]()
    task_ids = parse_task_ids(args.task_ids, task_suite.n_tasks)
    task_id = validate_batched_eval_task_ids(task_ids)
    task = task_suite.get_task(task_id)
    initial_states = task_suite.get_task_init_states(task_id)
    max_steps = get_suite_max_steps(task_suite_name)

    if args.num_trials_per_task > len(initial_states):
        raise ValueError(
            f"Requested {args.num_trials_per_task} trials but only {len(initial_states)} init states are available"
        )

    model = BatchedM1Inference(
        policy_ckpt_path=args.pretrained_path,
        host=args.host,
        port=args.port,
        image_size=args.resize_size,
    )

    total_episodes = 0
    total_successes = 0
    task_episodes = 0
    task_successes = 0
    task_description = task.language

    for trial_batch in tqdm.tqdm(
        list(partition_trial_indices(args.num_trials_per_task, args.parallel_envs)),
        desc=f"task {task_id} batches",
    ):
        slots = _create_slots(
            task=task,
            task_description=task_description,
            initial_states=initial_states,
            trial_batch=trial_batch,
            seed=args.seed,
            model=model,
        )
        try:
            _run_slot_batch(
                slots=slots,
                model=model,
                max_steps=max_steps,
                num_steps_wait=args.num_steps_wait,
                save_videos=args.save_videos,
            )
            for slot in slots:
                total_episodes += 1
                task_episodes += 1
                if slot.success:
                    total_successes += 1
                    task_successes += 1
                _save_slot_artifacts(slot, args.video_out_path, args.save_videos)
                logging.info(
                    f"Episode {slot.episode_idx}: success={slot.success}; "
                    f"total={total_successes}/{total_episodes}"
                )
        finally:
            for slot in slots:
                slot.env.close()

        summary = build_eval_summary(
            task_suite_name=args.task_suite_name,
            num_trials_per_task=args.num_trials_per_task,
            total_episodes=total_episodes,
            total_successes=total_successes,
            tasks=[
                {
                    "task_id": task_id,
                    "task_description": task_description,
                    "episodes": task_episodes,
                    "successes": task_successes,
                }
            ],
        )
        save_eval_summary(args.video_out_path, summary)

    logging.info(f"Total success rate: {float(total_successes) / float(total_episodes)}")
    logging.info(f"Total episodes: {total_episodes}")


def _create_slots(task, task_description, initial_states, trial_batch, seed, model):
    slots = []
    for slot_id, episode_idx in enumerate(trial_batch):
        env, resolved_task_description = _get_libero_env(task, LIBERO_ENV_RESOLUTION, seed)
        if resolved_task_description != task_description:
            task_description = resolved_task_description
        model.reset_slot(slot_id, task_description)
        env.reset()
        obs = env.set_init_state(initial_states[episode_idx])
        slots.append(
            EnvSlot(
                slot_id=slot_id,
                episode_idx=episode_idx,
                env=env,
                task_description=task_description,
                obs=obs,
            )
        )
    return slots


def _run_slot_batch(slots, model, max_steps, num_steps_wait, save_videos):
    while any(not slot.done and slot.t < max_steps + num_steps_wait for slot in slots):
        for slot in slots:
            if slot.done or slot.t >= max_steps + num_steps_wait:
                continue
            if slot.t < num_steps_wait:
                slot.obs, reward, done, info = slot.env.step(LIBERO_DUMMY_ACTION)
                slot.t += 1
                if done:
                    slot.done = True
                    slot.success = True
                continue

        active_slots = [
            slot
            for slot in slots
            if not slot.done and slot.t < max_steps + num_steps_wait and slot.t >= num_steps_wait
        ]
        if not active_slots:
            continue

        slot_inputs = []
        for slot in active_slots:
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

        start_time = time.time()
        responses = model.step_many(slot_inputs)
        logging.debug(f"Batched inference B={len(slot_inputs)} time={time.time() - start_time:.3f}s")
        response_by_slot = {response["slot_id"]: response for response in responses}

        for slot in active_slots:
            raw_action = response_by_slot[slot.slot_id]["raw_action"]
            world_vector_delta = np.asarray(raw_action.get("world_vector"), dtype=np.float32).reshape(-1)
            rotation_delta = np.asarray(raw_action.get("rotation_delta"), dtype=np.float32).reshape(-1)
            open_gripper = np.asarray(raw_action.get("open_gripper"), dtype=np.float32).reshape(-1)
            if not (world_vector_delta.size == 3 and rotation_delta.size == 3 and open_gripper.size == 1):
                raise ValueError(
                    f"Invalid action sizes for slot {slot.slot_id}: "
                    f"world_vector={world_vector_delta.shape}, "
                    f"rotation_delta={rotation_delta.shape}, open_gripper={open_gripper.shape}"
                )
            gripper = _binarize_gripper_open(open_gripper)
            delta_action = np.concatenate([world_vector_delta, rotation_delta, gripper], axis=0)
            slot.full_actions.append(delta_action)
            slot.obs, reward, done, info = slot.env.step(delta_action.tolist())
            slot.t += 1
            slot.step += 1
            if done:
                slot.done = True
                slot.success = True


def _save_slot_artifacts(slot: EnvSlot, video_out_path: str, save_videos: bool) -> None:
    suffix = "success" if slot.success else "failure"
    task_segment = slot.task_description.replace(" ", "_")
    save_replay_video(
        enabled=save_videos,
        output_path=Path(video_out_path)
        / f"rollout_{task_segment}_episode{slot.episode_idx}_{suffix}.mp4",
        replay_images=slot.replay_images,
    )


def start_debugpy_once():
    import debugpy

    if getattr(start_debugpy_once, "_started", False):
        return
    debugpy.listen(("0.0.0.0", 5678))
    print("Waiting for VSCode attach on 0.0.0.0:5678 ...")
    debugpy.wait_for_client()
    start_debugpy_once._started = True


if __name__ == "__main__":
    if os.getenv("DEBUG", False):
        start_debugpy_once()
    tyro.cli(eval_libero_batched)
