import collections
import dataclasses
import json
import logging
import multiprocessing as mp
import os
import pathlib
from pathlib import Path
import queue
import time
from typing import Literal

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
    load_replay_actions,
    partition_trial_indices,
    replay_action_for_slot,
    validate_batched_eval_task_ids,
    validate_env_worker_config,
)
from examples.LIBERO.model2libero_interface import BatchedM1Inference  # noqa: E402
from examples.LIBERO.multiprocess_env_worker import (  # noqa: E402
    MSG_CLOSE,
    MSG_ERROR,
    MSG_FINISHED,
    MSG_READY,
    MSG_START_EPISODE,
    MSG_STEP,
    MSG_STEPPED,
    libero_env_worker_loop,
)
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
    action_source: Literal["policy", "dummy", "replay"] = "policy"
    action_trace_dir: str = ""
    replay_action_dir: str = ""
    env_step_mode: Literal["serial", "multiprocess"] = "serial"
    env_workers: int = 1
    worker_timeout_sec: int = 300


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
    action_trace_dir: str = ""


@dataclasses.dataclass
class MultiprocessEnvHandle:
    worker_id: int
    request_queue: object
    process: object


def eval_libero_batched(args: Args) -> None:
    logging.info(f"Arguments: {json.dumps(dataclasses.asdict(args), indent=4)}")
    np.random.seed(args.seed)
    pathlib.Path(args.video_out_path).mkdir(parents=True, exist_ok=True)

    benchmark_dict = benchmark.get_benchmark_dict()
    task_suite_name = ensure_suite_registered(args.task_suite_name, benchmark_dict)
    task_suite = benchmark_dict[task_suite_name]()
    task_ids = parse_task_ids(args.task_ids, task_suite.n_tasks)
    validate_env_worker_config(
        env_step_mode=args.env_step_mode,
        env_workers=args.env_workers,
        parallel_envs=args.parallel_envs,
        task_ids=task_ids,
        action_source=args.action_source,
    )
    task_id = validate_batched_eval_task_ids(task_ids)
    task = task_suite.get_task(task_id)
    initial_states = task_suite.get_task_init_states(task_id)
    max_steps = get_suite_max_steps(task_suite_name)

    if args.num_trials_per_task > len(initial_states):
        raise ValueError(
            f"Requested {args.num_trials_per_task} trials but only {len(initial_states)} init states are available"
        )

    if args.action_source == "policy":
        model = BatchedM1Inference(
            policy_ckpt_path=args.pretrained_path,
            host=args.host,
            port=args.port,
            image_size=args.resize_size,
        )
    else:
        model = None

    total_episodes = 0
    total_successes = 0
    task_episodes = 0
    task_successes = 0
    task_description = task.language

    for trial_batch in tqdm.tqdm(
        list(partition_trial_indices(args.num_trials_per_task, args.parallel_envs)),
        desc=f"task {task_id} batches",
    ):
        batch_start_time = time.time()
        logging.info(
            "Starting trial batch task_id=%s episodes=%s batch_size=%s",
            task_id,
            list(trial_batch),
            len(trial_batch),
        )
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

        for slot in slots:
            total_episodes += 1
            task_episodes += 1
            if slot.success:
                total_successes += 1
                task_successes += 1
            _save_slot_artifacts(
                slot=slot,
                video_out_path=args.video_out_path,
                save_videos=args.save_videos,
                action_trace_dir=args.action_trace_dir,
            )
            logging.info(
                f"Episode {slot.episode_idx}: success={slot.success}; "
                f"total={total_successes}/{total_episodes}"
            )
        logging.info(
            "Finished trial batch task_id=%s episodes=%s duration=%.3fs",
            task_id,
            list(trial_batch),
            time.time() - batch_start_time,
        )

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


def _create_slots(task, task_description, initial_states, trial_batch, seed, model, action_trace_dir):
    slots = []
    diag_enabled = _batched_diag_enabled()
    slot_log_interval = _batched_diag_positive_int("LIBERO_BATCHED_DIAG_SLOT_INTERVAL", 10)
    create_start_time = time.time()
    for slot_id, episode_idx in enumerate(trial_batch):
        slot_start_time = time.time()
        env, resolved_task_description = _get_libero_env(task, LIBERO_ENV_RESOLUTION, seed)
        if resolved_task_description != task_description:
            task_description = resolved_task_description
        if model is not None:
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
                action_trace_dir=action_trace_dir,
            )
        )
        if diag_enabled and ((slot_id + 1) % slot_log_interval == 0 or slot_id + 1 == len(trial_batch)):
            logging.info(
                "Created slot %s/%s episode=%s slot_time=%.3fs total_create_time=%.3fs",
                slot_id + 1,
                len(trial_batch),
                episode_idx,
                time.time() - slot_start_time,
                time.time() - create_start_time,
            )
    return slots


def _run_slot_batch(
    slots,
    model,
    max_steps,
    num_steps_wait,
    save_videos,
    action_source,
    replay_action_dir,
):
    if action_source not in {"policy", "dummy", "replay"}:
        raise ValueError(f"Unsupported action_source: {action_source}")
    if action_source == "policy" and model is None:
        raise ValueError("model is required when action_source='policy'")
    replay_actions = load_replay_actions(slots, replay_action_dir) if action_source == "replay" else {}
    diag_enabled = _batched_diag_enabled()
    diag_infer_interval = _batched_diag_positive_int("LIBERO_BATCHED_DIAG_INFER_INTERVAL", 25)
    slot_log_interval = _batched_diag_positive_int("LIBERO_BATCHED_DIAG_SLOT_INTERVAL", 10)
    batch_start_time = time.time()
    env_step_seconds = 0.0
    infer_seconds = 0.0
    infer_calls = 0
    loop_idx = 0
    logging.info(
        "Running slot batch size=%s max_steps=%s num_steps_wait=%s",
        len(slots),
        max_steps,
        num_steps_wait,
    )
    while any(not slot.done and slot.t < max_steps + num_steps_wait for slot in slots):
        loop_idx += 1
        wait_steps = 0
        for slot in slots:
            if slot.done or slot.t >= max_steps + num_steps_wait:
                continue
            if slot.t < num_steps_wait:
                wait_step_start = time.time()
                slot.obs, reward, done, info = slot.env.step(LIBERO_DUMMY_ACTION)
                env_step_seconds += time.time() - wait_step_start
                slot.t += 1
                wait_steps += 1
                if done:
                    slot.done = True
                    slot.success = True
                if diag_enabled and (
                    wait_steps % slot_log_interval == 0 or wait_steps == len(slots)
                ):
                    logging.info(
                        "Wait-step progress loop=%s stepped=%s/%s done=%s env_step_seconds=%.3f elapsed=%.3f",
                        loop_idx,
                        wait_steps,
                        len(slots),
                        sum(slot.done for slot in slots),
                        env_step_seconds,
                        time.time() - batch_start_time,
                    )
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
            if action_source == "policy":
                slot_inputs.append(
                    {
                        "slot_id": slot.slot_id,
                        "images": [img, wrist_img],
                        "task_description": slot.task_description,
                        "state": state,
                        "step": slot.step,
                    }
                )

        if action_source == "policy":
            start_time = time.time()
            responses = model.step_many(slot_inputs)
            infer_elapsed = time.time() - start_time
            infer_seconds += infer_elapsed
            infer_calls += 1
            logging.debug(f"Batched inference B={len(slot_inputs)} time={infer_elapsed:.3f}s")
            if diag_enabled and (infer_calls <= 3 or infer_calls % diag_infer_interval == 0):
                logging.info(
                    "Batched inference call=%s B=%s time=%.3fs infer_seconds=%.3f env_step_seconds=%.3f "
                    "done=%s t_range=%s step_range=%s elapsed=%.3f",
                    infer_calls,
                    len(slot_inputs),
                    infer_elapsed,
                    infer_seconds,
                    env_step_seconds,
                    sum(slot.done for slot in slots),
                    _slot_range(slots, "t"),
                    _slot_range(slots, "step"),
                    time.time() - batch_start_time,
                )
            response_by_slot = {response["slot_id"]: response for response in responses}
        else:
            response_by_slot = {}

        action_steps = 0
        for slot in active_slots:
            if action_source == "policy":
                raw_action = response_by_slot[slot.slot_id]["raw_action"]
                delta_action = _policy_response_to_delta_action(slot.slot_id, raw_action)
            elif action_source == "dummy":
                delta_action = np.asarray(LIBERO_DUMMY_ACTION, dtype=np.float32)
            else:
                delta_action = replay_action_for_slot(slot, replay_actions)
            slot.full_actions.append(delta_action)
            _save_incremental_action_trace(slot)
            action_step_start = time.time()
            slot.obs, reward, done, info = slot.env.step(delta_action.tolist())
            env_step_seconds += time.time() - action_step_start
            slot.t += 1
            slot.step += 1
            action_steps += 1
            if done:
                slot.done = True
                slot.success = True
            if diag_enabled and (
                action_steps % slot_log_interval == 0 or action_steps == len(active_slots)
            ):
                logging.info(
                    "Action-step progress loop=%s stepped=%s/%s done=%s env_step_seconds=%.3f elapsed=%.3f",
                    loop_idx,
                    action_steps,
                    len(active_slots),
                    sum(slot.done for slot in slots),
                    env_step_seconds,
                    time.time() - batch_start_time,
                )
    logging.info(
        "Completed slot batch size=%s duration=%.3fs infer_calls=%s infer_seconds=%.3f env_step_seconds=%.3f",
        len(slots),
        time.time() - batch_start_time,
        infer_calls,
        infer_seconds,
        env_step_seconds,
    )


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
    if not workers_by_id[worker_id].process.is_alive():
        raise RuntimeError(f"Env worker {worker_id} exited unexpectedly with response={response}")
    return response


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
            for slot in active_slots.values():
                if slot.done or slot.t >= max_total_steps:
                    continue
                if slot.t < num_steps_wait:
                    continue
                img = np.ascontiguousarray(slot.obs["agentview_image"][::-1, ::-1])
                wrist_img = np.ascontiguousarray(slot.obs["robot0_eye_in_hand_image"][::-1, ::-1])
                maybe_record_replay_image(slot.replay_images, img, save_videos)
                if action_source == "policy":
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


def _batched_diag_enabled() -> bool:
    return os.environ.get("LIBERO_BATCHED_DIAG", "0") == "1"


def _batched_diag_positive_int(name: str, default: int) -> int:
    value = os.environ.get(name)
    if value is None:
        return default
    parsed = int(value)
    if parsed <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return parsed


def _slot_range(slots, attr: str) -> tuple[int, int]:
    values = [int(getattr(slot, attr)) for slot in slots]
    return min(values), max(values)


def _save_slot_artifacts(
    slot: EnvSlot,
    video_out_path: str,
    save_videos: bool,
    action_trace_dir: str,
) -> None:
    suffix = "success" if slot.success else "failure"
    task_segment = slot.task_description.replace(" ", "_")
    save_replay_video(
        enabled=save_videos,
        output_path=Path(video_out_path)
        / f"rollout_{task_segment}_episode{slot.episode_idx}_{suffix}.mp4",
        replay_images=slot.replay_images,
    )
    if action_trace_dir:
        trace_dir = Path(action_trace_dir)
        trace_dir.mkdir(parents=True, exist_ok=True)
        action_path = trace_dir / f"episode_{slot.episode_idx}_actions.npy"
        if slot.full_actions:
            actions = np.asarray(slot.full_actions, dtype=np.float32)
        else:
            actions = np.empty((0, 7), dtype=np.float32)
        np.save(action_path, actions)


def _save_incremental_action_trace(slot: EnvSlot) -> None:
    if not slot.action_trace_dir:
        return
    trace_dir = Path(slot.action_trace_dir)
    trace_dir.mkdir(parents=True, exist_ok=True)
    action_path = trace_dir / f"episode_{slot.episode_idx}_actions.npy"
    np.save(action_path, np.asarray(slot.full_actions, dtype=np.float32))


def start_debugpy_once():
    import debugpy

    if getattr(start_debugpy_once, "_started", False):
        return
    debugpy.listen(("0.0.0.0", 5678))
    print("Waiting for VSCode attach on 0.0.0.0:5678 ...")
    debugpy.wait_for_client()
    start_debugpy_once._started = True


if __name__ == "__main__":
    if os.environ.get("DEBUG") == "1":
        start_debugpy_once()
    tyro.cli(eval_libero_batched)
