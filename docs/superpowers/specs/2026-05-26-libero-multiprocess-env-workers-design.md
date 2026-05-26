# LIBERO Multiprocess Env Workers Design

## Context

LIBERO-Pro batched eval currently batches only policy inference. The current
`examples/LIBERO/eval_libero_batched.py` keeps all LIBERO envs in the main
process and steps them sequentially:

1. collect observations from all active slots;
2. call `BatchedM1Inference.step_many(...)`;
3. loop over slots and call `slot.env.step(...)` one by one.

Manual validation on `server02` showed:

- native `eval_libero.py` runs `libero_10_object` task 0 with 5 and 50 trials
  on both GPU 0 and GPU 1 without aborting;
- current batched client runs `parallel_envs=1/5/50` on GPU 1 without aborting;
- `parallel_envs=50` finished 50 episodes, but spent most wall time in env
  simulation/render (`env_step_seconds ~= 761.7s`, `infer_seconds ~= 67.3s`).

The next optimization should parallelize env simulation/render while preserving
policy inference batching.

## Goals

- Add a multiprocess env stepping mode for LIBERO batched eval.
- Keep a single main-process policy client so model inference remains batched.
- Make env parallelism configurable with `env_workers <= parallel_envs`.
- Preserve existing result format, action traces, and fail-fast behavior.
- Keep the first version scoped to one task shard, matching the current batched
  client contract.

## Non-Goals

- Do not implement GPU-kernel-level batched MuJoCo rendering.
- Do not add cross-task scheduling in this version.
- Do not implement retries, fallback clients, or silent degradation.
- Do not change policy server behavior.
- Do not require video saving in the multiprocess path.

## User-Facing Interface

Extend `examples/LIBERO/eval_libero_batched.py` with:

```text
--args.env-step-mode serial|multiprocess
--args.env-workers <int>
--args.worker-timeout-sec <int>
```

Defaults:

```text
env_step_mode=serial
env_workers=1
worker_timeout_sec=300
```

`serial` preserves the current code path. `multiprocess` enables env workers.
The first implementation must reject invalid combinations:

- `env_workers <= 0`
- `env_workers > parallel_envs`
- multiple task ids
- unsupported `action_source` values

The first multiprocess version supports `action_source=policy` and
`action_source=dummy`. `replay` remains serial-only until a later change.

## Architecture

The main process owns global eval state:

- task suite metadata and initial states;
- policy client and action chunk cache through `BatchedM1Inference`;
- slot bookkeeping;
- action trace persistence;
- summary generation;
- error handling and worker shutdown.

Each worker process owns its own LIBERO environment:

- create `OffScreenRenderEnv` with the requested task;
- seed the env;
- reset and set the assigned initial state;
- execute wait steps and action steps;
- return observations and status messages to the main process;
- close env before taking another episode or exiting.

Workers are long-lived for one task shard. A worker handles one episode at a
time and receives another episode after finishing, until the episode queue is
empty.

## Worker Protocol

Use `multiprocessing` with explicit request and response messages. The runtime
uses the Linux `fork` start method. The eval client process talks to an external
policy server over WebSocket and does not load the policy model/CUDA context, so
forking workers avoids repeated LIBERO/matplotlib imports without copying model
state into workers. Messages are
plain dataclasses or dictionaries, with small typed payloads and no implicit
fallback.

Requests from main to worker:

- `START_EPISODE`: episode index, initial state, task metadata, seed.
- `STEP`: action vector, or dummy action for wait steps.
- `CLOSE`: close the current env and exit.

Responses from worker to main:

- `READY`: env was created and initialized; includes initial observation.
- `STEPPED`: one step completed; includes observation, reward, done, and info.
- `FINISHED`: episode is complete; includes success state.
- `ERROR`: worker hit an exception; includes formatted traceback.

The main process maps each active episode to a stable slot id. Policy inputs use
that stable slot id, so `BatchedM1Inference` can keep its per-slot action chunk
cache unchanged.

## Main Loop

In multiprocess mode the loop becomes event-driven:

1. Start up to `env_workers` workers and assign the first episode to each.
2. Wait for `READY` from active workers.
3. For slots still in wait steps, send dummy `STEP`.
4. For slots needing policy action, build `slot_inputs` from the latest obs.
5. Call `model.step_many(slot_inputs)` once for all active slots needing policy.
6. Send one action to each corresponding worker.
7. Collect `STEPPED` or `FINISHED` responses.
8. Save action traces in the main process.
9. Assign new episodes to freed workers until all requested trials finish.
10. Write the same `eval_results.json` format as the serial path.

Any `ERROR`, timeout, malformed response, non-finite action, or invalid obs
shape terminates the eval and closes all workers.

## Data Handling

Observations are transferred from worker to main through multiprocessing queues.
This copies RGB arrays through IPC, which is acceptable for the first version
because the measured bottleneck is sequential simulation/render.

To keep the first implementation simple and auditable:

- send only the observation fields needed by policy:
  `agentview_image`, `robot0_eye_in_hand_image`, `robot0_eef_pos`,
  `robot0_eef_quat`, and `robot0_gripper_qpos`;
- do not send replay images unless video saving is enabled;
- keep action trace saving in the main process.

## Error Handling

The multiprocess path must be fail-fast:

- worker exception: send `ERROR`, main raises with traceback;
- worker timeout: main raises and terminates all workers;
- worker exits unexpectedly: main raises;
- invalid action shape or non-finite values: main raises before sending action;
- summary completeness mismatch: main raises.

No retry or node-specific fallback is allowed in this first version.

## Testing And Validation

Unit tests:

- validate CLI/default argument parsing for `env_step_mode`, `env_workers`, and
  `worker_timeout_sec`;
- validate argument rejection for invalid worker counts and unsupported replay
  mode;
- test worker protocol helpers with a fake worker or fake env where possible.

Manual compute-node validation, using an already running policy server:

1. `parallel_envs=5`, `env_workers=2`
2. `parallel_envs=5`, `env_workers=5`
3. `parallel_envs=50`, `env_workers=10`
4. `parallel_envs=50`, `env_workers=25`
5. `parallel_envs=50`, `env_workers=50`

For each run record:

- total episodes;
- success count;
- action trace count and shape;
- wall time;
- policy inference seconds;
- env step seconds, counted as aggregate worker-side step time;
- aborts, worker errors, or timeouts.

The main success criterion is completing 50 episodes without abort and with
lower wall time than current serial-env batched eval, while preserving policy
batching and result format.
