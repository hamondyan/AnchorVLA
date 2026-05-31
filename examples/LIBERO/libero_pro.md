# LIBERO-Pro Eval Runbook

This note records the installation and evaluation flow that was verified for
AnchorVLA. LIBERO-Pro is used here as an eval-only generalization benchmark.
Do not mix it into VLA training unless separate action trajectory demonstrations
have been collected and converted.

## Scope

Keep the code changes in AnchorVLA and keep LIBERO-Pro as an external checkout.

AnchorVLA owns:

- policy server integration: `deployment/model_server/server_policy_M1.py`
- LIBERO/LIBERO-Pro eval clients: `examples/LIBERO/eval_libero.py`,
  `examples/LIBERO/eval_libero_batched.py`
- suite metadata: `examples/LIBERO/suite_config.py`
- pinned LIBERO-Pro benchmark registry:
  `examples/LIBERO/libero_pro_benchmark/`
- matrix runners under `scripts/run_scripts/`

The external LIBERO-Pro checkout owns benchmark assets and generated files:

- `libero/libero/bddl_files/`
- `libero/libero/init_files/`
- `libero/config.yaml`

## Environments

Use two Python environments:

- `internvla-m1`: starts the AnchorVLA policy server.
- `libero`: runs LIBERO/LIBERO-Pro simulator clients and env generation.

On the Slurm cluster, do downloads, env generation, rollouts, and smoke tests on
compute nodes. Do not run IO-heavy or render-heavy tasks on `mgmtserver02`.

Common environment variables:

```bash
export REPO_ROOT=/public/home/chenglongyan/workspace/AnchorVLA
export LIBERO_HOME=/public/home/chenglongyan/workspace/LIBERO-PRO
export LIBERO_CONFIG_PATH=${LIBERO_HOME}/libero
export PYTHONPATH=${REPO_ROOT}:${LIBERO_HOME}:${PYTHONPATH}
export TOKENIZERS_PARALLELISM=false
export NO_ALBUMENTATIONS_UPDATE=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
unset DEBUG
```

## Prepare LIBERO-Pro

Clone the official LIBERO-Pro checkout outside AnchorVLA:

```bash
git clone https://github.com/Zxy-MLlab/LIBERO-PRO.git "${LIBERO_HOME}"
```

Do not use a plain base LIBERO checkout as the LIBERO-Pro root. Applying the
pinned AnchorVLA benchmark registry to base LIBERO is not enough: the object
perturbation suites need LIBERO-Pro self-designed objects and assets such as
`yellow_cabinet`, `black_bowl`, and `bigger_alphabet_soup`. A base LIBERO
checkout will register the suite names but fail when creating these envs.

If network cloning is unstable, copy an already cloned official LIBERO-Pro tree
instead of copying base LIBERO:

```bash
cp -a /public/home/chenglongyan/workspace/LIBERO-PRO-official-probe "${LIBERO_HOME}"
cp "${REPO_ROOT}/examples/LIBERO/libero_pro_benchmark/__init__.py" \
  "${LIBERO_HOME}/libero/libero/benchmark/__init__.py"
cp "${REPO_ROOT}/examples/LIBERO/libero_pro_benchmark/libero_suite_task_map.py" \
  "${LIBERO_HOME}/libero/libero/benchmark/libero_suite_task_map.py"
```

Write `libero/config.yaml` so the active LIBERO package resolves assets from the
external checkout:

```bash
cat >"${LIBERO_HOME}/libero/config.yaml" <<YAML
assets: ${LIBERO_HOME}/libero/libero/./assets
bddl_files: ${LIBERO_HOME}/libero/libero/./bddl_files
benchmark_root: ${LIBERO_HOME}/libero/libero
datasets: ${LIBERO_HOME}/libero/libero/../datasets
init_states: ${LIBERO_HOME}/libero/libero/./init_files
YAML
```

Validate that the checkout is visible:

```bash
conda activate libero
python - <<'PY'
from libero.libero import benchmark

for name in ["libero_goal_lan", "libero_spatial_lan", "libero_object_lan", "libero_10_lan"]:
    suite = benchmark.get_benchmark_dict()[name]()
    print(name, suite.n_tasks, len(suite.get_task_init_states(0)))
PY
```

## Prepare Packaged Perturbations

The packaged LIBERO-Pro assets cover these 16 suites:

```text
libero_goal_{lan,object,swap,task}
libero_spatial_{lan,object,swap,task}
libero_object_{lan,object,swap,task}
libero_10_{lan,object,swap,task}
```

Use the official LIBERO-Pro README or the existing Slurm runner to place the
corresponding `bddl_files/<suite>/` and `init_files/<suite>/` directories under
`${LIBERO_HOME}/libero/libero/`. The runner
`scripts/run_scripts/slurm_libero_pro_pretrained_matrix.sbatch` contains the
download and validation logic used locally.

## Generate Env Perturbations

The `env` perturbation is registered by LIBERO-Pro but is not present in the
packaged HuggingFace data. Generate it from the official perturbation code on a
GPU/EGL compute node. CPU-only generation can fail with `EGL_BAD_DISPLAY`.

Important details:

- call `perturbation.create_env(configs=cfg)` with
  `cfg["task_suite_name"] = <base_suite>`
- the official code writes `<base_suite>_temp`
- copy `<base_suite>_temp` to `<base_suite>_env` for the benchmark registry

Minimal generation script body:

```bash
conda activate libero
export REPO_ROOT=/public/home/chenglongyan/workspace/AnchorVLA
export LIBERO_HOME=/public/home/chenglongyan/workspace/LIBERO-PRO
export LIBERO_CONFIG_PATH=${LIBERO_HOME}/libero
export PYTHONPATH=${REPO_ROOT}:${LIBERO_HOME}:${PYTHONPATH}

work_root=${REPO_ROOT}/results/libero_pro/env_generation
mkdir -p "${work_root}/notebooks" "${work_root}/libero_ood"
cd "${work_root}"

curl -fsSL https://raw.githubusercontent.com/Zxy-MLlab/LIBERO-PRO/master/perturbation.py \
  -o perturbation.py
curl -fsSL https://raw.githubusercontent.com/Zxy-MLlab/LIBERO-PRO/master/evaluation_config.yaml \
  -o evaluation_config.yaml
curl -fsSL https://raw.githubusercontent.com/Zxy-MLlab/LIBERO-PRO/master/notebooks/generate_init_states.py \
  -o notebooks/generate_init_states.py
for name in ood_language.yaml ood_object.yaml ood_spatial_relation.yaml ood_task.yaml ood_environment.yaml; do
  curl -fsSL "https://raw.githubusercontent.com/Zxy-MLlab/LIBERO-PRO/master/libero_ood/${name}" \
    -o "libero_ood/${name}"
done

python - <<'PY'
import shutil
from pathlib import Path

import perturbation
import yaml
from libero.libero import benchmark, get_libero_path

libero_home = Path(__import__("os").environ["LIBERO_HOME"])
base_cfg = yaml.safe_load(Path("evaluation_config.yaml").read_text())
suites = ["libero_goal", "libero_spatial", "libero_object", "libero_10"]

for base_suite in suites:
    temp_name = f"{base_suite}_temp"
    env_name = f"{base_suite}_env"
    bddl_base = libero_home / "libero/libero/bddl_files" / base_suite
    bddl_temp = libero_home / "libero/libero/bddl_files" / temp_name
    init_temp = libero_home / "libero/libero/init_files" / temp_name
    bddl_env = libero_home / "libero/libero/bddl_files" / env_name
    init_env = libero_home / "libero/libero/init_files" / env_name

    for path in (bddl_temp, init_temp, bddl_env, init_env):
        if path.exists():
            shutil.rmtree(path)

    cfg = dict(base_cfg)
    cfg["bddl_files_path"] = str(bddl_base)
    cfg["script_path"] = str(Path.cwd() / "notebooks/generate_init_states.py")
    cfg["init_file_dir"] = str(libero_home / "libero/libero/init_files")
    cfg["task_suite_name"] = base_suite
    cfg["use_environment"] = True
    cfg["use_swap"] = False
    cfg["use_object"] = False
    cfg["use_language"] = False
    cfg["use_task"] = False

    print(f"generating {env_name}", flush=True)
    perturbation.create_env(configs=cfg)
    shutil.copytree(bddl_temp, bddl_env)
    shutil.copytree(init_temp, init_env)
    print(env_name, len(list(bddl_env.glob("*.bddl"))), len(list(init_env.glob("*.pruned_init"))))

benchmark_dict = benchmark.get_benchmark_dict()
for env_name in ["libero_goal_env", "libero_spatial_env", "libero_object_env", "libero_10_env"]:
    suite = benchmark_dict[env_name]()
    assert suite.n_tasks == 10, (env_name, suite.n_tasks)
    for task_idx in range(suite.n_tasks):
        task = suite.get_task(task_idx)
        bddl = Path(suite.get_task_bddl_file_path(task_idx))
        init = Path(get_libero_path("init_states")) / env_name / task.init_states_file
        assert bddl.is_file(), bddl
        assert init.is_file(), init
    print(env_name, "task0_init_states", len(suite.get_task_init_states(0)))
PY
```

Expected validation for each `*_env` suite:

- `n_tasks == 10`
- 10 `.bddl` files
- 10 `.pruned_init` files
- task0 has 50 init states

## Evaluation

Use the same checkpoint path for the policy server and the eval client. The
client reads checkpoint-specific action unnormalization stats from
`--args.pretrained-path`.

The four official pretrained checkpoints map to base suites as follows:

```text
Goal    -> playground/Pretrained_models/LIBERO/InternVLA-M1-LIBERO-Goal/checkpoints/steps_30000_pytorch_model.pt
Spatial -> playground/Pretrained_models/LIBERO/InternVLA-M1-LIBERO-Spatial/checkpoints/steps_30000_pytorch_model.pt
Object  -> playground/Pretrained_models/LIBERO/InternVLA-M1-LIBERO-Object/checkpoints/steps_30000_pytorch_model.pt
Long    -> playground/Pretrained_models/LIBERO/InternVLA-M1-LIBERO-Long/checkpoints/steps_30000_pytorch_model.pt
```

Single-suite smoke with the batched client:

```bash
SUITES=libero_goal_lan \
TASK_IDS=0 \
NUM_TRIALS_PER_TASK=2 \
EVAL_CLIENT=batched \
PARALLEL_ENVS=2 \
SAVE_VIDEOS=0 \
CKPT_PATH=playground/Pretrained_models/LIBERO/InternVLA-M1-LIBERO-Goal/checkpoints/steps_30000_pytorch_model.pt \
GPU_ID=0 \
PORT=13000 \
LIBERO_HOME=/public/home/chenglongyan/workspace/LIBERO-PRO \
bash scripts/run_scripts/run_libero_pro_eval_matrix.sh
```

One task with 50 parallel trials:

```bash
SUITES=libero_goal_lan \
TASK_IDS=0 \
NUM_TRIALS_PER_TASK=50 \
EVAL_CLIENT=batched \
PARALLEL_ENVS=50 \
SAVE_VIDEOS=0 \
CKPT_PATH=playground/Pretrained_models/LIBERO/InternVLA-M1-LIBERO-Goal/checkpoints/steps_30000_pytorch_model.pt \
GPU_ID=0 \
PORT=13000 \
LIBERO_HOME=/public/home/chenglongyan/workspace/LIBERO-PRO \
bash scripts/run_scripts/run_libero_pro_eval_matrix.sh
```

Full 20-suite matrix after `env` files are generated:

```bash
export SUITES=libero_goal_lan,libero_goal_object,libero_goal_swap,libero_goal_task,libero_goal_env,\
libero_spatial_lan,libero_spatial_object,libero_spatial_swap,libero_spatial_task,libero_spatial_env,\
libero_object_lan,libero_object_object,libero_object_swap,libero_object_task,libero_object_env,\
libero_10_lan,libero_10_object,libero_10_swap,libero_10_task,libero_10_env
```

Then run the matrix runner with the desired checkpoint. If `SUITES` is unset,
the current runner default targets the 16 packaged non-`env` suites.

Matched evaluation for the four official pretrained checkpoints:

```bash
sbatch scripts/run_scripts/slurm_libero_pro_matched_pretrained_matrix.sbatch
```

This runner uses the intended matched mapping:

```text
Goal ckpt    -> libero_goal_{lan,object,swap,task,env}
Spatial ckpt -> libero_spatial_{lan,object,swap,task,env}
Object ckpt  -> libero_object_{lan,object,swap,task,env}
Long ckpt    -> libero_10_{lan,object,swap,task,env}
```

It runs task shards with:

```text
TASK_SHARD_IDS=0,1,2,3,4,5,6,7,8,9
NUM_TRIALS_PER_TASK=50
EVAL_CLIENT=batched
PARALLEL_ENVS=50
```

Total workload:

```text
4 checkpoints * 5 perturbations * 10 tasks * 50 trials = 10000 episodes
```

The output root contains per-task `eval_results.json` files plus:

```text
matched_worker_plan.tsv
summary_matched_tasks.json
summary_matched_tasks.csv
summary_matched_suites.json
summary_matched_suites.csv
```

### AnchorVLA 30k+ Full Matrix

The four AnchorVLA 4-suite experiments under `playground/Checkpoints` are
evaluated differently from the four official pretrained checkpoints: each
checkpoint is evaluated on all four base suite groups.

The current 30k+ checkpoint plan is:

```text
anchorvla_adaln_...          steps 30000-100000: 8 checkpoints
anchorvla_cross_attn_...     steps 30000-100000: 8 checkpoints
anchorvla_replace_...        steps 30000-100000: 8 checkpoints
anchorvla_replace_dinov3_... steps 30000-90000: 7 checkpoints
```

Total workload:

```text
31 checkpoints * 4 suite groups * 5 perturbations * 10 tasks * 50 trials
= 310000 episodes
```

Use the node-aware submitter by default. It pins at most one suite-group eval to
each node in a wave, so our own `p50,w50` eval jobs do not stack on the same
physical machine:

```bash
run_id=anchorvla_libero_pro_p50w50_sg_$(date +%Y%m%d_%H%M%S)
python examples/LIBERO/anchorvla_node_aware_submit.py \
  --eval-run-id "${run_id}" \
  --nodes server23,server34,server44,server57 \
  --units all
```

The submitter creates `anchorvla_eval_units.tsv`, submits one array unit per
listed node, waits for that wave to finish, then submits the next wave. It does
not request node exclusivity, so other users can still use the remaining GPUs
and CPU resources on those nodes.

For a small controlled run:

```bash
python examples/LIBERO/anchorvla_node_aware_submit.py \
  --eval-run-id "${run_id}" \
  --nodes server23,server34 \
  --units 0,1 \
  --dry-run
```

If you intentionally want Slurm-level node exclusivity for a short emergency
rerun, pass it explicitly:

```bash
python examples/LIBERO/anchorvla_node_aware_submit.py \
  --eval-run-id "${run_id}" \
  --nodes server23,server34 \
  --units 0,1 \
  --sbatch-arg=--exclusive
```

Each array task runs exactly one `(checkpoint, suite_group)` unit and requests:

```text
1 GPU
48 CPUs
220G memory
PARALLEL_ENVS=50
ENV_STEP_MODE=multiprocess
ENV_WORKERS=50
WORKER_TIMEOUT_SEC=900
```

This layout avoids running four suite groups and 200 env workers inside one job.
It also avoids CPU bottlenecks by giving each 50-worker client more CPU
headroom. Do not submit the raw array as `--array=0-123%8` unless you also add a
strong placement constraint. Slurm can otherwise pack multiple one-GPU array
tasks onto the same physical node. That changes the tested condition from one
`p50,w50` eval to two or more independent policy servers plus 100+ env workers
on the same node, which has produced env worker timeouts.

The Slurm entry excludes `server63,server45,server24,server35,server33,server40`
by default and runs a fast `nvidia-smi` health check before starting the policy
server/client. If a node hangs on `nvidia-smi`, cancel the job and resubmit on
another node instead of using its rollout timing for performance estimates.
`server24/server35` stalled on long-suite `libero_10_lan` task 0 before
producing the first 50-episode batch; `server33/server40` showed the same
no-first-result pattern on spatial/goal units in the AnchorVLA full run. The
same long sbatch path and parameters completed on `server03`.

Do not use a fixed policy server port for every array task. Slurm can place
multiple array tasks on the same node, so the runner defaults to:

```text
BASE_PORT = 15000 + SLURM_ARRAY_TASK_ID
```

The output root contains `anchorvla_eval_units.tsv` plus one directory per
experiment / checkpoint step / suite group.
After all suite-group array tasks finish, build the official-format AnchorVLA
table with:

```bash
python examples/LIBERO/anchorvla_libero_pro_results.py \
  /public/home/chenglongyan/workspace/AnchorVLA/results/libero_pro/${run_id}
```

For long full-matrix runs, keep a watchdog pass available. It only treats a job
as stale after a current-job client log contains `Starting trial batch` and no
`eval_results.json` appears for the configured window, so old logs from a prior
failed attempt do not trigger a false kill. Pass the root Slurm job ids you want
`sacct` to inspect; otherwise failed array tasks that have already left
`squeue` are invisible.

```bash
python examples/LIBERO/anchorvla_eval_watchdog.py \
  --eval-run-id "${run_id}" \
  --result-root "/public/home/chenglongyan/workspace/AnchorVLA/results/libero_pro/${run_id}" \
  --nodes server03,server21,server23,server30,server34,server44,server57 \
  --job-ids 83882,83883,83884,83885 \
  --once --dry-run
```

For unattended full runs, use the supervisor instead of submitting all remaining
units at once. The supervisor repeats the watchdog pass, then fills only nodes
that do not already have one active/pending eval unit. It also parses pending
jobs' requested nodes through `scontrol`, because `squeue` does not show
`ReqNodeList`.

```bash
setsid bash -lc 'cd /public/home/chenglongyan/workspace/AnchorVLA-libero-pro-eval && \
  exec /public/home/chenglongyan/apps/miniconda3/envs/internvla-m1/bin/python -u \
  examples/LIBERO/anchorvla_eval_supervisor.py \
  --eval-run-id "${run_id}" \
  --result-root "/public/home/chenglongyan/workspace/AnchorVLA/results/libero_pro/${run_id}" \
  --nodes server03,server13,server14,server21,server23,server27,server30,server34,server42,server44,server57 \
  --job-ids "${root_job_ids}" \
  --poll-seconds 120 >> "${log_path}" 2>&1'
```

## Batched Client Notes

`eval_libero_batched.py` parallelizes trials within a single task shard. It is
not a multi-task scheduler. The recommended shard is:

```text
one suite + one task id + num_trials_per_task trials
```

For standard LIBERO-Pro evaluation, `num_trials_per_task=50` and
`PARALLEL_ENVS=50` lets one client finish one task in a single batched rollout.
This was validated on `libero_goal_lan` task0. Other tasks and suites should be
sample-smoked before large runs.

The multiprocess env-worker mode keeps the policy batching in the main client
and moves LIBERO `env.step()` / offscreen render into worker processes:

```bash
python examples/LIBERO/eval_libero_batched.py \
  --args.pretrained-path "$CKPT_PATH" \
  --args.host 127.0.0.1 \
  --args.port "$PORT" \
  --args.task-suite-name "$SUITE" \
  --args.num-trials-per-task 50 \
  --args.parallel-envs 50 \
  --args.task-ids 0 \
  --args.no-save-videos \
  --args.video-out-path "$OUT" \
  --args.env-step-mode multiprocess \
  --args.env-workers 50 \
  --args.worker-timeout-sec 900
```

On `server02` with the Long checkpoint and `libero_10_object` task0, this mode
completed 50 trials in one shard with:

```text
p=50,w=1:  2105.6s wall, 26000 client inference calls, GPU avg util ~7%
p=50,w=50:  211.7s wall,   520 client inference calls, GPU avg util ~46%
```

The measured speedup is about `9.94x`, not `50x`, because `w=1` loses both env
parallelism and policy batching, while `w=50` is still limited by MuJoCo /
robosuite step-render time, IPC, per-step synchronization, and one policy server.
The `w=50` run used about `45.5GiB` peak GPU memory and `107.9GiB` peak client
RSS on a 2-GPU, 32-CPU, 256GiB allocation. Treat this as a large-memory-node
configuration.

## Known Pitfalls

- LIBERO-Pro is eval-only in this setup. It does not provide supervised action
  trajectory training data.
- `env` perturbations need dynamic generation; packaged data only covers
  `lan/object/swap/task`.
- Generate init states on a GPU/EGL compute node. CPU partition generation can
  fail with `EGL_BAD_DISPLAY`.
- Do not force `MUJOCO_GL`, `PYOPENGL_PLATFORM`, or `MUJOCO_EGL_DEVICE_ID` unless
  debugging a specific node. The README-style setup without explicit EGL
  overrides was more stable locally.
- Keep the server/client launch close to the native manual path when validating
  stability: activate the LIBERO env normally, set `LIBERO_HOME`,
  `LIBERO_CONFIG_PATH`, and `PYTHONPATH`, then start one policy server and one
  client on the same compute node. Avoid extra automatic port probing or EGL
  overrides in the first stability pass.
- Some nodes can native-abort in robosuite `read_pixels` during rollout. If the
  server is ready and the client aborts early in native code, first retry on a
  known-good node before changing eval logic.
- `env_workers=50` creates 50 simultaneous offscreen render contexts. It can be
  stable on a good large-memory node but is not a portable default for smaller
  allocations. Check both GPU memory and RSS before using it in a full matrix.
- The policy server and client must use the same port and the same checkpoint
  path.
- `libero_10` is the long-horizon suite; use the Long checkpoint for it.
- Low success in a 2-trial smoke does not by itself mean integration failure.
  The smoke criterion is that the server, simulator, state/action adapter, and
  result writing complete without abort.

## Local Verification Record

Known-good smoke results from this integration:

```text
libero_goal_env    task0, 2 trials, Goal ckpt:    0/2, job 80882
libero_spatial_env task0, 2 trials, Spatial ckpt: 1/2, job 80975
libero_object_env  task0, 2 trials, Object ckpt:  0/2, job 80977
libero_10_env      task0, 2 trials, Long ckpt:    2/2, job 80976
```

All four jobs completed with Slurm exit code `0:0`, so the `env` perturbation
path is runnable end to end.

Known-good `p=50,w=50` multiprocess env-worker smoke results on `server02`
using the native manual environment style:

```text
libero_goal_object    task0, 50 trials, Goal ckpt:    49/50,  92.8s wall
libero_spatial_object task0, 50 trials, Spatial ckpt: 45/50,  76.9s wall
libero_object_object  task0, 50 trials, Object ckpt:  26/50, 106.7s wall
libero_10_object      task0, 50 trials, Long ckpt:     0/50, 211.7s wall
```

All four completed without native aborts, worker timeouts, or server crashes.
The success counts are model outcomes, not integration criteria. For this smoke,
the integration criterion is completing all 50 episodes and writing
`eval_results.json`.
