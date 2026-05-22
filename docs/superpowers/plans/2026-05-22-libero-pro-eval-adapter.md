# LIBERO-Pro Eval Adapter Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add eval-only support for the full LIBERO-Pro matrix through an external LIBERO-Pro checkout while preserving the existing AnchorVLA policy server/client protocol.

**Architecture:** Keep LIBERO-Pro data and benchmark registration outside this repository via `LIBERO_HOME`. Add a small suite registry utility in AnchorVLA that validates suite names, maps LIBERO/LIBERO-Pro suite prefixes to max rollout steps, and exports the official 4-suite by 5-perturbation matrix. Update the LIBERO eval client and add a matrix runner script that starts one policy server per checkpoint and evaluates selected LIBERO-Pro suites sequentially.

**Tech Stack:** Python 3.10+, tyro CLI, LIBERO benchmark API, bash runners, pytest for unit-level suite parsing tests.

---

## File Structure

- Create `examples/LIBERO/suite_config.py`
  - Owns LIBERO suite name parsing, max-step lookup, and the full LIBERO-Pro eval matrix.
  - No simulator imports, so it is safe to unit test without a LIBERO installation.
- Modify `examples/LIBERO/eval_libero.py`
  - Replace hard-coded suite max-step `if/elif` with `get_suite_max_steps()`.
  - Validate suite existence against `benchmark.get_benchmark_dict()` and print available names on failure.
  - Preserve image/state/action conversion and websocket inference behavior.
- Create `tests/model/test_libero_suite_config.py`
  - Unit tests for base suite max steps, LIBERO-Pro perturbed suite max steps, matrix size/order, and invalid names.
- Create `scripts/run_scripts/run_libero_pro_eval_matrix.sh`
  - Eval-only runner for external LIBERO-Pro checkout.
  - Runs one checkpoint across all 20 LIBERO-Pro suites by default.
  - Supports `DRY_RUN=1`, comma-separated `SUITES`, `NUM_TRIALS_PER_TASK`, GPU/port overrides, and manifest output.
- Modify `examples/LIBERO/README.md`
  - Add LIBERO-Pro eval-only workflow.
  - State that LIBERO-Pro provides evaluation `bddl_files/init_files`, not supervised training trajectories.
  - Warn that data download and real rollouts must run on a Slurm compute node.
- Modify `AGENTS.md`
  - Add a short Memory note after the implementation is verified.

## Task 1: Add Testable Suite Config

**Files:**
- Create: `examples/LIBERO/suite_config.py`
- Test: `tests/model/test_libero_suite_config.py`

- [ ] **Step 1: Write failing tests**

Create `tests/model/test_libero_suite_config.py`:

```python
import pytest

from examples.LIBERO.suite_config import (
    LIBERO_PRO_BASE_SUITES,
    LIBERO_PRO_PERTURBATIONS,
    build_libero_pro_suite_matrix,
    get_suite_max_steps,
)


@pytest.mark.parametrize(
    ("suite_name", "max_steps"),
    [
        ("libero_spatial", 220),
        ("libero_spatial_lan", 220),
        ("libero_spatial_object", 220),
        ("libero_spatial_swap", 220),
        ("libero_spatial_task", 220),
        ("libero_spatial_env", 220),
        ("libero_object", 280),
        ("libero_object_lan", 280),
        ("libero_goal", 300),
        ("libero_goal_task", 300),
        ("libero_10", 520),
        ("libero_10_env", 520),
        ("libero_90", 400),
    ],
)
def test_get_suite_max_steps_for_libero_and_libero_pro(suite_name, max_steps):
    assert get_suite_max_steps(suite_name) == max_steps


def test_get_suite_max_steps_rejects_unknown_suite():
    with pytest.raises(ValueError, match="Unknown LIBERO task suite"):
        get_suite_max_steps("libero_goal_unknown")


def test_libero_pro_matrix_is_official_four_by_five_order():
    suites = build_libero_pro_suite_matrix()
    assert len(suites) == len(LIBERO_PRO_BASE_SUITES) * len(LIBERO_PRO_PERTURBATIONS)
    assert suites[:5] == [
        "libero_goal_lan",
        "libero_goal_object",
        "libero_goal_swap",
        "libero_goal_task",
        "libero_goal_env",
    ]
    assert suites[-5:] == [
        "libero_10_lan",
        "libero_10_object",
        "libero_10_swap",
        "libero_10_task",
        "libero_10_env",
    ]
```

- [ ] **Step 2: Run the failing tests**

Run:

```bash
/public/home/chenglongyan/apps/miniconda3/envs/internvla-m1/bin/python -m pytest tests/model/test_libero_suite_config.py -q
```

Expected: FAIL with `ModuleNotFoundError: No module named 'examples.LIBERO.suite_config'`.

- [ ] **Step 3: Implement suite config**

Create `examples/LIBERO/suite_config.py`:

```python
from __future__ import annotations

LIBERO_PRO_BASE_SUITES: tuple[str, ...] = (
    "libero_goal",
    "libero_spatial",
    "libero_object",
    "libero_10",
)

LIBERO_PRO_PERTURBATIONS: tuple[str, ...] = (
    "lan",
    "object",
    "swap",
    "task",
    "env",
)

_MAX_STEPS_BY_BASE_SUITE: dict[str, int] = {
    "libero_spatial": 220,
    "libero_object": 280,
    "libero_goal": 300,
    "libero_10": 520,
    "libero_90": 400,
}


def _base_suite_name(task_suite_name: str) -> str:
    for base_suite in sorted(_MAX_STEPS_BY_BASE_SUITE, key=len, reverse=True):
        if task_suite_name == base_suite or task_suite_name.startswith(f"{base_suite}_"):
            return base_suite
    raise ValueError(
        f"Unknown LIBERO task suite: {task_suite_name}. "
        f"Known base suites: {sorted(_MAX_STEPS_BY_BASE_SUITE)}"
    )


def get_suite_max_steps(task_suite_name: str) -> int:
    return _MAX_STEPS_BY_BASE_SUITE[_base_suite_name(task_suite_name)]


def build_libero_pro_suite_matrix(
    base_suites: tuple[str, ...] = LIBERO_PRO_BASE_SUITES,
    perturbations: tuple[str, ...] = LIBERO_PRO_PERTURBATIONS,
) -> list[str]:
    return [f"{base_suite}_{perturbation}" for base_suite in base_suites for perturbation in perturbations]
```

- [ ] **Step 4: Run tests**

Run:

```bash
/public/home/chenglongyan/apps/miniconda3/envs/internvla-m1/bin/python -m pytest tests/model/test_libero_suite_config.py -q
```

Expected: PASS.

- [ ] **Step 5: Commit**

Run:

```bash
git add examples/LIBERO/suite_config.py tests/model/test_libero_suite_config.py
git commit -m "test: add LIBERO-Pro suite config"
```

## Task 2: Update Single-Suite Eval Client

**Files:**
- Modify: `examples/LIBERO/eval_libero.py`
- Test: `tests/model/test_libero_suite_config.py`

- [ ] **Step 1: Add validation expectation to existing tests**

Extend `tests/model/test_libero_suite_config.py` with:

```python
from examples.LIBERO.suite_config import ensure_suite_registered


def test_ensure_suite_registered_accepts_present_suite():
    suite_name = ensure_suite_registered(
        "libero_goal_lan",
        {"libero_goal_lan": object, "libero_goal_task": object},
    )
    assert suite_name == "libero_goal_lan"


def test_ensure_suite_registered_rejects_missing_suite_with_available_names():
    with pytest.raises(ValueError, match="Available suites: libero_goal_lan, libero_goal_task"):
        ensure_suite_registered(
            "libero_goal_env",
            {"libero_goal_lan": object, "libero_goal_task": object},
        )
```

- [ ] **Step 2: Run tests to verify failure**

Run:

```bash
/public/home/chenglongyan/apps/miniconda3/envs/internvla-m1/bin/python -m pytest tests/model/test_libero_suite_config.py -q
```

Expected: FAIL because `ensure_suite_registered` does not exist.

- [ ] **Step 3: Implement registry validation**

Add to `examples/LIBERO/suite_config.py`:

```python
from collections.abc import Mapping
from typing import Any


def ensure_suite_registered(task_suite_name: str, benchmark_dict: Mapping[str, Any]) -> str:
    if task_suite_name in benchmark_dict:
        return task_suite_name
    available_suites = ", ".join(sorted(benchmark_dict))
    raise ValueError(
        f"Task suite is not registered in the active LIBERO checkout: {task_suite_name}. "
        f"Available suites: {available_suites}"
    )
```

- [ ] **Step 4: Replace hard-coded max-step logic**

Modify `examples/LIBERO/eval_libero.py`:

```python
from examples.LIBERO.suite_config import ensure_suite_registered, get_suite_max_steps
```

Replace:

```python
benchmark_dict = benchmark.get_benchmark_dict()
task_suite = benchmark_dict[args.task_suite_name]()
num_tasks_in_suite = task_suite.n_tasks
logging.info(f"Task suite: {args.task_suite_name}")

if args.task_suite_name == "libero_spatial":
    max_steps = 220
elif args.task_suite_name == "libero_object":
    max_steps = 280
elif args.task_suite_name == "libero_goal":
    max_steps = 300
elif args.task_suite_name == "libero_10":
    max_steps = 520
elif args.task_suite_name == "libero_90":
    max_steps = 400
else:
    raise ValueError(f"Unknown task suite: {args.task_suite_name}")
```

with:

```python
benchmark_dict = benchmark.get_benchmark_dict()
task_suite_name = ensure_suite_registered(args.task_suite_name, benchmark_dict)
task_suite = benchmark_dict[task_suite_name]()
num_tasks_in_suite = task_suite.n_tasks
logging.info(f"Task suite: {task_suite_name}")
max_steps = get_suite_max_steps(task_suite_name)
```

- [ ] **Step 5: Run unit tests**

Run:

```bash
/public/home/chenglongyan/apps/miniconda3/envs/internvla-m1/bin/python -m pytest tests/model/test_libero_suite_config.py -q
```

Expected: PASS.

- [ ] **Step 6: Syntax-check eval client**

Run:

```bash
/public/home/chenglongyan/apps/miniconda3/envs/internvla-m1/bin/python -m py_compile examples/LIBERO/eval_libero.py examples/LIBERO/suite_config.py
```

Expected: no output and exit 0.

- [ ] **Step 7: Commit**

Run:

```bash
git add examples/LIBERO/eval_libero.py examples/LIBERO/suite_config.py tests/model/test_libero_suite_config.py
git commit -m "feat: support LIBERO-Pro suite names in eval client"
```

## Task 3: Add LIBERO-Pro Matrix Runner

**Files:**
- Create: `scripts/run_scripts/run_libero_pro_eval_matrix.sh`

- [ ] **Step 1: Create runner script**

Create `scripts/run_scripts/run_libero_pro_eval_matrix.sh`:

```bash
#!/usr/bin/env bash
set -euo pipefail

repo_root="${REPO_ROOT:-/public/home/chenglongyan/workspace/AnchorVLA-libero-pro-eval}"
cd "${repo_root}"

internvla_python="${INTERNVLA_PYTHON:-/public/home/chenglongyan/apps/miniconda3/envs/internvla-m1/bin/python}"
libero_python="${LIBERO_PYTHON:-/public/home/chenglongyan/apps/miniconda3/envs/libero/bin/python}"
libero_home="${LIBERO_HOME:-/public/home/chenglongyan/workspace/LIBERO-PRO}"
libero_config_path="${LIBERO_CONFIG_PATH:-${libero_home}/libero}"

ckpt_path="${CKPT_PATH:?Set CKPT_PATH to the policy checkpoint .pt file}"
gpu_id="${GPU_ID:-0}"
port="${PORT:-13000}"
num_trials_per_task="${NUM_TRIALS_PER_TASK:-50}"
eval_run_id="${EVAL_RUN_ID:-libero_pro_eval_$(date +%Y%m%d_%H%M%S)}"
result_root="${RESULT_ROOT:-results/libero_pro/${eval_run_id}}"
log_root="${LOG_ROOT:-${result_root}/logs}"
server_ready_timeout="${SERVER_READY_TIMEOUT:-900}"

default_suites="libero_goal_lan,libero_goal_object,libero_goal_swap,libero_goal_task,libero_goal_env,libero_spatial_lan,libero_spatial_object,libero_spatial_swap,libero_spatial_task,libero_spatial_env,libero_object_lan,libero_object_object,libero_object_swap,libero_object_task,libero_object_env,libero_10_lan,libero_10_object,libero_10_swap,libero_10_task,libero_10_env"
IFS=',' read -r -a suites <<< "${SUITES:-${default_suites}}"

export LIBERO_HOME="${libero_home}"
export LIBERO_CONFIG_PATH="${libero_config_path}"
export PYTHONPATH="${repo_root}:${libero_home}:${PYTHONPATH:-}"
export PYTHONUNBUFFERED="${PYTHONUNBUFFERED:-1}"
export TOKENIZERS_PARALLELISM=false
export NO_ALBUMENTATIONS_UPDATE="${NO_ALBUMENTATIONS_UPDATE:-1}"
unset DEBUG

mkdir -p "${result_root}" "${log_root}"

if [[ ! -x "${internvla_python}" ]]; then
  echo "Missing internvla python: ${internvla_python}" >&2
  exit 1
fi
if [[ ! -x "${libero_python}" ]]; then
  echo "Missing libero python: ${libero_python}" >&2
  exit 1
fi
if [[ ! -f "${ckpt_path}" ]]; then
  echo "Missing checkpoint: ${ckpt_path}" >&2
  exit 1
fi
if [[ ! -d "${libero_config_path}" ]]; then
  echo "Missing LIBERO-Pro config path: ${libero_config_path}" >&2
  exit 1
fi

assert_port_free() {
  local checked_port="$1"
  if "${libero_python}" - "${checked_port}" <<'PY'
import socket
import sys

port = int(sys.argv[1])
with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
    sock.settimeout(1.0)
    sys.exit(1 if sock.connect_ex(("127.0.0.1", port)) == 0 else 0)
PY
  then
    return 0
  fi
  echo "Port already in use: ${checked_port}" >&2
  exit 1
}

wait_for_port() {
  local checked_port="$1"
  local server_pid="$2"
  local start
  start="$(date +%s)"
  while true; do
    if "${libero_python}" - "${checked_port}" <<'PY'
import socket
import sys

port = int(sys.argv[1])
with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
    sock.settimeout(1.0)
    sys.exit(0 if sock.connect_ex(("127.0.0.1", port)) == 0 else 1)
PY
    then
      return 0
    fi
    if ! kill -0 "${server_pid}" >/dev/null 2>&1; then
      echo "Server process exited before port ${checked_port} became ready" >&2
      return 1
    fi
    if (( $(date +%s) - start > server_ready_timeout )); then
      echo "Timed out waiting for port ${checked_port}" >&2
      return 1
    fi
    sleep 5
  done
}

{
  echo "eval_run_id=${eval_run_id}"
  echo "host=$(hostname)"
  echo "start_time=$(date --iso-8601=seconds)"
  echo "repo_root=${repo_root}"
  echo "libero_home=${libero_home}"
  echo "libero_config_path=${libero_config_path}"
  echo "ckpt_path=${ckpt_path}"
  echo "gpu_id=${gpu_id}"
  echo "port=${port}"
  echo "num_trials_per_task=${num_trials_per_task}"
  echo "suites=${suites[*]}"
} | tee "${result_root}/manifest.txt"

if [[ "${DRY_RUN:-0}" == "1" ]]; then
  echo "DRY_RUN=1, not starting server or clients." | tee -a "${result_root}/manifest.txt"
  exit 0
fi

assert_port_free "${port}"
CUDA_VISIBLE_DEVICES="${gpu_id}" "${internvla_python}" deployment/model_server/server_policy_M1.py \
  --ckpt_path "${ckpt_path}" \
  --port "${port}" \
  --use_bf16 \
  >"${log_root}/server.log" 2>&1 &
server_pid="$!"

cleanup_server() {
  if kill -0 "${server_pid}" >/dev/null 2>&1; then
    kill "${server_pid}" >/dev/null 2>&1 || true
    wait "${server_pid}" >/dev/null 2>&1 || true
  fi
}
trap cleanup_server EXIT

wait_for_port "${port}" "${server_pid}"

for suite in "${suites[@]}"; do
  suite="$(printf '%s' "${suite}" | xargs)"
  if [[ -z "${suite}" ]]; then
    continue
  fi
  out_dir="${result_root}/${suite}"
  client_log="${log_root}/${suite}_client.log"
  mkdir -p "${out_dir}"
  echo "[$(date --iso-8601=seconds)] suite=${suite} out_dir=${out_dir}" | tee -a "${result_root}/manifest.txt"
  CUDA_VISIBLE_DEVICES="${gpu_id}" "${libero_python}" examples/LIBERO/eval_libero.py \
    --args.pretrained-path "${ckpt_path}" \
    --args.host 127.0.0.1 \
    --args.port "${port}" \
    --args.task-suite-name "${suite}" \
    --args.num-trials-per-task "${num_trials_per_task}" \
    --args.video-out-path "${out_dir}" \
    >"${client_log}" 2>&1
done

echo "end_time=$(date --iso-8601=seconds)" | tee -a "${result_root}/manifest.txt"
```

- [ ] **Step 2: Syntax-check script**

Run:

```bash
bash -n scripts/run_scripts/run_libero_pro_eval_matrix.sh
```

Expected: no output and exit 0.

- [ ] **Step 3: Dry-run script**

Run:

```bash
DRY_RUN=1 CKPT_PATH=/tmp/nonexistent.pt bash scripts/run_scripts/run_libero_pro_eval_matrix.sh
```

Expected: FAIL with `Missing checkpoint: /tmp/nonexistent.pt`.

Then run with an existing small file:

```bash
DRY_RUN=1 CKPT_PATH=pyproject.toml bash scripts/run_scripts/run_libero_pro_eval_matrix.sh
```

Expected: PASS and writes a manifest under `results/libero_pro/libero_pro_eval_*`.

- [ ] **Step 4: Commit**

Because `.gitignore` ignores `scripts/*`, force-add the script:

```bash
git add -f scripts/run_scripts/run_libero_pro_eval_matrix.sh
git commit -m "feat: add LIBERO-Pro eval matrix runner"
```

## Task 4: Document Eval-Only Workflow

**Files:**
- Modify: `examples/LIBERO/README.md`
- Modify: `AGENTS.md`

- [ ] **Step 1: Update README**

Add a `LIBERO-Pro Eval-Only` section after the regular LIBERO workflow:

```markdown
## LIBERO-Pro Eval-Only

LIBERO-Pro is used here only as an evaluation benchmark. The official release provides
perturbed `bddl_files` and `init_files`; it does not provide supervised action
trajectory training data. Do not add LIBERO-Pro to `datasets.vla_data` unless a
separate demonstration/action dataset has been collected and converted to LeRobot.

Use an external LIBERO-Pro checkout so the original LIBERO environment remains clean:

```bash
export LIBERO_HOME=/public/home/chenglongyan/workspace/LIBERO-PRO
export LIBERO_CONFIG_PATH=${LIBERO_HOME}/libero
export PYTHONPATH=$(pwd):${LIBERO_HOME}:${PYTHONPATH}
```

Download and place LIBERO-Pro `bddl_files` and `init_files` according to the official
LIBERO-Pro README. Do downloads and real rollouts on a Slurm compute node, not on
`mgmtserver02`.

Full matrix runner:

```bash
CKPT_PATH=playground/Checkpoints/phase2_B_prefix_dino_xattn_libero_goal_gpus4_bz40/checkpoints/steps_40000_pytorch_model.pt \
GPU_ID=0 \
PORT=13000 \
NUM_TRIALS_PER_TASK=50 \
LIBERO_HOME=/public/home/chenglongyan/workspace/LIBERO-PRO \
bash scripts/run_scripts/run_libero_pro_eval_matrix.sh
```

The default matrix is:

```text
libero_goal_{lan,object,swap,task,env}
libero_spatial_{lan,object,swap,task,env}
libero_object_{lan,object,swap,task,env}
libero_10_{lan,object,swap,task,env}
```

For smoke tests, restrict `SUITES` and trials:

```bash
SUITES=libero_goal_lan \
NUM_TRIALS_PER_TASK=1 \
CKPT_PATH=playground/Checkpoints/phase2_B_prefix_dino_xattn_libero_goal_gpus4_bz40/checkpoints/steps_40000_pytorch_model.pt \
bash scripts/run_scripts/run_libero_pro_eval_matrix.sh
```
```

- [ ] **Step 2: Update AGENTS Memory**

Add a short memory entry:

```markdown
- LIBERO-Pro is integrated as eval-only through an external `LIBERO_HOME` checkout; AnchorVLA uses `examples/LIBERO/suite_config.py` and `scripts/run_scripts/run_libero_pro_eval_matrix.sh` for the 4-suite x 5-perturbation matrix. Do not mix LIBERO-Pro into training unless separate action-trajectory demos are collected and converted.
```

- [ ] **Step 3: Commit**

Run:

```bash
git add AGENTS.md examples/LIBERO/README.md
git commit -m "docs: document LIBERO-Pro eval-only workflow"
```

## Task 5: Final Verification

**Files:**
- Verify all changed files.

- [ ] **Step 1: Run unit tests**

Run:

```bash
/public/home/chenglongyan/apps/miniconda3/envs/internvla-m1/bin/python -m pytest tests/model/test_libero_suite_config.py -q
```

Expected: PASS.

- [ ] **Step 2: Run syntax checks**

Run:

```bash
/public/home/chenglongyan/apps/miniconda3/envs/internvla-m1/bin/python -m py_compile examples/LIBERO/eval_libero.py examples/LIBERO/suite_config.py
bash -n scripts/run_scripts/run_libero_pro_eval_matrix.sh
```

Expected: no output and exit 0.

- [ ] **Step 3: Run runner dry-run**

Run:

```bash
DRY_RUN=1 CKPT_PATH=pyproject.toml bash scripts/run_scripts/run_libero_pro_eval_matrix.sh
```

Expected: PASS and manifest lists all 20 default suites.

- [ ] **Step 4: Inspect git status and diff**

Run:

```bash
git status -sb
git diff --stat HEAD
```

Expected: clean if tasks committed; otherwise only intended files modified.

- [ ] **Step 5: Report compute-node smoke command**

Do not run simulator rollout on `mgmtserver02`. Report this command for a compute node:

```bash
SUITES=libero_goal_lan \
NUM_TRIALS_PER_TASK=1 \
CKPT_PATH=playground/Checkpoints/phase2_B_prefix_dino_xattn_libero_goal_gpus4_bz40/checkpoints/steps_40000_pytorch_model.pt \
GPU_ID=0 \
PORT=13000 \
LIBERO_HOME=/public/home/chenglongyan/workspace/LIBERO-PRO \
bash scripts/run_scripts/run_libero_pro_eval_matrix.sh
```
