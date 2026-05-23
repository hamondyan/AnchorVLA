#!/usr/bin/env bash
#SBATCH -J upgrade-tf456
#SBATCH -p gpu
#SBATCH -N 1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=240G
#SBATCH -t 08:00:00
#SBATCH -o slurm-%j.out
#SBATCH -e slurm-%j.err

set -euo pipefail

repo_root="/public/home/chenglongyan/workspace/AnchorVLA"
cd "${repo_root}"

export PYTHONUNBUFFERED="${PYTHONUNBUFFERED:-1}"
export NO_ALBUMENTATIONS_UPDATE="${NO_ALBUMENTATIONS_UPDATE:-1}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export WANDB_MODE="${WANDB_MODE:-disabled}"
export NCCL_SOCKET_IFNAME="${NCCL_SOCKET_IFNAME:-bond0}"
export MAIN_PROCESS_PORT="${MAIN_PROCESS_PORT:-$((20000 + (${SLURM_JOB_ID:-0} % 40000)))}"

conda_bin="${CONDA_BIN:-/public/home/chenglongyan/apps/miniconda3/bin/conda}"
env_path="${ENV_PATH:-/public/home/chenglongyan/apps/miniconda3/envs/internvla-m1}"
backup_env="${BACKUP_ENV:-/public/home/chenglongyan/apps/miniconda3/envs/internvla-m1-backup}"
probe_root="${PROBE_ROOT:-results/anchorvla/transformers_456_env_upgrade/${SLURM_JOB_ID:-manual}}"
before_file="${probe_root}/pip_freeze_before.txt"
after_file="${probe_root}/pip_freeze_after.txt"
diff_file="${probe_root}/pip_freeze_diff.txt"
smoke_run_id="${SMOKE_RUN_ID:-transformers456_env_upgrade_smoke_${SLURM_JOB_ID:-manual}}"
baseline_freeze_file="${BASELINE_FREEZE_FILE:-}"

mkdir -p "${probe_root}"
exec > >(stdbuf -oL tee -a "${probe_root}/upgrade.log") 2>&1

echo "host=$(hostname)"
echo "start_time=$(date --iso-8601=seconds)"
echo "env_path=${env_path}"
echo "backup_env=${backup_env}"
echo "probe_root=${probe_root}"
echo "MAIN_PROCESS_PORT=${MAIN_PROCESS_PORT}"

if [[ ! -x "${env_path}/bin/python" ]]; then
  echo "env python not found: ${env_path}/bin/python" >&2
  exit 2
fi
if [[ -e "${backup_env}" && "${ALLOW_EXISTING_BACKUP:-0}" != "1" ]]; then
  echo "backup env already exists, refusing to overwrite: ${backup_env}" >&2
  exit 3
fi

echo "Recording current env versions before upgrade/repair..."
"${env_path}/bin/python" - <<'PY'
import sys
import torch
import transformers
import tokenizers
import numpy
import pyarrow

print("python", sys.executable)
print("torch", torch.__version__)
print("transformers", transformers.__version__)
print("tokenizers", tokenizers.__version__)
print("numpy", numpy.__version__)
print("pyarrow", pyarrow.__version__)
PY
"${env_path}/bin/python" -m pip freeze | sort > "${probe_root}/pip_freeze_current_before.txt"
if [[ -n "${baseline_freeze_file}" ]]; then
  echo "Using baseline freeze file for dependency diff: ${baseline_freeze_file}"
  cp "${baseline_freeze_file}" "${before_file}"
else
  cp "${probe_root}/pip_freeze_current_before.txt" "${before_file}"
fi
"${conda_bin}" list -p "${env_path}" --explicit > "${probe_root}/conda_explicit_before.txt"

if [[ -e "${backup_env}" ]]; then
  echo "Backup env already exists; verifying and reusing it because ALLOW_EXISTING_BACKUP=1."
else
  echo "Cloning backup env..."
  "${conda_bin}" create -y -p "${backup_env}" --clone "${env_path}"
fi
"${backup_env}/bin/python" - <<'PY'
import sys
import transformers
import tokenizers
import numpy
import pyarrow

print("backup_python", sys.executable)
print("backup_transformers", transformers.__version__)
print("backup_tokenizers", tokenizers.__version__)
print("backup_numpy", numpy.__version__)
print("backup_pyarrow", pyarrow.__version__)
if transformers.__version__ != "4.52.3":
    raise SystemExit(f"unexpected backup transformers version: {transformers.__version__}")
if tokenizers.__version__ != "0.21.4":
    raise SystemExit(f"unexpected backup tokenizers version: {tokenizers.__version__}")
if numpy.__version__ != "1.26.4":
    raise SystemExit(f"unexpected backup numpy version: {numpy.__version__}")
if pyarrow.__version__ != "14.0.1":
    raise SystemExit(f"unexpected backup pyarrow version: {pyarrow.__version__}")
PY
"${backup_env}/bin/python" -m pip freeze | sort > "${probe_root}/pip_freeze_backup.txt"
"${conda_bin}" list -p "${backup_env}" --explicit > "${probe_root}/conda_explicit_backup.txt"

clean_transformers_metadata() {
  local label="$1"
  echo "Cleaning stale transformers metadata (${label})..."
  "${env_path}/bin/python" - <<'PY'
import shutil
import sysconfig
from pathlib import Path

site = Path(sysconfig.get_paths()["purelib"])
new_info = site / "transformers-4.56.0.dist-info"
if new_info.exists():
    metadata = new_info / "METADATA"
    if not metadata.exists():
        raise SystemExit(f"new transformers dist-info is missing METADATA: {new_info}")
    if "Version: 4.56.0" not in metadata.read_text(encoding="utf-8", errors="replace"):
        raise SystemExit(f"unexpected transformers metadata version in {metadata}")

removed = []
for info in sorted(site.glob("transformers-*.dist-info")):
    if info.name == "transformers-4.56.0.dist-info":
        continue
    metadata = info / "METADATA"
    if metadata.exists():
        raise SystemExit(f"refusing to remove complete unexpected transformers dist-info: {info}")
    names = {child.name for child in info.iterdir()}
    if not names.issubset({"INSTALLER", "REQUESTED"}):
        raise SystemExit(f"refusing to remove non-empty unexpected transformers dist-info: {info}, files={sorted(names)}")
    shutil.rmtree(info)
    removed.append(info.name)

print("removed_stale_transformers_dist_info", removed)
PY
}

clean_transformers_metadata "pre-install"

echo "Upgrading original env with constrained dependencies..."
"${env_path}/bin/python" -m pip install --upgrade --force-reinstall --no-deps \
  "transformers==4.56.0" \
  "tokenizers==0.22.2"

clean_transformers_metadata "post-install"

"${env_path}/bin/python" -m pip freeze | sort > "${after_file}"
diff -u "${before_file}" "${after_file}" > "${diff_file}" || true
cat "${diff_file}"

echo "Checking upgraded versions and ABI-sensitive imports..."
"${env_path}/bin/python" - <<'PY'
import sys
import torch
import transformers
import tokenizers
import numpy
import pyarrow
import importlib.metadata as metadata
from pathlib import Path
from transformers import AutoConfig, AutoProcessor, DINOv3ViTConfig, DINOv3ViTModel, Qwen2_5_VLForConditionalGeneration

base = Path("/public/home/chenglongyan/workspace/AnchorVLA/playground/Pretrained_models/InternVLA-M1")
print("python", sys.executable)
print("torch", torch.__version__)
print("transformers", transformers.__version__)
print("tokenizers", tokenizers.__version__)
print("numpy", numpy.__version__)
print("pyarrow", pyarrow.__version__)
if transformers.__version__ != "4.56.0":
    raise SystemExit(f"unexpected transformers version: {transformers.__version__}")
if metadata.version("transformers") != "4.56.0":
    raise SystemExit(f"unexpected transformers metadata version: {metadata.version('transformers')}")
if tokenizers.__version__ != "0.22.2":
    raise SystemExit(f"unexpected tokenizers version: {tokenizers.__version__}")
if numpy.__version__ != "1.26.4":
    raise SystemExit(f"unexpected numpy version: {numpy.__version__}")
if pyarrow.__version__ != "14.0.1":
    raise SystemExit(f"unexpected pyarrow version: {pyarrow.__version__}")

cfg = AutoConfig.from_pretrained(base, attn_implementation="flash_attention_2")
processor = AutoProcessor.from_pretrained(base, use_fast=False)
dino_cfg = DINOv3ViTConfig()
print("qwen_config_model_type", cfg.model_type)
print("processor_type", type(processor).__name__)
print("transformers_metadata_version", metadata.version("transformers"))
print("qwen_class", Qwen2_5_VLForConditionalGeneration)
print("dinov3_config_model_type", dino_cfg.model_type)
print("dinov3_hidden_size", dino_cfg.hidden_size)
print("dinov3_patch_size", dino_cfg.patch_size)
print("dinov3_model_class", DINOv3ViTModel)
PY

echo "Validating dependency diff allowlist..."
"${env_path}/bin/python" - "${diff_file}" <<'PY'
import sys
from pathlib import Path

diff_path = Path(sys.argv[1])
allowed = {"transformers", "tokenizers", "pyarrow"}
changed = set()
for line in diff_path.read_text(encoding="utf-8").splitlines():
    if not line or line.startswith(("---", "+++", "@@")):
        continue
    if line[0] not in "+-":
        continue
    package = line[1:].split("==", 1)[0].split("@", 1)[0].lower()
    changed.add(package)
unexpected = changed - allowed
print("changed_packages", sorted(changed))
if unexpected:
    raise SystemExit(f"unexpected dependency changes: {sorted(unexpected)}")
PY

echo "Running AnchorVLA 1-step smoke in upgraded env..."
export CONDA_PREFIX="${env_path}"
export CONDA_DEFAULT_ENV="$(basename "${env_path}")"
export PATH="${env_path}/bin:${PATH}"
export CONFIG_YAML="${CONFIG_YAML:-InternVLA/config/training/anchorvla_traj_libero_4suite_replace.yaml}"
export RUN_ID="${smoke_run_id}"
export DATA_MIX="${DATA_MIX:-libero_anchor_4suite}"
export PER_DEVICE_BATCH_SIZE="${PER_DEVICE_BATCH_SIZE:-1}"
export GRADIENT_ACCUMULATION_STEPS="${GRADIENT_ACCUMULATION_STEPS:-1}"
export MAX_TRAIN_STEPS="${MAX_TRAIN_STEPS:-1}"
export SAVE_INTERVAL="${SAVE_INTERVAL:-1000000}"
export RUN_ROOT_DIR="${RUN_ROOT_DIR:-./playground/Checkpoints}"

bash scripts/run_scripts/run_libero_train.sh \
  --trainer.logging_frequency 1

echo "end_time=$(date --iso-8601=seconds)"
