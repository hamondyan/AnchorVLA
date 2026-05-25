#!/usr/bin/env bash
#SBATCH --job-name=libpro_anchorvla
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=96
#SBATCH --time=2-00:00:00
#SBATCH --output=/public/home/chenglongyan/workspace/AnchorVLA/results/libero_pro/anchorvla-full-%j.out
#SBATCH --error=/public/home/chenglongyan/workspace/AnchorVLA/results/libero_pro/anchorvla-full-%j.err

set -euo pipefail

repo_root="${REPO_ROOT:-/public/home/chenglongyan/workspace/AnchorVLA-libero-pro-eval}"
cd "${repo_root}"

bash scripts/run_scripts/run_libero_pro_anchorvla_full_matrix.sh
