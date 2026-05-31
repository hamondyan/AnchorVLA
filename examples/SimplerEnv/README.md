This document provides instructions for reproducing our **experimental results** with SimplerEnv.  

# 🚀 Eval SimplerEnv


The evaluation process consists of two main parts:  

1. Setting up the `simpler_env` environment and dependencies.  
2. Running the evaluation by launching services in both `internvla_m1` and `simpler_env` environments. See [2. Evaluation Entrypoints](#-2-evaluation-entrypoints) and [3. Evaluation Workflow](#-3-evaluation-workflow).  
3. 如果用户提供 ckpt 要求你进行测试, 直接去看 [2. Evaluation Entrypoints](#-2-evaluation-entrypoints) 和 [3. Evaluation Workflow](#-3-evaluation-workflow) 部分, 对应的虚拟环境我已经安装, 你可以使用 `conda activate simpler_env` 激活. 当你启动 server 端时, 如果机器上没有对应的 Dino ckpt, 可能会先进行下载, 这部分会消耗一定的时间. 在分配 GPU 时, 如果用户没有指定, 请你根据当前机器的 GPU 使用情况, 选择较为空闲的 GPU 来运行并在分配 port 时先检查该 port 是否空闲可用. 如果用户提供了多个 ckpt, 尽可能使用不同 GPU 和不同 port 并行测试. 
4. 测试时可能会出现`[2026-04-26 08:48:08.187] [svulkan2] [error] GLFW error: X11: Failed to open display 
[2026-04-26 08:48:08.187] [svulkan2] [warning] Continue without GLFW.`的warning, 请你忽略它, 这不会影响评测的正常进行.


## 📊 Experimental Results

### 1. WidowX Robot

| Task                              | Success Rate (%) |
| --------------------------------- | ---------------- |
| Put Spoon on Towel                | 87.5             |
| Put Carrot on Plate               | 67.9             |
| Stack Green Block on Yellow Block | 31.3             |
| Put Eggplant in Yellow Basket     | 100.0            |
| **Average**                       | **71.7**         |

---

### 2. Google Robot (Visual Matching)

| Task                                     | Success Rate (%) |
| ---------------------------------------- | ---------------- |
| Pick Coke Can                            | 95.3             |
| Move Near                                | 90.0             |
| Open/Close Drawer                        | 75.5             |
| Open Top Drawer and Place Apple          | 62.0             |
| **Average**                              | **80.7**         |

---

### 3. Google Robot (Variant Aggregation)

| Task                                     | Success Rate (%) |
| ---------------------------------------- | ---------------- |
| Pick Coke Can                            | 86.1             |
| Move Near                                | 82.0             |
| Open/Close Drawer                        | 72.0             |
| Open Top Drawer and Place Apple          | 64.0             |
| **Average**                              | **76.0**         |


---

## ⬇️ 0. Download Checkpoints
First, download the checkpoints from [[InternVLA-M1-Pretrain-RT-1-Bridge](https://huggingface.co/InternRobotics/InternVLA-M1-Pretrain-RT-1-Bridge)]



## 📦 1. Environment Setup

To set up the environment, please first follow the official [SimplerEnv repository](https://github.com/simpler-env/SimplerEnv) to install the base `simpler_env` environment. 

Afterwards, inside the `simpler_env` environment, install the following dependencies:  

```bash
pip install tyro matplotlib mediapy websockets msgpack
pip install numpy==1.24.4
```

⚠️ **Common Issues**
When testing SimplerEnv on NVIDIA A100, you may encounter the following error:
`libvulkan.so.1: cannot open shared object file: No such file or directory`
You can refer to this link to fix: [Installation Guide – Vulkan Section](https://maniskill.readthedocs.io/en/latest/user_guide/getting_started/installation.html#vulkan)

---

## 🚀 2. Evaluation Entrypoints

Run all commands from the repository root.

| File | Purpose | Environment |
| ---- | ------- | ----------- |
| `examples/SimplerEnv/run_policy_server.sh` | Start the InternVLA policy websocket server. | `internvla_m1` |
| `examples/SimplerEnv/run_eval.py` | Run one SimplerEnv task configuration. Benchmark scripts call this. | `simpler_env` |
| `examples/SimplerEnv/run_widowx_bridge_benchmark.sh` | Run the full WidowX Bridge benchmark with multiple client workers against one policy server. | `simpler_env` |
| `examples/SimplerEnv/run_google_robot_visual_matching_parallel_benchmark.sh` | Run the Google Robot visual matching benchmark with multiple client workers against one policy server. | `simpler_env` |
| `examples/SimplerEnv/run_google_robot_variant_aggregation_benchmark.sh` | Run the full Google Robot variant aggregation benchmark with multiple client workers against one policy server. | `simpler_env` |

### Runtime Variables

The scripts can be configured without editing files:

| Variable | Default | Meaning |
| -------- | ------- | ------- |
| `CKPT_PATH` or first script argument | `playground/Pretrained_models/.../steps_50000_pytorch_model.pt` | Policy checkpoint path. |
| `PORT` | `10093` | Websocket server port. Must match server and eval scripts. |
| `GPU_ID` | First value in `CUDA_VISIBLE_DEVICES`, otherwise `0` | GPU used by the server or eval process. |
| `SimplerEnv_PATH` | `/remote-home/share/chenglong/Workplace/SimplerEnv` | Local SimplerEnv checkout path. |
| `RESULTS_ROOT` | `./results/simpler_env` | Root folder for benchmark outputs. |
| `RUN_ID` | Current timestamp, e.g. `20260426_120000` | Prefix for a new benchmark result folder. |
| `LOGGING_DIR` | `${RESULTS_ROOT}/${RUN_ID}_${BENCHMARK_NAME}` | Full output folder override. |
| `PARALLEL_JOBS` | `2` | Number of concurrent client workers for benchmark scripts. |

Ray-tracing evaluations keep `shader_dir=rt`, but disable the OptiX denoiser by default to avoid local
`Failed to denoise OptiX Error` crashes. This applies to explicit ray tracing and Google Robot drawer envs,
which default to ray tracing internally. Pass `--enable-raytracing-denoiser` to `run_eval.py` only when the local
SAPIEN/OptiX stack is known to support denoising.

Each benchmark writes to:

```text
${LOGGING_DIR}/${checkpoint_name}/
├── task_results.jsonl   # one success_arr record per task invocation
├── eval_results.json    # aggregated success-rate report
├── task_summary.md      # README-style task table with success rates
└── ...                  # SimplerEnv videos and per-episode artifacts
```

Benchmark scripts pass expected result counts to the summarizer. Defaults are WidowX
`4 * TSET_NUM` task invocations and `96 * TSET_NUM` episodes, Google Robot visual matching
`244` task invocations and `864` episodes, and Google Robot variant aggregation `92` task
invocations and `1992` episodes. If the merged results are incomplete, summary generation
fails instead of producing a misleading final report.

---

## 🚀 3. Evaluation Workflow

The evaluation uses two terminals:

- `internvla_m1`: runs the policy server.
- `simpler_env`: runs the simulator benchmark.

### Step 1. Start the policy server

```bash
conda activate internvla-m1-xformers
CKPT_PATH=playground/Pretrained_models/InternVLA-M1-Pretrain-RT-1-Bridge/checkpoints/steps_50000_pytorch_model.pt \
GPU_ID=2 \
PORT=10093 \
bash examples/SimplerEnv/run_policy_server.sh
```

### Step 2. Run WidowX Bridge benchmark

```bash
conda activate simpler_env
export SimplerEnv_PATH=/remote-home/share/chenglong/Workplace/SimplerEnv
export CKPT_PATH=playground/Pretrained_models/InternVLA-M1-Pretrain-RT-1-Bridge/checkpoints/steps_50000_pytorch_model.pt
export GPU_ID=3
export PORT=10093
export PARALLEL_JOBS=4

bash examples/SimplerEnv/run_widowx_bridge_benchmark.sh
```

### Step 3. Run Google Robot benchmarks

Visual matching:

```bash
conda activate simpler_env
export SimplerEnv_PATH=/remote-home/share/chenglong/Workplace/SimplerEnv
export CKPT_PATH=playground/Pretrained_models/InternVLA-M1-Pretrain-RT-1-Bridge/checkpoints/steps_50000_pytorch_model.pt
export GPU_ID=3
export PORT=10093
export PARALLEL_JOBS=8

bash examples/SimplerEnv/run_google_robot_visual_matching_parallel_benchmark.sh
```

Variant aggregation:

```bash
conda activate simpler_env
export SimplerEnv_PATH=/remote-home/share/chenglong/Workplace/SimplerEnv
export CKPT_PATH=playground/Pretrained_models/InternVLA-M1-Pretrain-RT-1-Bridge/checkpoints/steps_50000_pytorch_model.pt
export GPU_ID=3
export PORT=10093
export PARALLEL_JOBS=8

bash examples/SimplerEnv/run_google_robot_variant_aggregation_benchmark.sh
```

To force a specific output folder, set `LOGGING_DIR`:

```bash
LOGGING_DIR=./results/simpler_env/debug_widowx \
bash examples/SimplerEnv/run_widowx_bridge_benchmark.sh
```


# 🚀 Training on OXE

## Data Preparation
1. Prepare the OXE data following the GR00T / Open-X Embodiment procedure (download + convert). Keep only the subsets you need (e.g. bridge / rt1, etc.).
2. YAML parameter snippet (InternVLA/config/training/internvla_cotrain_oxe.yaml):
```
datasets:
  vla_data:
    dataset_py: lerobot_datasets
    data_root_dir: playground/Datasets/OXE_LEROBOT_DATASET
    data_mix: bridge_rt_1   # change or extend if you add more mixture
```
3. Make sure you can load batched data:
```bash
python InternVLA/dataloader/lerobot_datasets.py --config_yaml InternVLA/config/training/internvla_cotrain_oxe.yaml
```

## Training
Use the generic training launcher with the validated OXE config:

```bash
CONFIG_YAML=InternVLA/config/training/internvla_cotrain_oxe.yaml \
DATA_ROOT_DIR=playground/Datasets/OXE_LEROBOT_DATASET \
bash scripts/run_scripts/run_libero_train.sh
```
