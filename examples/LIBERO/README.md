# 🚀 LIBERO Evaluation

This document provides instructions for reproducing our **experimental results** with LIBERO.  
The evaluation process consists of two main parts:  

1. Setting up the `LIBERO` environment and dependencies.  
2. Running the evaluation by launching services in both `internvla-m1` and `LIBERO` environments.
3. 如果用户提供 ckpt 要求你进行测试, 直接看 [2. Evaluation Entrypoints](#-2-evaluation-entrypoints) 和 [3. Evaluation Workflow](#-3-evaluation-workflow) 部分. 对应的虚拟环境我已经安装, 你可以使用 `conda activate libero` 激活 LIBERO 评测环境. 在分配 GPU 时, 如果用户没有指定, 请你根据当前机器的 GPU 使用情况选择较为空闲的 GPU, 并在分配 port 时先检查该 port 是否空闲可用. LIBERO 的 server 端和 client 端必须使用同一个 checkpoint 对应的 unnormalization stats, 且 `--port` 必须一致. 如果用户提供了多个 ckpt, 尽可能使用不同 GPU 和不同 port 并行测试.

---

## ⬇️ 0. Download Checkpoints
First, download the checkpoints from 
- [LIBERO-Object](https://huggingface.co/InternRobotics/InternVLA-M1-LIBERO-Object)
- [LIBERO-Spatial](https://huggingface.co/InternRobotics/InternVLA-M1-LIBERO-Spatial)
- [LIBERO-Goal](https://huggingface.co/InternRobotics/InternVLA-M1-LIBERO-Goal)
- [LIBERO-Long](https://huggingface.co/InternRobotics/InternVLA-M1-LIBERO-Long)



## 📦 1. Environment Setup

To set up the environment, please first follow the official [LIBERO repository](https://github.com/Lifelong-Robot-Learning/LIBERO) to install the base `LIBERO` environment.  

---

## 🚀 2. Evaluation Entrypoints

Run all commands from the repository root.

| File | Purpose | Environment |
| ---- | ------- | ----------- |
| `deployment/model_server/server_policy_M1.py` | Start the InternVLA policy websocket server. | `internvla_m1` |
| `examples/LIBERO/eval_libero.py` | Run one LIBERO task suite against the policy server. | `libero` |
| `examples/LIBERO/libero.md` | Runbook with suite-specific server/client commands. | docs |
| `examples/LIBERO/result_utils.py` | Save `eval_results.json` success-rate summaries. | imported by eval |

### Runtime Variables

The commands below are explicit bash examples. These are the values you usually change:

| Variable | Meaning |
| -------- | ------- |
| `LIBERO_HOME` | Local LIBERO checkout path. Default used below: `/remote-home/share/chenglong/Workplace/LIBERO`. |
| `LIBERO_CONFIG_PATH` | LIBERO config path. Usually `${LIBERO_HOME}/libero`. |
| `CUDA_VISIBLE_DEVICES` | GPU selected for server or eval process. |
| `--ckpt_path` | Checkpoint path loaded by the policy server. |
| `--args.pretrained-path` | Same checkpoint path used by the eval client for action unnormalization stats. |
| `--port` / `--args.port` | Websocket port. Server and client must match. |
| `--args.task-suite-name` | LIBERO suite: `libero_spatial`, `libero_object`, `libero_goal`, or `libero_10`. |
| `--args.video-out-path` | Output folder for videos and `eval_results.json`. Use a unique folder to avoid overwriting old runs. |

Each eval writes to:

```text
${VIDEO_OUT_PATH}/
├── eval_results.json
└── rollout_<task>_episode<idx>_<success|failure>.mp4
```

---

## 🚀 3. Evaluation Workflow

The evaluation uses two terminals:

- `internvla-m1`: runs the policy server.
- `libero`: runs the simulator eval client.

Run the common LIBERO environment setup once before starting any client command:

```bash
conda activate libero
export LIBERO_HOME=/remote-home/share/chenglong/Workplace/LIBERO
export LIBERO_CONFIG_PATH=${LIBERO_HOME}/libero
export PYTHONPATH=$PYTHONPATH:${LIBERO_HOME}
export PYTHONPATH=$(pwd):${PYTHONPATH}
```

### Spatial

Server:

```bash
conda activate internvla-m1
CUDA_VISIBLE_DEVICES=4 python deployment/model_server/server_policy_M1.py \
  --ckpt_path playground/Pretrained_models/InternVLA-M1-LIBERO-Spatial/checkpoints/steps_30000_pytorch_model.pt \
  --port 10095 \
  --use_bf16
```

Client:

```bash
conda activate libero
export LIBERO_HOME=/remote-home/share/chenglong/Workplace/LIBERO
export LIBERO_CONFIG_PATH=${LIBERO_HOME}/libero
export PYTHONPATH=$PYTHONPATH:${LIBERO_HOME}
export PYTHONPATH=$(pwd):${PYTHONPATH}

CUDA_VISIBLE_DEVICES=4 python examples/LIBERO/eval_libero.py \
  --args.pretrained-path playground/Pretrained_models/InternVLA-M1-LIBERO-Spatial/checkpoints/steps_30000_pytorch_model.pt \
  --args.host 127.0.0.1 \
  --args.port 10095 \
  --args.task-suite-name libero_spatial \
  --args.num-trials-per-task 50 \
  --args.video-out-path results/libero_spatial/spatial_run
```

### Object

Server:

```bash
conda activate internvla-m1
CUDA_VISIBLE_DEVICES=1 python deployment/model_server/server_policy_M1.py \
  --ckpt_path playground/Pretrained_models/InternVLA-M1-LIBERO-Object/checkpoints/steps_30000_pytorch_model.pt \
  --port 10096 \
  --use_bf16
```

Client:

```bash
conda activate libero
export LIBERO_HOME=/remote-home/share/chenglong/Workplace/LIBERO
export LIBERO_CONFIG_PATH=${LIBERO_HOME}/libero
export PYTHONPATH=$PYTHONPATH:${LIBERO_HOME}
export PYTHONPATH=$(pwd):${PYTHONPATH}

CUDA_VISIBLE_DEVICES=5 python examples/LIBERO/eval_libero.py \
  --args.pretrained-path playground/Pretrained_models/InternVLA-M1-LIBERO-Object/checkpoints/steps_30000_pytorch_model.pt \
  --args.host 127.0.0.1 \
  --args.port 10096 \
  --args.task-suite-name libero_object \
  --args.num-trials-per-task 50 \
  --args.video-out-path results/libero_object/object_run
```

### Goal

Server:

```bash
conda activate internvla-m1
CUDA_VISIBLE_DEVICES=0 python deployment/model_server/server_policy_M1.py \
  --ckpt_path playground/Checkpoints/phase2_B_prefix_dino_xattn_libero_goal_gpus4_bz40/checkpoints/steps_40000_pytorch_model.pt \
  --port 10095 \
  --use_bf16
```

Client:

```bash
conda activate libero
export LIBERO_HOME=/public/home/chenglongyan/workspace/LIBERO
export LIBERO_CONFIG_PATH=${LIBERO_HOME}/libero
export PYTHONPATH=$PYTHONPATH:${LIBERO_HOME}
export PYTHONPATH=$(pwd):${PYTHONPATH}

CUDA_VISIBLE_DEVICES=0 python examples/LIBERO/eval_libero.py \
  --args.pretrained-path playground/Checkpoints/phase2_B_prefix_dino_xattn_libero_goal_gpus4_bz40/checkpoints/steps_40000_pytorch_model.pt \
  --args.host 127.0.0.1 \
  --args.port 10095 \
  --args.task-suite-name libero_goal \
  --args.num-trials-per-task 50 \
  --args.video-out-path results/libero_goal/pretrained_goal_run_server34_parellel
```

### Long

Server:

```bash
conda activate internvla-m1
CUDA_VISIBLE_DEVICES=7 python deployment/model_server/server_policy_M1.py \
  --ckpt_path playground/Pretrained_models/InternVLA-M1-LIBERO-Long/checkpoints/steps_30000_pytorch_model.pt \
  --port 10097 \
  --use_bf16
```

Client:

```bash
conda activate libero
export LIBERO_HOME=/remote-home/share/chenglong/Workplace/LIBERO
export LIBERO_CONFIG_PATH=${LIBERO_HOME}/libero
export PYTHONPATH=$PYTHONPATH:${LIBERO_HOME}
export PYTHONPATH=$(pwd):${PYTHONPATH}

CUDA_VISIBLE_DEVICES=7 python examples/LIBERO/eval_libero.py \
  --args.pretrained-path playground/Pretrained_models/InternVLA-M1-LIBERO-Long/checkpoints/steps_30000_pytorch_model.pt \
  --args.host 127.0.0.1 \
  --args.port 10097 \
  --args.task-suite-name libero_10 \
  --args.num-trials-per-task 50 \
  --args.video-out-path results/libero_long/long_run
```

---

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

The default eval matrix is:

```text
libero_goal_{lan,object,swap,task,env}
libero_spatial_{lan,object,swap,task,env}
libero_object_{lan,object,swap,task,env}
libero_10_{lan,object,swap,task,env}
```

Full matrix runner:

```bash
CKPT_PATH=playground/Checkpoints/phase2_B_prefix_dino_xattn_libero_goal_gpus4_bz40/checkpoints/steps_40000_pytorch_model.pt \
GPU_ID=0 \
PORT=13000 \
NUM_TRIALS_PER_TASK=50 \
LIBERO_HOME=/public/home/chenglongyan/workspace/LIBERO-PRO \
bash scripts/run_scripts/run_libero_pro_eval_matrix.sh
```

For smoke tests, restrict `SUITES` and trials:

```bash
SUITES=libero_goal_lan \
NUM_TRIALS_PER_TASK=1 \
CKPT_PATH=playground/Checkpoints/phase2_B_prefix_dino_xattn_libero_goal_gpus4_bz40/checkpoints/steps_40000_pytorch_model.pt \
GPU_ID=0 \
PORT=13000 \
LIBERO_HOME=/public/home/chenglongyan/workspace/LIBERO-PRO \
bash scripts/run_scripts/run_libero_pro_eval_matrix.sh
```


# 🚀 LIBERO Training
## 📦 Step0: Download the training dataset

Download the datasets into `playground/Datasets/LEROBOT_LIBERO_DATA`, which matches the `data_root_dir` used by the training config.

```bash
mkdir -p playground/Datasets/LEROBOT_LIBERO_DATA
hf auth login
```

Then download the required LIBERO splits one by one:

```bash
DATA_ROOT=playground/Datasets/LEROBOT_LIBERO_DATA

hf download --repo-type dataset \
	IPEC-COMMUNITY/libero_spatial_no_noops_1.0.0_lerobot \
	--local-dir "$DATA_ROOT/libero_spatial_no_noops_1.0.0_lerobot" 

hf download --repo-type dataset \
	IPEC-COMMUNITY/libero_object_no_noops_1.0.0_lerobot \
	--local-dir "$DATA_ROOT/libero_object_no_noops_1.0.0_lerobot" 

hf download --repo-type dataset \
	IPEC-COMMUNITY/libero_goal_no_noops_1.0.0_lerobot \
	--local-dir "$DATA_ROOT/libero_goal_no_noops_1.0.0_lerobot" 

hf download --repo-type dataset \
	IPEC-COMMUNITY/libero_10_no_noops_1.0.0_lerobot \
	--local-dir "$DATA_ROOT/libero_10_no_noops_1.0.0_lerobot" 
```

If you only need the evaluation checkpoints, use the links in the section above instead of the training datasets.

## 🚀 Step1: Start Training

```bash
bash scripts/run_scripts/run_libero_train.sh
```
