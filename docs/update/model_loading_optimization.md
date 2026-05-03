# InternVLA-M1 模型加载优化

本文是模型加载优化的事实来源。目标是减少重复加载 Qwen/DINO base 权重，同时保持 `load_state_dict(strict=True)` 的严格语义：如果 checkpoint 没有完整覆盖即将跳过 base 初始化的模块，必须尽早失败，不能留下随机初始化参数继续训练或推理。

## 背景问题

优化前，推理和训练都会先构建完整 base 模型，再用 policy checkpoint 覆盖参数：

1. `base_framework.from_pretrained()` 读取 checkpoint 旁边的 `config.yaml` 和 `dataset_statistics.json`。
2. `InternVLA_M1.__init__()` 构建 `qwen_vl_interface` 和 `dino_encoder`。
3. Qwen 调用 `Qwen2_5_VLForConditionalGeneration.from_pretrained(base_vlm)`，先加载 base VLM 权重。
4. DINO 调用 `torch.hub.load("facebookresearch/dinov2", backone_name)`，先加载官方 DINO 权重。
5. 随后 `torch.load(policy_ckpt)` 和 `load_state_dict(strict=True)` 再覆盖完整模型。

如果 policy checkpoint 已经包含 `qwen_vl_interface.model.*` 和 `dino_encoder.*`，前两次 base 权重加载就是重复 I/O 和重复内存峰值。

训练入口也有同类问题：`train_internvla.py` / `train_internvla_cotrain.py` 先 `build_framework(cfg)`，再根据 `trainer.pretrained_checkpoint` 加载 checkpoint。对于完整 checkpoint 或完整 reload 的 backbone 模块，同样会发生先加载 base、再覆盖的重复流程。

## 当前实现

### Load Plan

新增 `InternVLA/model/framework/load_plan.py`，用 `CheckpointLoadPlan` 显式描述是否跳过 base 权重：

- `skip_qwen_base`
- `skip_dino_base`
- `full_checkpoint`
- `reload_modules`

推理路径 `InternVLA_M1.from_pretrained(policy_ckpt)` 视为完整 checkpoint，默认：

```text
skip_qwen_base=True
skip_dino_base=True
full_checkpoint=True
```

训练路径通过 `InternVLA/training/trainer_utils/model_loading.py` 在 build model 前构造 load plan：

- 无 `trainer.pretrained_checkpoint`：不跳过任何 base 权重。
- 有 checkpoint 且无 `reload_modules`：视为完整模型加载，跳过 Qwen/DINO base 权重。
- 有 `reload_modules`：只有完整模块 reload 时才跳过对应 base 权重。

当前允许跳过的完整模块名：

```text
Qwen: qwen_vl_interface, qwen_vl_interface.model
DINO: dino_encoder, dino_encoder.body
```

子模块 reload 不会跳过完整 base。例如 `qwen_vl_interface.model.visual` 不会跳过 Qwen base，因为 checkpoint 只覆盖子树时，其余 Qwen 参数必须来自 base pretrained 初始化。

### Qwen

`InternVLA/model/modules/vlm/QWen2_5.py` 增加 `load_pretrained` 参数：

- `load_pretrained=True`：保持原行为，调用 `Qwen2_5_VLForConditionalGeneration.from_pretrained(...)`。
- `load_pretrained=False`：只加载 `AutoConfig` 和 `AutoProcessor`，用 config-only 方式构建 Qwen 模型，不读取 base 权重 shard。

processor/tokenizer 不在 policy checkpoint 的 `state_dict` 中，因此无论是否跳过 Qwen base 权重，都仍然从 `base_vlm` 加载 processor/tokenizer。

config-only Qwen 会根据 HF config 的 `torch_dtype` 或训练混精开关选择 dtype。当前 LIBERO checkpoint 的 Qwen 参数在真实 smoke 中是 `torch.bfloat16`。

### DINO

`InternVLA/model/modules/dino_model/dino.py` 增加 `load_pretrained` 参数：

- `load_pretrained=True`：调用 `torch.hub.load("facebookresearch/dinov2", backone_name, pretrained=True)`，允许下载/缓存 DINOv2 代码和官方 base 权重。
- `load_pretrained=False`：调用 `torch.hub.load("facebookresearch/dinov2", backone_name, pretrained=False)`，允许下载/缓存 DINOv2 代码，但不加载官方 base 权重。

远程 Torch Hub 失败时，才回退到本地 `~/.cache/torch/hub/facebookresearch_dinov2_main`。这条 fallback 只解决离线 cache 场景，不会静默改变权重语义。

关键边界：

- 可以跳过 DINO base 权重。
- 不能跳过 DINOv2 模型定义代码。
- 如果既不能访问远程 hub，又没有本地 hub repo，构建必须失败。

### Checkpoint 加载

checkpoint 读取统一走 `load_checkpoint_state_dict()`：

- 新版 PyTorch 优先使用 `torch.load(..., weights_only=True)`。
- 旧版 PyTorch 不支持该参数时回退到普通 `torch.load(..., map_location="cpu")`。

完整加载继续使用 `model.load_state_dict(checkpoint, strict=True)`。

partial reload 也使用 `strict=True`。如果指定模块没有任何 checkpoint key，直接 raise；不再只是打印 warning 后继续。

### 训练入口顺序

训练脚本现在按以下顺序初始化：

1. `build_model(cfg)`：带 load plan 构建模型，必要时跳过 Qwen/DINO base 权重。
2. `prepare_data(...)`。
3. `load_checkpoint_and_freeze_model(cfg, model)`：加载 checkpoint，然后 freeze，再打印可训练参数。
4. 构建 optimizer/scheduler。
5. trainer `prepare_training()` 只负责 accelerator/distributed setup。

这样 optimizer 创建时看到的是已经加载 checkpoint、已经 freeze 后的参数状态。

## 涉及文件

- `InternVLA/model/framework/load_plan.py`
- `InternVLA/model/framework/base_framework.py`
- `InternVLA/model/framework/M1.py`
- `InternVLA/model/modules/vlm/QWen2_5.py`
- `InternVLA/model/modules/dino_model/dino.py`
- `InternVLA/training/trainer_utils/model_loading.py`
- `InternVLA/training/trainer_utils/metrics.py`
- `InternVLA/training/train_internvla.py`
- `InternVLA/training/train_internvla_cotrain.py`
- `tests/model/test_checkpoint_load_plan.py`
- `tests/model/test_dino_loading.py`

## 验证记录

验证日期：2026-04-27。

环境：

- GPU：`CUDA_VISIBLE_DEVICES=0`
- 设备：NVIDIA A100-SXM4-80GB
- checkpoint：`playground/Pretrained_models/InternVLA-M1-LIBERO-Spatial/checkpoints/steps_30000_pytorch_model.pt`
- checkpoint 大小：8.4G

真实加载 smoke：

```text
from_pretrained_seconds 322.2
load_plan CheckpointLoadPlan(skip_qwen_base=True, skip_dino_base=True, full_checkpoint=True, reload_modules=())
norm_stats_keys ['franka']
qwen_param_before cpu torch.bfloat16
dino_param_before cpu torch.float32
to_cuda_seconds 8.27
qwen_param_after cuda:0 torch.bfloat16
dino_param_after cuda:0 torch.bfloat16
cuda_mem_allocated_mb 8061.68
predict_action_seconds 37.21
normalized_actions_shape (1, 8, 7)
normalized_actions_dtype float32
smoke=PASS
```

说明：

- `from_pretrained()` 已跑完整真实 checkpoint strict load。
- 模型成功移动到 GPU 0。
- `predict_action()` 使用 dummy RGB image 和一条 instruction 跑通 Qwen + DINO + QFormer + DiT action head。
- DINO skip path 使用 Torch Hub 代码构建模型，但未加载官方 pretrained 权重；后续由 policy checkpoint 覆盖。

补充验证：

```text
python -m py_compile ...  # 覆盖上述相关 Python 文件，通过
python -m unittest tests.model.test_checkpoint_load_plan tests.model.test_dino_loading tests.SimplerEnv.test_entrypoint_scripts tests.SimplerEnv.test_result_utils -v
Ran 13 tests in 0.335s
OK
git diff --check ...  # 通过
```

真实 DINO skip 构建：

```text
get_dino_model(backone_name='dinov2_vitl14', load_pretrained=False)
dino_skip_build=PASS 1024
```

## 已知注意事项

- DINO skip path 仍需要 DINOv2 模型代码。联网时 Torch Hub 会自动获取；离线时需要本地 hub repo cache。
- `load_pretrained=False` 只跳过 base 权重，不跳过 config、processor/tokenizer 或模型结构构建。
- `load_state_dict()` 会把 checkpoint tensor 拷贝到当前模型参数 dtype。推理服务通常随后执行 `model.to(torch.bfloat16)` / `model.to("cuda")`。
- 当前实现仍会在 CPU 上构建完整模型参数再加载 checkpoint。进一步降低 CPU 峰值可以考虑 `accelerate.init_empty_weights()`，但这不是本轮优化范围。
- 新增文件必须纳入版本控制，否则已有 import 会失败：`load_plan.py`、`model_loading.py`、`test_checkpoint_load_plan.py`、`test_dino_loading.py`。
