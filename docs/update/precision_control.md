# InternVLA-M1 精度控制改造

本文记录 2026-05-09 的训练精度链路改造。目标是消除旧路径中 `Accelerate mixed_precision=no` 与 DeepSpeed `bf16.enabled=auto` 组合导致 checkpoint 变成 fp32 的隐式行为。

## 核心规则

`trainer.mixed_precision` 是唯一事实来源：

```text
training YAML / launch script
  -> trainer.mixed_precision
  -> Accelerator(mixed_precision=...)
  -> DeepSpeedPlugin bf16/fp16 state
  -> prepare 后 dtype self-check
  -> checkpoint tensor dtype
```

DeepSpeed launch config 只选择 ZeRO stage 和资源策略，不再负责决定训练精度。`enable_mixed_precision_training` 保留在旧 YAML 中，但已废弃，不参与 dtype、autocast、DeepSpeed 或 generation 决策。

## 配置字段

所有训练 YAML 都应包含：

```yaml
trainer:
  mixed_precision: bf16        # bf16 | fp16 | no
  diffusion_loss_dtype: fp32   # fp32 | bf16
```

- `mixed_precision=bf16`：正式训练默认路径。
- `mixed_precision=fp16`：接口保留，不作为推荐路径。
- `mixed_precision=no`：fp32 训练。
- `diffusion_loss_dtype=fp32`：只表示 diffusion/action loss 局部数学使用 fp32，不表示 DiT 参数保持 fp32。

## DeepSpeed 配置

新增配置：

```text
InternVLA/config/deepseeds/
├── zero1_bf16.yaml
├── zero2_bf16.yaml
├── zero3_bf16.yaml
├── zero2_fp32.yaml
└── README.md
```

默认入口使用 `zero2_bf16.yaml`。H200 上若显存允许，优先尝试 `zero1_bf16.yaml`；显存紧张或更大模型再使用 `zero3_bf16.yaml`。

旧文件保留并标记 deprecated：

```text
deepspeed_zero2.yaml
ds_config.yaml
zero2.yaml
zero3.json
```

## 训练入口

`scripts/run_scripts/run_libero_train.sh` 默认：

```bash
DS_CONFIG="${DS_CONFIG:-InternVLA/config/deepseeds/zero2_bf16.yaml}"
```

切换 ZeRO stage：

```bash
DS_CONFIG=InternVLA/config/deepseeds/zero1_bf16.yaml bash scripts/run_scripts/run_libero_train.sh
DS_CONFIG=InternVLA/config/deepseeds/zero3_bf16.yaml bash scripts/run_scripts/run_libero_train.sh
```

fp32 训练必须同时让训练配置变为 fp32：

```bash
DS_CONFIG=InternVLA/config/deepseeds/zero2_fp32.yaml \
  bash scripts/run_scripts/run_libero_train.sh --trainer.mixed_precision no
```

如果 DeepSpeed 最终解析出的 `accelerator.mixed_precision` 与 `trainer.mixed_precision` 不一致，训练会 fail fast。
脚本会保留尾部 CLI override，例如上面的 `--trainer.mixed_precision no` 会继续传给训练入口。

## Runtime dtype 行为

新增 `InternVLA/training/precision_utils.py`，统一负责：

- 校验 `trainer.mixed_precision`
- dtype 映射：`bf16 -> torch.bfloat16`，`fp16 -> torch.float16`，`no -> torch.float32`
- 训练 autocast context
- DeepSpeed precision state 读取与一致性检查
- 主模块 dtype summary 和 fail-fast 检查
- checkpoint load/freeze 后、optimizer 创建前的模型 dtype cast

训练脚本顺序为：

```text
build model
load checkpoint / freeze
cast_model_to_mixed_precision(...)
build optimizer
accelerator.prepare(...)
unwrap model and dtype self-check
```

prepare 后检查这些主模块：

```text
qwen_vl_interface
dino_encoder
layer_qformer
action_model
```

`bf16/fp16` 下若主模块缺失或参数 dtype 不匹配，直接报错；`mixed_precision=no` 允许 fp32。

## Autocast 和 diffusion loss

训练 loop 拥有外层 autocast。M1/Qwen 不再在训练 forward 内硬编码 bf16/fp16 autocast。

旧写法：

```python
with torch.autocast("cuda", dtype=torch.float32):
    ...
```

不再使用。diffusion loss 改为明确的 fp32 island：

```python
noise_pred, noise, timestep = self.action_model(...)

with torch.autocast(device_type, enabled=False):
    action_loss = self.action_model.loss(noise_pred.float(), noise.float())
```

DiT forward 仍跟随 `trainer.mixed_precision`。本轮不实现 “DiT 参数 fp32 + 其它模块 bf16” 的混合参数训练。
数据集中 action 可能以 fp16 numpy 数组返回；M1 会在构造 action tensor 时显式对齐到 `action_condition.dtype`，避免数据 dtype 成为 `trainer.mixed_precision` 之外的暗线。

## Qwen 加载与生成

Qwen pretrained/config-only load 使用 `trainer.mixed_precision` 推导 dtype。`QWen2_5.generate()` 不再访问未定义的 `self.enable_mixed_precision_training`，改用统一 helper。

## 测试建议

基础验证：

```bash
/usr/bin/python3 -m py_compile \
  InternVLA/training/precision_utils.py \
  InternVLA/training/accelerator_utils.py \
  InternVLA/training/train_internvla.py \
  InternVLA/training/train_internvla_cotrain.py \
  InternVLA/model/framework/M1.py \
  InternVLA/model/modules/vlm/QWen2_5.py
```

脚本 dry-run：

```bash
DRY_RUN=1 CUDA_VISIBLE_DEVICES=0 BASE_VLM=. DATA_ROOT_DIR=. bash scripts/run_scripts/run_libero_train.sh
DS_CONFIG=InternVLA/config/deepseeds/zero1_bf16.yaml DRY_RUN=1 CUDA_VISIBLE_DEVICES=0 BASE_VLM=. DATA_ROOT_DIR=. bash scripts/run_scripts/run_libero_train.sh
```

实际 smoke 建议覆盖：

1. 无 checkpoint，从 base VLM/DINO 开始训练 1 step。
2. 从不同 pretrained checkpoint 以 `trainer.reload_modules` partial reload 开始训练 1 step。
3. 从微调过的 LIBERO 完整 checkpoint 继续训练 1 step。

每个 smoke 都检查日志中的 mixed precision、DeepSpeed state、主模块 dtype summary，并检查保存 checkpoint 的 floating tensor dtype。

## 2026-05-09 实测结果

以下 smoke 均使用单卡、`max_train_steps=1`、`save_interval=1`、`per_device_batch_size=1`、`gradient_accumulation_steps=1`，DeepSpeed 配置为 `InternVLA/config/deepseeds/zero2_bf16.yaml`。

1. Base VLM/DINO 直接训练：
   - run: `playground/Checkpoints/precision_smoke_base_bf16_20260509_145737`
   - 日志：`Mixed precision type = bf16`，DeepSpeed `{'bf16.enabled': True, 'fp16.enabled': False}`
   - prepare 后主模块 dtype：`qwen_vl_interface`、`dino_encoder`、`layer_qformer`、`action_model` 均为 `torch.bfloat16`
   - `checkpoints/steps_1_pytorch_model.pt` floating tensor dtype: `{'torch.bfloat16': 1334}`

2. 从 RT-1-Bridge 预训练 checkpoint partial reload 后训练：
   - checkpoint: `playground/Pretrained_models/InternVLA-M1-Pretrain-RT-1-Bridge/checkpoints/steps_50000_pytorch_model.pt`
   - reload modules: `qwen_vl_interface,layer_qformer,dino_encoder,dino_pro`
   - run: `playground/Checkpoints/precision_smoke_rt1_partial_bf16_20260509_151629`
   - 日志：`Mixed precision type = bf16`，DeepSpeed `{'bf16.enabled': True, 'fp16.enabled': False}`
   - prepare 后主模块 dtype 全为 `torch.bfloat16`
   - `checkpoints/steps_1_pytorch_model.pt` floating tensor dtype: `{'torch.bfloat16': 1127}`

3. 从微调过的 LIBERO-Goal checkpoint 完整继续训练：
   - checkpoint: `playground/Pretrained_models/InternVLA-M1-LIBERO-Goal/checkpoints/steps_30000_pytorch_model.pt`
   - 匹配配置：`InternVLA/config/training/internvla_cotrain_libero.yaml` + `--framework.action_model.future_action_window_size 7`
   - run: `playground/Checkpoints/precision_smoke_libero_continue_matched_bf16_20260509_155132`
   - 日志：`Mixed precision type = bf16`，DeepSpeed `{'bf16.enabled': True, 'fp16.enabled': False}`
   - prepare 后主模块 dtype 全为 `torch.bfloat16`
   - `checkpoints/steps_1_pytorch_model.pt` floating tensor dtype: `{'torch.bfloat16': 1295}`

一次刻意的不匹配测试也按预期 fail fast：用 Phase2 B (`use_dino_cross_attn: true`) 配置完整加载旧 LIBERO-Goal checkpoint 会因缺少 `dino_cross_attn` / `dino_to_dit_proj` 权重而 strict load 失败。结论是继续训练必须使用与 checkpoint 结构一致的 YAML，不能靠宽松加载掩盖结构差异。

## 2026-05-10 真实加载矩阵

在 GPU 4 上单卡串行补跑了加载矩阵，覆盖 `build_framework + load_checkpoint_and_freeze_model + cast_model_to_mixed_precision` 和 `from_pretrained` 两条真实路径。

### 训练入口路径

- 无 checkpoint 的 base 训练：通过。
- 官方 LIBERO-Goal full strict load：通过。
- RT-1-Bridge partial reload：
  - `qwen_vl_interface,layer_qformer,dino_encoder,dino_pro`：通过。
  - `qwen_vl_interface.model.model.visual`：通过。
  - `action_model,layer_qformer`：通过。
  - `qwen_vl_interface.model.visual`：按预期失败，checkpoint 里不存在该路径。
- Phase2 B finetuned full strict load：通过。
- 旧 LIBERO-Goal checkpoint 直接全量进 Phase2 B：按预期失败，缺 `dino_cross_attn` / `dino_to_dit_proj`。

### 推理式恢复路径

- `InternVLA-M1-LIBERO-Goal`
- `InternVLA-M1-LIBERO-Object`
- `InternVLA-M1-LIBERO-Spatial`
- `InternVLA-M1-LIBERO-Long`
- `InternVLA-M1-Pretrain-RT-1-Bridge`
- `20260504_035503_libero_goal_B_prefix_dino_xattn`
- `precision_smoke_libero_continue_matched_bf16_20260509_155132`

以上 checkpoint 在 `from_pretrained()` 下都能恢复并保持 `trainer.mixed_precision=bf16` 的主模块 dtype。

### 额外修复

这次矩阵还暴露并修复了一个遗漏：`baseframework.from_pretrained()` 以前只做 strict load，没把恢复后的模型统一 cast 到 `trainer.mixed_precision`，导致部分模块会残留 fp32。现在这条路径和训练入口一致了。
