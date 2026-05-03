# Phase 2: DiT 条件注入消融设计

本文记录下一阶段 InternVLA-M1 action head 条件注入的设计想法。目标是在保持当前 baseline 可对照的前提下，统一实现两个新方案：

- **B**：VLM hidden states 继续通过 QFormer 形成语义条件 token；DINO 特征通过 DiT cross-attention 注入。
- **C**：VLM hidden states 通过 QFormer 形成语义条件，再通过 adaLN 调制 DiT；DINO 特征仍通过 DiT cross-attention 注入。


## 当前 Baseline

当前 `InternVLA_M1.forward()` 中：

1. Qwen2.5-VL 处理多视角图像和语言指令，输出 hidden states。
2. DINOv2 处理多视角图像，输出 dense patch tokens。
3. DINO tokens 先被 `dino_pro` 投到 Qwen hidden size。
4. 指定层的 Qwen hidden states 与 DINO tokens 在 token 维拼接。
5. Layer-wise QFormer 对拼接后的特征做 cross-attention，输出固定数量的 action condition tokens。
6. DiT 把 condition tokens 作为 prefix tokens 拼到 action tokens 前面，通过 self-attention 联合建模。

这个 baseline 实现简单，但 QFormer 同时承担语义压缩和空间视觉融合，DINO 的空间特征被提前压缩，DiT 无法在动作生成过程中反复查询 DINO 的局部空间信息。

## 设计目标

核心目标是把语义条件和空间视觉条件拆开：

- **Qwen / QFormer**：提供任务语义、目标对象、语言和 VLM 推理信息。
- **DINO**：提供多视角局部空间和几何细节。
- **DiT**：建模未来动作序列，并在生成过程中显式查询 DINO 特征。

已确认的设计边界：

- B/C 使用同一个增强版 DiT，通过配置切换 `condition_injection`。
- B/C 共用 DINO cross-attention 路径。
- Baseline 保持当前路径：DINO 先拼入 QFormer 输入，再以 prefix condition tokens 注入 DiT。
- `use_dino_cross_attn=true` 时，QFormer 强制只接收 Qwen hidden states，DINO 不再进入 QFormer。
- B 是 prefix-only：QFormer condition tokens 作为 prefix 注入 DiT，不额外做 adaLN。
- C 是 adaLN-only：QFormer tokens mean-pool 后变成全局 adaLN condition，不再作为 prefix tokens。
- CFG 按第一性原理定义：conditional branch 看 QFormer condition + real DINO；unconditional branch 看 null QFormer + null DINO。


## 模块边界

为了避免把条件来源、条件注入和 diffusion 过程揉在一起，Phase 2 应保持下面的职责划分：

- `InternVLA/model/framework/M1.py`：只负责 Qwen/DINO 编码、QFormer 输入构造、DINO 投影和把条件传给 action head。
- `InternVLA/model/modules/action_model/DiTActionHeader.py`：只负责 diffusion 训练包装、`q_sample`、loss、DDIM sampler 创建和把 `dino_context` 透传给 DiT。
- `InternVLA/model/modules/action_model/DiT_modules/models.py`：负责 DiT 内部条件注入，包括 prefix/adaLN、DINO cross-attention、strict CFG 和 null condition。

推荐在 DiT 内保持小模块：

- `DinoCrossAttention`：封装 DINO cross-attention 与 `action_tokens`/`all_tokens` 切片逻辑。
- `AdaLNCondition` 或等价模块：封装 QFormer tokens mean-pool 与 adaLN 全局条件投影。
- `DiTBlock`：保留 self-attention + optional DINO cross-attention + MLP 的 block 顺序。
- `DiT`：只做 action/timestep/condition embedding、block 编排、CFG 编排和 final projection。

核心原则是：**M1 管条件来源，DiT 管条件注入，ActionModel 管 diffusion**。


## 方案 B

方案 B 保持当前 VLM 条件的注入方式：

```text
Qwen hidden states -> QFormer -> prefix condition tokens
DINO tokens -> DiT cross-attention context
action tokens + prefix condition tokens -> DiT
```

关键变化：

- QFormer 只 cross-attend Qwen hidden states，不再接收 DINO tokens。
- DINO tokens 不再拼进 QFormer 输入，而是作为 `dino_features` 传入 DiT。
- DiT block 保留原始 self-attention，再额外插入 DINO cross-attention。
- prefix 模式不做 adaLN，因为 QFormer 条件已经作为 prefix tokens 注入。

不建议直接使用现有 `DiTCrossAttn` 作为最终方案。现有实现是偶数层 cross-attention、奇数层 self-attention，本质上是用 cross-attention 替代一部分 self-attention。更干净的实验应该保留原始 self-attention，只额外增加 DINO cross-attention：

```text
x = self_attn(x)
x_action = cross_attn(query=x_action, key/value=dino_tokens)
x = mlp(x)
```

这样可以直接回答问题：DINO 通过 cross-attention 注入是否优于提前拼入 QFormer。

## 方案 C

方案 C 在 B 的基础上改变 VLM 条件注入方式：

```text
Qwen hidden states -> QFormer -> adaLN condition
DINO tokens -> DiT cross-attention context
action tokens -> DiT
```

关键变化：

- QFormer token 不再作为 prefix tokens 拼入 DiT token 序列。
- QFormer 输出使用 mean-pool 得到一个全局条件向量，再投影成 adaLN modulation 所需的条件表示。
- DINO cross-attention 路径与 B 共用。
- C 的 DiT token 序列只包含 action tokens，positional embedding 长度也只覆盖 action length。

C 的结构边界最清楚：语义控制走 modulation，空间细节走 attention。但它改动更大，对 checkpoint 兼容性更差，应和 B 共用尽可能多的底层实现。

## DINO Cross-Attention 层选择

常规 diffusion transformer 中，文本或外部条件常以每层 cross-attention 的形式注入：

```text
self-attn -> cross-attn -> MLP
```

但本项目中 action tokens 很短，而 DINO tokens 相对多。多视角下 DINO token 数约为 `num_view * num_patch_tokens`，每层都 cross-attend 会增加显存和算力，也可能让底层动作动态过早受空间细节扰动。

建议实现为可配置，而不是写死：

- `dino_cross_attn_interval = 1`：每层注入，表达力最强。
- `dino_cross_attn_interval = 2`：隔层注入，默认推荐。
- `dino_cross_attn_start_layer` / `dino_cross_attn_end_layer`：可选，用于只在中后层注入。

默认实验先使用隔层注入.

DiT block 的推荐顺序固定为：

```text
self-attn
optional DINO cross-attn
MLP
```

B 的 prefix 模式不做 adaLN：

```text
z_embedder(z) + t.unsqueeze(1) -> prefix tokens
cat(prefix tokens, action tokens)
self-attn -> DINO cross-attn -> MLP
```

C 的 adaLN 模式不使用 prefix tokens：

```text
qformer_global = mean_pool(QFormer tokens)
c = timestep_embedding + condition_projection(qformer_global)
self-attn / DINO cross-attn / MLP are modulated by adaLN(c)
```

C 推荐使用标准 DiT adaLN-zero 语义，对 self-attention、DINO cross-attention 和 MLP 分别产生 shift/scale/gate。训练初期 block 应接近 identity，避免新增条件路径一开始破坏 denoising 主干。

## 只让 Action Tokens 查询 DINO

B 中 DiT token 序列包含 prefix condition tokens 和 action tokens：

```text
x[:, :num_cond_tokens] = QFormer condition tokens
x[:, num_cond_tokens:] = action tokens
```

为了保持语义和空间边界，默认只让 action tokens cross-attend DINO：

```python
prefix = x[:, :prefix_token_count]
target = x[:, prefix_token_count:]

target = target + dino_cross_attn(
    norm_cross(target),
    context=dino_features,
)

x = torch.cat([prefix, target], dim=1)
```

对于 B，`prefix_token_count = num_cond_tokens`。对于 C，QFormer 条件不再作为 prefix tokens，`prefix_token_count = 0`，整段 `x` 都是 action tokens。

是否允许 condition tokens 也查询 DINO 可以保留为配置，但不应作为默认：

```yaml
dino_cross_attn_target: action_tokens  # action_tokens | all_tokens
```

默认使用 `action_tokens`，避免 QFormer 语义 token 再次混入 DINO 空间信息。

## DINO 特征投影

当前 `dino_pro` 把 DINO 输出投到 Qwen hidden size，是为了与 Qwen hidden states 拼接。新方案中 DINO 直接作为 DiT cross-attention context，应单独投到 DiT token size：

```text
dino_encoder output dim -> dino_to_dit_proj -> DiT token_size
```

例如 `DiT-B` 的 token size 为 768。不要继续复用投到 Qwen hidden size 的 `dino_pro` 作为 DiT cross-attention 输入。

## CFG 和采样

CFG 指 classifier-free guidance。当前 `predict_action()` 里当 `cfg_scale > 1` 时，会把同一份 diffusion noise 复制成两份：

```text
conditional branch:   使用 QFormer 条件
unconditional branch: 使用 action_model.net.z_embedder.uncondition
```

模型分别预测两份噪声，然后用：

```text
uncond + cfg_scale * (cond - uncond)
```

把条件分支相对无条件分支的方向放大。这里的“采样”指 DDIM diffusion sampling，即从随机 action noise 逐步去噪得到未来动作序列。

B/C 引入 DINO cross-attention 后，推理时 `cfg_scale > 1` 仍然会把 diffusion batch 翻倍。因此需要同步处理：

- action noise
- QFormer condition
- DINO features

按照第一性原理，图像也是控制条件。因此严格 CFG 应定义为：

```text
conditional branch:   使用 QFormer 条件 + DINO features
unconditional branch: 使用 null QFormer 条件 + null DINO features
```

也就是说，unconditional 分支不应继续看真实 DINO features。不能静默采用“cond/uncond 都看 DINO，只对语言做 CFG”的折中定义。

因此实现 B/C 时必须明确 DINO 的 unconditional 表示。候选方式：

- learnable null DINO token：语义最清楚，但会新增参数。
- zero DINO tokens：实现简单，但零向量是否合理需要验证。
- skip DINO cross-attention：uncond 分支不执行 DINO cross-attn，但 mixed batch 实现更麻烦。

第一版固定使用 learnable null DINO token，因为它和现有 `z_embedder.uncondition` 的语义最一致。null DINO 不应绑定固定 token 数，推荐参数形状为：

```text
null_dino_token: [1, 1, D]
```

forward 时根据真实 DINO token 数扩展：

```text
real dino_context: [B, M, D]
null dino_context: null_dino_token.expand(B, M, D)
```

这样 unconditional 分支不看真实图像，但仍然有一个“空图像条件”的占位表示。

CFG 逻辑应统一放在 DiT 内部。`M1.predict_action()` 不再手动拼接 `z_embedder.uncondition`，而是传入原始 batch 的条件：

```python
model_kwargs = dict(
    z=action_condition_feature,
    dino_context=dino_context,
    cfg_scale=cfg_scale,
)
sample_fn = self.action_model.net.forward_with_cfg
```

`DiT.forward_with_cfg()` 内部负责：

```text
1. 复制 x/t
2. 构造 conditional / unconditional z
3. 构造 conditional / unconditional dino_context
4. forward
5. uncond + cfg_scale * (cond - uncond)
```

训练时也必须保持 strict CFG 语义。`LabelEmbedder` 不能独立随机 drop QFormer 条件后让 DINO 继续保持真实特征。应由 DiT 统一采样一次 drop mask，并同步作用于：

```text
not dropped:
  z = real QFormer condition
  dino_context = real DINO tokens

dropped:
  z = null QFormer condition
  dino_context = null DINO tokens
```

也就是说，QFormer condition dropout 和 DINO condition dropout 必须共享同一个 mask。

## DINO 是否训练

当前仓库默认没有冻结 DINO。配置中的 `trainer.freeze_modules` 默认是空字符串，优化器会收集所有未冻结参数。因此：

- `dino_encoder` 默认可训练。
- `dino_to_dit_proj` 默认可训练。

Phase 2 不做 DINO 冻结消融，保持当前默认设置即可。

初始化也不作为 Phase 2 的额外设计变量。计划使用 `base_vlm: ./playground/Pretrained_models/InternVLA-M1` 作为 base 训练，该 checkpoint 本身不包含动作头参数，因此新增/替换的 action head 参数按当前模块初始化逻辑训练即可。

## 建议配置

建议新增或整理 action model 配置：

```yaml
framework:
  action_model:
    action_model_type: DiT-B
    condition_injection: prefix        # prefix | adaln
    use_dino_cross_attn: false         # baseline default
    dino_cross_attn_interval: 2        # 1 = every layer, 2 = every other layer
    dino_cross_attn_target: action_tokens
    dino_cross_attn_start_layer: 0
    dino_cross_attn_end_layer: null
    cfg_null_dino: learnable_token
```

对应实验：

```text
Baseline: current QFormer(VLM + DINO) -> prefix DiT
B:        QFormer(VLM) -> prefix DiT, DINO -> DiT cross-attn
C:        QFormer(VLM) -> adaLN DiT,  DINO -> DiT cross-attn
```

配置语义应保持简单：

```text
use_dino_cross_attn = false:
  DINO 走旧路径，先用 dino_pro 投到 Qwen hidden size，再拼进 QFormer 输入。

use_dino_cross_attn = true:
  DINO 走新路径，先用 dino_to_dit_proj 投到 DiT token size，再作为 DiT cross-attention context。
  QFormer 只看 Qwen hidden states。
```

不建议第一版增加独立的 `qformer_input` 配置，否则容易出现 DINO 同时进入 QFormer 和 DiT 的混合方案，导致 B/C 消融不干净。

## 实现边界

第一版实现应避免扩大范围：

- 不改变 dataloader。
- 不改变 action normalization。
- 不改变 diffusion loss。
- 不改变 Qwen 输入 prompt。
- CFG unconditional 分支必须显式定义 null DINO，不使用真实 DINO features。
- 不默认启用 `DiTCrossAttn` 当前的 alternating replace-self-attn 结构。

可复用现有 `CrossAttention` 组件，但 block 逻辑应调整为“保留 self-attention，额外插入 DINO cross-attention”。

建议 fail fast：

- `condition_injection` 不是 `prefix` 或 `adaln` 时直接报错。
- `dino_cross_attn_target` 不是 `action_tokens` 或 `all_tokens` 时直接报错。
- `use_dino_cross_attn=true` 但 forward 没有传 `dino_context` 时直接报错。
- `cfg_scale > 1` 且 `use_dino_cross_attn=true` 但 null DINO 未定义时直接报错。
- `condition_injection=adaln` 时不应拼 prefix tokens；如果仍然传入 prefix 长度逻辑，应直接暴露问题。

## 测试边界

Phase 2 的单元测试应使用小模型和假输入，不需要真实 Qwen/DINO：

1. Baseline 兼容：
   - 旧配置不填新字段时能构建。
   - `condition_injection=prefix` 且 `use_dino_cross_attn=false` 时 forward 输出 shape 不变。

2. B 路径：
   - `condition_injection=prefix` 且 `use_dino_cross_attn=true`。
   - 输入 `z: [B, 64, D]`、`dino_context: [B, M, D]`。
   - 输出 `[B, T, action_dim]`。
   - 验证 prefix token 数正确，默认只有 action tokens 查询 DINO。

3. C 路径：
   - `condition_injection=adaln` 且 `use_dino_cross_attn=true`。
   - 输入 `z: [B, 64, D]`，mean-pool 后变成全局 condition。
   - DiT token 序列只包含 action tokens，不包含 prefix tokens。
   - 输出 shape 正确。

4. strict CFG：
   - `forward_with_cfg()` 只接收原始 batch 的 `z` 和 `dino_context`，内部生成 conditional/unconditional branch。
   - unconditional branch 使用 null QFormer 和 null DINO。
   - 训练 forward 中同一个 drop mask 同步作用于 QFormer condition 和 DINO condition。
   - 禁止 cond/uncond 都看真实 DINO 的 shortcut。

## 待验证问题

需要通过实验回答：

1. B 是否优于当前 baseline。
2. C 是否优于 B。
3. DINO cross-attention 每层注入是否优于隔层注入。
4. 只让 action tokens 查询 DINO 是否优于 all tokens 查询 DINO。

这些问题应分阶段做，不要一次性打开所有变量。
