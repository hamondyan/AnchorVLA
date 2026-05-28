---
title: "AnchorVLA-M1: Contact-Supervised Spatial Bridge for InternVLA-M1"
type: "original"
status: "archived"
archived: 2026-05-28
archive_reason: "Original idea draft; current implementation facts are in docs/AnchorVLA-M1/README.md."
created: 2026-05-19
updated: 2026-05-21
tags:
  - 3D-VLA
  - AnchorVLA
  - contact-field
  - internvla-m1
  - model-architecture
  - robotics
  - spatial-bridge
related:
  - papers/chen-2025-internvla-m1
  - papers/wang-2026-vggt-omega
  - originals/coact-vla-actionable-contact-field-idea
  - concepts/intermediate-representation-supervision-for-vla
  - concepts/3d-integration-strategies-for-vla
  - concepts/contact-guided-local-3d-routing-for-vla
---

# AnchorVLA-M1: Contact-Supervised Spatial Bridge for InternVLA-M1

## Summary

AnchorVLA-M1 是当前最稳的主线版本：以 InternVLA-M1 为 baseline，不额外堆一个推理期重型 3D 模块，而是把 InternVLA-M1 原本的 `lightweight querying transformer / latent spatial bridge` 训练成一个 `Contact Anchor Bridge`。这个 bridge 接收 VLM planner 的空间 token 和机器人状态，输出少量 contact anchor tokens，让动作头知道应该在哪里接触、怎样靠近、离接触还有多远、当前处于什么操作阶段。 [Source: papers/chen-2025-internvla-m1, compiled truth, 2026-05-18; User discussion, 2026-05-19]

这版吸收了早期 Co-Anchor 3D-VLA 的核心价值：训练时用 ROI 级 VGGT / VGGT-Ω 作为局部 3D teacher，把局部几何知识蒸馏进 contact anchors；但它删除了早期版本里容易显得臃肿的多模块叙事，不再把 Contact Router、ROI-VGGT、Co-Anchored Fusion 都包装成独立主贡献。核心贡献只保留一个：**把 InternVLA-M1 的空间桥改造成接触监督的动作接口**。 [Source: originals/co-anchor-3d-vla-idea-and-model-structure, compiled truth, 2026-05-05; papers/wang-2026-vggt-omega, compiled truth, 2026-05-17]

推理期默认不运行 VGGT-Ω、不运行点云分支、不运行全局 3D fusion。更准确的 claim 是 `zero inference-time 3D overhead` 或 `no persistent runtime 3D branch`，而不是绝对 `zero architectural overhead`，因为训练期仍然会用 3D/contact auxiliary heads 和 teacher losses。 [Source: originals/phys-internvla-qformer-uplifting, compiled truth, 2026-05-06]

## Core Claim

> InternVLA-M1 已经证明，2D spatial grounding 可以成为 `where-to-act -> how-to-act` 的桥梁；AnchorVLA-M1 进一步证明，对于精细接触任务，这个桥不应该只携带 point / box / trace，而应该被训练成 contact-aware bridge，携带局部 3D 接触先验和轨迹接触监督。 [Source: papers/chen-2025-internvla-m1, compiled truth, 2026-05-18; User discussion, 2026-05-19]

更短：

> **不是给 InternVLA-M1 外挂一个 3D 模块，而是改变它中间 bridge 被迫学会的东西：不只是目标在哪，而是机器人应该在哪里、以什么方式发生接触。**

## Why This Replaces The Older Names

`Phys-InternVLA` 这个名字保留了正确方向，但不够直接。`QFormer` 也不准确，因为 InternVLA-M1 的桥接模块在当前记录里更准确地叫 `lightweight querying transformer / latent bridge`，不是标准 Q-Former。 [Source: papers/chen-2025-internvla-m1, compiled truth, 2026-05-18]

`Co-Anchor 3D-VLA` 保留了有价值的 ROI-VGGT teacher 和 contact-anchor student，但它把系统写成六个模块，容易被 reviewer 看成模块堆叠。AnchorVLA-M1 把这些内容压回一个中心对象：InternVLA-M1 的 bridge。 [Source: originals/co-anchor-3d-vla-idea-and-model-structure, compiled truth, 2026-05-05; originals/coact-vla-actionable-contact-field-idea, compiled truth, 2026-05-06]

`Surg-VLA` 和 `Loop-VLA` 属于另一条路线：它们更强调推理时的 3D injection 或 denoising-loop adaptive perception。它们可以作为历史想法，但不再是当前 InternVLA-M1 baseline 下的主线。 [Source: originals/surg-vla-semantic-guided-3d-injection, compiled truth, 2026-05-06; originals/loop-vla-perception-in-the-denoising-loop, compiled truth, 2026-05-06]

## Architecture

AnchorVLA-M1 保持 InternVLA-M1 的大结构：

```text
RGB / multi-view RGB + instruction + robot state
  -> InternVLA-M1 VLM Planner
  -> Contact Anchor Bridge
  -> Diffusion Action Expert
  -> action chunk
```

和 InternVLA-M1 的区别在中间：

```text
InternVLA-M1:
  planner tokens -> lightweight querying transformer -> fixed query set -> action expert

AnchorVLA-M1:
  planner tokens + robot state -> Contact Anchor Bridge -> contact anchor tokens -> action expert
```

## Module Roles

### 1. VLM Planner

VLM Planner 负责理解任务和场景。它输出的不是最终动作，而是 planner-side tokens 和空间提示，包括目标物体、目标区域、手爪位置、point / box / trace、候选 contact ROI、全局任务语义。 [Source: papers/chen-2025-internvla-m1, compiled truth, 2026-05-18]

输入：

```text
image tokens
language instruction
spatial prompt
optional point / box / trace labels during training
```

输出：

```text
planner hidden tokens
spatial grounding tokens
object / target / eef candidates
global task token
```

### 2. Contact Anchor Bridge

Contact Anchor Bridge 是主创新。它不是完整动作头，也不是 3D reconstructor，而是 VLM 和动作头之间的中间翻译器。

输入：

```text
VLM planner tokens
object / eef / target candidates
DINO dense / ROI visual tokens
robot proprioception
camera tokens
optional history tokens
```

输出：

```text
K contact anchor tokens
```

每个 contact anchor 可以显式带这些训练头：

```text
z_k: latent contact token
p_k: contact point
h_k: contact heatmap
v_k: approach direction
d_k: eef-to-contact distance
phase_k: operation phase
u_k: uncertainty
g_k: local 3D geometry feature
```

推理时动作头主要使用 `z_k` 这类 contact anchor tokens；显式 heads 可以保留用于解释和调试，也可以只在训练时使用。 [Source: originals/coact-vla-actionable-contact-field-idea, compiled truth, 2026-05-06; User discussion, 2026-05-19]

结构上，Contact Anchor Bridge 可以参考 VGGT-Ω 的 `register bottleneck` 思想，但不应该照搬 VGGT-Ω 的重建结构。更稳的设计是用少量 learned contact queries / anchor queries 作为 bottleneck，让这些 queries 分别读取 VLM hidden states、DINO ROI tokens 和 robot state，最后形成少量 contact anchor tokens。 [Source: papers/wang-2026-vggt-omega, compiled truth, 2026-05-17; User discussion, 2026-05-20]

推荐的数据流：

```text
RGB / multi-view RGB
  -> VLM planner
      -> H_vlm: semantic + grounding hidden states
      -> object / target / eef candidates: bbox / point / trace

RGB / multi-view RGB
  -> DINO encoder
      -> F_dino: dense visual tokens

robot state
  -> S_robot: eef pose, gripper, joint/state, camera/calibration embedding

H_vlm + F_dino + S_robot
  -> Contact Anchor Bridge
      -> K contact anchor tokens
      -> auxiliary contact heads
```

推荐的 bridge 内部结构：

```text
candidate anchors from VLM grounding
  + learned contact queries
  + robot-state embedding
        ↓
Contact Query Decoder
        ↓
cross-attend to VLM hidden states
        ↓
gated cross-attend to DINO ROI / soft-ROI tokens
        ↓
robot-state FiLM / AdaLN conditioning
        ↓
self-attend among contact anchors
        ↓
K contact anchor tokens
```

不要简单把 VLM hidden、DINO tokens 和 robot state 直接 concat 成一个长序列塞给 action expert。更清晰的接口是：Anchor Bridge 先把这些信息压缩成 contact anchors，动作头只消费压缩后的 action-facing contact representation。 [Source: concepts/intermediate-representation-supervision-for-vla, compiled truth, 2026-05-05; papers/li-2025-pointvla, compiled truth, 2026-05-05; User discussion, 2026-05-20]

注入优先级：

```text
anchor query
  -> cross-attn(VLM hidden)       # 读取语义、任务目标和 grounding
  -> gated cross-attn(DINO ROI)   # 读取局部视觉细节
  -> FiLM/AdaLN(robot state)      # 注入当前手爪、本体状态和相机状态
```

这里的 gate 可以由 `global task token + phase/state token` 控制，让模型学会什么时候更依赖语义，什么时候更依赖局部视觉/几何细节。这个设计比 runtime global VGGT / 3D-Mix-style fusion 更窄：它不是把几何 token 常驻注入动作头，而是把局部感知压进 contact bridge。 [Source: papers/yu-2026-3d-mix-for-vla, compiled truth, 2026-05-04; User discussion, 2026-05-20]

### 2.5 Anchor Definition And Supervision Priority

当前实现阶段，anchor 不应先被定义成“精确接触点预测器”，而应先被定义成“动作头可使用的接触阶段接口”。也就是说，contact anchor 的第一职责是让 action expert 知道当前应该朝哪个接触阶段推进、离接触还有多远、应该怎样接近，以及接触后的短期动作趋势，而不是一开始就强 claim 精确 contact point。 [Source: User discussion, 2026-05-21]

推荐的 anchor 字段：

```text
c_k = {
  z_k: action-facing latent contact token
  r_k: contact ROI / soft mask
  p_k: contact point or contact-region center
  v_k: approach direction
  d_k: eef-to-contact distance
  phase_k: operation phase
  g_k: local geometry distillation feature
  u_k: uncertainty
}
```

训练优先级应从最可靠的轨迹信号开始：

```text
Priority 1:
  phase_k
  d_k: eef-to-contact distance
  v_k: approach direction
  future waypoint / short-horizon motion
  z_k -> action loss

Priority 2:
  r_k: contact ROI / soft mask
  h_k: contact heatmap
  p_k: contact point or contact-region center

Priority 3:
  g_k: VGGT-Ω local geometry distillation feature
  u_k: uncertainty
```

这个顺序是为了避免把最难、最不稳定的精确 contact point 当成主监督。轨迹中相对容易抽取的是操作阶段、末端执行器到候选接触区域的距离、接近方向、夹爪开合时刻、未来 waypoint 和接触后短期运动；精确接触点、接触法向、接触力则只有在有仿真状态、物体 pose、force/tactile 或高质量分割/几何标注时才适合强监督。 [Source: User discussion, 2026-05-21]

监督来源分工：

```text
trajectory / action data:
  phase
  eef-to-contact distance proxy
  approach direction
  pre-contact waypoint
  post-contact short motion
  gripper close / open timing

VLM grounding:
  object / target bbox
  point
  trace
  candidate ROI

DINO / visual tokens:
  ROI visual detail
  soft-mask feature

VGGT-Ω:
  local geometry feature distillation
  depth / surface / relative-geometry proxy

sim / privileged data if available:
  true contact event
  true contact point
  contact normal
  object pose
  collision / contact force
```

最小可行版本应先调通：

```text
VLM gives candidate ROI
EEF trajectory gives phase / distance / approach / waypoint supervision
VGGT-Ω gives local geometry distillation
Anchor Bridge outputs z_k + auxiliary heads
Action Expert consumes z_k
```

如果后续拿到仿真接触、tactile、force 或物体 pose 等强标签，再升级为精确 contact point / contact normal supervision。 [Source: User discussion, 2026-05-21]

### 3. VGGT-Ω Teacher

VGGT-Ω 是训练期局部 3D 老师，不是默认推理模块。它对 task-relevant ROI 提取局部几何特征，然后监督 Contact Anchor Bridge 的 `g_k` 或 `z_k`。 [Source: papers/wang-2026-vggt-omega, compiled truth, 2026-05-17]

训练时：

```text
object / eef / target / contact ROI crops
  -> frozen VGGT-Ω
  -> pooled local 3D teacher feature
  -> supervise Contact Anchor Bridge
```

核心蒸馏 loss：

```text
L_3D = 1 - cos(P_s z_k, T_vggt)
```

其中 `T_vggt` 是 VGGT-Ω 在局部 ROI 上看到的 3D teacher feature，`P_s z_k` 是 contact anchor 投影后的 student feature。

### 4. Diffusion Action Expert

动作头仍然是 InternVLA-M1 风格的 fast executor。它接收图像/action encoder 特征、机器人状态、全局任务 token、contact anchor tokens，然后输出未来一段 action chunk。 [Source: papers/chen-2025-internvla-m1, compiled truth, 2026-05-18]

输入：

```text
noisy action chunk
diffusion timestep
robot state
global task token
contact anchor tokens
optional visual/action encoder features
```

输出：

```text
future end-effector motion
gripper open / close
optional joint or delta-pose action chunk
```

Action Expert 的修改应保持克制：保留 InternVLA-M1 的 diffusion action expert 主体，只新增一个清晰的 conditioning path。它不应该同时消费完整 VLM hidden、完整 DINO dense tokens 和完整 Anchor Bridge hidden；否则 bridge 的作用会被冲淡，系统也会变成难解释的多路 token fusion。 [Source: papers/chen-2025-internvla-m1, compiled truth, 2026-05-18; concepts/3d-integration-strategies-for-vla, compiled truth, 2026-05-05; User discussion, 2026-05-20]

推荐 action conditioning：

```text
C_action = [
  global_task_token,
  z_1, z_2, ..., z_K
]
```

注入方式：

```text
contact anchor tokens -> DiT cross-attention
global task token     -> AdaLN / FiLM
robot state           -> state embedding
phase / distance      -> optional conditioning token
DINO/action features  -> keep existing InternVLA-M1 visual-action path if present
```

如果要更保守，可以只在 DiT 中后层注入 contact anchors，避免早期 denoising 被语义或局部视觉信号过度扰动。这个取向接近 PointVLA 的手术式注入原则：只在最有用的位置加几何/接触条件，不重写整个 action expert。 [Source: papers/li-2025-pointvla, compiled truth, 2026-05-05; User discussion, 2026-05-20]

## Training Recipe

### Stage 1: Spatial Planner Training

这一步基本沿用 InternVLA-M1：用 point / box / trace / trajectory-style spatial data 训练 VLM planner，让它先学会 `where to act`。 [Source: papers/chen-2025-internvla-m1, compiled truth, 2026-05-18]

主要监督：

```text
point loss
bbox loss
trace loss
language grounding loss
```

### Stage 2: Contact Anchor Bridge Pretraining

这是 AnchorVLA-M1 最关键的一步。此时还不依赖动作头训练成功，而是直接用轨迹提取出来的接触标签和 VGGT-Ω teacher 来监督 bridge。 [Source: User discussion, 2026-05-19]

输入：

```text
VLM planner tokens
DINO ROI / soft-ROI visual tokens
robot state
camera tokens
object / eef / target candidates
```

输出：

```text
contact point
contact heatmap
approach direction
eef-to-contact distance
operation phase
local 3D geometry feature
contact anchor token
```

轨迹监督负责教：

```text
哪里发生接触
什么时候接触
从哪个方向接近
离接触还有多远
接触后短期运动是什么
```

VGGT-Ω 监督负责教：

```text
接触 ROI 的局部 3D 几何
目标和手爪的局部空间关系
表面形状和深度关系
```

如果采用上面的 bridge 结构，Stage 2 的训练目标可以更清晰地分成两类：轨迹监督教 `action meaning`，VGGT-Ω teacher 教 `local geometry`。前者对应接触时机、接近方向、距离、phase 和接触后短期运动；后者对应 contact ROI 的局部表面、深度和 object-eef / object-target 空间关系。 [Source: originals/coact-vla-actionable-contact-field-idea, compiled truth, 2026-05-06; papers/wang-2026-vggt-omega, compiled truth, 2026-05-17; User discussion, 2026-05-20]

Stage 2 loss：

```text
L_stage2 =
  L_contact_point
+ L_contact_heatmap
+ L_approach
+ L_distance
+ L_phase
+ L_3D
```

如果数据只有图像和动作，没有仿真状态、物体 pose、接触传感或分割标注，就不能强 claim 精确 contact point supervision。此时应改成弱监督版本：用夹爪闭合时刻、末端执行器轨迹、未来 waypoint、phase label、eef-relative distance 来监督 latent contact anchors。 [Source: User discussion, 2026-05-19]

### Stage 3: Contact-Conditioned Action Fine-Tuning

最后再训练动作头，让 action expert 真正学会使用 contact anchor tokens。

输入：

```text
image / instruction / robot state
Contact Anchor Bridge outputs
global task token
noisy action chunk
```

输出：

```text
future action chunk
```

Stage 3 loss：

```text
L_stage3 =
  L_action
+ λ_contact L_contact
+ λ_phase L_phase
+ λ_3D L_3D
```

其中 `L_action` 是 diffusion / flow matching action loss。保留一部分 contact auxiliary loss 是为了防止动作训练把 bridge 重新压回不可解释的普通 latent。 [Source: concepts/intermediate-representation-supervision-for-vla, compiled truth, 2026-05-05]

Stage 3 的关键约束是：动作头应该主要通过 `global_task_token + contact anchor tokens` 接收 planner/bridge 信息，而不是重新直接读取所有 VLM 和 DINO tokens。DINO 特征如果已经存在于 InternVLA-M1 的 action visual path 中，可以沿用；否则不要为了 AnchorVLA-M1 额外引入一条全量 dense-token runtime path。 [Source: papers/chen-2025-internvla-m1, compiled truth, 2026-05-18; User discussion, 2026-05-20]

## Inference

默认推理路径：

```text
images + instruction + robot state
  -> VLM Planner
  -> Contact Anchor Bridge
  -> Diffusion Action Expert
  -> action
```

默认不运行：

```text
VGGT-Ω
global point-cloud encoder
runtime 3D fusion branch
```

可选 precise mode 只作为扩展：当 contact anchor 的 uncertainty 很高，或者任务处于 insertion / alignment / pre-contact 阶段时，可以局部调用 VGGT-Ω refine contact anchor。但这不是核心版本。 [Source: originals/coact-vla-actionable-contact-field-idea, compiled truth, 2026-05-06]

## What To Test

实验设计应该分成三张表，而不是把所有 baseline 混在一张表里。主表回答“整体能力是否追得上 SOTA”；机制表回答“是不是只是在重复已有 spatial / 3D 方法”；消融表回答“Contact Anchor Bridge 本身是否真的有用”。 [Source: User discussion, 2026-05-21]

### 1. SOTA Main Table

主表用于证明 AnchorVLA-M1 不是只在小机制实验里有效，而是在通用 VLA benchmark 上没有掉队。推荐比较：

```text
InternVLA-M1
GR00T
π0
π0.5
X-VLA
AnchorVLA-M1 full
```

其中 `InternVLA-M1` 是必须比较的直接 baseline，因为 AnchorVLA-M1 的 claim 本质是把 InternVLA-M1 的 `spatial bridge` contact-aware 化。GR00T、π0、π0.5 和 X-VLA 更适合作为强 SOTA / generalist policy reference，而不是机制邻居。 [Source: papers/chen-2025-internvla-m1, compiled truth, 2026-05-18; User discussion, 2026-05-21]

### 2. Mechanism Neighbor Table

机制表用于证明 AnchorVLA-M1 不是已有 3D/spatial trick 的换名版本。推荐比较：

```text
SpatialVLA
Spatial Forcing
3D-Mix GatedFusion
Semantic-Contact Fields / contact-field baseline
GeoPredict / training-time geometry baseline
AnchorDP3 or sparse keypose/contact-anchor baseline
AnchorVLA-M1 full
```

`SpatialVLA` 代表空间化输入和空间化动作接口；`Spatial Forcing` 代表训练期 VGGT-style 隐式几何对齐、推理无额外 3D；`3D-Mix GatedFusion` 代表 runtime VGGT geometric fusion 中效果最强的变体。 [Source: papers/qu-2025-spatialvla, compiled truth, 2026-05-05; papers/li-2025-spatial-forcing, compiled truth, 2026-05-04; papers/yu-2026-3d-mix-for-vla, compiled truth, 2026-05-04]

还需要至少一个 contact/action-anchor 邻居，否则 reviewer 可能会说 AnchorVLA-M1 只和 spatial / 3D 方法比了，没有和 contact-level representation 比。Semantic-Contact Fields、GeoPredict、AnchorDP3 这一组分别覆盖 dense contact field、training-time predictive geometry、sparse affordance keypose / action anchor 三种相邻路线。 [Source: concepts/contact-guided-local-3d-routing-for-vla, compiled truth, 2026-05-06; User discussion, 2026-05-21]

### 3. Core Ablation Table

最关键的说服力来自消融，而不是 SOTA 名单。推荐核心矩阵：

```text
InternVLA-M1
InternVLA-M1 + contact supervision only
InternVLA-M1 + VGGT / Spatial-Forcing-style distillation only
InternVLA-M1 + 3D-Mix GatedFusion
AnchorVLA-M1 full
AnchorVLA-M1 without explicit contact heads
AnchorVLA-M1 latent-only anchors
AnchorVLA-M1 equal-budget global 3D tokens
AnchorVLA-M1 equal-budget contact-ROI tokens
```

真正决定论文是否站得住的是：

```text
AnchorVLA-M1 full
  > InternVLA-M1 + VGGT / Spatial-Forcing-style distillation only
  > InternVLA-M1 + 3D-Mix GatedFusion
```

尤其要在接触密集任务上赢，而不是只在普通 pick-and-place 上微弱涨点。如果 full model 只和 global 3D fusion 打平，论文应被改写成效率 / 可解释性贡献，而不是新能力贡献。 [Source: concepts/contact-guided-local-3d-routing-for-vla, compiled truth, 2026-05-06; User discussion, 2026-05-21]

必须保留的内部消融：

```text
remove VGGT-Ω teacher
remove trajectory-derived contact supervision
remove explicit contact heads
latent-only anchors vs explicit anchors
camera-frame target vs eef-relative target
freeze bridge vs tune bridge
DiT early-layer injection vs mid/late-layer injection
hard ROI vs soft ROI / uncertainty-expanded ROI
```

关键指标：

```text
task success
contact point error
pre-contact alignment error
grasp closure error
insertion success
collision rate
action smoothness
latency
runtime VGGT calls
```

## Current Positioning

AnchorVLA-M1 最强的论文定位不是“我们有一个新 3D 模块”，而是：

> InternVLA-M1 证明了可规模化 spatial grounding 是有效的 planner-action bridge；AnchorVLA-M1 证明这个 bridge 可以进一步被接触监督和训练期 3D teacher 改造成更适合精细操作的 contact-aware bridge。

这条线比 runtime 3D injection 更轻，也比普通隐式 3D distillation 更可解释。 [Source: concepts/3d-integration-strategies-for-vla, compiled truth, 2026-05-05; concepts/intermediate-representation-supervision-for-vla, compiled truth, 2026-05-05]

## Cleanup Decision

本页合并并取代以下历史页：

```text
originals/phys-internvla-qformer-uplifting
originals/co-anchor-3d-vla-idea-and-model-structure
```

本页不取代 `originals/coact-vla-actionable-contact-field-idea`。CoAct-VLA 更适合作为理论支撑页，解释为什么 contact field 是一个重要的 planner-executor 接口，而 AnchorVLA-M1 是这个理论在 InternVLA-M1 baseline 下的具体实现。 [Source: User discussion, 2026-05-19]

<!-- timeline -->

## Timeline

- **2026-05-21** | Clarified the minimum anchor design: define anchors first as action-facing contact-stage interfaces rather than precise contact-point predictors, prioritize trajectory-derived phase/distance/approach/waypoint supervision, and treat precise contact point / normal supervision as an upgrade only when stronger labels exist. [Source: User discussion, 2026-05-21]
- **2026-05-21** | Clarified the evaluation plan into three layers: SOTA main table, mechanism-neighbor comparison, and core ablation table; the decisive test is whether AnchorVLA-M1 full beats both training-time VGGT / Spatial-Forcing-style distillation and runtime 3D-Mix GatedFusion on contact-heavy tasks. [Source: User discussion, 2026-05-21]
- **2026-05-20** | Clarified the module/input-output design: Contact Anchor Bridge should borrow VGGT-Ω's register bottleneck idea, use contact queries to read VLM hidden states, DINO ROI tokens, and robot state, then pass compact contact anchors to the action expert through cross-attention / AdaLN conditioning instead of concatenating all dense tokens into the action head. [Source: User discussion, 2026-05-20]
- **2026-05-19** | Renamed and consolidated the InternVLA-M1-based AnchorVLA direction into `AnchorVLA-M1`, merging the useful parts of Phys-InternVLA and Co-Anchor while deleting runtime-3D-injection historical branches that no longer match the current baseline. [Source: User discussion, 2026-05-19]
- **2026-05-19** | Clarified Stage 2 training: Contact Anchor Bridge can be supervised before action-head training by trajectory-derived contact labels and VGGT-Ω ROI-level 3D distillation. [Source: User discussion, 2026-05-19]
- **2026-05-06** | Earlier Phys-InternVLA version reframed the idea as a contact-supervised correction to InternVLA-M1's spatial bridge and rejected the over-strong Q-Former / zero-architectural-overhead framing. [Source: originals/phys-internvla-qformer-uplifting, compiled truth, 2026-05-06]
- **2026-05-05** | Earlier Co-Anchor version proposed ROI-VGGT teacher distillation into contact-anchor tokens for efficient contact-level 3D guidance. [Source: originals/co-anchor-3d-vla-idea-and-model-structure, compiled truth, 2026-05-05]
