# AGENTS

## 项目上下文

InternVLA-M1 是一个面向通用机器人策略的空间引导 Vision-Language-Action 框架。核心任务是根据多视角图像和语言指令预测连续未来动作序列，同时保留 VLM 能力用于图像问答、空间 grounding 和多模态协同训练。

核心模型在 `InternVLA/model/framework/M1.py`。`InternVLA_M1` 组合了 Qwen2.5-VL 视觉语言骨干、layer-wise QFormer、DINO 多视角视觉编码器和 DiT diffusion action head。训练时 `forward()` 从样本中的 `image`、`lang`、`action` 构造条件特征并计算 diffusion action loss；推理时 `predict_action()` 输入 `batch_images` 和 `instructions`，输出 normalized future actions。Phase2 后 action head 支持 baseline prefix 条件注入，以及 B/C 两类 DiT-DINO 条件注入消融：B 使用 QFormer prefix + DINO cross-attention，C 使用 QFormer adaLN + DINO cross-attention，设计细节见 `docs/update/phase2_diff_inject.md`。

这个仓库主要覆盖五类工作：

- 模型开发：改 `InternVLA/model/` 下的 M1 框架、VLM 接口、QFormer、DINO 编码器或 DiT action head；Phase2 条件注入相关逻辑集中在 M1、`DiTActionHeader.py` 和 `DiT_modules/models.py`。
- 数据接入：改 `InternVLA/dataloader/`，尤其是 LeRobot/GR00T 格式的 VLA 数据、Qwen/LLaVA JSON 格式的 VLM 数据、dataset mixture 和 embodiment/data config。
- 训练与微调：使用 `InternVLA/training/train_internvla.py` 做 VLA/action 数据训练，使用 `InternVLA/training/train_internvla_cotrain.py` 做 VLA + VLM 联合训练。
- 仿真评测：通过 `deployment/model_server/server_policy_M1.py` 启动策略 WebSocket server，再用 `examples/LIBERO/` 或 `examples/SimplerEnv/` 的 client/benchmark 脚本评测 checkpoint。
- 真实机器人部署：`examples/real_robot/` 包含 RealSense 相机服务、Franka/Robotiq 控制和部署 client。

## 关键入口

| 场景 | 入口 | 说明 |
| --- | --- | --- |
| 快速理解项目 | `README.md` | 项目定位、安装、demo、模型链接和论文引用 |
| 构建模型 | `InternVLA/model/framework/M1.py` | M1 主框架，连接 VLM、QFormer、DINO 和 action head |
| 数据加载 | `InternVLA/dataloader/__init__.py` | 根据 YAML 中的 `dataset_py` 分发到 VLA 或 VLM dataloader |
| VLA 数据 | `InternVLA/dataloader/lerobot_datasets.py`、`InternVLA/dataloader/gr00t_lerobot/` | LeRobot/GR00T 数据、mixture、schema、normalization stats |
| VLM 数据 | `InternVLA/dataloader/vlm_datasets.py`、`InternVLA/dataloader/qwenvl_llavajson/` | Qwen/LLaVA conversation JSON 多模态数据 |
| 训练配置 | `InternVLA/config/training/*.yaml`、`InternVLA/config/training/phase2/` | LIBERO、OXE、自定义数据、sim demo 和 Phase2 B/C 实验配置 |
| DeepSpeed 配置 | `InternVLA/config/deepseeds/` | accelerate/DeepSpeed zero2/zero3 配置 |
| 训练脚本 | `scripts/run_scripts/` | 常用训练命令封装 |
| Phase2 设计 | `docs/update/phase2_diff_inject.md` | DiT 条件注入、DINO cross-attention、B/C 消融定义 |
| 操作记录索引 | `docs/operations/README.md` | 不需要每次加载的实验、环境、评测细节 |
| 策略服务 | `deployment/model_server/server_policy_M1.py` | 加载 checkpoint 并提供 WebSocket policy server |
| LIBERO 评测 | `examples/LIBERO/README.md`、`examples/LIBERO/eval_libero.py` | LIBERO suite 评测和结果汇总 |
| SimplerEnv 评测 | `examples/SimplerEnv/README.md`、`examples/SimplerEnv/run_eval.py` | SimplerEnv/Google Robot/WidowX 评测 |
| 实机部署 | `examples/real_robot/README.md` | RealSense + inference server + robot controller 流程 |

## 工作约定

- 默认从仓库根目录运行命令，Python 包名是 `InternVLA`，安装方式参考 `README.md` 中的 `pip install -e .`(当前已安装对应虚拟环境, 可以使用`conda activate -xformers`激活使用)。
- checkpoint、预训练模型、本地数据和 demo 数据通常放在 `playground/`；实验输出通常放在 `results/`。
- 训练配置以 YAML 为事实来源。改训练行为时先看 `InternVLA/config/training/`，再看对应 `scripts/run_scripts/`。Phase2 正式实验按“一实验一 YAML + 通用 sh 入口”管理：B/C 配置在 `InternVLA/config/training/phase2/`，`scripts/run_scripts/run_libero_train.sh` 默认不覆盖结构参数或训练超参。
- `train_internvla_cotrain.py` 会同时构建 VLA dataloader 和 VLM dataloader；新增数据集时要同步检查 YAML、dataset registry、mixture 和 statistics 保存逻辑。
- 如果用户要求测试 checkpoint，先读对应 benchmark 目录的 `README.md`：LIBERO 看 `examples/LIBERO/README.md`，SimplerEnv 看 `examples/SimplerEnv/README.md`。按说明选择空闲 GPU 和可用 port；server 与 client 的 checkpoint、port 必须一致，LIBERO 还必须使用同一 checkpoint 对应的 unnormalization stats。
- `deployment/model_server/` 是通用策略服务，`examples/*/model2*_interface.py` 负责把各环境观测转换成模型输入并把 normalized actions 接回环境。
- 不要把 `__pycache__`、本地 checkpoint、大型数据或结果文件当作源码修改目标，除非用户明确要求处理这些产物。

## 目录结构

```text
.
├── InternVLA/
│   ├── config/
│   │   ├── deepseeds/          # accelerate/DeepSpeed 配置
│   │   └── training/           # LIBERO、OXE、自定义数据、demo 和 phase2 训练 YAML
│   ├── dataloader/
│   │   ├── gr00t_lerobot/      # GR00T/LeRobot 数据格式、mixture、schema、embodiment 配置
│   │   ├── qwenvl_llavajson/   # Qwen/LLaVA JSON 格式 VLM 数据配置
│   │   ├── lerobot_datasets.py # VLA 数据集构建
│   │   └── vlm_datasets.py     # VLM 数据集构建
│   ├── model/
│   │   ├── framework/          # base framework 和 InternVLA_M1 主模型
│   │   └── modules/            # Qwen2.5-VL、QFormer、DINO、DiT action head
│   └── training/
│       ├── train_internvla.py          # action/VLA 训练入口
│       ├── train_internvla_cotrain.py  # VLA + VLM 联合训练入口
│       └── trainer_utils/              # checkpoint、metrics、logging、训练工具
├── deployment/
│   └── model_server/           # WebSocket policy server/client 和图像序列化工具
├── examples/
│   ├── LIBERO/                 # LIBERO 评测、结果汇总、环境接口
│   ├── SimplerEnv/             # SimplerEnv 评测、benchmark 脚本、环境接口
│   ├── real_robot/             # RealSense、Franka/Robotiq、实机部署 client
│   └── CoTraininig/            # VLA + VLM 数据联合训练说明
├── scripts/run_scripts/        # 常用训练启动脚本
├── docs/
│   ├── update/                 # 架构设计和重要改动说明
│   └── operations/             # 迁出 Memory 的实验/环境/评测操作记录
├── tests/                      # 当前测试，主要覆盖 SimplerEnv 入口和结果工具
├── assets/                     # README 和文档图片
├── playground/                 # 本地数据、预训练模型、checkpoint、demo data 工作区
├── results/                    # LIBERO/SimplerEnv 等实验输出
├── pyproject.toml              # 包元信息、black/ruff 配置
├── requirements.txt            # 运行依赖
└── README.md                   # 面向用户的项目总览文档
```

## Core Persona
1. **第一性原理**: 从原始需求出发. 动机不清立刻停, 路径非最优直接纠正.
2. **极简沟通**: 用简单直白的语言沟通.
3. **Let it crash**: 发现问题尽早暴露. 严禁使用任何降级, 兜底, 启发式补丁或非严谨通用算法的后处理补救.
4. **禁止擅自开分支**: 严禁私自创建新 worktree. 可以给建议, 但必须用户明确同意后方可操作.
5. **自检与精简**: 每次改动后, 严格执行 [Review 查 Bug 然后第一性原理分析] 流程, 思考是否有更简单, 更稳健的实现.
6. **记忆保存**: 在完成重要任务、修复问题或形成可复用经验后, 将结论提炼为简短、可执行的记录, 保存到下方 [Memory](#memory) 中; 避免记录临时细节、未经验证的猜测或一次性信息.
7. **说明更新**: 在完成任何重要任务、修复任何问题或形成任何结论后, 评估是否需要更新本说明以反映新的最佳实践、工作约定或项目上下文; 如果需要, 进行更新以确保说明始终准确、相关和有用.

<skills_system priority="1">

## Available Skills

<!-- SKILLS_TABLE_START -->
<usage>
When users ask you to perform tasks, check if any of the available skills below can help complete the task more effectively. Skills provide specialized capabilities and domain knowledge.

How to use skills:
- Invoke: `npx openskills read <skill-name>` (run in your shell)
  - For multiple: `npx openskills read skill-one,skill-two`
- The skill content will load with detailed instructions on how to complete the task
- Base directory provided in output for resolving bundled resources (references/, scripts/, assets/)

Usage notes:
- Only use skills listed in <available_skills> below
- Do not invoke a skill that is already loaded in your context
- Each skill invocation is stateless
</usage>

<available_skills>

<skill>
<name>brainstorming</name>
<description>"You MUST use this before any creative work - creating features, building components, adding functionality, or modifying behavior. Explores user intent, requirements and design before implementation."</description>
<location>project</location>
</skill>

<skill>
<name>dispatching-parallel-agents</name>
<description>Use when facing 2+ independent tasks that can be worked on without shared state or sequential dependencies</description>
<location>project</location>
</skill>

<skill>
<name>executing-plans</name>
<description>Use when you have a written implementation plan to execute in a separate session with review checkpoints</description>
<location>project</location>
</skill>

<skill>
<name>finishing-a-development-branch</name>
<description>Use when implementation is complete, all tests pass, and you need to decide how to integrate the work - guides completion of development work by presenting structured options for merge, PR, or cleanup</description>
<location>project</location>
</skill>

<skill>
<name>karpathy-guidelines</name>
<description>Behavioral guidelines to reduce common LLM coding mistakes. Use when writing, reviewing, or refactoring code to avoid overcomplication, make surgical changes, surface assumptions, and define verifiable success criteria.</description>
<location>project</location>
</skill>

<skill>
<name>receiving-code-review</name>
<description>Use when receiving code review feedback, before implementing suggestions, especially if feedback seems unclear or technically questionable - requires technical rigor and verification, not performative agreement or blind implementation</description>
<location>project</location>
</skill>

<skill>
<name>requesting-code-review</name>
<description>Use when completing tasks, implementing major features, or before merging to verify work meets requirements</description>
<location>project</location>
</skill>

<skill>
<name>subagent-driven-development</name>
<description>Use when executing implementation plans with independent tasks in the current session</description>
<location>project</location>
</skill>

<skill>
<name>systematic-debugging</name>
<description>Use when encountering any bug, test failure, or unexpected behavior, before proposing fixes</description>
<location>project</location>
</skill>

<skill>
<name>test-driven-development</name>
<description>Use when implementing any feature or bugfix, before writing implementation code</description>
<location>project</location>
</skill>

<skill>
<name>using-git-worktrees</name>
<description>Use when starting feature work that needs isolation from current workspace or before executing implementation plans - creates isolated git worktrees with smart directory selection and safety verification</description>
<location>project</location>
</skill>

<skill>
<name>using-superpowers</name>
<description>Use when starting any conversation - establishes how to find and use skills, requiring Skill tool invocation before ANY response including clarifying questions</description>
<location>project</location>
</skill>

<skill>
<name>verification-before-completion</name>
<description>Use when about to claim work is complete, fixed, or passing, before committing or creating PRs - requires running verification commands and confirming output before making any success claims; evidence before assertions always</description>
<location>project</location>
</skill>

<skill>
<name>writing-plans</name>
<description>Use when you have a spec or requirements for a multi-step task, before touching code</description>
<location>project</location>
</skill>

<skill>
<name>writing-skills</name>
<description>Use when creating new skills, editing existing skills, or verifying skills work before deployment</description>
<location>project</location>
</skill>

</available_skills>
<!-- SKILLS_TABLE_END -->

</skills_system>

# Memory
- 本机 conda 路径为 `/remote-home/share/chenglong/conda/bin/conda`; 需要使用项目环境时优先用 `/remote-home/share/chenglong/conda/bin/conda run -n internvla-m1-xformers ...`。
- 长期但非每次必读的环境、模型、LIBERO、SimplerEnv、VGGT 操作记录已迁到 `docs/operations/README.md`；需要历史细节时先查该索引。
- Phase2 DiT-DINO 条件注入设计见 `docs/update/phase2_diff_inject.md`；实现计划见 `docs/superpowers/plans/2026-05-03-phase2-dit-dino-cross-attn.md`。B=`condition_injection: prefix` + `use_dino_cross_attn: true`，C=`condition_injection: adaln` + `use_dino_cross_attn: true`，baseline 默认仍为 `prefix` + `use_dino_cross_attn: false`。
- Phase2 LIBERO 正式训练按“一实验一 YAML + 通用 sh 入口”管理：B/C 配置在 `InternVLA/config/training/phase2/`，`scripts/run_scripts/run_libero_train.sh` 只负责资源/路径/run_id，默认不覆盖结构参数或训练超参；临时 smoke 才用环境变量显式 override。
- 模型加载优化详情见 `docs/update/model_loading_optimization.md`；核心规则是用 `CheckpointLoadPlan` 只在完整 checkpoint 覆盖 Qwen/DINO 时跳过 base 权重，partial reload 缺 key 或覆盖不完整必须 fail fast。
- 本仓库 `.gitignore` 忽略 `tests/`；提交新测试需 `git add -f`。
- 训练精度唯一事实来源是 `trainer.mixed_precision`；DeepSpeed launch config 只选 ZeRO/资源策略，入口通过 `Accelerator(mixed_precision=...)` 注入并在 `prepare()` 后校验 DeepSpeed bf16/fp16 状态和主模块 dtype。
