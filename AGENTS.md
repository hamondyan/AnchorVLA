# AGENTS

## 项目上下文

InternVLA-M1 是一个面向通用机器人策略的空间引导 Vision-Language-Action 框架。核心任务是根据多视角图像和语言指令预测连续未来动作序列，同时保留 VLM 能力用于图像问答、空间 grounding 和多模态协同训练。

核心模型在 `InternVLA/model/framework/M1.py`。`InternVLA_M1` 组合了 Qwen2.5-VL 视觉语言骨干、layer-wise QFormer、DINO 多视角视觉编码器和 DiT diffusion action head。训练时 `forward()` 从样本中的 `image`、`lang`、`action` 构造条件特征并计算 diffusion action loss；推理时 `predict_action()` 输入 `batch_images` 和 `instructions`，输出 normalized future actions。

当前仓库已经不只是原版 InternVLA-M1。当前上下文应区分可复用能力、已完成实验和下一阶段设计：

- Phase2 DiT-DINO 条件注入：实验已完成，后续不再作为项目关注方向；保留 `condition_injection`、`use_dino_cross_attn`、AdaLN 和 DINO cross-attention 等 action head 架构能力供后续复用。设计、结果和历史复现入口见 `docs/archive/phase2.md`。
- AnchorVLA-traj：实验已完成并归档，结果证明 pipeline 可跑通，但不支持继续沿 Contact Anchor Bridge V2 做更多低信息增益 sweep。下一阶段应重新设计 Bridge 监督、表示和 action expert 接口。结论见 `docs/archive/anchorvla_traj.md`。
- DINOv3 backbone ablation：`InternVLA/model/modules/dino_model/dino.py` 支持 DINOv2 和 Transformers-only DINOv3 ViT backend。默认仍是 DINOv2；DINOv3 作为显式配置消融。
- AnchorVLA-full / 下一阶段：尚未定稿。VGGT-Omega 只作为训练期 geometry teacher 候选，推理期不运行 VGGT-Omega/3D teacher；在写代码前先形成新阶段设计并写入 `docs/superpowers/specs/`，完成后再把稳定结论归档到 `docs/archive/`。

这个仓库主要覆盖五类工作：

- 模型开发：改 `InternVLA/model/` 下的 M1 框架、VLM 接口、QFormer、Contact Anchor Bridge、DINO 编码器或 DiT action head；通用 action 条件注入和 Anchor 条件注入相关逻辑集中在 M1、`ContactAnchorBridge.py`、`DiTActionHeader.py` 和 `DiT_modules/models.py`。
- 数据接入：改 `InternVLA/dataloader/`，尤其是 LeRobot/GR00T 格式的 VLA 数据、Qwen/LLaVA JSON 格式的 VLM 数据、dataset mixture、embodiment/data config 和 AnchorVLA trajectory target 提取。
- 训练与微调：使用 `InternVLA/training/train_internvla.py` 做 VLA/action 数据训练，使用 `InternVLA/training/train_internvla_cotrain.py` 做 VLA + VLM 联合训练。
- 仿真评测：通过 `deployment/model_server/server_policy_M1.py` 启动策略 WebSocket server，再用 `examples/LIBERO/` 或 `examples/SimplerEnv/` 的 client/benchmark 脚本评测 checkpoint。
- 真实机器人部署：`examples/real_robot/` 包含 RealSense 相机服务、Franka/Robotiq 控制和部署 client。

## 关键入口

| 场景 | 入口 | 说明 |
| --- | --- | --- |
| 快速理解项目 | `README.md` | 项目定位、安装、demo、模型链接和论文引用 |
| 构建模型 | `InternVLA/model/framework/M1.py` | M1 主框架，连接 VLM、QFormer、DINO、Contact Anchor Bridge 和 action head |
| Anchor Bridge | `InternVLA/model/modules/projector/ContactAnchorBridge.py` | 已归档 Bridge V2 实现和可复用模块；下一阶段不要默认沿用其设计 |
| Action Expert | `InternVLA/model/modules/action_model/DiTActionHeader.py`、`InternVLA/model/modules/action_model/DiT_modules/models.py` | DiT diffusion action head、DINO cross-attn、Anchor AdaLN/cross-attn 注入 |
| DINO backbone | `InternVLA/model/modules/dino_model/dino.py` | DINOv2 torch.hub/local hub 和 Transformers DINOv3 ViT wrapper |
| 数据加载 | `InternVLA/dataloader/__init__.py` | 根据 YAML 中的 `dataset_py` 分发到 VLA 或 VLM dataloader |
| VLA 数据 | `InternVLA/dataloader/lerobot_datasets.py`、`InternVLA/dataloader/gr00t_lerobot/` | LeRobot/GR00T 数据、mixture、schema、normalization stats |
| Anchor targets | `InternVLA/dataloader/gr00t_lerobot/anchor_targets.py` | AnchorVLA-traj 阶段的 trajectory-derived 辅助监督，可复用前需重新确认假设 |
| VLM 数据 | `InternVLA/dataloader/vlm_datasets.py`、`InternVLA/dataloader/qwenvl_llavajson/` | Qwen/LLaVA conversation JSON 多模态数据 |
| 训练配置 | `InternVLA/config/training/*.yaml`、`InternVLA/config/training/phase2/` | LIBERO、OXE、自定义数据、sim demo 和已归档实验配置；`phase2/` 仅作历史复现 |
| DeepSpeed 配置 | `InternVLA/config/deepseeds/` | accelerate/DeepSpeed zero2/zero3 配置 |
| 训练脚本 | `scripts/run_scripts/run_libero_train.sh` | 当前唯一保留的通用 LIBERO/VLA 训练命令封装 |
| AnchorVLA 脚本 | `scripts/anchorvla/` | 只保留参数统计和历史 4GPU Slurm 训练示例；新阶段复用前先确认配置 |
| Phase2 历史总结 | `docs/archive/phase2.md` | 已完成的 DiT-DINO 条件注入设计、LIBERO-goal 结果和历史复现入口 |
| AnchorVLA-traj 文档 | `docs/archive/anchorvla_traj.md` | AnchorVLA-traj 已完成实现、target schema、Bridge V2、deferred work 和 archive 索引 |
| 操作记录索引 | `docs/operations.md` | 不需要每次加载的实验、环境、评测和历史命令细节 |
| 策略服务 | `deployment/model_server/server_policy_M1.py` | 加载 checkpoint 并提供 WebSocket policy server |
| LIBERO 评测 | `examples/LIBERO/README.md`、`examples/LIBERO/eval_libero.py` | LIBERO suite 评测和结果汇总 |
| SimplerEnv 评测 | `examples/SimplerEnv/README.md`、`examples/SimplerEnv/run_eval.py` | SimplerEnv/Google Robot/WidowX 评测 |
| 实机部署 | `examples/real_robot/README.md` | RealSense + inference server + robot controller 流程 |
| 测试 | `tests/model/`、`tests/training/` | 模型路由、DINO loading、checkpoint load plan、precision 和训练配置测试 |
| VGGT-Omega | `third_party/vggt-omega/` | 本地第三方 teacher 仓库；目录被 `.gitignore` 忽略，不作为主源码提交 |

## 工作约定

- 默认从仓库根目录运行命令，Python 包名是 `InternVLA`，安装方式参考 `README.md` 中的 `pip install -e .`。当前主要虚拟环境是 `internvla-m1`，可用 `conda activate internvla-m1` 或 Slurm 脚本中显式的 env path 使用。
- 当前系统是 Slurm 队列系统；管理节点 `mgmtserver02` 只适合代码阅读、编辑、git 和轻量静态检查。数据下载、训练、eval、模型 smoke、dataloader benchmark、真实权重验证等都应申请计算节点运行。
- checkpoint、预训练模型、本地数据和 demo 数据通常放在 `playground/`；实验输出通常放在 `results/`。
- 训练配置以 YAML 为事实来源。改训练行为时先看 `InternVLA/config/training/`，再看对应 launcher。正式实验按“一实验一 YAML + 通用入口”管理；launcher 可以显式覆盖 batch、steps、save interval 等运行参数，但结构参数和关键训练设定必须写回 YAML 或在实验日志中明确记录。Phase2 和 AnchorVLA-traj 配置只作为历史复现或参考入口。
- AnchorVLA-traj 已完成并压缩归档到 `docs/archive/anchorvla_traj.md`；长实验日志已删除，只保留可复用操作坑在 `docs/operations.md`。新阶段不要继续写入旧实验目录，应先建立 superpowers spec，再开始实现。
- AnchorVLA-traj dataloader 默认不返回 state/anchor targets；需要在 YAML 的 `datasets.vla_data` 显式设置 `return_state: true` 和 `return_anchor_targets: true`。历史吞吐、target audit 和可视化结论保留在 `docs/archive/anchorvla_traj.md` 和 `docs/operations.md`；后续若复用该 schema，必须重新说明它服务的新假设。
- 对已归档 Contact Anchor Bridge checkpoint，推理时 policy server/client 必须传入与训练 schema 一致的 `batch_states` 或 `states`，否则 M1 会 fail fast。下一阶段如果改模型输入签名，要同步更新 policy server 和 eval adapter。
- 正式训练和验证不应依赖运行时在线 HuggingFace 下载；DINOv3、VGGT-Omega 等大权重应预先下载到 `playground/Pretrained_models/` 或使用已验证的本地缓存。
- `train_internvla.py` 构建 VLA dataloader；`train_internvla_cotrain.py` 会同时构建 VLA dataloader 和 VLM dataloader。新增数据集时要同步检查 YAML、dataset registry、mixture、embodiment/data config 和 statistics 保存逻辑。
- 如果用户要求测试 checkpoint，先读对应 benchmark 目录的 `README.md`：LIBERO 看 `examples/LIBERO/README.md`，SimplerEnv 看 `examples/SimplerEnv/README.md`。按说明选择空闲 GPU 和可用 port；server 与 client 的 checkpoint、port 必须一致，LIBERO 还必须使用同一 checkpoint 对应的 unnormalization stats。AnchorVLA checkpoint 还要确保 eval client 传入 robot state。
- `deployment/model_server/` 是通用策略服务，`examples/*/model2*_interface.py` 负责把各环境观测转换成模型输入并把 normalized actions 接回环境。改模型输入签名时要同步检查 policy server 和对应环境 adapter。
- `scripts/*`、`tests/`、`third_party/` 和 Slurm 顶层日志按当前 `.gitignore` 默认不跟踪；如确实要提交脚本或测试，需要对具体文件使用 `git add -f`。不要提交 `__pycache__`、本地 checkpoint、大型数据、训练结果、第三方仓库或 Slurm log。
- 不要把 `__pycache__`、本地 checkpoint、大型数据或结果文件当作源码修改目标，除非用户明确要求处理这些产物。

## 目录结构

```text
.
├── InternVLA/
│   ├── config/
│   │   ├── deepseeds/          # accelerate/DeepSpeed 配置
│   │   └── training/           # LIBERO、OXE、自定义数据、demo、AnchorVLA 训练 YAML；phase2 为历史复现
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
├── scripts/
│   ├── run_scripts/            # 当前只保留 run_libero_train.sh 通用训练入口
│   └── anchorvla/              # 参数统计脚本和历史 4GPU Slurm 训练示例
├── docs/
│   ├── current/                # 当前仍影响代码和决策的全局事实
│   ├── archive/                # 已完成实验的压缩结论
│   ├── operations.md           # 环境、job、下载、eval 等按需操作记录
│   └── superpowers/            # superpowers specs/plans 草稿区，不作为默认事实来源
├── tests/                      # 模型、训练配置、precision、checkpoint loading 等测试；当前被 .gitignore 忽略
├── assets/                     # README 和文档图片
├── playground/                 # 本地数据、预训练模型、checkpoint、demo data 工作区
├── results/                    # 临时/本地实验输出；工作树只保留 README 索引
├── third_party/                # 本地第三方仓库，如 vggt-omega；当前被 .gitignore 忽略
├── pyproject.toml              # 包元信息、black/ruff 配置
├── requirements.txt            # 运行依赖
└── README.md                   # 面向用户的项目总览文档
```


# Memory
- docs 默认读档顺序：先读 `docs/README.md` 和 `docs/current/`；只有任务明确需要历史结论时才读 `docs/archive/anchorvla_traj.md` 或 `docs/archive/phase2.md`，需要环境/下载/job 细节时才读 `docs/operations.md`。不要默认读取 `docs/superpowers/specs|plans/`；历史文档中的可复用结论必须提炼到 current、archive 或 AGENTS Memory 后，才作为新阶段事实来源。
- 管理节点 `mgmtserver02` 只作为代码阅读、编辑、git、轻量静态检查环境；训练、eval、模型 smoke、dataloader benchmark、数据下载和真实验证都应提交到计算节点。管理节点上的 Python/NumPy/Torch 导入抖动不等价于计算节点训练环境坏，计算节点以 job log 和 exit code 为准。
- RoboInter-Data 子集已通过 staged hf-mirror 下载到 `playground/Datasets/RoboInter-Data`；校验 job `93511` 在 `server33` 完成，`484/484` 文件 size 匹配 metadata，`476` 个 LFS 文件 sha256 匹配，`472` 个 tar 结构校验通过，`missing/size_bad/sha_bad/tar_bad` 全为 0。下载/校验脚本是 `scripts/anchorvla/robointer_stage_download.py`、`scripts/anchorvla/verify_robointer_download.py` 及对应 Slurm 入口。
- 模型加载优化详情见 `docs/current/model_loading_optimization.md`；核心规则是只在完整 checkpoint 覆盖 Qwen/DINO 时跳过 base 权重，partial reload 缺 key 或覆盖不完整必须 fail fast。
- 训练精度唯一事实来源是 `trainer.mixed_precision`；DeepSpeed launch config 只选 ZeRO/资源策略，入口通过 `Accelerator(mixed_precision=...)` 注入并在 `prepare()` 后校验 DeepSpeed bf16/fp16 状态和主模块 dtype。
- Qwen `AutoProcessor` 必须显式 `use_fast=False` 以保持旧图像处理行为。
- Phase2 已完成并归档；不要新增 Phase2 专项实验或文档。相关代码能力仍可复用：`condition_injection: prefix|adaln`、`use_dino_cross_attn: true` 和 baseline `prefix` + `use_dino_cross_attn: false`。
- AnchorVLA-traj 已完成并归档；LIBERO-Pro 结果不支持继续沿 Contact Anchor Bridge V2 做同类 sweep。下一阶段应先重新设计 Bridge 监督、表示和 action expert 接口，再开始正式实验。
- AnchorVLA trajectory target schema 是历史可复用机制，不是下一阶段默认假设。若复用，保留规则：target event 优先用 `action.gripper` binary change，不能用 `state.gripper` 微分；phase/distance/approach loss 必须使用 valid mask。
- LIBERO dataset `observation.state` metadata 是 `[x,y,z,axis_angle1,axis_angle2,axis_angle3,gripper,gripper]`；eval 拼接 `robot0_eef_pos + quat2axisangle(robot0_eef_quat) + robot0_gripper_qpos`，语义顺序一致。`Libero4in1DataConfig` 的 `roll/pitch/yaw/pad` 是索引 alias，不代表 axis-angle 到 Euler 转换；`state.pad` 实际索引第一个 gripper qpos，不是训练 padding。
- InternVLA-M1 当前 action path 每个 checkpoint 固定 `action_dim`，没有 OpenPI/GR00T 式 action-channel padding 或 masked diffusion loss；未来多 embodiment 训练需要 canonical state/action padding、`state_mask/action_mask`、masked loss 和 robot-specific adapters。
- DINOv3 backend 是 Transformers-only，默认仍为 DINOv2；DINOv3 wrapper 只返回 patch tokens，不把 CLS/register tokens 传给 QFormer/Anchor/DiT。正式训练不应依赖运行时在线 HuggingFace 下载；Transformers DINOv3 的 zero-sized 参数必须保持 non-trainable，optimizer param groups 也要过滤 zero-sized 参数。
- VGGT-Omega 只作为下一阶段训练期 geometry teacher 候选，推理期不运行 VGGT-Omega/3D teacher。第一版 teacher loss 倾向 register-token latent distillation，但必须先完成新阶段设计再实现。
