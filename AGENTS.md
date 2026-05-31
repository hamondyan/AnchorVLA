# AGENTS

## 项目上下文

InternVLA-M1 是一个面向通用机器人策略的空间引导 Vision-Language-Action 框架。核心任务是根据多视角图像和语言指令预测连续未来动作序列，同时保留 VLM 能力用于图像问答、空间 grounding 和多模态协同训练。

核心模型在 `InternVLA/model/framework/M1.py`。`InternVLA_M1` 组合了 Qwen2.5-VL 视觉语言骨干、layer-wise QFormer、DINO 多视角视觉编码器和 DiT diffusion action head。训练时 `forward()` 从样本中的 `image`、`lang`、`action` 构造条件特征并计算 diffusion action loss；推理时 `predict_action()` 输入 `batch_images` 和 `instructions`，输出 normalized future actions。

当前仓库已经不只是原版 InternVLA-M1。主线包括：

- Phase2 DiT-DINO 条件注入：实验已完成，后续不再作为项目关注方向；保留 `condition_injection`、`use_dino_cross_attn`、AdaLN 和 DINO cross-attention 等 action head 架构能力供后续复用。设计、结果和历史复现入口见 `docs/update/phase2_diff_inject.md`。
- AnchorVLA-traj：在 QFormer token 上构建 Contact Anchor Bridge，使用 trajectory-derived `phase / distance_to_event / approach_direction / waypoint_delta` 辅助监督，并比较 `replace`、`adaln`、`cross_attn` 三种 action expert 注入方式。
- DINOv3 backbone ablation：`InternVLA/model/modules/dino_model/dino.py` 支持 DINOv2 和 Transformers-only DINOv3 ViT backend。默认仍是 DINOv2；DINOv3 作为显式配置消融。
- AnchorVLA-full 设计方向：VGGT-Omega 只作为训练期 geometry teacher 候选，推理期不运行 VGGT-Omega/3D teacher；当前仓库已有 `third_party/vggt-omega` 和本地权重验证记录，但尚未把 teacher loss 接入主训练图。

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
| Anchor Bridge | `InternVLA/model/modules/projector/ContactAnchorBridge.py` | Contact-query Anchor Bridge、anchor 辅助预测头和 masked loss |
| Action Expert | `InternVLA/model/modules/action_model/DiTActionHeader.py`、`InternVLA/model/modules/action_model/DiT_modules/models.py` | DiT diffusion action head、DINO cross-attn、Anchor AdaLN/cross-attn 注入 |
| DINO backbone | `InternVLA/model/modules/dino_model/dino.py` | DINOv2 torch.hub/local hub 和 Transformers DINOv3 ViT wrapper |
| 数据加载 | `InternVLA/dataloader/__init__.py` | 根据 YAML 中的 `dataset_py` 分发到 VLA 或 VLM dataloader |
| VLA 数据 | `InternVLA/dataloader/lerobot_datasets.py`、`InternVLA/dataloader/gr00t_lerobot/` | LeRobot/GR00T 数据、mixture、schema、normalization stats |
| Anchor targets | `InternVLA/dataloader/gr00t_lerobot/anchor_targets.py` | 从单条 trajectory 的 state/action 生成 AnchorVLA 辅助监督 |
| VLM 数据 | `InternVLA/dataloader/vlm_datasets.py`、`InternVLA/dataloader/qwenvl_llavajson/` | Qwen/LLaVA conversation JSON 多模态数据 |
| 训练配置 | `InternVLA/config/training/*.yaml`、`InternVLA/config/training/phase2/` | LIBERO、OXE、自定义数据、sim demo、AnchorVLA-traj 配置；`phase2/` 仅作历史复现 |
| DeepSpeed 配置 | `InternVLA/config/deepseeds/` | accelerate/DeepSpeed zero2/zero3 配置 |
| 训练脚本 | `scripts/run_scripts/` | 常用训练命令封装 |
| AnchorVLA 脚本 | `scripts/anchorvla/` | Anchor target audit、dataloader benchmark、参数统计、smoke/overfit/probe、正式 Slurm 训练 |
| Phase2 历史总结 | `docs/update/phase2_diff_inject.md` | 已完成的 DiT-DINO 条件注入设计、LIBERO-goal 结果和历史复现入口 |
| AnchorVLA-M1 文档 | `docs/AnchorVLA-M1/README.md` | AnchorVLA 当前实现、target schema、Bridge V2、deferred work 和 archive 索引 |
| 设计/计划文档 | `docs/superpowers/specs/`、`docs/superpowers/plans/` | 通过 superpowers 流程形成的规格和实施计划 |
| 操作记录索引 | `docs/operations/README.md` | 不需要每次加载的实验、环境、评测和历史命令细节 |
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
- 训练配置以 YAML 为事实来源。改训练行为时先看 `InternVLA/config/training/`，再看对应 launcher。AnchorVLA 正式实验按“一实验一 YAML + 通用入口”管理；launcher 可以显式覆盖 batch、steps、save interval 等运行参数，但结构参数和关键训练设定必须写回 YAML 或在实验日志中明确记录。Phase2 配置只作为历史复现入口。
- AnchorVLA-traj 当前事实维护在 `docs/AnchorVLA-M1/`；长实验日志、节点/job 细节和历史命令维护在 `docs/operations/`。实现过程中没有写进规范的当前决策、权衡或环境限制应写入 `docs/AnchorVLA-M1/implementation.md`，一次性操作记录写入 `docs/operations/anchorvla_history.md`。
- AnchorVLA dataloader 默认不返回 state/anchor targets；需要在 YAML 的 `datasets.vla_data` 显式设置 `return_state: true` 和 `return_anchor_targets: true`。相关吞吐、target audit、可视化脚本在 `scripts/anchorvla/`，应在计算节点运行。
- AnchorVLA inference 与原 InternVLA-M1 不同：启用 Contact Anchor Bridge 的 checkpoint 推理时需要 policy server/client 传入与训练 schema 一致的 `batch_states` 或 `states`，否则 M1 会 fail fast。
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
│   ├── run_scripts/            # 通用训练、历史 Phase2 训练/评测和 AnchorVLA 启动脚本
│   └── anchorvla/              # AnchorVLA audit、benchmark、smoke、probe、正式 Slurm 脚本
├── docs/
│   ├── AnchorVLA-M1/           # AnchorVLA 当前事实、target schema、Bridge V2、deferred work 和 archive
│   ├── update/                 # precision、model loading、DINOv3 等全局改动说明，以及已完成 Phase2 总结
│   ├── operations/             # 迁出 Memory 的实验/环境/评测/历史命令操作记录
│   └── superpowers/            # 规格和实施计划文档
├── tests/                      # 模型、训练配置、precision、checkpoint loading 等测试；当前被 .gitignore 忽略
├── assets/                     # README 和文档图片
├── playground/                 # 本地数据、预训练模型、checkpoint、demo data 工作区
├── results/                    # LIBERO/SimplerEnv 等实验输出
├── third_party/                # 本地第三方仓库，如 vggt-omega；当前被 .gitignore 忽略
├── pyproject.toml              # 包元信息、black/ruff 配置
├── requirements.txt            # 运行依赖
└── README.md                   # 面向用户的项目总览文档
```


# Memory
- 本机 Codex 已注册 home-local 插件 marketplace：`~/.agents/plugins/marketplace.json`；当前仅默认启用 `superpowers`，`github` 和 `hugging-face` 已停用，插件文件仍在 `~/plugins/`。2026-05-22 已额外将 `~/plugins/superpowers/skills/*` 安装到 `~/.codex/skills/`，重启 Codex 后可被 skill 发现机制加载。
- 长期但非每次必读的环境、模型、LIBERO、SimplerEnv、VGGT 操作记录放在 `docs/operations/README.md`；AnchorVLA 详细执行日志放在 `docs/operations/anchorvla_history.md`，当前实现摘要放在 `docs/AnchorVLA-M1/implementation.md`。AGENTS Memory 只保留跨任务可复用结论。
- 管理节点 `mgmtserver02` 只作为代码阅读、编辑、git、轻量静态检查环境；训练、eval、模型 smoke、dataloader benchmark、数据下载和真实验证都应提交到计算节点。管理节点上的 Python/NumPy/Torch 导入抖动不等价于计算节点训练环境坏，计算节点以 job log 和 exit code 为准。
- `conda env list`/`conda info --envs` 变慢时先排查 `/public` EPC 小文件读阻塞，不要误判为代码问题；避免在管理节点做 broad `find` 或大规模环境扫描，必要时用明确路径或计算节点。
- `internvla-m1` 已受控升级到 `transformers==4.56.0`、`tokenizers==0.22.2`，`numpy==1.26.4` 和 `pyarrow==14.0.1` 保持不变；旧环境备份在 `/public/home/chenglongyan/apps/miniconda3/envs/internvla-m1-backup`。Qwen `AutoProcessor` 必须显式 `use_fast=False` 以保持旧图像处理行为。
- `.gitignore` 忽略 `scripts/*`、`tests/`、`slurm-*.out` 和 `slurm-*.err`；提交 `scripts/anchorvla/` 或测试文件需要 `git add -f`，Slurm 顶层日志不应提交。
- 模型加载优化详情见 `docs/update/model_loading_optimization.md`；核心规则是只在完整 checkpoint 覆盖 Qwen/DINO 时跳过 base 权重，partial reload 缺 key 或覆盖不完整必须 fail fast。
- 训练精度唯一事实来源是 `trainer.mixed_precision`；DeepSpeed launch config 只选 ZeRO/资源策略，入口通过 `Accelerator(mixed_precision=...)` 注入并在 `prepare()` 后校验 DeepSpeed bf16/fp16 状态和主模块 dtype。
- Phase2 DiT-DINO 条件注入实验已完成，后续不再关注 Phase2 实验；唯一总结见 `docs/update/phase2_diff_inject.md`。相关代码能力仍保留：B=`condition_injection: prefix` + `use_dino_cross_attn: true`，C=`condition_injection: adaln` + `use_dino_cross_attn: true`，baseline 默认仍为 `prefix` + `use_dino_cross_attn: false`。
- Phase2 B/C 配置在 `InternVLA/config/training/phase2/`，`scripts/run_scripts/*phase2*` 保留为历史复现入口；不要新增 Phase2 专项实验或文档。
- AnchorVLA-M1 后续计划和进展维护在 `docs/AnchorVLA-M1/`；当前路线是先做 LIBERO 4-suite trajectory-derived anchor supervision 的 `AnchorVLA-traj`，站稳后再加 VGGT-Omega teacher 蒸馏，RoboInter 放到 target schema 稳定后的预训练阶段。
- AnchorVLA trajectory targets 由 `InternVLA/dataloader/gr00t_lerobot/anchor_targets.py` 定义；dataloader 默认不返回，需在 `datasets.vla_data` 中显式设置 `return_state: true` 和 `return_anchor_targets: true`。target event 优先用 `action.gripper` binary change，不能用 `state.gripper` 微分；phase/distance/approach loss 必须使用 valid mask。
- LIBERO dataset `observation.state` metadata 是 `[x,y,z,axis_angle1,axis_angle2,axis_angle3,gripper,gripper]`；eval 拼接 `robot0_eef_pos + quat2axisangle(robot0_eef_quat) + robot0_gripper_qpos`，语义顺序一致。`Libero4in1DataConfig` 的 `roll/pitch/yaw/pad` 是统一 state layout 的索引 alias，不代表做过 axis-angle 到 Euler 的转换；`state.pad` 实际索引第一个 gripper qpos，不是训练 padding。
- InternVLA-M1 当前 action path 每个 checkpoint 固定 `action_dim`，没有 OpenPI/GR00T 式 action-channel padding 或 masked diffusion loss；未来多 embodiment 训练需要 canonical state/action padding、`state_mask/action_mask`、masked loss 和 robot-specific adapters。设计记录在 `docs/AnchorVLA-M1/future_canonical_padding.md`，当前 AnchorVLA-traj 不接入。
- AnchorVLA-traj 正式配置是 `InternVLA/config/training/anchorvla_traj_libero_4suite.yaml` 和三个 V2 变体 YAML：使用 `libero_anchor_4suite`，返回 `state/anchor_targets`，启用 Contact Anchor Bridge，`freeze_modules: ''`；不保留单独 frozen 正式配置。
- AnchorVLA Bridge V2 使用 QFormer-token-only contact queries，并比较 `replace`、`adaln`、`cross_attn` 三个严格注入变体；Bridge 容量目标约为 DiT action expert 参数量的 40%，实现后必须记录 `contact_anchor_bridge params / action_model params`。`cross_attn` 正式配置采用错层注入：DINO cross-attn 在偶数层，Anchor cross-attn 在奇数层。
- `playground/Pretrained_models/InternVLA-M1` 是 HuggingFace `Qwen2_5_VLForConditionalGeneration` 格式的 VLM-only base；`model.safetensors.index.json` 只有 `model.*` 和 `visual.*`，没有 `layer_qformer`、`action_model`、`dino_encoder` 或 `contact_anchor_bridge`。
- DINOv3 backend 是 Transformers-only，默认仍为 DINOv2；DINOv3 wrapper 只返回 patch tokens，不把 CLS/register tokens 传给 QFormer/Anchor/DiT。DINOv3 ViT-L/16 本地权重在 `playground/Pretrained_models/dinov3-vitl16-pretrain-lvd1689m`；正式训练不应依赖运行时在线 HF 下载。Transformers DINOv3 的 zero-sized 参数必须保持 non-trainable，optimizer param groups 也要过滤 zero-sized 参数。
- AnchorVLA 正式消融预设：`contact_anchor_bridge.anchor_loss_weight=0.5`，`gradient_accumulation_steps=1`；4 卡每卡 batch 32 时 global batch 为 128，学习率先保持 `2.5e-5`。两实验一节点时每个实验单独 `--gres=gpu:4`，不要用 `--exclusive`，也不要在第二个 job 内手动设置 `CUDA_VISIBLE_DEVICES=4,5,6,7`；Slurm cgroup 内部会映射逻辑 `0,1,2,3`。
- LIBERO-Pro 已作为 AnchorVLA eval-only 泛化测试接入 `examples/LIBERO/`；不要把 LIBERO-Pro 混入训练集。评测复用 policy server，AnchorVLA checkpoint 必须让 eval client 传入与训练一致的 robot state schema，并使用 checkpoint 对应 action unnormalization stats。
- AnchorVLA LIBERO-Pro 正式评测默认使用 suite-group Slurm array：每个 task 跑一个 `(checkpoint, suite_group)`，1 GPU + 足够 CPU/内存，`EVAL_CLIENT=batched`、`PARALLEL_ENVS=50`、`ENV_STEP_MODE=multiprocess`、`ENV_WORKERS=50`。同一物理节点不要同时堆多个 `p50,w50` eval；优先用 `examples/LIBERO/anchorvla_node_aware_submit.py` 分波提交，并用端口偏移避免同节点冲突。
- AnchorVLA LIBERO-Pro 大规模 eval 使用 `examples/LIBERO/anchorvla_eval_supervisor.py` + `anchorvla_eval_watchdog.py` 处理 failed/stalled unit；900s 无首个结果再判定 stall，完整性以 `unit_root/<suite_group>/<suite>/task_*/eval_results.json` 为准。历史坏/需避开的节点包括 `server63,server45,server24,server35,server33,server40`；启动前用 `nvidia-smi -L` 和显存 query 做轻量健康检查。
- AnchorVLA LIBERO-Pro replace/replace_dinov3 eval 结果已整理到 `results/libero_pro/pretrained_libero_pro_matched_b50_split_20260524_212115_24c/leaderboard_combined_official.md`：`avla_replace` 30k-100k 全部完成，`avla_replace_dinov3` 完成 30k-70k，80k/90k 为用户确认后停止的 partial 结果。
- AnchorVLA-full 后续几何 teacher 统一按最新 VGGT-Omega 设计，不再按原 VGGT 作为主 teacher；VGGT-Omega 只用于训练期监督 Bridge，推理期不运行 VGGT-Omega/3D teacher。VGGT-Omega-1B-512 权重在 `playground/Pretrained_models/VGGT-Omega/vggt_omega_1b_512.pt`，SHA256 `c02da418b18bb01d0392598d3f6147366bcde1bb70fd08a5e3bf7925b0667934`；第一版 teacher loss 优先用 register-token latent distillation。
- LIBERO-Pro `libero_10_object task0` 的 `env.step -> robosuite camera_rgb -> sim.render -> read_pixels -> mujoco.mjr_readPixels` native abort 更可能是 MuJoCo/OpenGL/EGL/GLX、`MUJOCO_EGL_DEVICE_ID`、PyOpenGL 或多进程离屏渲染问题，不应先假设是 BDDL/init/asset 缺失；先按渲染后端和 EGL 设备映射做最小复现实验。
- 只有在用户明确要求并划清范围时，其他 agent 才可在新 worktree 中并行开发 AnchorVLA 模型结构或 LIBERO-Pro eval adapter；默认仍不得擅自创建 worktree。并行任务必须避免多个 agent 同时改同一批文件。
- RoboInter-Data 大规模下载不要让 HuggingFace `--local-dir` 直接写 `/public` 公共盘；实测会触发 `OSError: [Errno 37] No locks available`。使用计算节点私有 `/tmp/$USER/...` 作为 `HF_HOME/cache/local-dir` 暂存，单文件完成和 size 校验后再 `rsync` 到 `playground/Datasets/RoboInter-Data/`，并清理 tmp。`scripts/anchorvla/slurm_download_robointer_tmp_then_sync.sbatch` 是当前可续跑入口，默认使用 `HF_ENDPOINT=https://hf-mirror.com`。
