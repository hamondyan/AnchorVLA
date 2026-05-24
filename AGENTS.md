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
| AnchorVLA-M1 计划 | `docs/AnchorVLA-M1/` | AnchorVLA-M1 原始 idea、实施计划、后续 target schema 和实验结论 |
| 操作记录索引 | `docs/operations/README.md` | 不需要每次加载的实验、环境、评测细节 |
| 策略服务 | `deployment/model_server/server_policy_M1.py` | 加载 checkpoint 并提供 WebSocket policy server |
| LIBERO 评测 | `examples/LIBERO/README.md`、`examples/LIBERO/eval_libero.py` | LIBERO suite 评测和结果汇总 |
| SimplerEnv 评测 | `examples/SimplerEnv/README.md`、`examples/SimplerEnv/run_eval.py` | SimplerEnv/Google Robot/WidowX 评测 |
| 实机部署 | `examples/real_robot/README.md` | RealSense + inference server + robot controller 流程 |

## 工作约定

- 默认从仓库根目录运行命令，Python 包名是 `InternVLA`，安装方式参考 `README.md` 中的 `pip install -e .`(当前已安装对应虚拟环境, 可以使用`conda activate internvla-m1`激活使用)。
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


# Memory
- 本机 Codex 已注册 home-local 插件 marketplace：`~/.agents/plugins/marketplace.json`；当前仅默认启用 `superpowers`，`github` 和 `hugging-face` 已停用，插件文件仍在 `~/plugins/`。2026-05-22 已额外将 `~/plugins/superpowers/skills/*` 安装到 `~/.codex/skills/`，重启 Codex 后可被 skill 发现机制加载。
- 长期但非每次必读的环境、模型、LIBERO、SimplerEnv、VGGT 操作记录已迁到 `docs/operations/README.md`；需要历史细节时先查该索引。
- Phase2 DiT-DINO 条件注入设计见 `docs/update/phase2_diff_inject.md`；实现计划见 `docs/superpowers/plans/2026-05-03-phase2-dit-dino-cross-attn.md`。B=`condition_injection: prefix` + `use_dino_cross_attn: true`，C=`condition_injection: adaln` + `use_dino_cross_attn: true`，baseline 默认仍为 `prefix` + `use_dino_cross_attn: false`。
- Phase2 LIBERO 正式训练按“一实验一 YAML + 通用 sh 入口”管理：B/C 配置在 `InternVLA/config/training/phase2/`，`scripts/run_scripts/run_libero_train.sh` 只负责资源/路径/run_id，默认不覆盖结构参数或训练超参；临时 smoke 才用环境变量显式 override。
- 模型加载优化详情见 `docs/update/model_loading_optimization.md`；核心规则是用 `CheckpointLoadPlan` 只在完整 checkpoint 覆盖 Qwen/DINO 时跳过 base 权重，partial reload 缺 key 或覆盖不完整必须 fail fast。
- 训练精度唯一事实来源是 `trainer.mixed_precision`；DeepSpeed launch config 只选 ZeRO/资源策略，入口通过 `Accelerator(mixed_precision=...)` 注入并在 `prepare()` 后校验 DeepSpeed bf16/fp16 状态和主模块 dtype。
- `conda env list`/`conda info --envs` 变慢时先排查 `/public` EPC 小文件读阻塞，不要误判为 Phase2 代码问题；2026-05-18 观察到 `/public/home/chenglongyan/apps/miniconda3` 的 base conda 在读取 `menuinst` pycache 和 `*.dist-info/entry_points.txt` 时进入 `epc_proc_wait_request`，建议重建/迁移 conda 前缀或在计算节点本地化环境后再训练。
- 2026-05-19 在 `server55` 2 卡 H200 上验证：节点无 `eth0`，NCCL 不指定网卡或指定 `NCCL_SOCKET_IFNAME=bond0` 均可正常 2 进程 barrier；`NCCL_SOCKET_IFNAME=eth0` 会报 `Bootstrap : no socket interface found`。`libero_goal_B_prefix_dino_xattn` 2 卡 DeepSpeed smoke（batch=1, max_steps=1）可跑通。
- Phase2 LIBERO 4 卡正式训练可用 `scripts/run_scripts/slurm_phase2_libero_4gpu.sbatch` 提交；默认 ZeRO-1、batch size 40、gradient accumulation 1、wandb online，日志写到 `playground/Checkpoints/<RUN_ID>/train_<SLURM_JOB_ID>.txt`，B/C 并行时用 `--export=ALL,EXPERIMENT=B|C,JOB_NAME=...`。
- 2026-05-21 Phase2 LIBERO-goal ckpt 并行评测排查：用户在 `server34` 按 README 手动启动两个 B server/client（GPU0、不同 port、50 trials）可正常超过自动脚本失败位置；自动 runner 失败的主要可疑点是强制设置了 `MUJOCO_GL=egl`、`PYOPENGL_PLATFORM=egl`、`MUJOCO_EGL_DEVICE_ID`，以及 TCP 端口探测。后续自动评测应保持 README 风格，不显式设置 MuJoCo/EGL 环境，让 client 自行等待 server。
- 2026-05-21 在 `server34` 额外验证：`CUDA_VISIBLE_DEVICES=1`、不设置 `MUJOCO_GL/PYOPENGL_PLATFORM/MUJOCO_EGL_DEVICE_ID` 时，B `steps_30000` 的 LIBERO-goal smoke（5 trials/task，共 50 episodes）完整跑完，结果 47/50；说明 MuJoCo/EGL 不是只能跑 GPU0，之前自动脚本 abort 更可能来自显式 EGL 环境变量或端口探测流程。
- Phase2 LIBERO-goal 正式 ckpt 评测必须用 10 tasks * `num_trials_per_task` 判断完整性；`eval_results.json` 会按 task 阶段性落盘，少于 500 episodes 的文件是 partial，不能当最终结果。自动并行脚本启动 client 前应等待 server 日志出现 `server running`/`server listening`，避免 server 正在加载时 WebSocket 握手得到 invalid HTTP response。
- 2026-05-22 Phase2 LIBERO-goal C `steps_90000/100000` 在 `server31` 出现 server ready 后 client early native abort；排除该节点后在 `server44` 串行 1-GPU 重跑完整通过。遇到这类 server 正常、client rollout 前几集 native abort 时，优先换节点重跑，不要先改评测逻辑。
- AnchorVLA-M1 后续计划和进展维护在 `docs/AnchorVLA-M1/`；当前路线是先做 LIBERO 4-suite trajectory-derived anchor supervision 的 `AnchorVLA-traj`，站稳后再加 VGGT 蒸馏，RoboInter 放到 target schema 稳定后的预训练阶段。
- AnchorVLA trajectory targets 由 `InternVLA/dataloader/gr00t_lerobot/anchor_targets.py` 定义；dataloader 默认不返回，需在 `datasets.vla_data` 中显式设置 `return_anchor_targets: true`，吞吐测试用 `scripts/anchorvla/benchmark_lerobot_dataloader.py` 且应在计算节点运行。
- 2026-05-21 在 `server44` 测得 `libero_anchor_4suite` dataloader warm-cache 吞吐：baseline 231.0 samples/s，`return_state + return_anchor_targets` 222.8 samples/s，anchor target 提取约 3.6% 开销。
- 2026-05-21 AnchorVLA target audit 发现不能用 `state.gripper` 微分定义 event；应优先用 `action.gripper` binary change。`libero_goal` 有 76/428 no-event episodes，phase/distance/approach loss 必须使用 valid mask，详见 `docs/AnchorVLA-M1/target_audit_2026-05-21.md`。
- AnchorVLA-traj 正式配置是 `InternVLA/config/training/anchorvla_traj_libero_4suite.yaml`：使用 `libero_anchor_4suite`，返回 `state/anchor_targets`，启用 Contact Anchor Bridge，`freeze_modules: ''`；不保留单独 frozen 正式配置。
- 2026-05-21 AnchorVLA-traj 1-step smoke job `78278` 已在 `server34` 跑通 forward/loss/backward/save；日志在 `playground/Checkpoints/anchorvla_traj_smoke_78278/smoke.log`。训练完成后 DeepSpeed Triton atexit 有非致命 `FileNotFoundError` 警告。
- 2026-05-22 LIBERO dataset `observation.state` metadata 是 `[x,y,z,axis_angle1,axis_angle2,axis_angle3,gripper,gripper]`；eval 代码拼接 `robot0_eef_pos + quat2axisangle(robot0_eef_quat) + robot0_gripper_qpos`，语义顺序一致。`Libero4in1DataConfig` 的 `roll/pitch/yaw/pad` 是统一 state layout 的索引 alias，不代表做过 axis-angle 到 Euler 的转换；语义解释以 `info.json` metadata 为准。Anchor target 可视化见 `docs/AnchorVLA-M1/state_target_visualization_2026-05-22.md`。
- LIBERO `state.pad` 不会在 dataloader 或 Contact Anchor Bridge 中被跳过；它索引 `observation.state[6]`，即第一个 gripper qpos，`state.gripper` 索引第二个 gripper qpos。名字主要是为了 `modality.json` 子 key 唯一，不是训练 padding。
- InternVLA-M1 当前 action path 每个 checkpoint 固定 `action_dim`，没有 OpenPI/GR00T 式 action-channel padding 或 masked diffusion loss；未来多 embodiment 训练需要 canonical state/action padding、`state_mask/action_mask`、masked loss 和 robot-specific adapters。设计记录在 `docs/AnchorVLA-M1/future_canonical_padding.md`，LIBERO-only AnchorVLA-traj 第一阶段暂不接入。
- 2026-05-22 AnchorVLA-traj 50-step random-sample probe job `78823` 已在 `server21` 完成并保存 `playground/Checkpoints/anchorvla_traj_probe_78823/final_model`；它只证明训练 loop 和 valid-mask 路径稳定，不证明 overfit。下一步用 `datasets.vla_data.debug_fixed_sample` / `scripts/anchorvla/slurm_overfit_anchorvla_traj_single_sample.sh` 做单样本 overfit。
- 2026-05-22 AnchorVLA-traj 单样本 overfit job `78828` 已在 `server31` 跑通；固定 `libero_goal` `trajectory_id=0, base_index=0`，`anchor_loss` 从 step10 `0.1176` 降到 step300 `2.16e-4`，`action_dit_loss` 从 `1.1105` 降到 `0.1448`。下一步可以进入小规模多样本/单 suite 训练，而不是继续调 auxiliary heads。
- 2026-05-22 AnchorVLA-traj 4-suite random-sampling probe job `78841` 已在 `server31` 跑通；`DATA_MIX=libero_anchor_4suite`、batch size 1、200 steps，混合采样/forward/backward/final save 均正常。该结果是稳定性检查，不是收敛结论；下一步可启动正式 4-suite 训练。
- 2026-05-22 AnchorVLA 下一步架构方向：把简单 Anchor Bridge 升级为 contact-query bridge，并比较三种注入方式：Anchor-Replace、Anchor-AdaLN、Anchor-CrossAttn；设计见 `docs/AnchorVLA-M1/anchor_injection_variants.md`。旧 smoke/probe 是 frozen 配置下的代码路径检查，正式对比需 no-freeze 重跑。
- AnchorVLA 主线 Anchor Bridge 容量目标约为 DiT action expert 参数量的 40%；实现后必须打印/记录 `contact_anchor_bridge params / action_model params`，不要只按 YAML 猜测。
- 2026-05-22 AnchorVLA 后续要接入 LIBERO-Pro 作为 `libero_anchor_4suite` 训练 checkpoint 的 eval-only 泛化测试；先不要把 LIBERO-Pro 混入训练集。接入时复用 policy server，确保 eval client 传入与训练一致的 robot state schema，并使用 checkpoint 对应 action unnormalization stats。
- 用户已明确允许后续其他 agent 在新 worktree 中并行开发 AnchorVLA 模型结构或 LIBERO-Pro eval adapter；并行任务必须写入范围清晰，避免多个 agent 同时改同一批文件。
- `.gitignore` 忽略 `scripts/*`；若要提交 `scripts/anchorvla/` 下的 Slurm/诊断脚本，需要 `git add -f`。
- `.gitignore` 也忽略 `tests/`；若要提交测试文件改动，需要对具体测试文件使用 `git add -f`。
- Slurm 顶层日志通过 `.gitignore` 的 `slurm-*.out` 和 `slurm-*.err` 忽略，不应提交。
- 2026-05-22 AnchorVLA Bridge V2 使用 QFormer-token-only contact queries，并比较三个严格注入变体 `replace`、`adaln`、`cross_attn`；配置在 `InternVLA/config/training/anchorvla_traj_libero_4suite_*.yaml`，bridge/action 参数比例记录在 `docs/AnchorVLA-M1/implementation_notes.md`。
- 2026-05-22 管理节点 `mgmtserver02` 只作为代码阅读、编辑、git、轻量静态检查环境；训练、eval、模型 smoke、dataloader benchmark 和真实验证都应提交到计算节点。Codex 在管理节点直接跑本地单测可能遇到 Python/NumPy/Torch 导入抖动，这不等价于计算节点训练环境坏；计算节点仍需以 job log 和 exit code 为准。
- 2026-05-22 `playground/Pretrained_models/InternVLA-M1` 是 HuggingFace `Qwen2_5_VLForConditionalGeneration` 格式的 VLM-only base；`model.safetensors.index.json` 只有 `model.*` 和 `visual.*`，没有 `layer_qformer`、`action_model`、`dino_encoder` 或 `contact_anchor_bridge`。用它作为 `framework.qwenvl.base_vlm` 不会加载官方 DINO/action 分布。
- 2026-05-22 AnchorVLA Bridge V2 `cross_attn` 正式配置使用错层 DiT context 注入：DINO cross-attn 在偶数层从 0 开始，Anchor cross-attn 在奇数层从 1 开始；旧 job `78973` 是同层双注入 smoke，新的错层 smoke 是 job `79019`。
- 2026-05-23 `internvla-m1` 已受控升级到 `transformers==4.56.0`、`tokenizers==0.22.2`，`numpy==1.26.4` 和 `pyarrow==14.0.1` 保持不变；旧环境备份在 `/public/home/chenglongyan/apps/miniconda3/envs/internvla-m1-backup`，其中 Transformers/Tokenizers 仍为 4.52.3/0.21.4。Qwen `AutoProcessor` 必须显式 `use_fast=False` 以保持旧图像处理行为。若升级后 Accelerate 报 `metadata.version("transformers")` 不是字符串，先查是否残留缺 `METADATA` 的旧 `transformers-*.dist-info`。
- 2026-05-24 DINOv3 backend 是 Transformers-only，默认仍为 DINOv2；DINOv3 wrapper 只返回 patch tokens，不把 CLS/register tokens 传给 QFormer/Anchor/DiT。`framework.dino.load_pretrained` 默认 true；无本地 HF 权重时可设 false 做结构 smoke。Transformers DINOv3 的零尺寸 register token 参数必须保持 non-trainable，optimizer param groups 也要过滤 zero-sized 参数，否则 DeepSpeed ZeRO 会在 fp32/fp16 参数 linkage 阶段断言失败。`dinov3_vitl16` 无权重配置需使用真实 ViT-L/16 元数据：hidden 1024、24 layers、16 heads、MLP 4096、4 register tokens；结构 smoke job `80105` 已在 `server46` 通过。
- 2026-05-24 计算节点无法直接访问 HF/hf-mirror 下载 DINOv3，但 ModelScope raw endpoint 可用；DINOv3 ViT-L/16 真实权重已下载到 `playground/Pretrained_models/dinov3-vitl16-pretrain-lvd1689m` 并通过 SHA256 校验。真实权重验证：下载/shape job `80129` 输出 `(2,256,1024)`，1-step smoke `80133`、50-step fixed-sample overfit `80145`、4-suite 20-step probe `80150` 均 `0:0`；详见 `docs/AnchorVLA-M1/implementation.md`。
- 2026-05-24 AnchorVLA V2 replace 单卡 batch size 36 训练 probe job `80867` 在 DINOv2 forward 第 2 step CUDA OOM，140GB GPU 仅剩 53MiB，属于模型激活/GPU 内存上限而非 dataloader/cache 问题。LIBERO 4-suite 当前 1693 episodes / 273465 steps；anchor target cache numpy payload 估算约 15.1MiB/worker，8 workers 约 121MiB 加 Python overhead，cache 按 episode 有界，不会随训练步数无限增长。
- 2026-05-24 AnchorVLA V2 replace 双卡 ZeRO-2 global batch 36 probe job `80879` 在 `server14` 通过：`zero2_bf16.yaml`、2 processes、每卡 batch 18、global batch 36、20 steps、exit `0:0`。说明 batch 36 需要按 GPU 拆分；每卡 batch 36 仍会遇到单卡激活显存瓶颈。
- 2026-05-24 AnchorVLA V2 replace 双卡 ZeRO-2 global batch 36 显存采样 job `80897` 在 `server63` 通过，`nvidia-smi` 1s 采样峰值为 GPU0 `100249MiB/143771MiB`、GPU1 `100261MiB/143771MiB`；每张 H200 约 100.3GiB，占 69.7%，剩余约 43GiB。
- 2026-05-24 AnchorVLA V2 replace 双卡 ZeRO-2 每卡 batch 36 / global batch 72 probe job `80909` 在 `server63` 通过 3 steps，峰值 GPU0 `142057MiB/143771MiB`、GPU1 `142067MiB/143771MiB`；每卡只剩约 1.7GiB，不建议作为正式训练默认，除非进一步降低显存或接受节点差异/OOM 风险。
- 2026-05-24 AnchorVLA 正式消融预设：`contact_anchor_bridge.anchor_loss_weight=0.5`，`gradient_accumulation_steps=1`；4 卡每卡 batch 32 时 global batch 为 128，学习率先保持 `2.5e-5`。训练 job 不应依赖运行时在线 HF 下载；可使用预填 HF cache 或显式本地权重目录。
- 2026-05-24 AnchorVLA 四个正式消融的 4 卡 batch32 smoke 已通过：job `81107` replace、`81108` adaln、`81109` cross_attn、`81110` replace_dinov3 均 `0:0`，日志确认 total batch 128、3 个 optimizer steps 和 `anchor_weighted_loss`。在本集群上 `--exclusive` 可能暴露整节点 8 卡；正式 AnchorVLA 4 卡训练 launcher 必须内部设置 `CUDA_VISIBLE_DEVICES=0,1,2,3`，否则 `run_libero_train.sh` 会启动 8 进程。
- 2026-05-24 AnchorVLA 正式消融最终改为两实验一节点：不要用 `--exclusive`，每个实验单独 `--gres=gpu:4`。Slurm cgroup 会让每个 4 卡 job 内部都看到逻辑 `CUDA_VISIBLE_DEVICES=0,1,2,3`，但物理 PCI bus id 不同；不要手动给第二个 job 设置 `4,5,6,7`。最终运行 job：`81220` replace + `81221` adaln on `server33`，`81222` cross_attn + `81223` replace_dinov3 on `server26`，均已到 step10 且 total batch 128。
