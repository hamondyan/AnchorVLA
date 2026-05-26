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
- LIBERO-Pro eval-only 适配使用外部 `LIBERO_HOME` checkout；AnchorVLA 通过 `examples/LIBERO/suite_config.py` 和 `scripts/run_scripts/run_libero_pro_eval_matrix.sh` 管理 4 suite x 5 perturbation 评测矩阵。除非另行采集并转换 action trajectory demos，否则不要把 LIBERO-Pro 混入训练。
- 2026-05-22 LIBERO-Pro packaged 资源只覆盖 `lan/object/swap/task` 16 个 suite；`env` perturbation 在官方代码中注册但未随 HF dataset 打包 bddl/init 文件，后续要接 `env` 需接入官方动态生成流程。LIBERO-Pro Goal ckpt + `libero_goal_lan` task 0 smoke：`server45` 1 trial 成功 `1/1`；`server04/server05/server45` 的 5-trial 或 10-task run 会在第 4 个 rollout 附近 native abort。faulthandler 证明 abort 在 client `env.step(delta_action)` 后 robosuite `read_pixels` 渲染路径，dummy env probe 不复现，动作 finite；原始 `libero_goal` 在 `server05` 也复现，说明不是 LIBERO-Pro adapter 本身。`server05` 补 `MUJOCO_EGL_DEVICE_ID=0` 仍在第 4 个 episode abort（job `79076`）；相同 `libero_goal_lan` task0 5 trials 在 `server34` 完整通过 `5/5`（job `79054`）。后续正式评测优先用 `server34/server44`，避开已复现 abort 的节点；评测脚本默认 `HF_HUB_OFFLINE=1`/`TRANSFORMERS_OFFLINE=1`，避免无外网节点模型加载阶段反复 HF HEAD retry。
- 2026-05-23 新增 LIBERO batched eval client：`examples/LIBERO/eval_libero_batched.py` + `EVAL_CLIENT=batched`/`PARALLEL_ENVS`。设计粒度是单 task shard 内多 env 并行，先不跨 task 动态调度；`server10` job `79987` 验证 `libero_goal_lan` task0、`PARALLEL_ENVS=2`、2 trials 端到端完成，结果 `2/2`。后续压测按 `B=4/8/16/32/50` 递增，主要观察 MuJoCo/EGL `read_pixels` 稳定性和显存。
- 2026-05-24 LIBERO batched eval 在 `server34` 递增压测通过：Goal ckpt + `libero_goal_lan` task0 + 50 trials，`PARALLEL_ENVS=4/8/16/32/50` 分别对应 jobs `80024/80042/80062/80106/80114`，全部 `COMPLETED 0:0` 且结果均 `50/50`，未复现 `read_pixels` abort。含加载总时长约 `8:46/7:32/7:21/6:56/6:39`；该 task 上 B=50 可作为 task-shard 默认起点，但其它 suite/task 仍需至少抽样验证。
- 2026-05-24 用户决定放弃跨 task 并行/B=250 路线，LIBERO-Pro 后续默认只保留单 task shard 内 `PARALLEL_ENVS=50`。B=250 probe job `81474` 在取消前已创建 250 env slots 并触发 server batched 请求，但 client RSS 约 149GB、单卡总显存约 121.5GB/143.8GB，未产出 `eval_results.json`，不能视为通过。
- 2026-05-24 Long ckpt + official LIBERO-Pro `libero_10_lan` task0 在 `server57` 用 `EVAL_CLIENT=batched`、`PARALLEL_ENVS=50`、50 trials 跑通：job `81550` `COMPLETED 0:0`，结果 `48/50`，耗时 `13:33`，batch rollout 约 `9:20`；说明此前 Long 在 full matrix 早期断掉不是 B=50 的必然问题。
- 2026-05-24 LIBERO-Pro `env` 官方动态生成路径验证：官方 `perturbation.create_env()` 需要传 `task_suite_name`，不是 `benchmark_name`；实际输出目录是 `<base_suite>_temp`，而 single-perturbation README 分支会切到 `<base_suite>_env`，因此当前 registry 下需把生成的 `libero_goal_temp` bddl/init 复制为 `libero_goal_env` 后再跑。`server34` job `80876` 生成 `libero_goal` env bddl/init，log 确认 10 个任务均 `main_table -> living_room_table`，每任务 50 init states；`libero_goal_env` task0 smoke job `80882` 用 Goal ckpt + `EVAL_CLIENT=batched` + `PARALLEL_ENVS=2` 完成 2 episodes，结果 `0/2`，无 native abort。CPU 分区生成会触发 `EGL_BAD_DISPLAY`，env init 生成必须在有 GPU/EGL 的计算节点运行。
- 2026-05-24 其余 LIBERO-Pro `env` suite 已在 `server63` job `80901` 生成并通过 registry 校验：`libero_spatial_env`、`libero_object_env`、`libero_10_env` 均为 10 bddl + 10 init 文件，task0 各 50 init states。task0 smoke 使用对应官方 ckpt、`EVAL_CLIENT=batched`、`PARALLEL_ENVS=2`、2 trials 全部 `COMPLETED 0:0`：spatial job `80975` 得 `1/2`，object job `80977` 得 `0/2`，long/libero_10 job `80976` 得 `2/2`；说明四个原始 suite 的 `env` perturbation 现已可跑通 smoke。
- LIBERO-Pro 安装、packaged 资源准备、`env` 动态生成、batched smoke/full matrix 命令和已知坑已整理到 `examples/LIBERO/libero_pro.md`；其他机器复现优先看该 runbook。
- LIBERO-Pro 四个官方预训练 ckpt 的正式评测使用 matched runner：`scripts/run_scripts/slurm_libero_pro_matched_pretrained_matrix.sbatch` 调 `run_libero_pro_matched_pretrained_matrix.sh`，映射为 Goal->`libero_goal_*`、Spatial->`libero_spatial_*`、Object->`libero_object_*`、Long->`libero_10_*`，默认 `TASK_SHARD_IDS=0..9`、`NUM_TRIALS_PER_TASK=50`、`PARALLEL_ENVS=50`，总量 10000 episodes，并生成 task/suite 两级 summary。
- 2026-05-24 LIBERO-Pro 必须使用官方 `Zxy-MLlab/LIBERO-PRO` checkout；旧 `/workspace/LIBERO-PRO` 实际是 base LIBERO remote，即使复制 AnchorVLA registry，也会在 `*_object` suite env creation 时缺 `yellow_cabinet`、`black_bowl`、`bigger_alphabet_soup` 等自定义物体。当前官方探针 checkout 为 `/public/home/chenglongyan/workspace/LIBERO-PRO-official-probe`，运行时显式设置 `LIBERO_HOME` 和 `LIBERO_CONFIG_PATH` 指向它。
- 2026-05-24 官方 LIBERO-Pro checkout + matched pretrained runner 的 1-GPU 顺序 task0 presmoke job `81305` 已在 `server63` 完成 `0:0`：20/20 个 `4 ckpt x 5 perturbation` 小项均生成 `eval_results.json`，每项 2 episodes，总 40 episodes；summary 在 `results/libero_pro/pretrained_libero_pro_seq_presmoke_official/summary_tasks.{json,csv}`。这证明完整 LIBERO-Pro 评测矩阵接入可用；成功率只是 task0 小样本 sanity，不作为最终指标。
- 2026-05-25 官方 LIBERO-Pro checkout + matched pretrained runner 的四 ckpt 全矩阵 B=50 split 评测已完成：jobs `81639/81640/81641/81642` 均 `COMPLETED 0:0`，共 `200/200` task shards、`10000/10000` episodes，overall `4091/10000=0.4091`；summary 在 `results/libero_pro/pretrained_libero_pro_matched_b50_split_20260524_212115_24c/summary_split_*.{json,csv}`，耗时最长为 Long `07:18:58` 且未复现 abort。
- 2026-05-25 LIBERO-Pro leaderboard 按官方 README 当前表头整理：suite 顺序为 `LIBERO-Goal/Spatial/10/Object`，每 suite 五列 `Obj/Pos/Sem/Task/Env`，映射 `object/swap/lan/task/env`，总分为 10000 episodes 微平均；输出为 `results/libero_pro/pretrained_libero_pro_matched_b50_split_20260524_212115_24c/leaderboard_official_format.{md,csv,json}`。
- 2026-05-25 已把 LIBERO-Pro README 自带 leaderboard 行并入 AnchorVLA 本次结果，输出 `leaderboard_combined_official.{md,csv,json}`；官方 6 行为 `OpenVLA/Pi0/Pi0.5/Molmoact/NORA/x-VLA`，`InternVLA-M1` 行总分显示 `0.41`，精确值仍为 `4091/10000=0.4091`。
- 2026-05-25 AnchorVLA V2 ckpt 接 LIBERO-Pro eval 时，需先同步 V2 ContactAnchorBridge/DINOv3/Qwen loading 代码，否则 `steps_30000` strict load 会缺 `contact_anchor_bridge.encoder.layers.*` 并出现旧 bridge unexpected keys；eval worktree commit `303970a` 已修复。`anchorvla_replace@30k` 的 LIBERO-Pro smoke：goal/spatial/object task0 x2 和 `libero_10_lan` x2 可完成；`libero_10_object` 在 `PARALLEL_ENVS=1`、2 trials 于 `server32` job `82834` 完成，结果 `0/2`。
- 2026-05-25 `libero_10_object task0` 当前不是 AnchorVLA-only 问题：在 eval worktree commit `9d7484b`/`303970a` 上，官方 `InternVLA-M1-LIBERO-Long` ckpt 也可稳定复现 native abort。B=50 job `82895`、B=10 job `82942`、B=1 jobs `82952/82964` 均在 rollout loop 约 409、`env.step(delta_action)` 内 robosuite/MuJoCo `read_pixels -> render -> camera_rgb` 触发 `Fatal Python error: Aborted`；server 推理在此之前正常，显存/RSS 不构成瓶颈，且 `server54` 与 `server32` 都复现。正式 AnchorVLA LIBERO-Pro 评测前需先解决/规避该 long-object 渲染崩溃；不要把它判为 AnchorVLA 模型失败。
- 2026-05-25 LIBERO-Pro `libero_10_object task0` 进一步排查：官方 Long ckpt 在 `server34` 用 `PARALLEL_ENVS=1`、1 trial 完整跑完，action trace finite；同配置在 `server18` 的 `env.step` 每 8 步 action chunk 边界出现约 19s 级卡顿，显式 `MUJOCO_EGL_DEVICE_ID=0` 仍不改善。结论是该问题更像节点/GL 同步路径差异而非资产或模型动作本身；大规模评测应排除已复现慢/abort 的 `server04/server05/server07/server18/server32/server45/server54`，并优先使用 `server21/server30/server34/server44/server57/server63` 等已通过节点。
- 2026-05-25 `run_libero_pro_anchorvla_full_matrix.sh` 已修正 worker GPU 绑定：4-GPU Slurm 作业内按原始 `CUDA_VISIBLE_DEVICES` 列表切分给四个 suite-group worker，并在 worker 中 `unset GPU_ID`，让底层 runner 继承单卡 CVD；不要再在该路径里强行把 `GPU_ID=0/1/2/3` 当作物理卡号。
- 2026-05-26 LIBERO batched eval 新增 `--args.env-step-mode multiprocess --args.env-workers N`，主进程保留 WebSocket policy batching，worker 进程并行 LIBERO env step/render；在 `server02` Long ckpt + `libero_10_object` task0 验证 `p=5,w=2`、`p=5,w=5`、`p=50,w=10` 均完整跑通，`p50,w10` 为 50/50 episodes、50 个 `(520,7)` finite action traces，wall time `452.8s`，比旧 serial-env batched p50 `989.6s` 约 2.18x 快。
- 2026-05-26 同节点同任务继续验证 `p=50,w=20`：干净 GPU0 run 50/50 episodes、50 个 `(520,7)` finite traces，wall time `364.0s`，比 serial-env p50 `989.6s` 快约 2.72x，比 `w=10` 的 `452.8s` 快约 1.24x；`w=20` 仍需 3 波 worker，`infer_calls=1560`、`infer_seconds=102.1s`，GPU0 平均利用率约 19.5%，20 个 env worker 总 RSS 峰值约 56.8GiB，主要瓶颈是 MuJoCo/robosuite step-render、单 policy server 请求同步和 worker 波数，而不是 GPU 显存或纯模型推理。
- 2026-05-26 同节点同任务验证 `p=50,w=50`：50/50 episodes 完整完成，wall time `211.7s`，`infer_calls=520`、`infer_seconds=67.6s`；相比 `w=20` 的 `364.0s` 约 1.72x 快，相比 serial-env p50 `989.6s` 约 4.67x 快。代价是 GPU0 显存峰值升至 `45548MiB`、平均 util 约 46%、eval 进程 RSS 峰值约 `107.9GiB`（1 main + 50 workers）；`w=50` 更接近单 task shard 的速度上限，但需要大内存节点，并且 50 workers 同时创建 render context 会显著抬高 GPU 显存。
- 2026-05-26 真正的 `p=50,w=1` multiprocess 基线在同节点同任务耗时 `2105.6s`，`infer_calls=26000`、`infer_seconds=874.7s`、`env_step_seconds=1012.2s`、GPU0 平均 util 约 7%；因此 `p=50,w=50` 相比 `w=1` 为约 `9.94x`，不是 50x。原因是 `w=1` 同时失去 env 并行和 policy batching，退化为 50 个 episode 串行且大量 batch=1 小请求；`w=50` 虽然一波完成并把真实 server forward 聚成 batch=50，但仍受 MuJoCo/robosuite render/step、IPC、同步 barrier 和单 policy server 串行响应限制。
- 2026-05-26 用相同原生环境风格在 `server02` 验证其它原始 suite 的 `*_object` perturbation task0：Goal/Spatial/Object ckpt 分别跑 `libero_goal_object`、`libero_spatial_object`、`libero_object_object`，均使用 `p=50,w=50`、50 trials、matched server/client checkpoint，三项全部 exit 0 且 50/50 episodes 完成；wall time 分别约 `92.8s/76.9s/106.7s`，成功数 `49/50`、`45/50`、`26/50`，GPU1 显存峰值约 `54.9GB/46.2GB/51.0GB`，client RSS 峰值约 `82.6GiB/63.7GiB/86.7GiB`。结合 Long `libero_10_object` 的 `p50,w50` 通过结果，说明当前节点和原生启动方式下四个原始 suite 的 object perturbation task0 都能稳定跑通。
- 2026-05-26 AnchorVLA 四个 4-suite 实验的 LIBERO-Pro 30k+ full eval 计划共 27 个 checkpoint、108 个 suite-group job、5400 个 task shard、270000 episodes；正式跑法使用 suite-group Slurm array：每个 array task 只跑一个 `(checkpoint, suite_group)`，请求 1 GPU + 64 CPU + 220G，`EVAL_CLIENT=batched`、`PARALLEL_ENVS=50`、`ENV_STEP_MODE=multiprocess`、`ENV_WORKERS=50`，避免在单节点同时塞入 4 个 suite group 的 200 个 env workers。
- LIBERO-Pro suite-group Slurm array 里每个 array task 是独立 job，但 Slurm 可能把多个 task 放到同一节点；policy server 端口必须按 `SLURM_ARRAY_TASK_ID` 偏移（当前默认 `15000 + task_id`），不要所有 array task 固定使用 `15000`，否则同节点任务会端口冲突。
- 用户已明确允许后续其他 agent 在新 worktree 中并行开发 AnchorVLA 模型结构或 LIBERO-Pro eval adapter；并行任务必须写入范围清晰，避免多个 agent 同时改同一批文件。
- `.gitignore` 忽略 `scripts/*`；若要提交 `scripts/anchorvla/` 下的 Slurm/诊断脚本，需要 `git add -f`。
- Slurm 顶层日志通过 `.gitignore` 的 `slurm-*.out` 和 `slurm-*.err` 忽略，不应提交。
