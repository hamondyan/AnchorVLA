# 🚀 Co-Anchor 3D-VLA: 带有原生 3D 融合与物理监督的隐式多视角具身架构

## 💡 一、 核心理念 (The Core Idea)

当前的具身智能大模型（VLA）面临一个经典问题：**2D 语义泛化** 与 **3D 毫米级物理精度** 无法兼得。纯 2D VLM 看得懂但“抓不准”（缺乏深度）；全局 3D 重建（如点云/3DGS）计算极其昂贵且极易受机械臂标定误差的干扰。

**Co-Anchor 3D-VLA** 提出了一种“显隐结合、局部高光”的全新范式，实现了对传统方案的降维打击：

1. **解耦与聚焦 (Semantic-Guided Sparsity)：** 让 VLM 专职做“指挥官”，用 2D BBox 锁定目标，摒弃全局 3D 计算，仅在目标区域注入 3D 几何特征，计算效率极大提升。
    
2. **隐式对齐 (Implicit Camera Alignment)：** 彻底抛弃极易产生误差的显式坐标系矩阵变换，利用本体感觉（Proprioception）生成动态的 Camera Token，让神经网络自己在隐空间中完成多视角 3D 对齐。
    
3. **物理强制绑定 (Physical Grounding)：** 独创“接触点辅助监督（Contact-Point Loss）”，在没有任何 3D 点云真值的情况下，利用机器人真实的抓取坐标逼迫网络学懂 3D 物理法则。
    

---

## 🏗️ 二、 模型架构 (Model Architecture)

本架构以开源的 InternVLA-M1 为语义地基，平行挂载 VGGT 空间侧支，并自主重构了融合层与动作专家。

- **双轨感知器 (Dual-Track Encoders):**
    
    - **2D 语义轨：** 复用 InternVLA 原生的 DINO 编码器，提取全图高频 2D 纹理与边缘 Token 序列。
        
    - **3D 空间轨：** 引入 VGGT 网络，并行提取全图包含隐式深度与表面法向的 3D Token 序列。
        
- **VLM 锚定引擎 (VLM Anchoring Engine):**
    
    - 接收指令与图像，输出用于宏观避障的 **全局语义向量 (Global Context Vector)**。
        
    - 精准预测多视角下目标物体的 **2D Bounding Box**。
        
- **原地空间调制器 (In-Place FiLM Fusion)(这部分也可以考虑门控融合 (Gated Residual Fusion)**) [✨核心创新]:**
    
    - 利用 BBox 裁剪出 VGGT 目标区域的 3D 特征，生成缩放与平移系数。
        
    - 对 DINO Token 序列中的对应目标区域进行 **FiLM 空间调制**，打上“3D 物理高光”，随后原位放回全图序列中，保持序列长度不变。
        
- **双路由动作专家 (Dual-Routing DiT):**
    
    - 采用 Diffusion Transformer (DiT) 作为动作执行器。
        
    - **宏观感知：** 全局语义向量通过 **AdaLN** 注入 DiT，提供意图和背景避障指引。
        
    - **微观执行：** 带有 3D 高光的全图 Token 序列（并打上动态 Camera Token）通过 **Cross-Attention** 无损直通 DiT，引导毫米级动作生成。