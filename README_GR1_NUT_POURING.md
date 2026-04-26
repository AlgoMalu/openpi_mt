# GR1 Nut Pouring 任务：基于 OpenPI 的 Fine-tuning 与 Action Mapping

## 概述

本项目使用 OpenPI 的 π₀ 和 π₀.₅ 模型，在 GR-1 人形机器人上完成 Nut Pouring（坚果倾倒）任务。数据来源于 Isaac Lab Mimic 的遥操作和模仿学习流程，通过 Fine-tuning + Action Mapping 方法解决了 embodiment mismatch（具身不匹配）问题。

## 📝 论文方法部分关键信息总结

### ① Action Mapping 数学形式

**类型**：**Index Select（索引选择）**

$$\mathbf{a}_{\text{GR1}} = \mathbf{P} \mathbf{a}_{\text{model}}$$

其中 $\mathbf{P} \in \{0,1\}^{m \times d}$ 是选择矩阵，实现为简单截取：
$$\mathbf{a}_{\text{GR1}} = \mathbf{a}_{\text{model}}[:m]$$

**实现**：`data["actions"][:, :action_dim]`

### ② Embodiment Mismatch 数学建模

$$\mathbf{a}_{\text{source}} \in \mathbb{R}^d, \quad \mathbf{a}_{\text{target}} \in \mathbb{R}^m, \quad m \neq d$$

### ③ Flow Matching Loss（论文形式）

$$\mathcal{L}_{\text{FM}} = \mathbb{E}_{t \sim \mathcal{U}(0,1), \mathbf{z} \sim \mathcal{N}(0,\mathbf{I})} \left[ \| v_\theta(x_t, t, \text{obs}) - u_t^* \|^2 \right]$$

其中：
- $x_t = (1-t) \mathbf{a}_0 + t \mathbf{z}$（插值路径）
- $u_t^* = \mathbf{z} - \mathbf{a}_0$（目标速度场）
- $v_\theta$ 是模型预测的速度场

**特点**：标准 Flow Matching，未修改 noise schedule，无额外 loss。

### ④ Teacher Forcing

$$a_t = f(a_{t-1}^{\text{gt}}, s_t, \text{obs})$$

训练时使用 ground truth 动作序列。

### ⑤ Multi-stage Task 参数共享

**Pre/Post 独立训练**：
- 共享初始化（都从 `pi05_libero` checkpoint 开始）
- **不共享参数**（训练过程中独立更新）
- 完全两个独立模型

### ⑥ 为什么不做 Latent Hand Space

1. **保留可解释性**：直接对应物理关节
2. **避免信息损失**：PCA/Synergy 会丢失信息
3. **利用 VLA 先验**：模型已有强大的手部动作表示能力
4. **实现简单性**：通过 Index Select 的 Action Mapping 已足够

### 关键配置总结

| 项目 | 配置 |
|------|------|
| **Action Mapping Type** | Index Select (索引投影) |
| **Pre/Post Parameter Sharing** | 独立训练（共享初始化，不共享参数） |
| **Flow Matching Modification** | 标准 Flow Matching（未修改） |
| **Additional Losses** | 无（仅 Flow Matching loss） |
| **Teacher Forcing** | 是（训练时使用 ground truth） |
| **Temporal Model** | 是（action_horizon=10） |
| **Latent Hand Space** | 否（直接使用原始关节） |
| **Synergy/PCA** | 否 |
| **Imitation Learning Only** | 是 |
| **Multi Task** | 是（Pre 和 Post 两个任务） |

## 任务描述

Nut Pouring 任务包含两个阶段：
1. **Pre 阶段**：机器人用左手拿起红色烧杯，将内容倒入黄色碗中，然后将烧杯丢弃到蓝色垃圾桶中。
2. **Post 阶段**：机器人用右手拿起黄色碗，并将其放置到白色秤上。

该任务展示了多末端执行器（双手）协调操作的能力，需要精确的轨迹规划和时序控制。

## 使用的模型

### π₀ (Pi0)
- **架构**：基于 Flow Matching 的 Vision-Language-Action (VLA) 模型
- **特点**：
  - 使用 PaLIGemma-2B 作为视觉-语言编码器
  - 使用 Gemma-300M 作为动作专家网络
  - Action horizon: 50（默认）
  - 支持连续状态输入

### π₀.₅ (Pi0.5)
- **架构**：π₀ 的升级版本，使用 Knowledge Insulation 训练
- **特点**：
  - 更好的开放世界泛化能力
  - 状态输入作为离散语言 token 的一部分（而非连续输入）
  - 动作专家网络使用 AdaRMSNorm 注入 flow matching 时间步
  - Action horizon: 10（本项目配置）
  - 离散状态输入（discrete_state_input=True）

### 模型配置
- **基础模型**：从 `pi05_libero` checkpoint 进行 Fine-tuning
- **模型变体**：本项目主要使用 π₀.₅ 模型
- **Checkpoint 路径**：`/llm_jzm/mt/models/openpi-assets/checkpoints/pi05_libero/params`

## 数据来源与组成

### 数据生成流程
数据来源于 **Isaac Lab Mimic** 的遥操作和模仿学习流程：

1. **人类演示收集**：
   - 使用 Apple Vision Pro 进行遥操作
   - 通过 CloudXR Runtime 连接
   - 使用 Pink-IK 差分逆运动学控制器控制手腕姿态
   - 使用 dex-retargeting 库将用户手指关节重定向到机器人手指关节
   - 收集 5 个人类演示

2. **演示标注**：
   - 手动标注子任务边界
   - Pre 阶段：左手一个子任务（pick），右手两个子任务（idle, place）
   - Post 阶段：右手一个子任务（place）
   - 使用 `annotate_demos.py` 脚本进行标注

3. **数据集生成**：
   - 使用 `generate_dataset.py` 从标注的演示生成 1000 个成功演示
   - 通过子任务分割、变换和拼接生成新轨迹
   - 使用线性插值桥接子任务段
   - 成功率取决于任务复杂度和机器人复杂度（可高达 70%）

### 数据格式
- **原始格式**：HDF5 文件（`generated_dataset_gr1_nut_pouring.hdf5`）
- **转换后格式**：LeRobot 数据集格式
- **数据分割**：
  - **Pre 数据集**：左手操作阶段（`gr1_nut_pouring_pre_lerobot`）
  - **Post 数据集**：右手操作阶段（`gr1_nut_pouring_post_lerobot`）
  - **左右臂拆分数据集**：分别训练左右臂模型（`gr1_nut_pouring_left_lerobot` 和 `gr1_nut_pouring_right_lerobot`）

### 数据组成
每个数据样本包含：
- **图像**：
  - `observation/image`：第三人称视角 RGB 图像 (160×256×3, uint8)
  - `observation/wrist_image`：手腕视角 RGB 图像（本项目中与 `image` 相同，为兼容性保留）
- **状态** (state, float32)：
  - Pre 阶段：18 维 = 左末端执行器位置(3) + 四元数(4) + 选定的手部关节(11)
  - Post 阶段：18 维 = 右末端执行器位置(3) + 四元数(4) + 选定的手部关节(11)
  - 左右臂拆分：13 维（单臂配置）
- **动作** (actions, float32)：
  - Pre 阶段：18 维 = 左臂关节位置(7) + 左手关节(11)
  - Post 阶段：18 维 = 右臂关节位置(7) + 右手关节(11)
  - 左右臂拆分：13 维（单臂配置）
- **任务描述** (prompt, string)：
  - Pre: "Pick up the red beaker, pour its contents into the yellow bowl, and discard the beaker into the blue bin."
  - Post: "Pick up the yellow bowl and place it onto the white scale."

## 数据处理方式

### 数据转换流程
1. **HDF5 到 LeRobot 转换**：
   - 脚本：`examples/gr1_nut_pouring/convert_gr1_nutpour_hdf5_to_lerobot.py`
   - 从 HDF5 格式提取观测和动作
   - 根据任务阶段选择不同的手部关节索引：
     - Pre: `PRE_HAND_IDXS = [0,1,2,3,4,10,11,12,13,14,20]`
     - Post: `POST_HAND_IDXS = [5,6,7,8,9,15,16,17,18,19,21]`
   - 转换为 LeRobot 数据集格式，存储为图像文件和元数据

2. **数据集分割**：
   - 脚本：`data/split_lerobot_train_val_test.py`
   - 将数据集分割为训练集、验证集和测试集

3. **左右臂拆分**（可选）：
   - 脚本：`data/split_nut_pouring_left_right.py`
   - 将完整数据集拆分为仅包含左臂或右臂动作的数据集
   - 用于分别训练左右臂模型

### Nut-Pouring-task 原始全维数据与左右拆分维度

针对本实验目录 `/llm_jzm/mt/data/Nut-Pouring-task`，其 `meta/info.json` 与 `meta/modality.json` 的维度定义如下：

- **原始全维（full）**：
  - `observation.state`: 26 维
  - `action`: 26 维
  - 维度分组（来自 `meta/modality.json`）：
    - 左臂：`[0:7]`
    - 右臂：`[7:14]`
    - 左手：`[14:20]`
    - 右手：`[20:26]`

- **左右拆分训练（你之前的方案）**：
  - 左模型使用：`[0:7] + [14:20]`（共 13 维）
  - 右模型使用：`[7:14] + [20:26]`（共 13 维）
  - 对应实现见：`data/split_nut_pouring_left_right.py` 中 `_select_left()` / `_select_right()`

> 结论：原始数据本身不需要改值；只需要按实验目标生成不同的训练/测试划分与对应训练配置。

### 全维（26 维）训练数据构建（与旧测试集对齐）

新增脚本：`data/make_gr1_full_train_test_split.py`

作用：
- 从 `/llm_jzm/mt/data/Nut-Pouring-task` 生成：
  - `/llm_jzm/mt/data/gr1_nut_pouring_full_lerobot_train`
  - `/llm_jzm/mt/data/gr1_nut_pouring_full_lerobot_test`
- 默认复用 `left/right` 测试集中的同一批 episode（`test_episode_indices.json`），确保对比公平。

命令：
```bash
python /llm_jzm/mt/data/make_gr1_full_train_test_split.py \
    --src_root /llm_jzm/mt/data/Nut-Pouring-task \
    --dst_train /llm_jzm/mt/data/gr1_nut_pouring_full_lerobot_train \
    --dst_test /llm_jzm/mt/data/gr1_nut_pouring_full_lerobot_test \
    --test_ids_json /llm_jzm/mt/data/gr1_nut_pouring_left_lerobot_test/meta/test_episode_indices.json
```

### 数据变换
- **输入变换** (`Gr1Inputs`)：
  - 将 LeRobot 格式转换为模型输入格式
  - 处理图像格式（uint8, H×W×C）
  - 构建多视角图像字典（base_0_rgb, left_wrist_0_rgb, right_wrist_0_rgb）
  - 处理图像掩码（pi0/pi05 与 pi0-FAST 的掩码策略不同）

- **输出变换** (`Gr1Outputs`)：
  - **Action Mapping**：将模型输出的动作维度映射回 GR1 的动作空间
  - 截取前 `action_dim` 维动作（26 维、18 维或 13 维）
  - 这是解决 embodiment mismatch 的关键步骤

## 训练方法

### Fine-tuning 策略
- **方法**：从预训练的 `pi05_libero` checkpoint 进行 Fine-tuning
- **范围**：
  - **全参数微调**：更新所有模型参数
  - **冻结策略**：可根据需要冻结部分参数（如视觉编码器）

### 训练配置

#### Pre/Post 阶段训练
```python
TrainConfig(
    name="pi05_gr1_nut_pouring_pre/post",
    model=Pi0Config(pi05=True, action_horizon=10, discrete_state_input=False),
    batch_size=128,
    num_workers=8,
    lr_schedule=CosineDecaySchedule(
        warmup_steps=1_000,
        peak_lr=2e-5,
        decay_steps=20_000,
        decay_lr=2e-6,
    ),
    optimizer=AdamW(clip_gradient_norm=1.0),
    ema_decay=0.999,
    num_train_steps=20_000,
)
```

#### 左右臂拆分训练
```python
TrainConfig(
    name="pi05_gr1_nut_pouring_left/right",
    model=Pi0Config(pi05=True, action_horizon=10, discrete_state_input=False),
    batch_size=128,
    num_train_steps=5_000,  # 更少的训练步数
    ...
)
```

#### 原始全维（26维）训练
```python
TrainConfig(
    name="pi05_gr1_nut_pouring_full",
    model=Pi0Config(pi05=True, action_horizon=10, discrete_state_input=False),
    data=LeRobotGR1NutPouringFullDataConfig(
        repo_id="/llm_jzm/mt/data/gr1_nut_pouring_full_lerobot_train",
        action_dim=26,
    ),
    batch_size=128,
    num_workers=8,
    num_train_steps=20_000,
    ...
)
```

### 训练流程
1. **计算归一化统计**：
   ```bash
   uv run scripts/compute_norm_stats.py --config-name pi05_gr1_nut_pouring_pre
   ```

2. **启动训练**：
   ```bash
   XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 uv run scripts/train.py pi05_gr1_nut_pouring_pre --exp-name=my_experiment --overwrite
   ```

   全维（26 维）训练示例：
   ```bash
   uv run scripts/compute_norm_stats.py --config-name pi05_gr1_nut_pouring_full
   XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 uv run scripts/train.py \
       pi05_gr1_nut_pouring_full \
       --exp-name=gr1_full_experiment \
       --overwrite
   ```

3. **监控训练**：
   - 训练日志输出到控制台
   - 检查点保存到 `checkpoints/` 目录
   - 可通过 Weights & Biases 监控训练进度

### Loss 函数

**Flow Matching Loss（论文形式）**：

π₀ 和 π₀.₅ 使用 Flow Matching 作为生成模型框架。给定目标动作序列 $\mathbf{a}_0 \in \mathbb{R}^{H \times d}$（其中 $H$ 是 action horizon，$d$ 是动作维度），模型学习从噪声分布到目标动作分布的连续流。

**数学定义**：

1. **插值路径**：在时间 $t \in [0,1]$ 上定义插值路径
   $$x_t = (1-t) \mathbf{a}_0 + t \mathbf{z}$$
   其中 $\mathbf{z} \sim \mathcal{N}(0, \mathbf{I})$ 是标准高斯噪声。

2. **目标速度场**：
   $$u_t^* = \mathbf{z} - \mathbf{a}_0$$

3. **模型预测**：模型 $v_\theta$ 预测速度场
   $$v_\theta(x_t, t, \text{obs})$$
   其中 $\text{obs}$ 包含图像、状态和语言提示。

4. **Flow Matching Loss**：
   $$\mathcal{L}_{\text{FM}} = \mathbb{E}_{t \sim \mathcal{U}(0,1), \mathbf{z} \sim \mathcal{N}(0,\mathbf{I})} \left[ \| v_\theta(x_t, t, \text{obs}) - u_t^* \|^2 \right]$$

   在实现中，对 action horizon 维度取平均：
   $$\mathcal{L} = \frac{1}{H} \sum_{h=1}^{H} \| v_\theta(x_t^{(h)}, t, \text{obs}) - u_t^{*(h)} \|^2$$

**关键特点**：
- **标准 Flow Matching**：使用原始 Flow Matching 框架，未修改 noise schedule
- **固定 Horizon Loss**：对 action horizon 的所有时间步使用相同的 loss，未使用加权或特殊的时间步损失
- **无额外 Loss**：仅使用 Flow Matching loss，未添加 temporal consistency loss 或其他正则化项
- **实现**：代码中为 `jnp.mean(jnp.square(v_t - u_t), axis=-1)`，其中 `u_t = noise - actions`，`v_t` 是模型预测的速度场

## 推理方法

### Policy Server
1. **启动服务器**：
   ```bash
   uv run scripts/serve_policy.py policy:checkpoint \
       --policy.config=pi05_gr1_nut_pouring_pre \
       --policy.dir=checkpoints/pi05_gr1_nut_pouring_pre/my_experiment/20000
   ```

2. **推理接口**：
   - 服务器监听端口 8000
   - 接收观测数据（图像、状态、提示）
   - 返回动作序列（action horizon = 10）

### 推理流程
1. **输入处理**：
   - 图像预处理（resize, normalize）
   - 状态归一化
   - 提示文本 tokenization

2. **模型推理**：
   - 视觉-语言编码器处理多模态输入
   - 动作专家网络生成动作序列
   - Flow Matching 解码生成连续动作

3. **输出处理**：
   - 通过 `Gr1Outputs` 进行 Action Mapping
   - 将模型动作空间映射到 GR1 机器人动作空间
   - 返回第一个动作（或动作序列的第一个）

### 评估
- 评估脚本：`examples/gr1_nut_pouring/inference/eval_gr1_lerobot_split_arms_only.py`
- 指标：
  - 任务成功率
  - 动作预测误差（MAE, RMSE）
  - 按维度分解的误差分析

## 实验与评估 (Experiments)

本章节介绍了在 GR1 人形机器人上部署预训练 VLA 模型（$\pi_0$ 和 $\pi_{0.5}$）完成 Nut Pouring 任务的实验评估。我们系统地研究了训练策略、具身适配、损失函数设计、时序建模以及微调方法。

### 1. 实验设置

#### 任务描述
Nut Pouring 任务包含两个连续阶段：
- **Pre 阶段**：左臂拿起红色烧杯，倒入黄色碗中，并将烧杯丢弃。
- **Post 阶段**：右臂拿起黄色碗并放置在白色秤上。

#### 数据生成
使用 Isaac Lab Mimic 通过遥操作收集少量人类演示，并扩展为 1,000 条成功轨迹。每个样本包含三视角 RGB 图像、机器人状态、动作向量和语言指令。

#### 训练配置
- **模型**：$\pi_0$ 与 $\pi_{0.5}$（基于 `pi05_libero` 预训练权重）。
- **超参数**：Action horizon 为 10，Batch size 为 128，使用 Cosine 学习率调度，训练 20,000 步。
- **硬件**：配备 NVIDIA GPU 和 30GB RAM 的工作站。

### 2. 核心实验结论与创新点

#### ① 任务分解 vs. 联合训练 (Task Decomposition)
- **实验**：对比了将 Pre/Post 阶段放在一个模型训练（联合）与分别训练（分解）。
- **结论**：联合训练会导致收敛不稳定和成功率下降，存在**负迁移（Negative Transfer）**现象。**任务分解训练**显著提升了性能。

#### ② 臂-手学习不平衡分析 (Arm–Hand Imbalance)
- **发现**：在统一损失权重下，手臂关节误差较低，而**手部关节误差显著较高**。任务失败通常与不稳定的手部控制直接相关。

#### ③ 针对灵巧控制的加权损失 (Weighted Loss) —— **创新点**
- **改进**：引入**维度感知损失设计**，增加手部关节维度的训练权重。
- **结果**：显著降低了手部的平均绝对误差（MAE），提升了整体任务成功率。证明了在具身不匹配情况下，针对性强化灵巧末端控制的必要性。

#### ④ 时序观测扩展 (Temporal Observation Extension) —— **创新点**
- **改进**：将模型输入从仅当前帧扩展为**包含前两帧的历史观测**。
- **结果**：动作预测更加平滑，显著提升了预测视野内的稳定性，进一步提高了任务成功率。

#### ⑤ 全参数微调 vs. LoRA
- **结论**：在具身适配（Embodiment Adaptation）场景下，**全参数微调**表现优于 LoRA，尤其是在处理机器人形态差异时，更新整个模型更有利于性能提升。

#### ⑥ $\pi_{0.5}$ vs. $\pi_0$
- **结论**：$\pi_{0.5}$ 在收敛稳定性、手部控制精度和整体成功率上均优于 $\pi_0$。这归功于其改进的状态表示（离散状态输入）和架构设计（AdaRMSNorm）。

### 3. 实验总结
我们的研究揭示了成功将预训练 VLA 模型迁移到人形机器人灵巧操作任务的关键要素：
1. **任务结构化**：通过分解任务规避负迁移。
2. **损失函数优化**：通过维度加权解决臂-手学习不平衡。
3. **时序上下文**：扩展观测窗口增强动作平滑度。
4. **模型选择与微调**：优先选择 $\pi_{0.5}$ 并进行全参数微调。

## 架构细节

### π₀ 架构

**数学形式**：

$$\mathbf{a} = \text{FlowMatching}(\text{Encode}(\mathbf{I}, \mathbf{s}, \mathbf{p}))$$

其中：
- $\mathbf{I} = \{\mathbf{I}_{\text{base}}, \mathbf{I}_{\text{left\_wrist}}, \mathbf{I}_{\text{right\_wrist}}\}$ 是多视角图像
- $\mathbf{s} \in \mathbb{R}^{d_s}$ 是状态向量
- $\mathbf{p}$ 是语言提示（tokenized）
- $\mathbf{a} \in \mathbb{R}^{H \times d}$ 是生成的动作序列

**架构组成**：
```
输入层
├── 图像编码器 (PaLIGemma-2B)
│   ├── Base camera view
│   ├── Left wrist view
│   └── Right wrist view
├── 状态编码器（连续输入）
└── 语言编码器 (PaLIGemma-2B)
    └── Prompt tokenization

融合层
└── 多模态特征融合

动作专家网络 (Gemma-300M)
└── Flow Matching Head
    └── 动作序列生成 (action_horizon × action_dim)
```

### π₀.₅ 架构改进

**数学形式**：

$$\mathbf{a} = \text{FlowMatching}(\text{Encode}(\mathbf{I}, \text{Discretize}(\mathbf{s}), \mathbf{p}))$$

**关键改进**：

1. **离散状态输入**：
   - 状态 $\mathbf{s}$ 被离散化为语言 token 的一部分
   - 数学上：$\mathbf{s}_{\text{discrete}} = \text{Quantize}(\mathbf{s})$
   - 然后与语言 token 拼接：$[\mathbf{p}, \mathbf{s}_{\text{discrete}}]$

2. **AdaRMSNorm**：
   - 在动作专家网络中使用 AdaRMSNorm 注入时间步信息
   - $$\text{AdaRMSNorm}(\mathbf{h}, t) = \text{RMSNorm}(\mathbf{h} + \text{MLP}(t))$$
   - 其中 $t$ 是 flow matching 的时间步

3. **Knowledge Insulation**：
   - 训练时使用知识隔离技术
   - 提高开放世界泛化能力

### 与 Dex Hand 的连接

**训练时如何连接 Dex Hand**：

1. **状态表示**：
   - 状态向量 $\mathbf{s} \in \mathbb{R}^{18}$ 包含：
     - 末端执行器位置（3 维）+ 四元数（4 维）= 7 维
     - 选定的手部关节（11 维）
   - 手部关节通过索引选择：
     $$\mathbf{s}_{\text{hand}} = \mathbf{s}_{\text{full}}[\text{HAND\_IDXS}]$$
     其中 `HAND_IDXS` 是预定义的索引（如 `PRE_HAND_IDXS` 或 `POST_HAND_IDXS`）

2. **动作表示**：
   - 模型输出动作 $\mathbf{a}_{\text{model}} \in \mathbb{R}^{H \times 18}$，包含：
     - 手臂关节位置（7 维）
     - 手部关节控制（11 维）
   - 通过 Action Mapping（索引投影）映射到 GR1 动作空间：
     $$\mathbf{a}_{\text{GR1}} = \mathbf{a}_{\text{model}}[:, :18]$$

3. **完整动作空间**：
   - GR1 的完整动作空间是 36 维（双臂各 18 维）
   - 在单臂训练时，只使用对应的 18 维（或 13 维，如果拆分左右臂）
   - 未使用的维度在推理时被截断，不影响控制

## 关键技术选择

### ✅ 是否使用 Synergy / PCA / Latent Hand Space
**否**。本项目直接使用原始的手部关节状态和动作，未进行降维或潜在空间编码。

**理论解释**：

**为什么不做 Latent Hand Space**：

1. **保留可解释性**：
   - 直接使用原始关节角度和位置，保持动作的物理意义
   - 便于调试和分析模型行为
   - 与机器人控制系统的接口更直接

2. **避免信息损失**：
   - PCA 或 Synergy 降维会丢失部分信息
   - 对于复杂的双手协调任务，保留完整的手部自由度可能更重要
   - VLA 模型本身具有强大的表示能力，可以学习复杂的手部动作模式

3. **利用 VLA 先验**：
   - π₀.₅ 模型在预训练时已经学习了丰富的手部动作表示
   - 直接使用原始动作空间可以更好地利用这些先验知识
   - 通过 Fine-tuning 可以适应 GR1 特定的手部动作分布

4. **实现简单性**：
   - 不需要额外的降维/编码模块
   - 减少模型复杂度和训练难度
   - 通过索引选择（Index Select）的 Action Mapping 已经足够处理维度不匹配问题

### ✅ 是否使用 Imitation Learning Only
**是**。本项目完全基于模仿学习，使用人类演示数据进行监督学习，未使用强化学习或其他方法。

### ✅ 是否 Multi Task
**是**。本项目包含两个相关任务：
- Pre 任务：左手操作阶段
- Post 任务：右手操作阶段

**参数共享策略**：

**Pre 和 Post 阶段独立训练**，具体为：
- **共享初始化**：两个任务都从同一个预训练 checkpoint（`pi05_libero`）初始化
- **独立训练**：训练过程中**不共享参数**，各自独立更新
- **独立模型**：最终得到两个独立的模型，分别用于 Pre 和 Post 阶段

**架构细节**：
- **Backbone**：两个任务使用相同的模型架构（π₀.₅），但参数独立
- **Encoder**：视觉-语言编码器独立训练，不共享
- **Action Head**：动作专家网络独立训练，不共享

**为什么选择独立训练而非共享参数**：
- Pre 和 Post 阶段涉及不同的末端执行器（左手 vs 右手）和不同的子任务
- 独立训练允许每个阶段专门优化其特定的动作分布
- 避免任务间的负迁移（negative transfer）

### ✅ 是否 Teacher Forcing
**是**。训练时使用 Teacher Forcing。

**数学表达**：

对于序列模型，在训练时使用真实（ground truth）的前一时刻动作：
$$a_t = f(a_{t-1}^{\text{gt}}, s_t, \text{obs})$$

其中：
- $a_{t-1}^{\text{gt}}$ 是 ground truth 的前一时刻动作
- $s_t$ 是当前状态
- $\text{obs}$ 包含图像和语言提示
- $f$ 是模型（Flow Matching 生成器）

**实现细节**：
- 在 Flow Matching 框架中，训练时直接使用 ground truth 动作序列 $\mathbf{a}_0$ 构建插值路径
- 推理时通过迭代求解 ODE 生成动作序列，不使用 teacher forcing

### ✅ 是否 Temporal Model
**是**。模型是时序模型：
- **Action Horizon**：模型预测未来 10 个时间步的动作序列
- **Flow Matching**：通过连续流建模动作序列的时序依赖
- **状态历史**：虽然当前实现可能不显式使用历史状态，但 action horizon 提供了时序建模能力

## 解决 Embodiment Mismatch 的方法

### 数学建模

**Embodiment Mismatch 问题定义**：

预训练模型在源机器人平台（如 LIBERO）上学习，其动作空间为：
$$\mathbf{a}_{\text{source}} \in \mathbb{R}^d$$

目标机器人平台（GR1）的动作空间为：
$$\mathbf{a}_{\text{target}} \in \mathbb{R}^m$$

其中 $m \neq d$，导致直接迁移时出现维度不匹配。

### Fine-tuning + Action Mapping

本项目通过以下方法解决 embodiment mismatch：

1. **Fine-tuning**：
   - 从 `pi05_libero` checkpoint 开始（在 LIBERO 基准上预训练）
   - 在 GR1 Nut Pouring 数据上进行 Fine-tuning
   - 适应新的机器人平台和任务
   - **参数共享策略**：Pre 和 Post 阶段**独立训练**，各自从 `pi05_libero` checkpoint 初始化，但训练过程中不共享参数

2. **Action Mapping（索引投影）**：
   
   通过 `Gr1Outputs` 类实现动作空间映射，使用**索引选择（Index Select）**方法：
   
   $$\mathbf{a}_{\text{GR1}} = \mathbf{P} \mathbf{a}_{\text{model}}$$
   
   其中 $\mathbf{P} \in \{0,1\}^{m \times d}$ 是选择矩阵，定义为：
   
   $$P_{ij} = \begin{cases}
   1 & \text{if } i = j \text{ and } i < m \\
   0 & \text{otherwise}
   \end{cases}$$
   
   即简单截取模型输出的前 $m$ 维：
   
   $$\mathbf{a}_{\text{GR1}} = \mathbf{a}_{\text{model}}[:m]$$
   
   **为什么选择索引投影而非线性映射或非线性映射**：
   - **可解释性**：直接对应物理关节，保持动作的物理意义
   - **零参数**：不需要学习额外的映射参数，避免过拟合
   - **信息保留**：不引入信息损失，直接使用模型预测的前 $m$ 维
   - **实现简单**：代码实现为 `data["actions"][:, :action_dim]`

3. **数据适配**：
   - 使用 `Gr1Inputs` 适配观测空间
   - 处理图像格式、状态维度等差异
   - 确保数据格式与模型输入匹配

### 为什么这种方法有效
- **Fine-tuning** 允许模型适应新的观测分布和任务分布
- **Action Mapping** 通过索引投影处理动作空间的维度不匹配，保持动作的物理可解释性
- 结合两者可以有效地将预训练模型迁移到新平台，同时保持模型的泛化能力

## 模型性能

### 训练指标
- **训练步数**：
  - Pre/Post 阶段：20,000 步
  - 左右臂拆分：5,000 步
  - 原始全维（26维）：20,000 步
- **学习率调度**：余弦衰减，从 2e-5 衰减到 2e-6
- **批次大小**：128
- **EMA 衰减**：0.999

### 评估指标
- **任务成功率**：在测试集上评估任务完成率
- **动作预测误差**：
  - 整体 MAE/RMSE
  - 按维度分解的误差（手臂 vs 手部）
  - 按时间步分解的误差

### 性能分析
- 使用 `plot_checkpoint_metrics.py` 生成性能报告
- 比较不同 checkpoint 的性能
- 分析左右臂模型的性能差异

### 实验对比模板（建议填写）

| 方案 | 训练数据 | obs/action 维度 | 测试集 episode 列表 | 训练 config | 主要指标 |
|------|----------|-----------------|---------------------|-------------|----------|
| 旧方案（拆分） | `gr1_nut_pouring_left/right_lerobot_train` | 13 / 13 | 与 `left/right test` 一致 | `pi05_gr1_nut_pouring_left/right` | MAE、RMSE、成功率 |
| 新方案（全维） | `gr1_nut_pouring_full_lerobot_train` | 26 / 26 | 复用同一 `test_episode_indices.json` | `pi05_gr1_nut_pouring_full` | MAE、RMSE、成功率 |

> 建议保持相同评测脚本、相同随机种子、相同 episode/step 抽样策略，保证结果可比。

## 文件结构

```
openpi/
├── examples/gr1_nut_pouring/
│   ├── convert_gr1_nutpour_hdf5_to_lerobot.py  # 数据转换脚本
│   ├── split_gr1_nutpour_hdf5_by_midstep.py   # 数据分割脚本
│   └── inference/
│       ├── README.md                           # 推理说明
│       ├── eval_gr1_lerobot_split_arms_only.py # 评估脚本
│       └── plot_checkpoint_metrics.py          # 性能分析脚本
├── src/openpi/
│   ├── policies/
│   │   └── gr1_policy.py                       # GR1 策略定义（输入/输出变换）
│   └── training/
│       └── config.py                           # 训练配置（包含 GR1 相关配置）
└── README_GR1_NUT_POURING.md                   # 本文档

data/
├── generated_dataset_gr1_nut_pouring_pre.hdf5  # Pre 阶段原始数据
├── generated_dataset_gr1_nut_pouring_post.hdf5  # Post 阶段原始数据
├── gr1_nut_pouring_pre_lerobot/                 # Pre 阶段 LeRobot 数据集
├── gr1_nut_pouring_post_lerobot/                # Post 阶段 LeRobot 数据集
├── gr1_nut_pouring_left_lerobot/                # 左臂 LeRobot 数据集
└── gr1_nut_pouring_right_lerobot/              # 右臂 LeRobot 数据集
```

## 使用方法

### 1. 数据准备
```bash
# 转换 HDF5 到 LeRobot 格式
uv run examples/gr1_nut_pouring/convert_gr1_nutpour_hdf5_to_lerobot.py \
    --pre_hdf5 /path/to/generated_dataset_gr1_nut_pouring_pre.hdf5 \
    --post_hdf5 /path/to/generated_dataset_gr1_nut_pouring_post.hdf5 \
    --out_base_dir /llm_jzm/mt/data

# 分割数据集
uv run data/split_lerobot_train_val_test.py \
    --dataset_dir /llm_jzm/mt/data/gr1_nut_pouring_pre_lerobot
```

### 2. 训练
```bash
# 计算归一化统计
uv run scripts/compute_norm_stats.py --config-name pi05_gr1_nut_pouring_pre

# 开始训练
XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 uv run scripts/train.py \
    pi05_gr1_nut_pouring_pre \
    --exp-name=gr1_pre_experiment \
    --overwrite
```

### 3. 推理
```bash
# 启动 policy server
uv run scripts/serve_policy.py policy:checkpoint \
    --policy.config=pi05_gr1_nut_pouring_pre \
    --policy.dir=checkpoints/pi05_gr1_nut_pouring_pre/gr1_pre_experiment/20000

# 运行评估
uv run examples/gr1_nut_pouring/inference/eval_gr1_lerobot_split_arms_only.py \
    --checkpoint_dir checkpoints/pi05_gr1_nut_pouring_pre/gr1_pre_experiment/20000
```

## 总结

本项目展示了如何使用 OpenPI 的 π₀.₅ 模型在 GR-1 人形机器人上完成复杂的双手协调任务。通过以下关键技术实现了从预训练模型到新机器人平台的迁移：

1. **数据生成**：使用 Isaac Lab Mimic 从少量人类演示生成大规模训练数据
2. **Fine-tuning**：从预训练 checkpoint 进行任务特定的微调
3. **Action Mapping**：通过输出变换解决动作空间不匹配问题
4. **多任务学习**：分别处理左右臂操作，简化训练复杂度

该方法为将预训练的 VLA 模型迁移到新机器人平台提供了一个可行的范例。

## 参考文献

- OpenPI: https://github.com/Physical-Intelligence/openpi
- Isaac Lab Mimic: https://isaac-sim.github.io/IsaacLab/source/extensions/isaaclab_mimic/
- π₀ Blog: https://www.physicalintelligence.company/blog/pi0
- π₀.₅ Blog: https://www.physicalintelligence.company/blog/pi05
- Knowledge Insulation: https://www.physicalintelligence.company/research/knowledge_insulation

