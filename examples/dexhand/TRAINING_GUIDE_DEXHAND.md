# Dexhand 数据集训练指南

## 概述

本指南说明如何使用本地 Dexhand 数据集和 pi05 模型进行训练。

## 前提条件

1. ✅ 数据集已转换并位于：`/home/tione/notebook/tinghan.feng/mt/robot/openpi/dataset_test/dataset_lerobot`
2. ✅ 模型权重位于：`/home/tione/notebook/tinghan.feng/mt/robot/openpi/models/openpi-assets/checkpoints/pi05_libero/params`
3. ✅ 配置名称：`dexhand`

## 训练流程

### 步骤 1: 修复数据集 timestamp 字段（如果遇到错误）

如果运行 `compute_norm_stats.py` 时遇到 `TypeError: stack(): argument 'tensors' (position 1) must be tuple of Tensors, not Column` 错误，需要先修复数据集的 timestamp 字段：

```bash
cd /home/tione/notebook/tinghan.feng/mt/robot/openpi

# 修复数据集中的 timestamp 字段
python scripts/fix_dataset_timestamp.py /home/tione/notebook/tinghan.feng/mt/robot/openpi/dataset_test/dataset_lerobot
```

### 步骤 2: 计算归一化统计（必须）

在训练之前，必须先计算数据集的归一化统计信息。这些统计信息会被保存到配置的 assets 目录中。

```bash
cd /home/tione/notebook/tinghan.feng/mt/robot/openpi

# 计算归一化统计
python scripts/compute_norm_stats.py --config-name dexhand
```

**如果仍然遇到错误**，可能是 LeRobot 库版本兼容性问题。可以尝试：
1. 重新生成数据集（使用 `convert_libero_data_to_lerobot_modified.py`）
2. 检查 LeRobot 库版本是否与数据集格式兼容
3. 使用 `num_workers=0`（已在脚本中自动设置）

**说明：**
- 这个步骤会遍历数据集，计算 `state` 和 `actions` 的均值和标准差
- 统计信息会保存到 `./assets/dexhand/dexhand/norm_stats.json`
- 使用 `asset_id="dexhand"` 来确保统计信息保存在正确的位置

### 步骤 3: 开始训练

使用计算好的归一化统计开始训练：

```bash
cd /home/tione/notebook/tinghan.feng/mt/robot/openpi

# 训练命令
XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 python scripts/train.py dexhand --exp-name=my_experiment --overwrite
```

**参数说明：**
- `dexhand`: 配置名称（在 `config.py` 中定义的 `name="dexhand"`）
- `--exp-name=my_experiment`: 实验名称，用于创建检查点目录
- `--overwrite`: 如果检查点目录已存在，则覆盖（首次训练建议使用）
- `XLA_PYTHON_CLIENT_MEM_FRACTION=0.9`: 限制 JAX 使用的内存比例（避免 OOM）

**其他可选参数：**
- `--resume`: 从上次检查点恢复训练（而不是 `--overwrite`）
- `--batch-size=32`: 覆盖配置中的 batch_size
- `--num-train-steps=50000`: 覆盖配置中的训练步数
- `--wandb-enabled=false`: 禁用 wandb 日志记录

## 配置详情

当前 `dexhand` 配置的详细信息：

- **模型**: pi05 (LoRA 微调)
  - `action_horizon=10`
  - `discrete_state_input=False`
  - LoRA 变体：`gemma_2b_lora` 和 `gemma_300m_lora`

- **数据集**: DexhandDataConfig
  - 本地路径：`/home/tione/notebook/tinghan.feng/mt/robot/openpi/dataset_test/dataset_lerobot`
  - `prompt_from_task=True` (从任务中加载提示)
  - `extra_delta_transform=False`

- **训练参数**:
  - `num_train_steps=30_000`
  - `ema_decay=None` (LoRA 微调时关闭 EMA)
  - 使用 LoRA freeze_filter

- **权重加载**: 
  - 从本地路径加载：`/home/tione/notebook/tinghan.feng/mt/robot/openpi/models/openpi-assets/checkpoints/pi05_libero/params`

## 检查点位置

训练过程中的检查点会保存到：
```
./checkpoints/dexhand/my_experiment/
```

## 常见问题

### 1. 如果数据集还没有转换

如果你有原始的 pickle 文件需要转换，需要先创建转换脚本（类似于 `convert_libero_data_to_lerobot_modified.py`）。

### 2. 内存不足

如果遇到 OOM 错误，可以：
- 降低 `XLA_PYTHON_CLIENT_MEM_FRACTION` 的值（如 0.7）
- 减小 batch_size
- 使用 `--fsdp-devices=2` 启用 FSDP（如果有多 GPU）

### 3. 归一化统计计算失败 - timestamp 错误

如果遇到 `TypeError: stack()... timestamp` 错误：

1. **首先尝试修复数据集**：
   ```bash
   python scripts/fix_dataset_timestamp.py /path/to/dataset_lerobot
   ```

2. **如果修复脚本不起作用**，可能需要重新生成数据集：
   - 确保使用最新版本的转换脚本
   - 检查 LeRobot 库版本兼容性

3. **其他检查**：
   - 数据集路径正确
   - 数据集格式符合 LeRobot 标准
   - 有足够的磁盘空间

### 4. 训练中断后恢复

使用 `--resume` 而不是 `--overwrite`：
```bash
python scripts/train.py dexhand --exp-name=my_experiment --resume
```

## 监控训练

训练过程会：
1. 自动记录到 wandb（如果启用）
2. 定期保存检查点（根据 `save_interval` 配置）
3. 在控制台输出训练指标

查看训练日志：
```bash
# 查看最新的检查点
ls -lh ./checkpoints/dexhand/my_experiment/
```

## 下一步

训练完成后，可以使用训练好的模型进行推理。参考 `examples/` 目录下的推理示例。

