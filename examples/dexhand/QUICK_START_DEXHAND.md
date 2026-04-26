# Dexhand 快速开始指南

## 三个步骤完成训练

### 步骤 1: 计算归一化统计（必须，首次训练前执行一次）

```bash
cd /home/tione/notebook/tinghan.feng/mt/robot/openpi
python scripts/compute_norm_stats.py --config-name dexhand
```

**输出位置**: `./assets/dexhand/dexhand/norm_stats.json`

### 步骤 2: 开始训练

```bash
cd /home/tione/notebook/tinghan.feng/mt/robot/openpi
XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 python scripts/train.py dexhand --exp-name=my_experiment --overwrite
```

### 步骤 3: 恢复训练（如果中断）

```bash
cd /home/tione/notebook/tinghan.feng/mt/robot/openpi
XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 python scripts/train.py dexhand --exp-name=my_experiment --resume
```

## 重要说明

1. **配置名称**: `dexhand`（不是 `pi05_ur10`）
2. **数据集路径**: 已配置为本地路径，无需修改
3. **模型权重**: 已配置为本地 pi05_libero 权重，无需修改
4. **归一化统计**: 只需在首次训练前计算一次

## 检查点位置

训练检查点保存在：
```
./checkpoints/dexhand/my_experiment/
```

## 常见问题

- **内存不足**: 降低 `XLA_PYTHON_CLIENT_MEM_FRACTION` 到 0.7 或更小
- **路径错误**: 确保在项目根目录执行命令
- **配置不存在**: 确保配置名称是 `dexhand`（小写）

