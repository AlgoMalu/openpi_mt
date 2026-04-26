#!/bin/bash
# 使用 CPU 模式运行转换脚本，避免 GPU 内存问题

cd /home/tione/notebook/tinghan.feng/mt/robot/openpi

# 禁用 GPU，强制使用 CPU
CUDA_VISIBLE_DEVICES="" python examples/libero/convert_libero_data_to_lerobot_modified.py \
    --data_dir /home/tione/notebook/tinghan.feng/mt/robot/openpi/dataset_test/modified_libero_rlds

