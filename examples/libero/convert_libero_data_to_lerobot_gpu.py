"""
python examples/libero/convert_libero_data_to_lerobot_gpu.py \
    --data_dir /home/tione/notebook/tinghan.feng/mt/robot/openpi/dataset_test/modified_libero_rlds \
    --dataset_name libero_10_no_noops
"""

import os
import gc
import shutil
from pathlib import Path
import numpy as np
import tensorflow_datasets as tfds
import tyro

from lerobot.common.datasets.lerobot_dataset import LeRobotDataset


def pad_to_19d(data_7d: np.ndarray, use_noise=True):
    padded = np.zeros(19, dtype=data_7d.dtype)
    padded[:7] = data_7d
    if use_noise:
        padded[7:] = np.random.normal(0, 0.01, 12).astype(data_7d.dtype)
    return padded


def reduce_state_to_6d(s):
    return s[:6]


def main(data_dir: str, dataset_name: str):

    # ★ 输出目录 = 根目录/数据集名 （自动分文件夹）
    output_path = Path(
        f"/home/tione/notebook/tinghan.feng/mt/robot/openpi/dataset_test/dataset_lerobot/{dataset_name}"
    )

    # 清空旧目录
    if output_path.exists():
        print(f"⚠ 清理目录: {output_path}")
        shutil.rmtree(output_path)

    print(f"📦 输出路径: {output_path}")

    # 创建新 dataset
    dataset = LeRobotDataset.create(
        repo_id=f"your_hf_username/{dataset_name}_modified",
        root=output_path,
        robot_type="panda",
        fps=10,
        features={
            "image": {"dtype": "image", "shape": (256, 256, 3)},
            "wrist_image": {"dtype": "image", "shape": (256, 256, 3)},
            "state": {"dtype": "float32", "shape": (6,)},
            "actions": {"dtype": "float32", "shape": (19,)},
            "joint_state": {"dtype": "float32", "shape": (19,)},
        },
        image_writer_threads=1,
        image_writer_processes=1,
    )

    read_cfg = tfds.ReadConfig(skip_prefetch=True, add_tfds_id=False)

    print(f"\n🚀 开始处理数据集: {dataset_name}")
    raw_ds = tfds.load(
        dataset_name,
        data_dir=data_dir,
        split="train",
        shuffle_files=False,
        read_config=read_cfg,
    )

    episode_count = 0
    step_count = 0

    for episode in raw_ds:
        episode_count += 1

        for step in episode["steps"].as_numpy_iterator():
            step_count += 1

            s6 = reduce_state_to_6d(step["observation"]["state"])
            a19 = pad_to_19d(step["action"])
            j19 = pad_to_19d(step["observation"]["joint_state"])

            dataset.add_frame(
                {
                    "image": step["observation"]["image"],
                    "wrist_image": step["observation"]["wrist_image"],
                    "state": s6,
                    "actions": a19,
                    "joint_state": j19,
                    "task": step["language_instruction"].decode(),
                }
            )

        dataset.save_episode()

        if episode_count % 10 == 0:
            gc.collect()
            print(f"已处理 {episode_count} episodes, {step_count} steps")

    print(f"\n🎉 完成数据集 {dataset_name}")
    print(f"总 episodes: {episode_count}")
    print(f"总 steps: {step_count}")


if __name__ == "__main__":
    tyro.cli(main)
