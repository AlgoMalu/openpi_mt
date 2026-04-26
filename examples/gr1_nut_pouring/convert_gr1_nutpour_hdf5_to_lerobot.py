"""
Convert GR1 nut pouring HDF5 demos into LeRobot format for OpenPI (pi0/pi0.5) training.

This script converts TWO datasets:
- pre  : generated_dataset_gr1_nut_pouring_pre.hdf5
- post : generated_dataset_gr1_nut_pouring_post.hdf5

Each output is a LeRobot dataset directory placed under `/llm_jzm/mt/data/` by default.

We follow the OpenPI examples (e.g. `examples/droid/convert_droid_data_to_lerobot.py`) but adapt to this HDF5 layout:
  /data/demo_x/obs/<field>

Output keys (LeRobot features):
- image       : uint8 (H,W,3) from obs/robot_pov_cam
- wrist_image : same as image (duplicated to match OpenPI Libero-style pipeline)
- state       : float32 (18,)
- actions     : float32 (18,)
- task        : constant per dataset (string, not part of `features`)

Note:
- We keep a single physical camera (robot_pov_cam). `wrist_image` is duplicated for compatibility.
- We do NOT encode videos (use_videos=False); images are stored as image files.
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import h5py
import numpy as np


# ---- Index specs from user ----

# pre: observation includes left eef pose + selected hand joints
PRE_HAND_IDXS = np.array([0, 1, 2, 3, 4, 10, 11, 12, 13, 14, 20], dtype=np.int64)
PRE_ACT_IDXS = np.array(list(range(0, 7)) + [14, 15, 16, 17, 18, 24, 25, 26, 27, 28, 34], dtype=np.int64)

# post: observation includes right eef pose + selected hand joints
POST_HAND_IDXS = np.array([5, 6, 7, 8, 9, 15, 16, 17, 18, 19, 21], dtype=np.int64)
POST_ACT_IDXS = np.array(list(range(7, 14)) + [19, 20, 21, 22, 23, 29, 30, 31, 32, 33, 35], dtype=np.int64)


PRE_TASK = "Pick up the red beaker, pour its contents into the yellow bowl, and discard the beaker into the blue bin."
POST_TASK = "Pick up the yellow bowl and place it onto the white scale."


def _import_lerobot():
    """Import LeRobotDataset with compatibility for different lerobot package layouts."""
    try:
        # Older examples in this repo use lerobot.common...
        from lerobot.common.datasets.lerobot_dataset import LeRobotDataset  # type: ignore

        return LeRobotDataset
    except Exception:
        # Fallback to local source checkout layout: /llm_jzm/mt/lerobot/src/lerobot/...
        import sys

        src = "/llm_jzm/mt/lerobot/src"
        if src not in sys.path:
            sys.path.insert(0, src)
        from lerobot.datasets.lerobot_dataset import LeRobotDataset  # type: ignore

        return LeRobotDataset


def _finalize_lerobot_dataset(ds) -> None:
    """Finalize/close writers for different LeRobot versions."""
    # Newer lerobot (v3.x) exposes `finalize()`.
    if hasattr(ds, "finalize") and callable(getattr(ds, "finalize")):
        ds.finalize()
        return
    # Older lerobot.common may not have `finalize()`. Try to close parquet writers if present.
    # These are best-effort; if the underlying implementation doesn't have them, no-op.
    for attr in ("_close_writer", "close_writer", "close"):
        fn = getattr(ds, attr, None)
        if callable(fn):
            try:
                fn()
            except TypeError:
                # Some close() methods may expect args; ignore.
                pass
            break
    meta = getattr(ds, "meta", None)
    if meta is not None:
        for attr in ("_close_writer", "close_writer", "close"):
            fn = getattr(meta, attr, None)
            if callable(fn):
                try:
                    fn()
                except TypeError:
                    pass
                break


def _sorted_demo_names(data_group: h5py.Group) -> list[str]:
    def key_fn(name: str):
        # demo_123 -> 123
        try:
            return int(name.split("_")[-1])
        except Exception:
            return name

    return sorted(list(data_group.keys()), key=key_fn)


def _ensure_overwrite(path: Path, overwrite: bool) -> None:
    if path.exists():
        if not overwrite:
            raise FileExistsError(f"Output path already exists: {path}. Pass --overwrite to delete it.")
        shutil.rmtree(path)


def _convert_one(
    *,
    hdf5_path: Path,
    out_dir: Path,
    mode: str,  # "pre" or "post"
    repo_id: str,
    fps: int,
    image_writer_threads: int,
    image_writer_processes: int,
    overwrite: bool,
    limit_demos: int | None,
    limit_frames: int | None,
) -> Path:
    if mode not in ("pre", "post"):
        raise ValueError(f"Unsupported mode: {mode}")

    _ensure_overwrite(out_dir, overwrite=overwrite)

    LeRobotDataset = _import_lerobot()

    # Fixed image resolution from HDF5 (confirmed): (160, 256, 3)
    image_shape = (160, 256, 3)
    state_dim = 3 + 4 + 11  # eef pos (3) + eef quat (4) + selected hand joints (11)
    action_dim = 7 + 11  # selected indices from actions_joint_pos (36,)

    features = {
        "image": {"dtype": "image", "shape": image_shape, "names": ["height", "width", "channel"]},
        "wrist_image": {"dtype": "image", "shape": image_shape, "names": ["height", "width", "channel"]},
        "state": {"dtype": "float32", "shape": (state_dim,), "names": ["state"]},
        "actions": {"dtype": "float32", "shape": (action_dim,), "names": ["actions"]},
    }

    ds = LeRobotDataset.create(
        # `repo_id` is a logical dataset name; `root` is the on-disk directory we write to.
        repo_id=repo_id,
        root=str(out_dir),
        robot_type="gr1",
        fps=int(fps),
        features=features,
        use_videos=False,
        image_writer_threads=int(image_writer_threads),
        image_writer_processes=int(image_writer_processes),
    )

    task = PRE_TASK if mode == "pre" else POST_TASK
    hand_idxs = PRE_HAND_IDXS if mode == "pre" else POST_HAND_IDXS
    act_idxs = PRE_ACT_IDXS if mode == "pre" else POST_ACT_IDXS
    eef_prefix = "left" if mode == "pre" else "right"

    with h5py.File(hdf5_path, "r") as f:
        data_g = f["data"]
        demo_names = _sorted_demo_names(data_g)
        if limit_demos is not None:
            demo_names = demo_names[: int(limit_demos)]

        for demo_name in demo_names:
            demo = data_g[demo_name]
            obs = demo["obs"]

            img = obs["robot_pov_cam"]  # (T,160,256,3) uint8
            eef_pos = obs[f"{eef_prefix}_eef_pos"]  # (T,3) float32
            eef_quat = obs[f"{eef_prefix}_eef_quat"]  # (T,4) float32
            hand = obs["hand_joint_state"]  # (T,22) float32
            act = obs["actions_joint_pos"]  # (T,36) float32

            # Use the minimum common length (defensive).
            T = min(img.shape[0], eef_pos.shape[0], eef_quat.shape[0], hand.shape[0], act.shape[0])
            if limit_frames is not None:
                T = min(T, int(limit_frames))

            for t in range(T):
                state = np.concatenate(
                    [
                        np.asarray(eef_pos[t], dtype=np.float32),
                        np.asarray(eef_quat[t], dtype=np.float32),
                        np.asarray(hand[t], dtype=np.float32)[hand_idxs],
                    ],
                    axis=-1,
                )
                actions = np.asarray(act[t], dtype=np.float32)[act_idxs]

                frame = {
                    "image": np.asarray(img[t], dtype=np.uint8),
                    # Duplicate the only camera as wrist_image to stay compatible with OpenPI's libero-style pipeline.
                    "wrist_image": np.asarray(img[t], dtype=np.uint8),
                    "state": state,
                    "actions": actions,
                    "task": task,
                }
                ds.add_frame(frame)

            ds.save_episode()

    _finalize_lerobot_dataset(ds)
    return out_dir


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--pre_hdf5",
        default="/llm_jzm/mt/data/generated_dataset_gr1_nut_pouring_pre.hdf5",
        help="Input pre HDF5 path",
    )
    ap.add_argument(
        "--post_hdf5",
        default="/llm_jzm/mt/data/generated_dataset_gr1_nut_pouring_post.hdf5",
        help="Input post HDF5 path",
    )
    ap.add_argument(
        "--out_base_dir",
        default="/llm_jzm/mt/data",
        help="Base output directory. Two LeRobot datasets will be created under this directory.",
    )
    ap.add_argument("--fps", type=int, default=10, help="FPS to store in LeRobot metadata (used for indexing).")
    ap.add_argument("--overwrite", action="store_true", help="Overwrite output directories if they exist.")
    ap.add_argument("--image-writer-threads", type=int, default=0)
    ap.add_argument("--image-writer-processes", type=int, default=0)
    ap.add_argument("--limit-demos", type=int, default=None, help="Debug: only convert first N demos.")
    ap.add_argument("--limit-frames", type=int, default=None, help="Debug: only convert first N frames per demo.")
    ap.add_argument(
        "--only",
        choices=("pre", "post", "both"),
        default="both",
        help="Only convert one split (useful if pre already finished and post failed).",
    )
    args = ap.parse_args()

    out_base = Path(args.out_base_dir)
    out_pre = out_base / "gr1_nut_pouring_pre_lerobot"
    out_post = out_base / "gr1_nut_pouring_post_lerobot"

    if args.only in ("pre", "both"):
        _convert_one(
            hdf5_path=Path(args.pre_hdf5),
            out_dir=out_pre,
            mode="pre",
            repo_id="gr1_nut_pouring_pre",
            fps=args.fps,
            image_writer_threads=args.image_writer_threads,
            image_writer_processes=args.image_writer_processes,
            overwrite=args.overwrite,
            limit_demos=args.limit_demos,
            limit_frames=args.limit_frames,
        )
    if args.only in ("post", "both"):
        _convert_one(
            hdf5_path=Path(args.post_hdf5),
            out_dir=out_post,
            mode="post",
            repo_id="gr1_nut_pouring_post",
            fps=args.fps,
            image_writer_threads=args.image_writer_threads,
            image_writer_processes=args.image_writer_processes,
            overwrite=args.overwrite,
            limit_demos=args.limit_demos,
            limit_frames=args.limit_frames,
        )

    print("Done.")
    print("pre  ->", out_pre)
    print("post ->", out_post)


if __name__ == "__main__":
    main()


