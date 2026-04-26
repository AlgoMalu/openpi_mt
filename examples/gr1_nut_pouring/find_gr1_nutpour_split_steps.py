#!/usr/bin/env python3
"""
Find the mid split step for GR1 nut pouring demos in an HDF5 dataset.

Heuristic (matches "two-part demo" description):
- Use end-effector position deltas as a proxy for motion magnitude.
- Smooth with a rolling mean.
- The split is the earliest step where the right arm stays *significantly*
  more active than the left arm for N consecutive transitions.

Output:
- For each demo: total steps, split_step, and pre/post medians for both arms.

Example:
  python3 find_gr1_nutpour_split_steps.py \\
    --hdf5 /llm_jzm/mt/data/generated_dataset_gr1_nut_pouring.hdf5 \\
    --num-demos 10
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass

import h5py
import numpy as np


def rolling_mean(x: np.ndarray, w: int) -> np.ndarray:
    if w <= 1 or x.shape[0] < w:
        return x.astype(np.float64, copy=False)
    k = np.ones(w, dtype=np.float64) / float(w)
    return np.convolve(x.astype(np.float64, copy=False), k, mode="same")


def find_crossing_idx(
    right_sm: np.ndarray,
    left_sm: np.ndarray,
    *,
    consec: int,
    ratio: float,
    delta: float,
) -> int | None:
    """
    Return earliest diff-index i such that for i..i+consec-1:
        right_sm > left_sm * ratio + delta
    """
    cond = right_sm > (left_sm * ratio + delta)
    if cond.shape[0] < consec:
        return None
    run = np.convolve(cond.astype(np.int32), np.ones(consec, dtype=np.int32), mode="valid")
    idxs = np.where(run == consec)[0]
    if idxs.size == 0:
        return None
    return int(idxs[0])


def seg_median(x: np.ndarray, a: int, b: int) -> float:
    s = x[a:b]
    if s.size == 0:
        return float("nan")
    return float(np.median(s))


@dataclass(frozen=True)
class SplitResult:
    demo_name: str
    T: int
    split_step: int | None
    right_median_pre: float | None
    right_median_post: float | None
    left_median_pre: float | None
    left_median_post: float | None


def analyze_demo(
    g: h5py.Group,
    demo_name: str,
    *,
    window: int,
    consec: int,
    ratio: float,
    delta: float,
) -> SplitResult:
    rp = g["obs/right_eef_pos"][:]  # (T,3)
    lp = g["obs/left_eef_pos"][:]  # (T,3)
    T = int(rp.shape[0])

    r_dp = np.linalg.norm(np.diff(rp, axis=0), axis=1)  # (T-1,)
    l_dp = np.linalg.norm(np.diff(lp, axis=0), axis=1)

    r_sm = rolling_mean(r_dp, window)
    l_sm = rolling_mean(l_dp, window)

    idx = find_crossing_idx(r_sm, l_sm, consec=consec, ratio=ratio, delta=delta)
    split_step = None if idx is None else int(idx + 1)  # convert diff-index -> step index

    if split_step is None:
        return SplitResult(demo_name, T, None, None, None, None, None)

    pre_end = max(split_step - 1, 0)  # diffs up to (split_step-1) are pre
    return SplitResult(
        demo_name=demo_name,
        T=T,
        split_step=split_step,
        right_median_pre=seg_median(r_dp, 0, pre_end),
        right_median_post=seg_median(r_dp, pre_end, r_dp.shape[0]),
        left_median_pre=seg_median(l_dp, 0, pre_end),
        left_median_post=seg_median(l_dp, pre_end, l_dp.shape[0]),
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hdf5", required=True)
    ap.add_argument("--demo-prefix", default="data/demo_")
    ap.add_argument("--num-demos", type=int, default=10)
    ap.add_argument("--start-idx", type=int, default=0)

    ap.add_argument("--window", type=int, default=21, help="rolling mean window (diff space)")
    ap.add_argument("--consec", type=int, default=12, help="consecutive points required")
    ap.add_argument("--ratio", type=float, default=1.15, help="right > left*ratio + delta")
    ap.add_argument("--delta", type=float, default=7e-4, help="right > left*ratio + delta")
    args = ap.parse_args()

    with h5py.File(args.hdf5, "r") as f:
        for i in range(args.start_idx, args.start_idx + args.num_demos):
            name = f"{args.demo_prefix}{i}"
            if name not in f:
                raise KeyError(f"Missing demo group: {name}")
            res = analyze_demo(
                f[name],
                demo_name=name,
                window=args.window,
                consec=args.consec,
                ratio=args.ratio,
                delta=args.delta,
            )
            if res.split_step is None:
                print(f"{name}: T={res.T} split_step=None")
            else:
                print(
                    f"{name}: T={res.T} split_step={res.split_step} "
                    f"right_med(pre,post)=({res.right_median_pre:.6f},{res.right_median_post:.6f}) "
                    f"left_med(pre,post)=({res.left_median_pre:.6f},{res.left_median_post:.6f})"
                )


if __name__ == "__main__":
    main()


