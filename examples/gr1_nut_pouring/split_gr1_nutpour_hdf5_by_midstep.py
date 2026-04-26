#!/usr/bin/env python3
"""
Split GR1 nut pouring demos in an HDF5 dataset into two HDF5 files by a per-demo split step.

Goal:
- Do NOT lose any fields.
- Split only along the *time axis* (axis 0) for datasets that look time-indexed.
- The two output files concatenated along time (per-dataset, per-demo) should reconstruct the original.

How split_step is chosen:
- Same heuristic as `find_gr1_nutpour_split_steps.py`:
  use rolling-mean motion magnitude of right/left end-effector positions and find
  the earliest sustained segment where right is significantly more active than left.

Default assumptions (matches generated_dataset_gr1_nut_pouring.hdf5):
- demos live under group: /data
- demo names: demo_*
- time length T inferred from /data/<demo>/obs/right_eef_pos (shape (T,3))

Example:
  python3 split_gr1_nutpour_hdf5_by_midstep.py \
    --hdf5 /llm_jzm/mt/data/generated_dataset_gr1_nut_pouring.hdf5
"""

from __future__ import annotations

import argparse
import os
from dataclasses import dataclass
from typing import Iterable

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
    """Return earliest diff-index i such that for i..i+consec-1: right_sm > left_sm*ratio + delta."""
    cond = right_sm > (left_sm * ratio + delta)
    if cond.shape[0] < consec:
        return None
    run = np.convolve(cond.astype(np.int32), np.ones(consec, dtype=np.int32), mode="valid")
    idxs = np.where(run == consec)[0]
    if idxs.size == 0:
        return None
    return int(idxs[0])


def compute_split_step(
    demo_g: h5py.Group,
    *,
    window: int,
    consec: int,
    ratio: float,
    delta: float,
) -> int | None:
    """Return split_step in step-space (1..T-1), or None if not found."""
    rp = demo_g["obs/right_eef_pos"][:]  # (T,3)
    lp = demo_g["obs/left_eef_pos"][:]  # (T,3)
    r_dp = np.linalg.norm(np.diff(rp, axis=0), axis=1)  # (T-1,)
    l_dp = np.linalg.norm(np.diff(lp, axis=0), axis=1)
    r_sm = rolling_mean(r_dp, window)
    l_sm = rolling_mean(l_dp, window)
    idx = find_crossing_idx(r_sm, l_sm, consec=consec, ratio=ratio, delta=delta)
    if idx is None:
        return None
    return int(idx + 1)  # diff-index -> step index


@dataclass(frozen=True)
class DemoSplit:
    T: int
    split_step: int  # step index in [0..T]
    part: str  # "pre" or "post"

    def slice_for_len(self, n0: int) -> tuple[int, int] | None:
        """
        Return (start,end) along axis0 for a dataset with first-dim n0.

        Rules:
        - If n0 == T: slice by [0:split_step] (pre) or [split_step:T] (post)
        - If n0 == T-1: slice by [0:split_step-1] (pre) or [split_step-1:T-1] (post)
        - Else: None (not time-indexed; copy whole dataset to both files)
        """
        if n0 == self.T:
            if self.part == "pre":
                return (0, self.split_step)
            return (self.split_step, self.T)
        if n0 == self.T - 1:
            cut = max(self.split_step - 1, 0)
            if self.part == "pre":
                return (0, cut)
            return (cut, self.T - 1)
        return None


def _copy_attrs(src: h5py.AttributeManager, dst: h5py.AttributeManager) -> None:
    for k, v in src.items():
        dst[k] = v


def _best_chunk0(src_chunks: tuple[int, ...] | None, new_len: int) -> tuple[int, ...] | None:
    if src_chunks is None:
        return None
    if len(src_chunks) == 0:
        return None
    c0 = src_chunks[0]
    c0 = max(1, min(int(c0), int(new_len) if new_len > 0 else 1))
    return (c0, *src_chunks[1:])


def _create_dst_dataset(
    dst_g: h5py.Group,
    name: str,
    src_d: h5py.Dataset,
    new_shape: tuple[int, ...],
) -> h5py.Dataset:
    # Try to preserve creation properties where possible.
    kwargs: dict = {}
    if src_d.chunks is not None:
        kwargs["chunks"] = _best_chunk0(src_d.chunks, new_shape[0] if len(new_shape) > 0 else 1)
    if src_d.compression is not None:
        kwargs["compression"] = src_d.compression
        if src_d.compression_opts is not None:
            kwargs["compression_opts"] = src_d.compression_opts
    if src_d.shuffle:
        kwargs["shuffle"] = True
    if src_d.fletcher32:
        kwargs["fletcher32"] = True
    # Note: scaleoffset is not exposed consistently across h5py versions; skip.
    fillvalue = getattr(src_d, "fillvalue", None)
    if fillvalue is not None:
        kwargs["fillvalue"] = fillvalue
    return dst_g.create_dataset(name, shape=new_shape, dtype=src_d.dtype, **kwargs)


def _copy_dataset_data(
    src_d: h5py.Dataset,
    dst_d: h5py.Dataset,
    *,
    start: int,
    end: int,
    chunk_len: int = 32,
) -> None:
    """Copy src_d[start:end,...] to dst_d[0:(end-start),...], chunked along axis0."""
    if dst_d.shape == ():
        dst_d[()] = src_d[()]
        return
    n = int(end - start)
    if n <= 0:
        return
    # Conservative chunk_len to avoid huge memory spikes (esp. image tensors).
    step = max(1, int(chunk_len))
    out0 = 0
    while out0 < n:
        take = min(step, n - out0)
        s0 = start + out0
        s1 = s0 + take
        dst_d[out0 : out0 + take, ...] = src_d[s0:s1, ...]
        out0 += take


def copy_group_split(
    src_g: h5py.Group,
    dst_g: h5py.Group,
    *,
    demo_split: DemoSplit,
    chunk_len: int,
) -> None:
    _copy_attrs(src_g.attrs, dst_g.attrs)
    for name, item in src_g.items():
        if isinstance(item, h5py.Group):
            sub = dst_g.create_group(name)
            copy_group_split(item, sub, demo_split=demo_split, chunk_len=chunk_len)
        elif isinstance(item, h5py.Dataset):
            # Decide whether to slice along axis0
            shp = item.shape
            if shp == ():
                dst_d = _create_dst_dataset(dst_g, name, item, ())
                _copy_dataset_data(item, dst_d, start=0, end=0, chunk_len=chunk_len)
                _copy_attrs(item.attrs, dst_d.attrs)
                continue
            n0 = int(shp[0]) if len(shp) >= 1 else 0
            sl = demo_split.slice_for_len(n0) if len(shp) >= 1 else None
            if sl is None:
                # Not time-indexed: copy whole dataset to both outputs.
                sl = (0, n0)
            start, end = sl
            new_shape = (int(end - start), *shp[1:])
            dst_d = _create_dst_dataset(dst_g, name, item, new_shape)
            _copy_dataset_data(item, dst_d, start=start, end=end, chunk_len=chunk_len)
            _copy_attrs(item.attrs, dst_d.attrs)
        else:
            raise TypeError(f"Unsupported HDF5 object type at {item.name}: {type(item)}")


def iter_demo_names(data_g: h5py.Group, demo_prefix: str) -> list[str]:
    names = [k for k in data_g.keys() if k.startswith(demo_prefix)]
    # Sort by the numeric suffix if present, else lexicographically.
    def key_fn(s: str):
        try:
            return (0, int(s[len(demo_prefix) :]))
        except Exception:
            return (1, s)

    return sorted(names, key=key_fn)


def ensure_can_write(path: str, overwrite: bool) -> None:
    if os.path.exists(path):
        if not overwrite:
            raise FileExistsError(f"Refusing to overwrite existing file: {path} (use --overwrite)")
        os.remove(path)

def _walk_dataset_paths(g: h5py.Group, prefix: str = "") -> Iterable[str]:
    for name, item in g.items():
        if isinstance(item, h5py.Dataset):
            yield prefix + name
        elif isinstance(item, h5py.Group):
            yield from _walk_dataset_paths(item, prefix + name + "/")


def _verify_reconstruct_demo(
    src_demo: h5py.Group,
    pre_demo: h5py.Group,
    post_demo: h5py.Group,
    *,
    T: int,
    max_paths: int | None,
) -> None:
    # Use right_eef_pos time split as the reference for concatenation.
    pre_T = int(pre_demo["obs/right_eef_pos"].shape[0])
    post_T = int(post_demo["obs/right_eef_pos"].shape[0])
    if pre_T + post_T != T:
        raise AssertionError(f"{src_demo.name}: pre_T+post_T != T ({pre_T}+{post_T}!={T})")

    paths = list(_walk_dataset_paths(src_demo))
    if max_paths is not None:
        paths = paths[: int(max_paths)]

    for p in paths:
        sd = src_demo[p]
        ad = pre_demo[p]
        bd = post_demo[p]

        if sd.shape == ():
            if ad.shape != () or bd.shape != () or sd[()] != ad[()] or sd[()] != bd[()]:
                raise AssertionError(f"{src_demo.name}/{p}: scalar mismatch")
            continue

        if len(sd.shape) >= 1 and int(sd.shape[0]) == T:
            cat = np.concatenate([ad[...], bd[...]], axis=0)
            if not np.array_equal(cat, sd[...]):
                raise AssertionError(f"{src_demo.name}/{p}: concat mismatch for time-indexed dataset")
        else:
            if not np.array_equal(ad[...], sd[...]) or not np.array_equal(bd[...], sd[...]):
                raise AssertionError(f"{src_demo.name}/{p}: non-time dataset mismatch (should be copied)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hdf5", required=True, help="input .hdf5 path")
    ap.add_argument("--out-pre", default=None, help="output pre .hdf5 path (default: <in>_pre.hdf5)")
    ap.add_argument("--out-post", default=None, help="output post .hdf5 path (default: <in>_post.hdf5)")
    ap.add_argument("--overwrite", action="store_true")

    ap.add_argument("--demo-parent", default="data", help="group containing demos (default: data)")
    ap.add_argument("--demo-prefix", default="demo_", help="demo name prefix under demo-parent (default: demo_)")

    ap.add_argument("--window", type=int, default=21, help="rolling mean window (diff space)")
    ap.add_argument("--consec", type=int, default=12, help="consecutive points required")
    ap.add_argument("--ratio", type=float, default=1.15, help="right > left*ratio + delta")
    ap.add_argument("--delta", type=float, default=7e-4, help="right > left*ratio + delta")

    ap.add_argument(
        "--fallback",
        choices=["mid", "error", "skip"],
        default="mid",
        help="what to do if heuristic can't find split_step for a demo",
    )
    ap.add_argument("--chunk-len", type=int, default=16, help="copy chunk length along time axis")
    ap.add_argument("--max-demos", type=int, default=None, help="optional limit for debugging")
    ap.add_argument(
        "--verify",
        action="store_true",
        help="verify (by loading arrays) that pre/post reconstruct the original (can be slow)",
    )
    ap.add_argument(
        "--verify-max-paths",
        type=int,
        default=12,
        help="when --verify, max dataset paths to check per demo (default: 12)",
    )
    ap.add_argument(
        "--print-splits",
        action="store_true",
        help="print per-demo split_step and resulting pre/post lengths",
    )
    args = ap.parse_args()

    in_path = args.hdf5
    out_pre = args.out_pre or (os.path.splitext(in_path)[0] + "_pre.hdf5")
    out_post = args.out_post or (os.path.splitext(in_path)[0] + "_post.hdf5")

    ensure_can_write(out_pre, args.overwrite)
    ensure_can_write(out_post, args.overwrite)

    with h5py.File(in_path, "r") as f_in, h5py.File(out_pre, "w") as f_pre, h5py.File(
        out_post, "w"
    ) as f_post:
        # Copy root attrs
        _copy_attrs(f_in.attrs, f_pre.attrs)
        _copy_attrs(f_in.attrs, f_post.attrs)

        # Copy top-level groups: split demo-parent; other groups copy whole into both.
        for top_name, top_item in f_in.items():
            if top_name != args.demo_parent:
                # For non-demo groups, copy whole (identical) to both.
                src_g = f_in[top_name]
                dst_g_pre = f_pre.create_group(top_name)
                dst_g_post = f_post.create_group(top_name)
                # Copy recursively without slicing (treat as not time-indexed).
                dummy = DemoSplit(T=0, split_step=0, part="pre")
                copy_group_split(src_g, dst_g_pre, demo_split=dummy, chunk_len=args.chunk_len)
                copy_group_split(src_g, dst_g_post, demo_split=dummy, chunk_len=args.chunk_len)
                continue

            src_data = f_in[top_name]
            dst_data_pre = f_pre.create_group(top_name)
            dst_data_post = f_post.create_group(top_name)
            _copy_attrs(src_data.attrs, dst_data_pre.attrs)
            _copy_attrs(src_data.attrs, dst_data_post.attrs)

            demo_names = iter_demo_names(src_data, args.demo_prefix)
            if args.max_demos is not None:
                demo_names = demo_names[: int(args.max_demos)]

            for dn in demo_names:
                src_demo = src_data[dn]
                # Infer T from obs/right_eef_pos
                rp = src_demo["obs/right_eef_pos"]
                if rp.ndim < 1:
                    raise ValueError(f"Unexpected shape for {src_demo.name}/obs/right_eef_pos: {rp.shape}")
                T = int(rp.shape[0])

                split_step = compute_split_step(
                    src_demo, window=args.window, consec=args.consec, ratio=args.ratio, delta=args.delta
                )
                used_fallback = False
                if split_step is None:
                    if args.fallback == "error":
                        raise RuntimeError(f"Could not find split_step for {src_demo.name}")
                    if args.fallback == "skip":
                        continue
                    split_step = T // 2
                    used_fallback = True

                # Clamp for safety
                split_step = int(max(0, min(split_step, T)))

                pre_demo = dst_data_pre.create_group(dn)
                post_demo = dst_data_post.create_group(dn)

                copy_group_split(
                    src_demo,
                    pre_demo,
                    demo_split=DemoSplit(T=T, split_step=split_step, part="pre"),
                    chunk_len=args.chunk_len,
                )
                copy_group_split(
                    src_demo,
                    post_demo,
                    demo_split=DemoSplit(T=T, split_step=split_step, part="post"),
                    chunk_len=args.chunk_len,
                )

                if args.verify:
                    _verify_reconstruct_demo(
                        src_demo,
                        pre_demo,
                        post_demo,
                        T=T,
                        max_paths=args.verify_max_paths,
                    )

                if args.print_splits:
                    pre_T = int(pre_demo["obs/right_eef_pos"].shape[0])
                    post_T = int(post_demo["obs/right_eef_pos"].shape[0])
                    fb = " (fallback)" if used_fallback else ""
                    print(f"{dn}: T={T} split_step={split_step} pre={pre_T} post={post_T}{fb}")

    print(f"Wrote:\n  pre : {out_pre}\n  post: {out_post}")


if __name__ == "__main__":
    main()


