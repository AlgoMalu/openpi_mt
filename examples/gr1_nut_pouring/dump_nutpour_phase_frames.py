#!/usr/bin/env python3
# pyright: reportMissingImports=false
# pyright: reportMissingModuleSource=false
"""
Dump the video frames corresponding to:
  - pre_end_step (end of left-dominant phase)
  - post_start_step (start of right-dominant phase)

For the LeRobot Nut-Pouring-task dataset (video stored as mp4 under videos/).

This script:
1) Loads episode parquet to get per-step timestamps.
2) Computes phase bounds (pre_end_step/post_start_step) using the same heuristic as
   analyze_lerobot_nutpour_split_steps.py (phase_bounds).
3) Decodes the video frame at those timestamps and writes PNGs + a side-by-side comparison.

Example:
  python dump_nutpour_phase_frames.py \\
    --repo /llm_jzm/mt/data/Nut-Pouring-task \\
    --episode-index 0 \\
    --out-dir /llm_jzm/mt/openpi/examples/gr1_nut_pouring/_debug_frames
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from PIL import Image, ImageDraw, ImageFont

from lerobot.common.datasets.video_utils import decode_video_frames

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


def _load_modality_slices(modality_path: Path) -> tuple[slice, slice]:
    mod = json.loads(modality_path.read_text())
    a = mod["action"]
    l0, l1 = int(a["left_arm"]["start"]), int(a["left_arm"]["end"])
    lh0, lh1 = int(a["left_hand"]["start"]), int(a["left_hand"]["end"])
    r0, r1 = int(a["right_arm"]["start"]), int(a["right_arm"]["end"])
    rh0, rh1 = int(a["right_hand"]["start"]), int(a["right_hand"]["end"])
    left = slice(min(l0, lh0), max(l1, lh1))
    right = slice(min(r0, rh0), max(r1, rh1))
    return left, right


def _side_energy(d: np.ndarray, *, mode: str, topk: int) -> np.ndarray:
    if d.ndim != 2:
        raise ValueError(f"Expected 2D array, got {d.shape}")
    if d.shape[1] == 0:
        return np.zeros((d.shape[0],), dtype=np.float64)
    x = d.astype(np.float64, copy=False)
    if mode == "l2":
        return np.linalg.norm(x, axis=1)
    if mode == "l1":
        return np.sum(np.abs(x), axis=1)
    if mode == "maxabs":
        return np.max(np.abs(x), axis=1)
    if mode == "topk_l2":
        k = int(max(1, min(topk, x.shape[1])))
        sq = x * x
        part = np.partition(sq, -k, axis=1)[:, -k:]
        return np.sqrt(np.sum(part, axis=1))
    raise ValueError(f"Unknown energy mode: {mode}")


def compute_phase_bounds(
    actions: np.ndarray,
    *,
    left_slice: slice,
    right_slice: slice,
    window: int,
    dom_consec: int,
    dom_ratio: float,
    dom_delta: float,
    energy_mode: str,
    energy_topk: int,
) -> tuple[int | None, int | None]:
    """
    (pre_end_step, post_start_step) where:
      - pre: start..left-dominant END
      - post: right-dominant START..end
    """
    T = int(actions.shape[0])
    if T < 3:
        return (None, None)

    da = np.diff(actions, axis=0)  # (T-1, D)
    l_mag = _side_energy(da[:, left_slice], mode=energy_mode, topk=energy_topk)
    r_mag = _side_energy(da[:, right_slice], mode=energy_mode, topk=energy_topk)
    l_sm = rolling_mean(l_mag, window)
    r_sm = rolling_mean(r_mag, window)

    r_start = find_crossing_idx(r_sm, l_sm, consec=dom_consec, ratio=dom_ratio, delta=dom_delta)
    if r_start is None:
        return (None, None)

    l_dom = l_sm > (r_sm * dom_ratio + dom_delta)
    if l_dom.shape[0] < dom_consec:
        return (None, int(r_start + 1))
    l_run = np.convolve(l_dom.astype(np.int32), np.ones(dom_consec, dtype=np.int32), mode="valid")
    l_starts = np.where(l_run == dom_consec)[0]
    l_starts = l_starts[l_starts < r_start]
    if l_starts.size == 0:
        return (None, int(r_start + 1))
    l_last_start = int(l_starts[-1])
    l_end = int(l_last_start + dom_consec - 1)  # inclusive diff-index

    pre_end_step = int(max(0, min(l_end + 1, T)))
    post_start_step = int(max(0, min(r_start + 1, T)))
    return (pre_end_step, post_start_step)


def _episode_parquet_path(repo: Path, ep: int, *, info: dict) -> Path:
    data_tpl = info["data_path"]
    chunks_size = int(info.get("chunks_size", 1000))
    episode_chunk = ep // chunks_size
    rel = data_tpl.format(episode_chunk=episode_chunk, episode_index=ep)
    return repo / rel


def _episode_video_path(repo: Path, ep: int, *, info: dict, video_key: str) -> Path:
    video_tpl = info.get("video_path")
    if not video_tpl:
        raise ValueError("info.json has no video_path (dataset has no videos)")
    chunks_size = int(info.get("chunks_size", 1000))
    episode_chunk = ep // chunks_size
    rel = video_tpl.format(episode_chunk=episode_chunk, episode_index=ep, video_key=video_key)
    return repo / rel


def _read_timestamps(parquet_path: Path) -> np.ndarray:
    t = pq.read_table(parquet_path, columns=["timestamp"])
    ts = np.asarray(t["timestamp"].to_pylist(), dtype=np.float64)
    return ts


def _read_actions(parquet_path: Path, action_key: str) -> np.ndarray:
    t = pq.read_table(parquet_path, columns=[action_key])
    actions = np.asarray(t[action_key].to_pylist(), dtype=np.float64)
    if actions.ndim != 2:
        raise ValueError(f"Unexpected {action_key} shape from {parquet_path}: {actions.shape}")
    return actions


def _to_pil_rgb(chw01: np.ndarray) -> Image.Image:
    # input: (3,H,W) float in [0,1]
    x = np.clip(chw01 * 255.0, 0, 255).astype(np.uint8)
    hwc = np.transpose(x, (1, 2, 0))
    return Image.fromarray(hwc, mode="RGB")


def _label(im: Image.Image, text: str) -> Image.Image:
    out = im.copy()
    draw = ImageDraw.Draw(out)
    try:
        font = ImageFont.load_default()
    except Exception:
        font = None
    pad = 6
    draw.rectangle([0, 0, out.size[0], 18 + 2 * pad], fill=(0, 0, 0))
    draw.text((pad, pad), text, fill=(255, 255, 255), font=font)
    return out


def _side_by_side(a: Image.Image, b: Image.Image) -> Image.Image:
    ha = a.size[1]
    hb = b.size[1]
    h = max(ha, hb)
    wa, wb = a.size[0], b.size[0]
    out = Image.new("RGB", (wa + wb, h), (0, 0, 0))
    out.paste(a, (0, 0))
    out.paste(b, (wa, 0))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True, help="LeRobot dataset root path (contains meta/ and data/ and videos/)")
    ap.add_argument("--episode-index", type=int, required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--video-key", default="observation.images.ego_view")
    ap.add_argument("--action-key", default="action")
    ap.add_argument(
        "--offsets",
        default="5,10,15,20,25",
        help="comma-separated step offsets. Will export: pre_end_step+off and post_start_step-off",
    )

    # Phase bound params
    ap.add_argument("--window", type=int, default=21)
    ap.add_argument("--dom-consec", type=int, default=12)
    ap.add_argument("--dom-ratio", type=float, default=1.15)
    ap.add_argument("--dom-delta", type=float, default=7e-4)
    ap.add_argument("--energy-mode", choices=["l2", "l1", "topk_l2", "maxabs"], default="topk_l2")
    ap.add_argument("--energy-topk", type=int, default=3)

    # Video decode tolerance
    ap.add_argument("--tolerance-mult", type=float, default=1.5, help="tolerance_s = tolerance_mult / fps")
    ap.add_argument("--backend", default=None, help="video backend (torchcodec/pyav/video_reader); default auto")
    args = ap.parse_args()

    repo = Path(args.repo)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    info = json.loads((repo / "meta" / "info.json").read_text())
    modality_path = repo / "meta" / "modality.json"
    left_slice, right_slice = _load_modality_slices(modality_path)

    parquet_path = _episode_parquet_path(repo, args.episode_index, info=info)
    video_path = _episode_video_path(repo, args.episode_index, info=info, video_key=args.video_key)
    if not parquet_path.exists():
        raise FileNotFoundError(parquet_path)
    if not video_path.exists():
        raise FileNotFoundError(video_path)

    timestamps = _read_timestamps(parquet_path)
    actions = _read_actions(parquet_path, args.action_key)
    T = int(actions.shape[0])

    pre_end_step, post_start_step = compute_phase_bounds(
        actions,
        left_slice=left_slice,
        right_slice=right_slice,
        window=args.window,
        dom_consec=args.dom_consec,
        dom_ratio=args.dom_ratio,
        dom_delta=args.dom_delta,
        energy_mode=args.energy_mode,
        energy_topk=args.energy_topk,
    )
    if pre_end_step is None or post_start_step is None:
        raise RuntimeError(f"Could not compute phase bounds for episode {args.episode_index}: {pre_end_step=}, {post_start_step=}")

    pre_end_step = int(max(0, min(pre_end_step, T - 1)))
    post_start_step = int(max(0, min(post_start_step, T - 1)))

    # Parse offsets
    offsets = []
    for s in str(args.offsets).split(","):
        s = s.strip()
        if not s:
            continue
        offsets.append(int(s))
    offsets = sorted(set(offsets))

    # Collect step indices to export
    req_steps: list[tuple[str, int]] = []
    req_steps.append(("pre_end", pre_end_step))
    req_steps.append(("post_start", post_start_step))
    for off in offsets:
        req_steps.append((f"pre_plus_{off}", int(pre_end_step + off)))
        req_steps.append((f"post_minus_{off}", int(post_start_step - off)))

    # Clamp and dedup by step
    step_to_tags: dict[int, list[str]] = {}
    for tag, st in req_steps:
        st = int(max(0, min(st, T - 1)))
        step_to_tags.setdefault(st, []).append(tag)

    steps_sorted = sorted(step_to_tags.keys())
    ts_list = [float(timestamps[s]) for s in steps_sorted]

    fps = float(info.get("fps", 20))
    tol_s = float(args.tolerance_mult) / fps

    frames = decode_video_frames(video_path, ts_list, tolerance_s=tol_s, backend=args.backend)
    # frames: (N,C,H,W) float32 [0,1]

    stem = f"episode_{args.episode_index:06d}"
    written: list[Path] = []

    # Save all requested frames
    for i, step in enumerate(steps_sorted):
        t = ts_list[i]
        im = _to_pil_rgb(frames[i].cpu().numpy())
        tags = step_to_tags[step]
        tag_txt = ",".join(tags)
        im_l = _label(im, f"{tag_txt}  step={step}  t={t:.3f}s")
        out_path = out_dir / f"{stem}_{tag_txt}_step_{step:04d}.png"
        im_l.save(out_path)
        written.append(out_path)

    # Also save the classic side-by-side (pre_end vs post_start)
    t_pre = float(timestamps[pre_end_step])
    t_post = float(timestamps[post_start_step])
    # Find their frames back from decoded list
    idx_pre = steps_sorted.index(pre_end_step)
    idx_post = steps_sorted.index(post_start_step)
    f_pre = _to_pil_rgb(frames[idx_pre].cpu().numpy())
    f_post = _to_pil_rgb(frames[idx_post].cpu().numpy())
    f_pre_l = _label(f_pre, f"pre_end_step={pre_end_step}  t={t_pre:.3f}s")
    f_post_l = _label(f_post, f"post_start_step={post_start_step}  t={t_post:.3f}s")
    combo = _side_by_side(f_pre_l, f_post_l)
    p3 = out_dir / f"{stem}_pre_vs_post.png"
    combo.save(p3)
    written.append(p3)

    print("video:", str(video_path))
    print("parquet:", str(parquet_path))
    print(
        f"T={T} pre_end_step={pre_end_step} (t={t_pre:.3f}) post_start_step={post_start_step} (t={t_post:.3f}) "
        f"offsets={offsets} tol_s={tol_s:.4f}"
    )
    print("wrote:")
    for p in written:
        print(" ", str(p))


if __name__ == "__main__":
    main()


