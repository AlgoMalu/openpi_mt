#!/usr/bin/env python3
# pyright: reportMissingImports=false
# pyright: reportMissingModuleSource=false
"""
Analyze per-episode split step (pre/post) for LeRobot Nut-Pouring-task dataset.

We mimic the old HDF5 heuristic but adapt it to LeRobot parquet:
- Use action *change magnitude* (L2 norm of diff across time) as motion proxy.
- Split action dimensions into left/right using meta/modality.json.
- Smooth with rolling mean.
- Option A (crossing): find earliest diff-index i where for i..i+consec-1:
      right_sm > left_sm * ratio + delta
  then split_step = i + 1 in step space.
- Option B (vacuum-aware): detect a "low-activity gap" between left-dominant phase and right-dominant phase,
  then split at the gap midpoint (or right start). This helps avoid counting "dead time" into pre.
- Diagnostics: quantify "leakage" (how much the non-dominant side still moves) during dominant segments.

Output:
- For first N episodes: T, split_step, pre_len, post_len, and whether fallback was used.
- Summary stats for pre/post lengths.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from typing import TYPE_CHECKING

if TYPE_CHECKING:  # pragma: no cover
    import numpy as np  # type: ignore[import-not-found]
    import pyarrow.parquet as pq  # type: ignore[import-not-found]


def rolling_mean(x: np.ndarray, w: int) -> np.ndarray:
    import numpy as np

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
    import numpy as np

    """Return earliest diff-index i such that for i..i+consec-1: right_sm > left_sm*ratio + delta."""
    cond = right_sm > (left_sm * ratio + delta)
    if cond.shape[0] < consec:
        return None
    run = np.convolve(cond.astype(np.int32), np.ones(consec, dtype=np.int32), mode="valid")
    idxs = np.where(run == consec)[0]
    if idxs.size == 0:
        return None
    return int(idxs[0])


def _load_action_matrix(parquet_path: Path, action_key: str) -> np.ndarray:
    import numpy as np
    import pyarrow.parquet as pq

    """
    Returns actions array shape (T, D) in float64.
    LeRobot v2.0 often stores action as list<double> per row.
    """
    t = pq.read_table(parquet_path, columns=[action_key])
    col = t[action_key]
    # list<...> column -> python list per row -> np array
    actions = np.asarray(col.to_pylist(), dtype=np.float64)
    if actions.ndim != 2:
        raise ValueError(f"Unexpected {action_key} array shape from {parquet_path}: {actions.shape}")
    return actions


def _load_modality_slices(modality_path: Path) -> tuple[slice, slice]:
    mod = json.loads(modality_path.read_text())
    # Nut-Pouring-task modality.json has: action.left_arm/right_arm/left_hand/right_hand with start/end
    a = mod["action"]
    l0, l1 = int(a["left_arm"]["start"]), int(a["left_arm"]["end"])
    lh0, lh1 = int(a["left_hand"]["start"]), int(a["left_hand"]["end"])
    r0, r1 = int(a["right_arm"]["start"]), int(a["right_arm"]["end"])
    rh0, rh1 = int(a["right_hand"]["start"]), int(a["right_hand"]["end"])
    # Expect contiguous halves: left [0:13], right [13:26] in this dataset
    left = slice(min(l0, lh0), max(l1, lh1))
    right = slice(min(r0, rh0), max(r1, rh1))
    return left, right


@dataclass(frozen=True)
class SplitResult:
    episode_index: int
    T: int
    split_step_crossing: int | None
    split_step_vacuum: int | None
    pre_end_step: int | None  # inclusive end in step-space for pre (we report length as pre_end_step)
    post_start_step: int | None  # start in step-space for post
    used_fallback: bool
    pre_len: int
    post_len: int
    vacuum_start: int | None  # diff-index
    vacuum_end: int | None  # diff-index (exclusive)
    vacuum_len: int
    phase_vacuum_len: int


def compute_split_step_from_actions(
    actions: np.ndarray,
    *,
    left_slice: slice,
    right_slice: slice,
    window: int,
    consec: int,
    ratio: float,
    delta: float,
) -> int | None:
    import numpy as np

    T = int(actions.shape[0])
    if T < 3:
        return None

    # Use action delta magnitude as motion proxy.
    da = np.diff(actions, axis=0)  # (T-1, D)
    l_mag = np.linalg.norm(da[:, left_slice], axis=1)
    r_mag = np.linalg.norm(da[:, right_slice], axis=1)

    l_sm = rolling_mean(l_mag, window)
    r_sm = rolling_mean(r_mag, window)

    idx = find_crossing_idx(r_sm, l_sm, consec=consec, ratio=ratio, delta=delta)
    if idx is None:
        return None
    return int(idx + 1)  # diff-index -> step index


EnergyMode = Literal["l2", "l1", "topk_l2", "maxabs"]


def _side_energy(d: "np.ndarray", *, mode: EnergyMode, topk: int) -> "np.ndarray":
    """
    Compute per-timestep motion energy for a (T-1, D) delta-action matrix for ONE side.
    Returns shape (T-1,).

    Why multiple modes:
    - If only a few joints move at onset, full L2 over all dims can under-emphasize motion.
      topk_l2 / maxabs are more sensitive to sparse motion.
    """
    import numpy as np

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
        # squared per-dim, take top-k per row
        sq = x * x
        # partial sort: kth largest => partition at -k
        part = np.partition(sq, -k, axis=1)[:, -k:]
        return np.sqrt(np.sum(part, axis=1))
    raise ValueError(f"Unknown energy mode: {mode}")


def compute_phase_bounds(
    actions: "np.ndarray",
    *,
    left_slice: slice,
    right_slice: slice,
    window: int,
    dom_consec: int,
    dom_ratio: float,
    dom_delta: float,
    energy_mode: EnergyMode = "l2",
    energy_topk: int = 3,
) -> tuple[int | None, int | None]:
    """
    Compute (pre_end_step, post_start_step) following:
      - pre: from step 0 .. left-dominant END (inclusive)
      - post: from right-dominant START .. end

    Returns:
      pre_end_step: step index in [0..T], interpreted as *length* of pre (i.e. pre_len = pre_end_step)
      post_start_step: step index in [0..T]

    Notes on indices:
      - diff-space has length (T-1). A diff-index i corresponds to transition step i -> i+1.
      - If left-dominant segment ends at diff-index e (inclusive), then the last step in pre is (e+1),
        so pre_len = e+1.
      - If right-dominant segment starts at diff-index s, then post starts at step (s+1).
    """
    import numpy as np

    T = int(actions.shape[0])
    if T < 3:
        return (None, None)

    da = np.diff(actions, axis=0)  # (T-1, D)
    l_mag = _side_energy(da[:, left_slice], mode=energy_mode, topk=energy_topk)
    r_mag = _side_energy(da[:, right_slice], mode=energy_mode, topk=energy_topk)
    l_sm = rolling_mean(l_mag, window)
    r_sm = rolling_mean(r_mag, window)

    # Right-dominant start (diff-space)
    r_start = find_crossing_idx(r_sm, l_sm, consec=dom_consec, ratio=dom_ratio, delta=dom_delta)
    if r_start is None:
        return (None, None)

    # Find last sustained left-dominant run that occurs strictly before r_start.
    l_dom = l_sm > (r_sm * dom_ratio + dom_delta)
    if l_dom.shape[0] < dom_consec:
        return (None, None)
    l_run = np.convolve(l_dom.astype(np.int32), np.ones(dom_consec, dtype=np.int32), mode="valid")
    l_starts = np.where(l_run == dom_consec)[0]
    l_starts = l_starts[l_starts < r_start]
    if l_starts.size == 0:
        return (None, int(r_start + 1))
    l_last_start = int(l_starts[-1])
    l_end = int(l_last_start + dom_consec - 1)  # inclusive diff-index

    pre_end_step = int(l_end + 1)
    post_start_step = int(r_start + 1)
    pre_end_step = int(max(0, min(pre_end_step, T)))
    post_start_step = int(max(0, min(post_start_step, T)))
    return (pre_end_step, post_start_step)


@dataclass(frozen=True)
class LeakageStats:
    # Computed on diff-space indices [a:b) (exclusive of b)
    len: int
    other_over_dom_mean: float
    other_over_dom_p95: float
    frac_other_gt_dom_mul: float  # fraction where other > dom * leak_ratio
    frac_other_gt_abs: float  # fraction where other > leak_abs


def _leakage_stats(dom: "np.ndarray", other: "np.ndarray", a: int, b: int, *, leak_ratio: float, leak_abs: float) -> LeakageStats:
    import numpy as np

    if a >= b:
        return LeakageStats(0, float("nan"), float("nan"), float("nan"), float("nan"))
    d = dom[a:b].astype(np.float64, copy=False)
    o = other[a:b].astype(np.float64, copy=False)
    eps = 1e-9
    ratio = o / (d + eps)
    return LeakageStats(
        len=int(b - a),
        other_over_dom_mean=float(np.mean(ratio)),
        other_over_dom_p95=float(np.quantile(ratio, 0.95)),
        frac_other_gt_dom_mul=float(np.mean(o > d * float(leak_ratio))),
        frac_other_gt_abs=float(np.mean(o > float(leak_abs))),
    )


def _longest_run(mask: "np.ndarray") -> tuple[int | None, int | None]:
    """
    Return (start,end_exclusive) for the longest True run in a 1D boolean array.
    If no True, returns (None,None).
    """
    import numpy as np

    if mask.size == 0:
        return (None, None)
    idx = np.flatnonzero(mask)
    if idx.size == 0:
        return (None, None)
    # split into contiguous runs
    breaks = np.where(np.diff(idx) != 1)[0]
    starts = np.r_[idx[0], idx[breaks + 1]]
    ends = np.r_[idx[breaks] + 1, idx[-1] + 1]  # exclusive
    lens = ends - starts
    j = int(np.argmax(lens))
    return int(starts[j]), int(ends[j])


def compute_vacuum_gap_and_split(
    actions: "np.ndarray",
    *,
    left_slice: slice,
    right_slice: slice,
    window: int,
    # Dominance thresholds (diff-space) to define left-dominant / right-dominant phases.
    dom_consec: int = 12,
    dom_ratio: float = 1.15,
    dom_delta: float = 7e-4,
    # Vacuum threshold based on total motion magnitude quantile.
    vacuum_q: float = 0.20,
    min_gap: int = 6,
    split_mode: str = "mid",  # "mid" or "right_start"
) -> tuple[int | None, int | None, int | None, int]:
    """
    Returns (vac_start, vac_end, split_step, vac_len)
      - vac_* are diff-indices in [0..T-2], end is exclusive
      - split_step is step index in [0..T]
    """
    import numpy as np

    T = int(actions.shape[0])
    if T < 3:
        return (None, None, None, 0)

    da = np.diff(actions, axis=0)  # (T-1, D)
    # keep default l2 here; phase_bounds is the main path for sparsity-robust split
    l_mag = np.linalg.norm(da[:, left_slice], axis=1)
    r_mag = np.linalg.norm(da[:, right_slice], axis=1)
    l_sm = rolling_mean(l_mag, window)
    r_sm = rolling_mean(r_mag, window)
    tot = l_sm + r_sm

    vac_thr = float(np.quantile(tot, vacuum_q))

    # Define left/right dominant masks (more robust than per-side "active" for this dataset).
    l_dom = l_sm > (r_sm * dom_ratio + dom_delta)
    r_dom = r_sm > (l_sm * dom_ratio + dom_delta)
    vacuum = tot <= vac_thr

    # Find first sustained right-dominant segment start (diff-space).
    r_start = find_crossing_idx(r_sm, l_sm, consec=dom_consec, ratio=dom_ratio, delta=dom_delta)
    if r_start is None:
        return (None, None, None, 0)

    # Find last sustained left-dominant segment that occurs before r_start.
    # Use run detection: starts where l_dom holds for dom_consec points.
    if l_dom.shape[0] < dom_consec:
        return (None, None, None, 0)
    l_run = np.convolve(l_dom.astype(np.int32), np.ones(dom_consec, dtype=np.int32), mode="valid")
    l_starts = np.where(l_run == dom_consec)[0]
    l_starts = l_starts[l_starts < r_start]
    if l_starts.size == 0:
        return (None, None, None, 0)
    l_last_start = int(l_starts[-1])
    l_end = int(l_last_start + dom_consec - 1)  # inclusive diff-index

    # Candidate region: after early left phase and before right phase begins.
    lo = max(0, min(l_end + 1, r_start))
    hi = max(0, r_start)
    if hi - lo <= 1:
        return (None, None, None, 0)
    vac_mask = np.zeros_like(vacuum, dtype=bool)
    # Also require neither side is dominant during vacuum.
    vac_mask[lo:hi] = vacuum[lo:hi] & (~l_dom[lo:hi]) & (~r_dom[lo:hi])

    vac_s, vac_e = _longest_run(vac_mask)
    if vac_s is None or vac_e is None:
        return (None, None, None, 0)
    vac_len = int(vac_e - vac_s)
    if vac_len < int(min_gap):
        return (int(vac_s), int(vac_e), None, vac_len)

    if split_mode == "right_start":
        split_step = int(vac_e + 1)  # end of vacuum -> step
    else:
        # midpoint of vacuum in diff-space -> step index (+1)
        mid = (vac_s + vac_e) // 2
        split_step = int(mid + 1)
    split_step = int(max(0, min(split_step, T)))
    return int(vac_s), int(vac_e), split_step, vac_len


def main() -> None:
    import numpy as np

    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True, help="LeRobot dataset root path (contains meta/ and data/)")
    ap.add_argument("--num-episodes", type=int, default=100)
    ap.add_argument("--start-idx", type=int, default=0)
    ap.add_argument("--action-key", default="action", help="column name for actions (Nut-Pouring-task uses 'action')")
    ap.add_argument("--window", type=int, default=21)
    ap.add_argument("--consec", type=int, default=12)
    ap.add_argument("--ratio", type=float, default=1.15)
    ap.add_argument("--delta", type=float, default=7e-4)
    ap.add_argument("--fallback", choices=["mid", "skip", "none"], default="mid")
    ap.add_argument(
        "--split-mode",
        choices=["cross", "vacuum", "phase_bounds"],
        default="cross",
        help="cross: single split_step by dominance crossing; vacuum: split at vacuum midpoint; phase_bounds: pre=start..left_end, post=right_start..end",
    )
    ap.add_argument("--vacuum-q", type=float, default=0.20, help="quantile for defining total-magnitude 'vacuum' threshold")
    ap.add_argument("--min-gap", type=int, default=6, help="minimum vacuum run length in diff-space to accept")
    ap.add_argument("--vacuum-split-mode", choices=["mid", "right_start"], default="mid")
    ap.add_argument("--dom-consec", type=int, default=12, help="consecutive points for dominance detection")
    ap.add_argument("--dom-ratio", type=float, default=1.15, help="dominance ratio: side > other*ratio + delta")
    ap.add_argument("--dom-delta", type=float, default=7e-4, help="dominance delta: side > other*ratio + delta")
    ap.add_argument("--energy-mode", choices=["l2", "l1", "topk_l2", "maxabs"], default="l2", help="motion energy aggregation per side")
    ap.add_argument("--energy-topk", type=int, default=3, help="for topk_l2: how many dims to keep per side")
    ap.add_argument("--leak-ratio", type=float, default=0.30, help="count as 'large leakage' if other > dom * leak_ratio")
    ap.add_argument(
        "--leak-abs-q",
        type=float,
        default=0.50,
        help="absolute leakage threshold is quantile(leak_abs_q) of each episode's total-magnitude (l_sm+r_sm)",
    )
    args = ap.parse_args()

    repo = Path(args.repo)
    info = json.loads((repo / "meta" / "info.json").read_text())
    data_tpl = info["data_path"]  # e.g. data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet

    modality_path = repo / "meta" / "modality.json"
    if not modality_path.exists():
        raise FileNotFoundError(f"Missing modality.json at {modality_path}")
    left_slice, right_slice = _load_modality_slices(modality_path)

    results: list[SplitResult] = []
    fallback_cnt = 0
    none_cnt = 0
    skip_cnt = 0
    vacuum_missing_cnt = 0
    vacuum_too_short_cnt = 0
    phase_missing_left_cnt = 0
    phase_missing_right_cnt = 0
    phase_overlap_cnt = 0
    leak_rows = []

    for ep in range(args.start_idx, args.start_idx + args.num_episodes):
        episode_chunk = ep // int(info.get("chunks_size", 1000))
        rel = data_tpl.format(episode_chunk=episode_chunk, episode_index=ep)
        p = repo / rel
        if not p.exists():
            print(f"episode_{ep:06d}: MISSING parquet at {p}")
            break

        actions = _load_action_matrix(p, args.action_key)
        T = int(actions.shape[0])
        split_cross = compute_split_step_from_actions(
            actions,
            left_slice=left_slice,
            right_slice=right_slice,
            window=args.window,
            consec=args.consec,
            ratio=args.ratio,
            delta=args.delta,
        )

        vac_s, vac_e, split_vac, vac_len = compute_vacuum_gap_and_split(
            actions,
            left_slice=left_slice,
            right_slice=right_slice,
            window=args.window,
            dom_consec=args.dom_consec,
            dom_ratio=args.dom_ratio,
            dom_delta=args.dom_delta,
            vacuum_q=args.vacuum_q,
            min_gap=args.min_gap,
            split_mode=args.vacuum_split_mode,
        )
        if split_vac is None:
            if vac_s is None:
                vacuum_missing_cnt += 1
            elif vac_len < int(args.min_gap):
                vacuum_too_short_cnt += 1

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
        if post_start_step is None:
            phase_missing_right_cnt += 1
        if pre_end_step is None:
            phase_missing_left_cnt += 1
        phase_vac_len = 0
        if pre_end_step is not None and post_start_step is not None:
            phase_vac_len = int(max(0, post_start_step - pre_end_step))
            if post_start_step < pre_end_step:
                phase_overlap_cnt += 1

        # Leakage diagnostics: how much the other side still moves during dominant segments.
        # We recompute l_sm/r_sm with the same energy mode used for phase bounds.
        da = np.diff(actions, axis=0)
        l_mag = _side_energy(da[:, left_slice], mode=args.energy_mode, topk=args.energy_topk)
        r_mag = _side_energy(da[:, right_slice], mode=args.energy_mode, topk=args.energy_topk)
        l_sm = rolling_mean(l_mag, args.window)
        r_sm = rolling_mean(r_mag, args.window)
        tot = l_sm + r_sm
        leak_abs = float(np.quantile(tot, float(args.leak_abs_q)))

        # derive dominant segments (diff-space) that match the bounds we report:
        # - right starts at crossing (diff idx) = post_start_step-1
        # - left segment ends at pre_end_step-1
        r_start = None if post_start_step is None else int(max(0, post_start_step - 1))
        l_end = None if pre_end_step is None else int(max(0, pre_end_step - 1))
        # approximate a left segment as [0, l_end] and right segment as [r_start, T-1)
        left_seg = (0, int(l_end + 1)) if l_end is not None else (0, 0)
        right_seg = (int(r_start), int(l_sm.shape[0])) if r_start is not None else (0, 0)
        ls = _leakage_stats(l_sm, r_sm, left_seg[0], left_seg[1], leak_ratio=args.leak_ratio, leak_abs=leak_abs)
        rs = _leakage_stats(r_sm, l_sm, right_seg[0], right_seg[1], leak_ratio=args.leak_ratio, leak_abs=leak_abs)
        leak_rows.append((ls, rs))

        # Choose which split to report as "final" (single split_step mode) and compute pre/post lens.
        if args.split_mode == "vacuum":
            split_step = split_vac
        else:
            split_step = split_cross

        used_fallback = False
        if args.split_mode in ("cross", "vacuum") and split_step is None:
            none_cnt += 1
            if args.fallback == "skip":
                skip_cnt += 1
                print(f"episode_{ep:06d}: T={T} split_step=None (skip)")
                continue
            if args.fallback == "mid":
                split_step = T // 2
                used_fallback = True
                fallback_cnt += 1
            else:
                # keep None
                pass

        if args.split_mode == "phase_bounds":
            # pre: [0:pre_end_step], post: [post_start_step:T]
            pre_len = int(pre_end_step or 0)
            post_len = int(T - (post_start_step or T))
            split_step = None
        else:
            if split_step is None:
                pre_len = 0
                post_len = 0
            else:
                split_step = int(max(0, min(split_step, T)))
                pre_len = int(split_step)
                post_len = int(T - split_step)

        results.append(
            SplitResult(
                episode_index=ep,
                T=T,
                split_step_crossing=split_cross,
                split_step_vacuum=split_vac,
                pre_end_step=pre_end_step,
                post_start_step=post_start_step,
                used_fallback=used_fallback,
                pre_len=pre_len,
                post_len=post_len,
                vacuum_start=vac_s,
                vacuum_end=vac_e,
                vacuum_len=vac_len,
                phase_vacuum_len=phase_vac_len,
            )
        )

        fb = " (fallback)" if used_fallback else ""
        ss = "None" if split_step is None else str(split_step)
        vac_str = "vac=None"
        if vac_s is not None and vac_e is not None:
            vac_str = f"vac=[{vac_s},{vac_e}) len={vac_len}"
        sc = "None" if split_cross is None else str(split_cross)
        sv = "None" if split_vac is None else str(split_vac)
        mode = args.split_mode
        pb = f"phase(pre_end={pre_end_step}, post_start={post_start_step}, gap={phase_vac_len})"
        print(
            f"episode_{ep:06d}: T={T} split({mode})={ss} pre={pre_len} post={post_len} "
            f"(cross={sc} vac={sv} {vac_str} {pb} "
            f"leakL(mean={ls.other_over_dom_mean:.2f},p95={ls.other_over_dom_p95:.2f},frac>{args.leak_ratio:.2f}={ls.frac_other_gt_dom_mul:.2f}) "
            f"leakR(mean={rs.other_over_dom_mean:.2f},p95={rs.other_over_dom_p95:.2f},frac>{args.leak_ratio:.2f}={rs.frac_other_gt_dom_mul:.2f})"
            f"){fb}"
        )

    if not results:
        print("No episodes analyzed.")
        return

    pre = np.asarray([r.pre_len for r in results], dtype=np.float64)
    post = np.asarray([r.post_len for r in results], dtype=np.float64)
    T_all = np.asarray([r.T for r in results], dtype=np.float64)

    def _pct(x: np.ndarray, denom: np.ndarray) -> np.ndarray:
        out = np.zeros_like(x, dtype=np.float64)
        m = denom > 0
        out[m] = x[m] / denom[m] * 100.0
        return out

    pre_pct = _pct(pre, T_all)
    post_pct = _pct(post, T_all)

    def fmt(x: float) -> str:
        if math.isnan(x):
            return "nan"
        return f"{x:.2f}"

    print("\n== summary ==")
    print(f"episodes_analyzed: {len(results)}")
    print(f"split_not_found: {none_cnt}  fallback_used: {fallback_cnt}  skipped: {skip_cnt}")
    print(f"vacuum_missing: {vacuum_missing_cnt}  vacuum_too_short(<{args.min_gap}): {vacuum_too_short_cnt}")
    print(
        f"phase_missing_left: {phase_missing_left_cnt}  phase_missing_right: {phase_missing_right_cnt}  phase_overlap: {phase_overlap_cnt}"
    )
    print(f"T        mean={fmt(float(T_all.mean()))}   median={fmt(float(np.median(T_all)))}")
    print(f"pre_len  mean={fmt(float(pre.mean()))}     median={fmt(float(np.median(pre)))}     pct_mean={fmt(float(pre_pct.mean()))}%")
    print(f"post_len mean={fmt(float(post.mean()))}    median={fmt(float(np.median(post)))}    pct_mean={fmt(float(post_pct.mean()))}%")

    vac_lens = np.asarray([r.vacuum_len for r in results], dtype=np.float64)
    print(f"vacuum_len(diff) mean={fmt(float(vac_lens.mean()))} median={fmt(float(np.median(vac_lens)))} max={fmt(float(vac_lens.max()))}")

    phase_gap = np.asarray([r.phase_vacuum_len for r in results], dtype=np.float64)
    print(
        f"phase_gap(step)  mean={fmt(float(phase_gap.mean()))} median={fmt(float(np.median(phase_gap)))} max={fmt(float(phase_gap.max()))}"
    )

    # Leakage summary across episodes (ignore NaNs)
    def _nanmean(x: "np.ndarray") -> float:
        m = np.isfinite(x)
        return float(np.mean(x[m])) if m.any() else float("nan")

    l_mean = np.asarray([ls.other_over_dom_mean for (ls, _rs) in leak_rows], dtype=np.float64)
    r_mean = np.asarray([rs.other_over_dom_mean for (_ls, rs) in leak_rows], dtype=np.float64)
    l_p95 = np.asarray([ls.other_over_dom_p95 for (ls, _rs) in leak_rows], dtype=np.float64)
    r_p95 = np.asarray([rs.other_over_dom_p95 for (_ls, rs) in leak_rows], dtype=np.float64)
    l_frac = np.asarray([ls.frac_other_gt_dom_mul for (ls, _rs) in leak_rows], dtype=np.float64)
    r_frac = np.asarray([rs.frac_other_gt_dom_mul for (_ls, rs) in leak_rows], dtype=np.float64)

    print("\n== leakage (non-dominant side motion) ==")
    print(f"energy_mode={args.energy_mode} (topk={args.energy_topk})  leak_ratio={args.leak_ratio:.2f}  leak_abs_q={args.leak_abs_q:.2f}")
    print(f"left-dominant segment: other/dom mean={fmt(_nanmean(l_mean))}  p95={fmt(_nanmean(l_p95))}  frac(other>dom*ratio)={fmt(_nanmean(l_frac))}")
    print(f"right-dominant segment: other/dom mean={fmt(_nanmean(r_mean))} p95={fmt(_nanmean(r_p95))} frac(other>dom*ratio)={fmt(_nanmean(r_frac))}")


if __name__ == "__main__":
    main()


