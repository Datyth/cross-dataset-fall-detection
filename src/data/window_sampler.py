"""Primary-subject tracks, 25 fps resampling, anti-shortcut windows, features and normalisation.

A window is (video, start frame). The classifier sees all 64 frames; the fall midpoint sits at t=32
(+-jitter). Past = frames 0:32 and future = 32:64 are used only by the auxiliary predictive loss.
"""
from __future__ import annotations

import numpy as np

from .omnifall import FALL

SHOULDERS, HIPS = [5, 6], [11, 12]
META_FEATURES = ("orig_video_len", "scene_or_cam_id", "bbox_x_mean", "bbox_y_mean", "bbox_w_mean",
                 "bbox_h_mean", "bbox_scale_std", "valid_frame_ratio", "mean_pose_conf")
CONTEXT_FEATURES = META_FEATURES[:2]  # the part gate 1 applies to: cannot be caused by the fall itself
KINEMATIC_FEATURES = ("hip_vertical_vel_max", "hip_vertical_vel_mean", "torso_angle_deg_max",
                      "torso_angular_vel_max", "bbox_aspect_ratio_delta", "final_norm_hip_height")


# ------------------------------------------------------------------ tracking and resampling
def _iou(a, boxes):
    lo, hi = np.maximum(a[:2], boxes[:, :2]), np.minimum(a[2:], boxes[:, 2:])
    inter = np.prod(np.clip(hi - lo, 0, None), axis=1)
    area = lambda b: (b[..., 2] - b[..., 0]) * (b[..., 3] - b[..., 1])
    return inter / np.maximum(area(a) + area(boxes) - inter, 1e-6)


def primary_track(cache, max_gap_s=1.0, min_iou=.2, reach=1.0):
    """Greedy tracking; keep the track maximising mean box area x number of frames.

    A detection continues a track if the boxes overlap (IoU) or, because a falling body changes shape
    abruptly, if its centre moved less than `reach` box diagonals. Overlap matches take priority.
    """
    times, frame, boxes = cache["timestamp"], cache["frame_index"], cache["bbox"]
    tracks, active = [], []  # each track: list of detection indices
    bounds = np.searchsorted(frame, np.arange(len(times) + 1))
    for f in range(len(times)):
        detections = np.arange(bounds[f], bounds[f + 1])
        active = [t for t in active if times[f] - times[frame[t[-1]]] <= max_gap_s]
        pairs = []
        for k, track in enumerate(active):
            if not len(detections):
                break
            last, current = boxes[track[-1]], boxes[detections]
            moved = np.linalg.norm((current[:, :2] + current[:, 2:]) / 2 - (last[:2] + last[2:]) / 2, axis=1)
            moved = moved / max(np.linalg.norm(last[2:] - last[:2]), 1)
            for overlap, distance, d in zip(_iou(last, current), moved, detections):
                if overlap >= min_iou:
                    pairs.append((1 + overlap, k, d))
                elif distance < reach:
                    pairs.append((1 - distance, k, d))
        used_tracks, used = set(), set()
        for _, k, d in sorted(pairs, reverse=True):
            if k not in used_tracks and d not in used:
                active[k].append(d)
                used_tracks.add(k)
                used.add(d)
        new = [[d] for d in detections if d not in used]
        tracks += new
        active += new
    if not tracks:
        return np.empty(0, int)
    area = np.prod(boxes[:, 2:] - boxes[:, :2], axis=1)
    return np.asarray(max(tracks, key=lambda t: area[t].mean() * len(t)))


def resample(cache, fps, max_gap_s):
    """Primary subject on a fixed clock: xy (N,17,2), conf (N,17), box (N,4), present (N,)."""
    track = primary_track(cache)
    times = cache["timestamp"]
    grid = np.arange(int(np.floor(times[-1] * fps + 1e-6)) + 1) / fps
    n = len(grid)
    xy, conf = np.zeros((n, 17, 2), np.float32), np.zeros((n, 17), np.float32)
    box, present = np.zeros((n, 4), np.float32), np.zeros(n, bool)
    if len(track):
        seen = times[cache["frame_index"][track]]
        for i, t in enumerate(grid):
            right = np.searchsorted(seen, t - 1e-4)
            if right < len(seen) and abs(seen[right] - t) <= 1e-3:
                a = b = right
            else:
                a, b = right - 1, right
                if a < 0 or b >= len(seen) or seen[b] - seen[a] > max_gap_s:
                    nearest = min((j for j in (a, b) if 0 <= j < len(seen)), key=lambda j: abs(seen[j] - t))
                    if abs(seen[nearest] - t) > .5 / fps:
                        continue
                    a = b = nearest
            w = 0. if a == b else (t - seen[a]) / (seen[b] - seen[a])
            for out, key in ((xy, "keypoints"), (conf, "keypoint_scores"), (box, "bbox")):
                out[i] = (1 - w) * cache[key][track[a]] + w * cache[key][track[b]]
            present[i] = True
    return {"xy": xy, "conf": conf, "box": box, "present": present,
            "image_size": cache["image_size"].astype(np.float32)}


def pose_failures(sequence, threshold):
    return ~sequence["present"] | (np.median(sequence["conf"], axis=1) < threshold)


def cut(sequence, start, frames):
    """Window of a sequence; frames outside the video are zero and absent (never repeat-padded)."""
    n = len(sequence["present"])
    index = np.arange(start, start + frames)
    inside = (index >= 0) & (index < n)
    out = {}
    for key in ("xy", "conf", "box", "present"):
        value = np.zeros((frames,) + sequence[key].shape[1:], sequence[key].dtype)
        value[inside] = sequence[key][index[inside]]
        out[key] = value
    out["image_size"] = sequence["image_size"]
    return out


# ------------------------------------------------------------------ window sampling
def _overlaps_fall(start, frames, falls, fps):
    return any(min(start + frames, e * fps) - max(start, s * fps) > 0 for s, e in falls)


def clamp_start(start, n, frames):
    return int(min(max(start, 0), max(n - frames, 0)))


def candidate_windows(n, segments, cfg, rng):
    """Positives centred on each fall; negatives on a stride grid with no fall frame at all."""
    fps, size, jitter = cfg["fps"], cfg["frames"], cfg["jitter_frames"]
    falls = [(s, e) for label, s, e, *_ in segments if label == FALL]
    windows = []
    for s, e in falls:
        anchor = int(round((s + e) / 2 * fps)) - cfg["past"]
        if anchor + cfg["past"] >= n + jitter:  # labelled fall lies beyond the decoded video
            continue
        windows.append({"label": 1, "anchor": anchor, "kind": FALL,
                        "start": clamp_start(anchor + int(rng.integers(-jitter, jitter + 1)), n, size)})
    starts = list(range(0, max(n - size, 0) + 1, cfg["negative_stride"]))
    if starts[-1] != max(n - size, 0):
        starts.append(max(n - size, 0))
    for start in starts:
        if _overlaps_fall(start, size, falls, fps):
            continue
        overlap = {}
        for label, s, e, *_ in segments:
            amount = min(start + size, e * fps) - max(start, s * fps)
            if amount > 0:
                overlap[label] = overlap.get(label, 0) + amount
        windows.append({"label": 0, "anchor": start, "start": start,
                        "kind": max(overlap, key=overlap.get) if overlap else -1})
    return windows


def match_negatives(table, ratio, seed):
    """For every fall window pick `ratio` unused negatives with the same dataset, split and camera and the
    closest video length, so that those two attributes carry no label information."""
    rng = np.random.default_rng(seed)
    keep = table.label.to_numpy() == 1
    tie = rng.random(len(table))
    length, label = table.orig_video_len.to_numpy(), table.label.to_numpy()
    for _, group in table.groupby(["dataset", "split", "cam"], sort=True):
        rows = group.index.to_numpy()
        negatives, positives = rows[label[rows] == 0], rows[label[rows] == 1]
        free = np.ones(len(negatives), bool)
        for _round in range(ratio):  # one negative per positive per round: even coverage when they run short
            for p in rng.permutation(positives):
                if not free.any():
                    break
                distance = np.where(free, np.abs(length[negatives] - length[p]) + 1e-6 * tie[negatives], np.inf)
                j = int(np.argmin(distance))
                free[j] = False
                keep[negatives[j]] = True
    return keep


def legacy_clip_sampler(row, sequence, fps):
    """Old style for comparison: one sample per video, labelled by whether it contains any fall."""
    whole = cut(sequence, 0, len(sequence["present"]))
    return int(any(label == FALL for label, *_ in row["segments"])), whole, len(sequence["present"]) / fps


# ------------------------------------------------------------------ features
def _body(window, joint_conf):
    """Per-frame hip centre, shoulder centre and their validity."""
    good = (window["conf"] >= joint_conf) & window["present"][:, None]
    out = []
    for pair in (HIPS, SHOULDERS):
        weight = good[:, pair].astype(np.float32)
        centre = (window["xy"][:, pair] * weight[..., None]).sum(1) / np.maximum(weight.sum(1), 1)[:, None]
        out += [centre, weight.sum(1) > 0]
    hip, hip_ok, shoulder, shoulder_ok = out
    return good, hip, hip_ok, shoulder, shoulder_ok


def torso_scale(window, joint_conf=.1):
    """Median torso length over the window (pixels); one scale per window cannot blow up on one frame."""
    _, hip, hip_ok, shoulder, shoulder_ok = _body(window, joint_conf)
    both = hip_ok & shoulder_ok
    length = np.linalg.norm(shoulder - hip, axis=1)[both]
    if len(length) and np.median(length) > 1:
        return float(np.median(length))
    height = (window["box"][:, 3] - window["box"][:, 1])[window["present"]]
    return float(max(np.median(height) * .3, 1.)) if len(height) else 1.


def meta_features(window, video_len, cam_code, joint_conf=.1, failure_conf=.3):
    present, size = window["present"], window["image_size"]
    box = window["box"][present]
    if len(box):
        centre, extent = (box[:, :2] + box[:, 2:]) / 2 / size, (box[:, 2:] - box[:, :2]) / size
        scale = np.sqrt(np.clip(extent[:, 0] * extent[:, 1], 0, None))
        stats = [centre[:, 0].mean(), centre[:, 1].mean(), extent[:, 0].mean(), extent[:, 1].mean(), scale.std()]
    else:
        stats = [np.nan] * 5
    valid = ~pose_failures(window, failure_conf)
    confidence = float(window["conf"][present].mean()) if present.any() else 0.
    return [video_len, cam_code, *stats, float(valid.mean()), confidence]


def _median3(x):
    return np.median(np.stack([np.r_[x[:1], x[:-1]], x, np.r_[x[1:], x[-1:]]]), axis=0)


def kinematic_features(window, fps, joint_conf=.1):
    good, hip, hip_ok, shoulder, shoulder_ok = _body(window, joint_conf)
    scale, both = torso_scale(window, joint_conf), hip_ok & shoulder_ok
    out = [np.nan] * 6
    index = np.flatnonzero(both)
    if len(index) >= 3:
        y = _median3(hip[index, 1])
        torso = shoulder[index] - hip[index]
        angle = _median3(np.degrees(np.arctan2(np.abs(torso[:, 0]), -torso[:, 1])))  # 0 upright, 90 lying
        dt = np.diff(index) / fps
        near = dt <= 5 / fps  # do not differentiate across long gaps
        if near.any():
            velocity = (np.diff(y) / dt / scale)[near]  # image y grows downward: positive = falling
            out[0], out[1] = velocity.max(), velocity.mean()
            out[3] = np.abs(np.diff(angle) / dt)[near].max()
        out[2] = angle.max()
        tail = index[-8:]
        bottom = np.where(good[tail], window["xy"][tail, :, 1], -np.inf).max(axis=1)
        out[5] = float(np.mean((bottom - hip[tail, 1]) / scale))
    box = window["box"][window["present"]]
    if len(box) >= 2:
        aspect = (box[:, 2] - box[:, 0]) / np.maximum(box[:, 3] - box[:, 1], 1)
        k = min(8, len(aspect) // 2)
        out[4] = aspect[-k:].mean() - aspect[:k].mean()
    return out


# ------------------------------------------------------------------ network input
def normalise(window, joint_conf=.1, clip=10.):
    """Hip-centred (per frame), torso-scaled (per window median) input (5,T,17) and frame mask (T,).
    Channels: x, y, confidence, then hip displacement from the first frame (used only by E0+traj)."""
    good, hip, hip_ok, _, _ = _body(window, joint_conf)
    scale, frames = torso_scale(window, joint_conf) + 1e-6, len(hip_ok)
    x = np.zeros((5, frames, 17), np.float32)
    if hip_ok.any():
        relative = np.clip((window["xy"] - hip[:, None]) / scale, -clip, clip)
        use = good & hip_ok[:, None]
        x[:2] = np.where(use[None], relative.transpose(2, 0, 1), 0)
        x[2] = np.where(use, window["conf"], 0)
        path = np.clip((hip - hip[np.flatnonzero(hip_ok)[0]]) / scale, -clip, clip)
        x[3:] = np.where(hip_ok[None, :], path.T, 0)[:, :, None]
    return x, hip_ok


# ------------------------------------------------------------------ test-time corruptions
def corrupt(window, kind, level, rng, fps):
    """Observation corruptions on raw pixel keypoints, before any feature or normalisation step."""
    out = {k: v.copy() for k, v in window.items()}
    if kind == "joint_dropout":
        drop = rng.random(out["conf"].shape) < level
        out["conf"][drop] = 0
        out["xy"][drop] = 0
    elif kind == "jitter":
        noise = rng.normal(0, level * torso_scale(window), out["xy"].shape).astype(np.float32)
        out["xy"] += noise * (out["conf"] > 0)[..., None]
    elif kind == "fps":  # observe at a lower rate, then interpolate back to the model's clock
        frames = len(out["present"])
        low = np.unique(np.clip(np.round(np.arange(0, frames, fps / level)).astype(int), 0, frames - 1))
        low = low[window["present"][low]]
        if len(low):
            t = np.arange(frames)
            for key in ("xy", "conf", "box"):
                flat = window[key].reshape(frames, -1)
                value = np.stack([np.interp(t, low, flat[low, c]) for c in range(flat.shape[1])], axis=1)
                out[key] = np.where(window["present"].reshape((-1,) + (1,) * (window[key].ndim - 1)),
                                    value.reshape(window[key].shape), 0).astype(np.float32)
    else:
        raise ValueError(kind)
    return out
