"""Runtime inference for the saved OmniFall E1 window classifier."""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import torch

from src.data import window_sampler as ws
from src.models.pdi_ctrgcn import PDIModel, VARIANTS


class FallWindowClassifier:
    """Run the trained E1 CTR-GCN on 64-frame, 25-fps skeleton windows."""

    def __init__(self, project_root: Path, train_config: dict, settings: dict, device: str):
        self.root = project_root
        self.train_config = train_config
        self.settings = settings
        self.device = torch.device(device)
        self.checkpoint = project_root / settings["checkpoint"]
        if not self.checkpoint.is_file():
            raise FileNotFoundError(f"Fall classifier checkpoint not found: {self.checkpoint}")
        actual_hash = hashlib.sha256(self.checkpoint.read_bytes()).hexdigest()
        if actual_hash != settings["checkpoint_sha256"]:
            raise ValueError(f"Fall classifier checkpoint SHA-256 mismatch: {self.checkpoint}")
        if settings["variant"] not in VARIANTS:
            raise ValueError(f"Unknown CTR-GCN variant: {settings['variant']}")

        self.model = PDIModel(VARIANTS[settings["variant"]], **train_config["model"]).to(self.device)
        state = torch.load(self.checkpoint, map_location=self.device, weights_only=True)
        missing, unexpected = self.model.load_state_dict(state, strict=False)
        if unexpected or any(key.startswith(("encoder.", "classifier.")) for key in missing):
            raise ValueError(f"Incompatible fall classifier checkpoint: {self.checkpoint}")
        self.model.eval()
        self.threshold = float(settings["threshold"])
        self.window_frames = int(settings["window_frames"])
        self.window_stride = int(settings["window_stride"])
        self.fps = int(settings["fps"])
        self.max_gap = float(settings["max_interpolation_gap_s"])
        self.min_valid = float(settings["min_valid_pose_fraction"])
        self.joint_confidence = float(train_config["window"]["joint_confidence"])
        self.coordinate_clip = float(train_config["window"]["coordinate_clip"])

    def _classify_windows(self, sequence, starts):
        windows, masks, records = [], [], []
        for start in starts:
            raw = ws.cut(sequence, start, self.window_frames)
            x, mask = ws.normalise(raw, self.joint_confidence, self.coordinate_clip)
            valid_fraction = float(mask.mean())
            records.append({"start_frame": int(start),
                            "center_frame": int(start + self.window_frames // 2),
                            "center_s": float((start + self.window_frames // 2) / self.fps),
                            "valid_pose_fraction": valid_fraction,
                            "score": None, "label": "INSUFFICIENT POSE"})
            if valid_fraction >= self.min_valid:
                windows.append(x)
                masks.append(mask)
        if windows:
            x = torch.from_numpy(np.stack(windows)).to(self.device)
            mask = torch.from_numpy(np.stack(masks)).to(self.device)
            with torch.inference_mode():
                scores = torch.sigmoid(self.model(x, mask)).detach().cpu().numpy()
            score_index = 0
            for record in records:
                if record["valid_pose_fraction"] < self.min_valid:
                    continue
                record["score"] = float(scores[score_index])
                record["label"] = "FALL" if record["score"] >= self.threshold else "NO FALL"
                score_index += 1
        return records

    def classify_sequence(self, sequence):
        """Score overlapping windows across a resampled pose sequence."""
        length = len(sequence["present"])
        last_start = max(0, length - self.window_frames)
        starts = list(range(0, last_start + 1, self.window_stride))
        if not starts or starts[-1] != last_start:
            starts.append(last_start)
        return self._classify_windows(sequence, starts)

    def classify_live_samples(self, samples):
        """Interpolate recent live detections to the model clock and score the latest window."""
        if len(samples) < 2:
            return {"classifier_label": "COLLECTING WINDOW", "classifier_score": None,
                    "classifier_threshold": self.threshold, "valid_pose_fraction": 0.0,
                    "window_center_delay_s": self.window_frames / (2 * self.fps)}
        t0 = samples[0]["timestamp"]
        cache = {
            "frame_index": np.arange(len(samples), dtype=np.int32),
            "timestamp": np.asarray([s["timestamp"] - t0 for s in samples], dtype=np.float64),
            "bbox": np.stack([s["box"] for s in samples]).astype(np.float32),
            "bbox_score": np.asarray([s["person_score"] for s in samples], dtype=np.float32),
            "keypoints": np.stack([s["points"] for s in samples]).astype(np.float32),
            "keypoint_scores": np.stack([s["scores"] for s in samples]).astype(np.float32),
            "image_size": np.asarray(samples[-1]["image_size"], dtype=np.int32),
        }
        sequence = ws.resample(cache, self.fps, self.max_gap)
        if len(sequence["present"]) < self.window_frames:
            return {"classifier_label": "COLLECTING WINDOW", "classifier_score": None,
                    "classifier_threshold": self.threshold,
                    "valid_pose_fraction": float(sequence["present"].mean()) if len(sequence["present"]) else 0.0,
                    "window_center_delay_s": self.window_frames / (2 * self.fps)}
        start = max(0, len(sequence["present"]) - self.window_frames)
        record = self._classify_windows(sequence, [start])[0]
        return {"classifier_label": record["label"], "classifier_score": record["score"],
                "classifier_threshold": self.threshold,
                "valid_pose_fraction": record["valid_pose_fraction"],
                "window_center_delay_s": self.window_frames / (2 * self.fps)}

    def fall_events(self, predictions, merge_gap_s=0.8):
        """Group adjacent positive sliding windows into timestamped candidate events."""
        positive = [p for p in predictions if p["label"] == "FALL"]
        groups = []
        for item in positive:
            if not groups or item["center_s"] - groups[-1][-1]["center_s"] > merge_gap_s:
                groups.append([item])
            else:
                groups[-1].append(item)
        return [{"time_s": round(max(g, key=lambda p: p["score"])["center_s"], 2),
                 "score": max(p["score"] for p in g), "label": "Fall window classified"}
                for g in groups]
