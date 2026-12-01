"""Frozen RTMDet-m + RTMPose-m, batched. Keeps every detected person at native frame rate.

Video reading and pretrained weights follow the archived extractor (same configs, thresholds, NMS).
Primary-subject selection is done offline from these caches, so it can change without re-inference.
"""
from __future__ import annotations

import hashlib
import json
import os
import queue
import threading
from pathlib import Path

import numpy as np

MAX_PEOPLE = 8


def source_frames(path):
    """Yield (seconds, BGR frame) for a video file or a clip playlist (.json)."""
    import cv2
    path = Path(path)
    if path.suffix.lower() == ".json":
        last = -float("inf")
        for segment in json.loads(path.read_text())["segments"]:
            capture = cv2.VideoCapture(str(path.parent / segment["path"]))
            if not capture.isOpened():
                raise ValueError(f"Undecodable clip {segment['path']}")
            fps, i = capture.get(cv2.CAP_PROP_FPS), 0
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                t = float(segment["start"]) + i / fps
                if t > last + .001:  # overlapping clips: keep the earlier one
                    yield t, frame
                    last = t
                i += 1
            capture.release()
        return
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise ValueError(f"Undecodable video {path}")
    fps, i, last = capture.get(cv2.CAP_PROP_FPS), 0, -1.0
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        t = capture.get(cv2.CAP_PROP_POS_MSEC) / 1000
        if not t > last:  # containers that report zero/repeated timestamps
            t = max(i / fps, last + 1 / fps) if i else 0.0
        yield t, frame
        last, i = t, i + 1
    capture.release()


class Extractor:
    def __init__(self, weights_dir, pose_cfg, device="cuda"):
        os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
        import mmdet
        import mmpose
        from mmcv.transforms import Compose
        from mmdet.apis import init_detector
        from mmdet.utils import get_test_pipeline_cfg
        from mmpose.apis import init_model

        def weights(url):
            path = Path(weights_dir) / url.rsplit("/", 1)[-1]
            recorded = path.with_suffix(path.suffix + ".sha256").read_text().strip()
            if hashlib.sha256(path.read_bytes()).hexdigest() != recorded:
                raise ValueError(f"Checkpoint hash changed: {path}")
            return str(path)

        det_config = Path(mmdet.__file__).parent / ".mim/configs/rtmdet" / f"{pose_cfg['detector_config']}.py"
        pose_config = (Path(mmpose.__file__).parent / ".mim/configs/body_2d_keypoint/rtmpose/coco"
                       / f"{pose_cfg['pose_config']}.py")
        self.detector = init_detector(str(det_config), weights(pose_cfg["detector_checkpoint"]), device=device)
        pipeline = get_test_pipeline_cfg(self.detector.cfg.copy())
        pipeline[0].type = "mmdet.LoadImageFromNDArray"
        self.det_pipeline = Compose(pipeline)
        # Drop low scores before NMS instead of after: greedy NMS cannot let a weaker box suppress a kept
        # one, so boxes above the threshold are unchanged while NMS cost falls by orders of magnitude.
        self.detector.bbox_head.test_cfg["score_thr"] = pose_cfg["detector_score_threshold"]
        # init_detector/init_model switch mmengine's default scope; build each pipeline right after its model.
        self.pose = init_model(str(pose_config), weights(pose_cfg["pose_checkpoint"]), device=device)
        self.pose_pipeline = Compose(self.pose.cfg.test_dataloader.dataset.pipeline)
        self.cfg = pose_cfg

    def _batch(self, frames):
        """Return per frame (boxes[K,4], box_scores[K], keypoints[K,17,2], keypoint_scores[K,17])."""
        import torch
        from mmengine.dataset import pseudo_collate
        from mmengine.registry import DefaultScope
        from mmpose.evaluation.functional import nms
        with torch.no_grad(), DefaultScope.overwrite_default_scope("mmdet"):
            items = [self.det_pipeline(dict(img=f, img_id=0)) for f in frames]
            detections = self.detector.test_step({"inputs": [x["inputs"] for x in items],
                                                  "data_samples": [x["data_samples"] for x in items]})
        boxes, scores, crops = [], [], []
        with DefaultScope.overwrite_default_scope("mmpose"):
            for frame, detection in zip(frames, detections):
                p = detection.pred_instances.cpu().numpy()
                keep = (p.labels == 0) & (p.scores > self.cfg["detector_score_threshold"])
                joined = np.concatenate([p.bboxes[keep], p.scores[keep, None]], axis=1)
                joined = joined[nms(joined, .3)][:MAX_PEOPLE] if len(joined) else joined
                boxes.append(joined[:, :4].astype(np.float32))
                scores.append(joined[:, 4].astype(np.float32))
                for box in joined[:, :4]:
                    info = dict(img=frame, bbox=box[None].astype(np.float32), bbox_score=np.ones(1, np.float32))
                    info.update(self.pose.dataset_meta)
                    crops.append(self.pose_pipeline(info))
            points, confidence = [], []
            for start in range(0, len(crops), 64):
                with torch.no_grad():
                    for result in self.pose.test_step(pseudo_collate(crops[start:start + 64])):
                        points.append(result.pred_instances.keypoints[0])
                        confidence.append(result.pred_instances.keypoint_scores[0])
        out, offset = [], 0
        for box, score in zip(boxes, scores):
            n = len(box)
            out.append((box, score, np.asarray(points[offset:offset + n], np.float32).reshape(n, 17, 2),
                        np.asarray(confidence[offset:offset + n], np.float32).reshape(n, 17)))
            offset += n
        return out

    def extract(self, source, batch=32):
        """Decode in a thread, infer in batches, return flat per-detection arrays."""
        frames_queue, failure = queue.Queue(maxsize=3 * batch), []

        def reader():
            try:
                for item in source_frames(source):
                    frames_queue.put(item)
            except Exception as error:  # surfaced in the consumer
                failure.append(error)
            finally:
                frames_queue.put(None)

        threading.Thread(target=reader, daemon=True).start()
        times, rows, size, pending = [], [], None, []

        def flush():
            for box, score, points, confidence in self._batch([f for _, f in pending]):
                index = len(times)
                times.append(pending[len(times) - flush.base][0])
                rows.append((np.full(len(box), index, np.int32), box, score, points, confidence))
            pending.clear()

        while True:
            item = frames_queue.get()
            if item is not None:
                size = size or (item[1].shape[1], item[1].shape[0])
                pending.append(item)
            if pending and (len(pending) == batch or item is None):
                flush.base = len(times)
                flush()
            if item is None:
                break
        if failure:
            raise failure[0]
        if not times:
            raise ValueError(f"No decodable frames: {source}")
        names = ("frame_index", "bbox", "bbox_score", "keypoints", "keypoint_scores")
        arrays = {name: np.concatenate([r[i] for r in rows]) for i, name in enumerate(names)}
        arrays["timestamp"] = np.asarray(times, np.float64)
        arrays["image_size"] = np.asarray(size, np.int32)
        return arrays
