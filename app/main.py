"""FastAPI web interface for local video and webcam fall monitoring."""
from __future__ import annotations

import asyncio
import hashlib
import json
import re
import threading
import time
import uuid
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml
from fastapi import FastAPI, File, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool

from app.fall_monitor import FallMonitor
from app.classifier import FallWindowClassifier
from src.data import window_sampler as ws
from src.data.window_sampler import primary_track
from src.pose.rtmpose_extractor import Extractor

ROOT = Path(__file__).resolve().parents[1]
CONFIG = yaml.safe_load((ROOT / "configs" / "fallwatch.yaml").read_text())
CLASSIFIER_CONFIG = CONFIG["classifier"]
WEIGHTS = ROOT / CONFIG["paths"]["weights"]
JOBS = ROOT / "results" / "webapp" / "jobs"
MAX_UPLOAD_BYTES = 200 * 1024 * 1024
ALLOWED_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}

app = FastAPI(title="FallWatch", version="0.1.0")
app.mount("/static", StaticFiles(directory=Path(__file__).parent / "static"), name="static")

_extractor = None
_classifier = None
_model_lock = threading.RLock()


def get_extractor():
    global _extractor
    if _extractor is None:
        with _model_lock:
            if _extractor is None:
                device = "cuda" if torch.cuda.is_available() else "cpu"
                _extractor = Extractor(WEIGHTS, CONFIG["pose"], device=device)
    return _extractor


def get_classifier():
    global _classifier
    if _classifier is None:
        with _model_lock:
            if _classifier is None:
                device = "cuda" if torch.cuda.is_available() else "cpu"
                _classifier = FallWindowClassifier(ROOT, CONFIG, CLASSIFIER_CONFIG, device=device)
    return _classifier


def classifier_present_hash(path: Path) -> bool:
    return (path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest()
            == CLASSIFIER_CONFIG["checkpoint_sha256"])


def _track_for_video(source):
    with _model_lock:
        arrays = get_extractor().extract(source, batch=CONFIG["pose"]["batch"])
    selected = primary_track(arrays)
    per_frame = {}
    for index in selected:
        frame_index = int(arrays["frame_index"][index])
        per_frame[frame_index] = {
            "box": arrays["bbox"][index].astype(float).tolist(),
            "points": arrays["keypoints"][index].astype(float).tolist(),
            "scores": arrays["keypoint_scores"][index].astype(float).tolist(),
            "person_score": float(arrays["bbox_score"][index]),
        }
    return arrays, per_frame


def _analyse_video(input_path: Path, output_path: Path):
    capture = cv2.VideoCapture(str(input_path))
    if not capture.isOpened():
        raise ValueError("The uploaded file could not be decoded as a video.")
    fps = capture.get(cv2.CAP_PROP_FPS)
    fps = fps if fps and np.isfinite(fps) and fps > 0 else 25.0
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if width <= 0 or height <= 0:
        capture.release()
        raise ValueError("The video has invalid frame dimensions.")

    try:
        arrays, track = _track_for_video(input_path)
        with _model_lock:
            classifier = get_classifier()
            sequence = ws.resample(arrays, classifier.fps, classifier.max_gap)
            predictions = classifier.classify_sequence(sequence)
        fall_events = classifier.fall_events(predictions)
        positive_windows = [p for p in predictions if p["label"] == "FALL"]
        active_windows, next_positive = [], 0
        output_path.parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(str(output_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
        if not writer.isOpened():
            raise ValueError("Could not create the annotated video.")
        frame_index = 0
        skeleton_edges = ((5, 6), (5, 7), (7, 9), (6, 8), (8, 10), (5, 11), (6, 12),
                          (11, 12), (11, 13), (13, 15), (12, 14), (14, 16))
        try:
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                detection = track.get(frame_index)
                timestamp = frame_index / fps
                while (next_positive < len(positive_windows)
                       and positive_windows[next_positive]["start_frame"] / classifier.fps <= timestamp):
                    active_windows.append(positive_windows[next_positive])
                    next_positive += 1
                active_windows = [p for p in active_windows
                                  if (p["start_frame"] + classifier.window_frames) / classifier.fps > timestamp]
                active_window = max(active_windows, key=lambda p: p["score"], default=None)
                label = "FALL" if active_window else "NO FALL"
                score = active_window["score"] if active_window else None
                color = (45, 55, 235) if active_window else (70, 210, 126)
                if detection:
                    box = np.asarray(detection["box"], dtype=int)
                    cv2.rectangle(frame, tuple(box[:2]), tuple(box[2:]), color, 2)
                    points = np.asarray(detection["points"])
                    scores = np.asarray(detection["scores"])
                    for a, b in skeleton_edges:
                        if scores[a] >= .25 and scores[b] >= .25:
                            cv2.line(frame, tuple(points[a].astype(int)), tuple(points[b].astype(int)), color, 2)
                    for point, score in zip(points, scores):
                        if score >= .25:
                            cv2.circle(frame, tuple(point.astype(int)), 3, (238, 246, 255), -1)
                    text = f"{label} · {score:.2f}" if score is not None else label
                    detail = f"E1 threshold {classifier.threshold:.2f}"
                else:
                    text, detail = ("FALL" if active_window else "Person not visible"), (
                        f"E1 score {score:.2f} · threshold {classifier.threshold:.2f}"
                        if score is not None else "No tracked pose")
                cv2.rectangle(frame, (0, 0), (width, 62), (18, 28, 40), -1)
                cv2.putText(frame, text, (18, 27), cv2.FONT_HERSHEY_SIMPLEX, .65, color if detection else (190, 200, 210), 2)
                cv2.putText(frame, detail, (18, 50), cv2.FONT_HERSHEY_SIMPLEX, .48, (190, 200, 210), 1)
                writer.write(frame)
                frame_index += 1
        finally:
            writer.release()
    finally:
        capture.release()

    duration = frame_index / fps
    events = [{"time_s": item["time_s"], "state": "FALL", "label": item["label"],
               "score": round(item["score"], 4)} for item in fall_events]
    return {"frames": frame_index, "duration_s": round(duration, 2), "fps": round(fps, 2),
            "events": events, "fall_events": fall_events, "confirmed_falls": len(fall_events),
            "classifier": CLASSIFIER_CONFIG["name"], "classifier_threshold": classifier.threshold,
            "windows_scored": sum(p["score"] is not None for p in predictions),
            "pose_frames": len(arrays["timestamp"]), "tracked_detections": len(track)}


@app.get("/", response_class=HTMLResponse)
def index():
    return FileResponse(Path(__file__).parent / "static" / "index.html")


@app.get("/api/health")
def health():
    required = [WEIGHTS / Path(CONFIG["pose"][key]).name for key in ("detector_checkpoint", "pose_checkpoint")]
    present = all(p.exists() and p.with_suffix(p.suffix + ".sha256").exists() for p in required)
    classifier_path = ROOT / CLASSIFIER_CONFIG["checkpoint"]
    classifier_present = classifier_path.exists() and classifier_present_hash(classifier_path)
    return {"status": "ok", "pose_weights_available": present, "classifier_available": classifier_present,
            "classifier": CLASSIFIER_CONFIG["name"], "classifier_threshold": CLASSIFIER_CONFIG["threshold"],
            "model_loaded": _extractor is not None or _classifier is not None,
            "device": "cuda" if torch.cuda.is_available() else "cpu"}


@app.post("/api/analyze")
async def analyze(file: UploadFile = File(...)):
    suffix = Path(file.filename or "video.mp4").suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS:
        raise HTTPException(415, "Upload an MP4, AVI, MOV, MKV, or WebM video.")
    job_id = uuid.uuid4().hex
    folder = JOBS / job_id
    folder.mkdir(parents=True, exist_ok=False)
    input_path, output_path = folder / f"input{suffix}", folder / "annotated.mp4"
    size = 0
    try:
        with input_path.open("wb") as sink:
            while chunk := await file.read(1024 * 1024):
                size += len(chunk)
                if size > MAX_UPLOAD_BYTES:
                    raise HTTPException(413, "Video upload limit is 200 MB.")
                sink.write(chunk)
        result = await run_in_threadpool(_analyse_video, input_path, output_path)
    except HTTPException:
        raise
    except (ImportError, FileNotFoundError) as error:
        raise HTTPException(503, f"Pose model is not ready: {error}") from error
    except ValueError as error:
        raise HTTPException(422, str(error)) from error
    except Exception as error:
        raise HTTPException(500, f"Video analysis failed: {error}") from error
    finally:
        await file.close()
        input_path.unlink(missing_ok=True)
    return {"job_id": job_id, **result, "video_url": f"/api/jobs/{job_id}/video"}


@app.get("/api/jobs/{job_id}/video")
def annotated_video(job_id: str):
    if not re.fullmatch(r"[a-f0-9]{32}", job_id):
        raise HTTPException(404, "Annotated video not found.")
    path = JOBS / job_id / "annotated.mp4"
    if not path.is_file():
        raise HTTPException(404, "Annotated video not found.")
    return FileResponse(path, media_type="video/mp4")


@app.websocket("/api/live")
async def live(websocket: WebSocket):
    await websocket.accept()
    monitor = FallMonitor()
    previous_box = None
    samples = deque(maxlen=32)
    try:
        while True:
            encoded = await websocket.receive_bytes()
            frame = cv2.imdecode(np.frombuffer(encoded, np.uint8), cv2.IMREAD_COLOR)
            if frame is None:
                await websocket.send_json({"error": "Could not decode camera frame."})
                continue
            loop = asyncio.get_running_loop()
            def infer_frame():
                with _model_lock:
                    return get_extractor()._batch([frame])[0]
            detections = await loop.run_in_executor(None, infer_frame)
            boxes, box_scores, points, scores = detections
            if len(boxes):
                best = int(np.argmax(box_scores))
                if previous_box is not None:
                    old = np.asarray(previous_box)
                    centers = (boxes[:, :2] + boxes[:, 2:]) / 2
                    old_center = (old[:2] + old[2:]) / 2
                    diagonal = max(float(np.linalg.norm(old[2:] - old[:2])), 1.0)
                    distance = np.linalg.norm(centers - old_center, axis=1) / diagonal
                    overlap_lo = np.maximum(boxes[:, :2], old[:2])
                    overlap_hi = np.minimum(boxes[:, 2:], old[2:])
                    intersection = np.prod(np.clip(overlap_hi - overlap_lo, 0, None), axis=1)
                    area = lambda box: np.maximum(box[:, 2] - box[:, 0], 0) * np.maximum(box[:, 3] - box[:, 1], 0)
                    iou = intersection / np.maximum(area(boxes) + area(old[None, :]) - intersection, 1.0)
                    candidates = np.flatnonzero((iou >= .05) | (distance <= .75))
                    if len(candidates):
                        best = int(candidates[np.argmax(box_scores[candidates] + iou[candidates] - distance[candidates] * .1)])
                box = boxes[best]
                previous_box = box.copy()
                keypoints, confidence = points[best], scores[best]
                timestamp = time.monotonic()
                observation = monitor.update(timestamp, keypoints, confidence, box)
                samples.append({"timestamp": timestamp, "box": box.copy(), "points": keypoints.copy(),
                                "scores": confidence.copy(), "person_score": float(box_scores[best]),
                                "image_size": (frame.shape[1], frame.shape[0])})
                def classify_live():
                    with _model_lock:
                        return get_classifier().classify_live_samples(samples)
                result = await loop.run_in_executor(None, classify_live)
                payload = {**result, "state": result["classifier_label"], "label": result["classifier_label"],
                           "heuristic_state": observation.state,
                           "torso_angle": observation.torso_angle, "descent_speed": observation.descent_speed,
                           "pose_quality": result["valid_pose_fraction"], "fall_event": result["classifier_label"] == "FALL",
                           "box": box.tolist(), "keypoints": keypoints.tolist(), "scores": confidence.tolist()}
            else:
                observation = monitor.update(time.monotonic())
                payload = {"state": "INSUFFICIENT POSE", "classifier_label": "INSUFFICIENT POSE",
                           "label": "No person detected", "classifier_score": None,
                           "classifier_threshold": CLASSIFIER_CONFIG["threshold"],
                           "pose_quality": 0.0, "heuristic_state": observation.state,
                           "keypoints": [], "scores": []}
            await websocket.send_text(json.dumps(payload))
    except WebSocketDisconnect:
        return
    except Exception as error:
        await websocket.send_json({"error": str(error)})
        await websocket.close(code=1011)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app.main:app", host="127.0.0.1", port=8000, reload=False)
