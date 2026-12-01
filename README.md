# FallWatch

FallWatch is a local web app that classifies fall events from a webcam stream or a recorded video. It extracts person keypoints with the frozen RTMDet-m + RTMPose-m pose models, then classifies 64-frame skeleton windows using the saved **E1 / ItW / seed 42 CTR-GCN** checkpoint. It provides annotated video and a timestamped event list for review.

The selected checkpoint is `app/checkpoints/fallwatch_e1_itw_seed42.pt`. Its SHA-256 is checked at load time against `configs/fallwatch.yaml`. The default decision threshold (`0.709727`) is the F1-maximising threshold calculated from the checkpoint's source validation predictions (164 windows). The app does not train or update the classifier. The prior training and evaluation pipeline is not part of the app's runtime; the saved E1 weights are included because they directly produce the app's fall labels.

## Start

Use the existing `datpt` environment with PyTorch, the compatible OpenMMLab pose stack, and the local pose checkpoints in `research/data/model_weights/`.

```bash
conda activate datpt
python -m pip install -r requirements-web.txt
python -m app.main
```

Open <http://127.0.0.1:8000>. `/api/health` reports whether both the pose weights and the E1 classifier checkpoint are available. Webcam permission works on localhost; remote browser use requires HTTPS.

## Use

- **Live camera:** the browser samples frames at about 5 frames per second. FallWatch interpolates the poses to the model's 25 fps clock. A full 64-frame window (2.56 seconds) is required before scoring; the reported event time is the window center, so live decisions are delayed by about 1.28 seconds after that center.
- **Video file:** upload an MP4, AVI, MOV, MKV or WebM file up to 200 MB. FallWatch scores overlapping windows, groups adjacent positive windows into events, and returns an annotated MP4. The uploaded source file is deleted after analysis; the annotated video remains under `results/webapp/jobs/`.

The UI displays the E1 score and threshold. A window is labeled `FALL` when its score is at least the configured threshold. Windows with too little valid pose data are marked as insufficient rather than classified. As with any pose-based model, camera view, occlusion and differences from the training data can affect accuracy; review alerts before acting on them.

## Runtime settings

`configs/fallwatch.yaml` selects the checkpoint, window length/stride, resampling rate, minimum pose coverage and threshold. These are inference settings only. The app does not launch training, threshold selection, or research evaluation.

## Project layout

```text
app/
  main.py             # FastAPI upload and webcam routes
  classifier.py       # E1 checkpoint loading and window inference
  checkpoints/        # packaged E1 checkpoint and SHA-256 sidecar
  static/             # browser interface
configs/fallwatch.yaml
src/pose/              # frozen RTMDet + RTMPose extraction
src/data/window_sampler.py  # shared pose resampling and model input normalization
```

## Reference

The [reference project](https://github.com/AwaisShah75/Real-Time-Person-Elderly-Fall-Detection-System) informs the camera/video interaction flow. FallWatch uses its own pose extraction and classifier inference path.
