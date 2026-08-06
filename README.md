# On-Device Video Redaction

Blurs faces (and, soon, license plates) in body-cam/dashcam footage entirely on-device — no cloud upload — so agencies can redact evidence footage without shipping it off-device first. Built for the **Arm AI Optimization Challenge 2026** (Mobile AI track), targeting an Apple Silicon (M2) Mac.

## Pipelines and optimization variants

There are **two independent detection pipelines**, each finding boxes to blur:

1. **Face detection** — YuNet, pretrained, Apache-2.0. No training needed.
2. **License plate detection** — no usable pretrained model exists under a permissive license, so this one has to be fine-tuned from scratch (YOLOX-Nano, on an open plate dataset) before it can be used at all.

Blurring and tracking are identical for both pipelines and don't change across variants — only the detector model's precision/engine changes. Once a pipeline has a working model, **that model gets benchmarked in three variants**, not run once:

| Variant | Precision | Engine | Purpose |
|---|---|---|---|
| fp32 | full precision | CPU | baseline — what we have today for faces |
| INT8 | compressed | CPU | Arm-optimized, smaller/faster on plain CPU |
| FP16 | compressed | CoreML | Arm-optimized, using Apple's accelerated engine |

INT8 and FP16 aren't interchangeable — each is paired with a specific engine. CoreML silently falls back to slow CPU execution if handed an INT8 model (a known ONNX Runtime limitation), so **CPU always uses INT8, CoreML always uses FP16** — not all four combinations.

So the full matrix is **2 pipelines × 3 variants = 6 benchmark configurations**, each measured on: model size, FPS, recall/precision, and frames/watt (frames/watt only measurable on the M2, see Phase 4 below).

**Current status**: face pipeline, fp32-CPU variant only (this repo's Phase 1.1 baseline). Everything else in the matrix is upcoming work — see "What's next".

## Status: Phase 1.1 — traditional baseline

This is the first milestone: a plain, unoptimized face-detection-and-blur pipeline, used to establish baseline performance numbers before any Arm-specific optimization (quantization, CoreML, etc.) is layered on. See [PLAN.md](PLAN.md) for the full phase-by-phase plan.

- **Face detection**: [YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) (Apache-2.0, pretrained — not fine-tuned), run via OpenCV's `cv2.FaceDetectorYN`, fp32, CPU only.
- **No tracker yet**: every frame is detected independently; boxes are not persisted across missed-detection frames.
- **No quantization yet**: this is the full-precision (fp32) baseline.
- **License plate detection**: not yet implemented (planned: fine-tuned YOLOX-Nano, Apache-2.0 lineage, to avoid AGPL-licensed pretrained plate detectors).

## Setup

```bash
pip install -r requirements.txt
```

The YuNet model (`models/face_detection_yunet_2023mar.onnx`) is already included in this repo (Apache-2.0, from `opencv/opencv_zoo`).

## Usage

Blur faces in a single video:

```bash
python main.py path/to/input.mp4 path/to/output.mp4
```

Prints the number of frames processed and the achieved FPS.

## Benchmarking

Drop evaluation clips into `data/` (not committed — see "Test data" below), then run:

```bash
python -m benchmark.harness --data data
```

This reports model size and average FPS (3 runs per clip) across every clip in the directory, saves the blurred output of each clip to `results/<clip>_blurred.mp4` so you can actually watch the redaction, and writes `results/benchmark_results.csv`. Note: run as a module (`python -m benchmark.harness`), not as a script directly — it needs to import `main.py` from the repo root.

### Recall / precision

```bash
python -m benchmark.eval --data data --annotations annotations
```

Scores detections against ground-truth face boxes and writes `results/recall_precision.csv`. Ground truth here is derived from the [300VW dataset](https://ibug.doc.ic.ac.uk/resources/300-VW/)'s per-frame 68-point landmark annotations (bounding box of the landmarks, with a margin) rather than hand-labeled boxes — every frame already has a ground-truth face, so no manual labeling was needed for this baseline pass. 300VW clips are talking-head style (frontal, cooperative, mostly well-lit) — good for a correctness sanity check on the detector itself, but not representative of body-cam/dashcam conditions (motion blur, distance, side angles, low light). The dashcam/body-cam-style evaluation set described below is still needed before the real submission numbers.

Requires `annotations/<clip_id>/annot/*.pts` per clip (not included in this repo — 300VW has its own academic-use license). If you have the 300VW dataset zip, extract just the `annot/` folders for the clips you're using into `annotations/<clip_id>/annot/`.

## Test data

`data/` is empty in this repo (video files are git-ignored) — evaluation clips are **not real body-cam/dashcam footage** for privacy/legal reasons. Use royalty-free stock footage or short self-recorded clips with consenting people. Aim for 5–8 clips (15–30s each) covering distinct conditions: bright vs. low light, close-up vs. small/far faces, multiple people in frame, camera shake.

## What's next

- Build the dashcam/body-cam-style evaluation set (see "Test data") for a representative recall/precision number, alongside the 300VW sanity-check numbers.
- Quantize the face model (INT8 for CPU, FP16 for CoreML) and benchmark on the M2 Mac.
- Fine-tune and add the license-plate detector, plus a centroid/IOU tracker to persist boxes across missed-detection frames.
- Measure frames/watt via macOS `powermetrics`.
- Demo UI and submission writeup.

## License

Apache License 2.0 — see [LICENSE](LICENSE). The bundled YuNet model is Apache-2.0 licensed by its original authors (`opencv/opencv_zoo`).
