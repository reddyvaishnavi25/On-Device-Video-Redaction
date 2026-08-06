# Project Plan — On-Device Video Redaction

Arm AI Optimization Challenge 2026, Mobile AI track. Blurs faces and license plates in body-cam/dashcam footage entirely on-device (no cloud) so agencies can redact evidence footage without shipping it off-device first. Target hardware: an M2 Mac (Apple Silicon).

## The shape of the project

**Two independent detection pipelines**, each just finds boxes to blur — blurring itself is identical for both:

1. **Face detection** — [YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) (Apache-2.0, already trained). No training needed, ever.
2. **License plate detection** — no usable pretrained model exists under a permissive license (the common ones trace back to Ultralytics YOLOv8, which is AGPL-3.0 and clashes with this hackathon's required MIT/Apache-2.0 license). Has to be fine-tuned from scratch: YOLOX-Nano (Apache-2.0) on an open CC BY 4.0 Roboflow plate dataset.

**Each pipeline's detector model gets benchmarked in three variants**, once it exists:

| Variant | Precision | Engine | Purpose |
|---|---|---|---|
| fp32 | full precision | CPU | baseline |
| INT8 | compressed | CPU | Arm-optimized, plain CPU |
| FP16 | compressed | CoreML | Arm-optimized, Apple's accelerated engine |

INT8 and FP16 are not interchangeable — INT8 always pairs with CPU, FP16 always pairs with CoreML, because CoreML silently falls back to slow CPU execution if handed an INT8 model. So it's **2 pipelines × 3 variants = 6 configurations**, each measured on: model size, FPS, recall/precision, and frames/watt (frames/watt only measurable on the M2, via macOS `powermetrics`).

## Phases and status

### Phase 0 — Setup ✅ done
Repo scaffold, LICENSE (Apache-2.0), YuNet model downloaded.

### Phase 1 — Face pipeline, fp32-CPU baseline ✅ mostly done
- `pipeline/detect.py` + `pipeline/track_blur.py` + `main.py`: decode → detect → blur → write. No tracker yet (every frame detected independently).
- `benchmark/harness.py`: FPS + model size, 3 runs/clip averaged, blurred output videos + CSV saved to `results/`.
- `benchmark/eval.py`: recall/precision, using ground-truth face boxes derived from the [300VW dataset](https://ibug.doc.ic.ac.uk/resources/300-VW/)'s per-frame landmark annotations (no manual labeling needed).
- **Current numbers** (Windows CPU, 10 clips from 300VW): 117 FPS avg, 0.22 MB model, recall 0.998, precision 0.994.
- **Still open**: 300VW is talking-head footage (frontal, well-lit) — an easy-mode sanity check, not representative of body-cam/dashcam conditions (motion blur, distance, angle, low light). A harder, representative evaluation set (5–8 stock/self-recorded clips, see "Test data" in README) is still needed for the number that actually goes in the submission.
- Frames/watt is NOT part of Phase 1 — that's Phase 4, and needs the M2.

### Phase 2 — Face pipeline, INT8-CPU and FP16-CoreML variants — blocked on M2 access
- `pipeline/quantize.py`: INT8 static quantization (CPU path) + FP16 export (CoreML path) of the face model.
- Run both on the M2, log which execution provider actually ran each node (don't assume CoreML ran just because it was registered).
- Re-run the harness for all three face-pipeline variants → the core "measurable optimization" evidence table for the submission.
- Bonus, not required: check if Arm KleidiAI kernels are active in the CPU build (would show up as INT8-CPU being faster than compression alone explains).

### Phase 3 — License plate pipeline (fine-tune, then all 3 variants) — not started, doesn't need the M2
- Fine-tune YOLOX-Nano on a CC BY 4.0 Roboflow plate dataset, export to ONNX.
- Add a centroid/IOU tracker (persists boxes across missed-detection frames) — applies to both pipelines, boosts recall on harder footage.
- Once trained: repeat the fp32/INT8/FP16 benchmarking from Phase 1–2 for the plate model.
- Fallback if time runs short: ship an existing CC BY 4.0-licensed pretrained plate model with the license-provenance gap documented explicitly, rather than hidden.
- Can run in parallel with Phase 1/2 — good candidate to hand to a teammate.

### Phase 4 — Frames-per-watt — blocked on M2 access
- `powermetrics` (built into macOS) during a fixed benchmark clip, for each of the 6 variant configurations.
- Frames/watt = FPS ÷ average watts.

### Phase 5 — Demo UI + submission polish — not started
- Streamlit/Gradio app: before/after playback + the benchmark table on screen.
- README/submission writeup: project overview, functionality, setup instructions, full benchmark table, license-provenance notes, why Arm Performix was evaluated but not used (it's a cloud/server profiler, not a client-device tool).
- <3 min demo video on the actual M2.

### Explicit stretch goals (cut first if short on time)
- True frame-accurate live streaming display (a batch process-then-play demo with the same FPS number is judged equivalently and is far less fragile to build).
- KleidiAI-enabled build A/B as a distinct optimization slide.
- From-scratch plate detector training purely for license cleanliness, if the CC BY 4.0-pretrained fallback is used instead.

## What blocks on the M2 vs. what doesn't

| Needs the M2 | Doesn't need the M2 |
|---|---|
| CoreML variant (any pipeline) | Everything CPU-only (fp32, INT8) |
| Real frames/watt numbers | Fine-tuning the plate detector |
| Official submission benchmark numbers | Building the harder evaluation clip set |
| Recording the demo video | Adding the tracker |

## Verification checklist
- Benchmark harness produces real (not estimated) FPS/size/recall/precision numbers for each variant, on the actual target hardware for that variant.
- Recall is the headline accuracy number (missing a face is worse than an extra blur) — report per-variant so "quality retained at smaller size" is explicit and citable.
- Log which ONNX Runtime execution provider actually ran on the CoreML path — the INT8-silently-falls-back-to-CPU trap can invalidate the optimization claim if unchecked.
- `LICENSE` renders in the GitHub repo's "About" section before submission.
