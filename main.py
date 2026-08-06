"""Phase 1.1 baseline: decode -> detect faces -> blur -> write output. No tracker, no quantization."""

import argparse
import time

import cv2

from pipeline.detect import DEFAULT_MODEL_PATH, detect_faces, load_detector
from pipeline.track_blur import blur_boxes


def process_video(input_path: str, output_path: str, model_path: str = DEFAULT_MODEL_PATH):
    """Runs the baseline redaction pipeline and returns timing stats."""
    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        raise IOError(f"Could not open video: {input_path}")

    fps_in = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(output_path, fourcc, fps_in, (w, h))

    detector = load_detector(model_path)

    frame_count = 0
    start = time.time()
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        boxes = detect_faces(detector, frame)
        frame = blur_boxes(frame, boxes)
        writer.write(frame)
        frame_count += 1
    elapsed = time.time() - start

    cap.release()
    writer.release()

    fps = frame_count / elapsed if elapsed > 0 else 0.0
    return {"frames": frame_count, "seconds": elapsed, "fps": fps}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Baseline face-blur redaction (Phase 1.1)")
    parser.add_argument("input", help="Path to input video")
    parser.add_argument("output", help="Path to write blurred output video")
    parser.add_argument("--model", default=DEFAULT_MODEL_PATH, help="Path to YuNet ONNX model")
    args = parser.parse_args()

    stats = process_video(args.input, args.output, args.model)
    print(f"Processed {stats['frames']} frames in {stats['seconds']:.2f}s "
          f"({stats['fps']:.2f} FPS)")
