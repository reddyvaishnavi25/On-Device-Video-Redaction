"""Recall/precision scoring against 300VW ground-truth landmark annotations.

Ground truth boxes are derived from the 68-point iBUG landmarks distributed
with the 300VW dataset (annotations/<clip_id>/annot/NNNNNN.pts), not hand
labeled — every frame of every clip has a ground-truth face already.

Each annotated frame has exactly one face, so per frame:
  - a prediction counts as a true positive if its IoU with the ground-truth
    box is >= IOU_THRESHOLD
  - any extra predicted box beyond the matched one is a false positive
  - no prediction matching the ground truth is a false negative (a miss)

recall    = true_positives / total_frames
precision = true_positives / (true_positives + false_positives)
"""

import argparse
import csv
import os

import cv2

from pipeline.detect import DEFAULT_MODEL_PATH, detect_faces, load_detector

IOU_THRESHOLD = 0.3  # lenient: landmark-derived boxes are tighter than a detector's face box
GT_MARGIN = 0.15      # matches the margin used when blurring, for a fair box-shape comparison


def parse_pts(path):
    with open(path) as f:
        lines = f.read().splitlines()
    points = []
    for line in lines:
        line = line.strip()
        if not line or line in ("{", "}") or line.startswith(("version", "n_points")):
            continue
        x, y = line.split()
        points.append((float(x), float(y)))
    return points


def bbox_from_points(points, margin=GT_MARGIN):
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    x0, x1 = min(xs), max(xs)
    y0, y1 = min(ys), max(ys)
    w, h = x1 - x0, y1 - y0
    mx, my = w * margin, h * margin
    return (x0 - mx, y0 - my, w + 2 * mx, h + 2 * my)


def iou(box_a, box_b):
    ax0, ay0, aw, ah = box_a
    ax1, ay1 = ax0 + aw, ay0 + ah
    bx0, by0, bw, bh = box_b
    bx1, by1 = bx0 + bw, by0 + bh

    ix0, iy0 = max(ax0, bx0), max(ay0, by0)
    ix1, iy1 = min(ax1, bx1), min(ay1, by1)
    iw, ih = max(0.0, ix1 - ix0), max(0.0, iy1 - iy0)
    inter = iw * ih
    if inter == 0:
        return 0.0
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


def evaluate_clip(video_path, annot_dir, model_path=DEFAULT_MODEL_PATH):
    pts_files = sorted(f for f in os.listdir(annot_dir) if f.endswith(".pts"))
    detector = load_detector(model_path)
    cap = cv2.VideoCapture(video_path)

    tp = fp = fn = 0
    frame_idx = 0
    for pts_name in pts_files:
        ok, frame = cap.read()
        if not ok:
            break
        frame_idx += 1
        gt_box = bbox_from_points(parse_pts(os.path.join(annot_dir, pts_name)))
        preds = detect_faces(detector, frame)

        best_iou = 0.0
        for (x, y, w, h, _score) in preds:
            best_iou = max(best_iou, iou((x, y, w, h), gt_box))

        if best_iou >= IOU_THRESHOLD:
            tp += 1
            fp += max(0, len(preds) - 1)
        else:
            fn += 1
            fp += len(preds)

    cap.release()
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    return {
        "clip": os.path.basename(video_path),
        "frames": frame_idx,
        "tp": tp, "fp": fp, "fn": fn,
        "recall": recall, "precision": precision,
    }


def evaluate_all(data_dir="data", annot_root="annotations", model_path=DEFAULT_MODEL_PATH,
                  results_dir="results"):
    clips = sorted(f for f in os.listdir(data_dir) if f.lower().endswith((".mp4", ".avi", ".mov")))
    results = []
    for clip in clips:
        stem = os.path.splitext(clip)[0]
        annot_dir = os.path.join(annot_root, stem, "annot")
        if not os.path.isdir(annot_dir):
            print(f"Skipping {clip}: no annotations at {annot_dir}")
            continue
        r = evaluate_clip(os.path.join(data_dir, clip), annot_dir, model_path)
        results.append(r)
        print(f"{r['clip']:<15} frames={r['frames']:<6} recall={r['recall']:.3f}  precision={r['precision']:.3f}")

    if results:
        avg_recall = sum(r["recall"] for r in results) / len(results)
        avg_precision = sum(r["precision"] for r in results) / len(results)
        print(f"\nOverall: recall={avg_recall:.3f}  precision={avg_precision:.3f} across {len(results)} clip(s)")

        os.makedirs(results_dir, exist_ok=True)
        csv_path = os.path.join(results_dir, "recall_precision.csv")
        with open(csv_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["clip", "frames", "tp", "fp", "fn", "recall", "precision"])
            for r in results:
                writer.writerow([r["clip"], r["frames"], r["tp"], r["fp"], r["fn"],
                                  f"{r['recall']:.4f}", f"{r['precision']:.4f}"])
        print(f"Metrics CSV: {csv_path}")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Recall/precision eval against 300VW ground truth")
    parser.add_argument("--data", default="data")
    parser.add_argument("--annotations", default="annotations")
    parser.add_argument("--model", default=DEFAULT_MODEL_PATH)
    parser.add_argument("--results-dir", default="results")
    args = parser.parse_args()

    evaluate_all(args.data, args.annotations, args.model, args.results_dir)
