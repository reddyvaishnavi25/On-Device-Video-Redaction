"""Phase 1.1 benchmark harness: FPS + model size over the evaluation clip set.

Recall/precision scoring against hand-labeled ground truth gets added once the
labeled clip set exists (see plan, Phase 1). Frames/watt is a macOS-only
measurement added in Phase 4.
"""

import argparse
import csv
import os
import tempfile

from main import process_video
from pipeline.detect import DEFAULT_MODEL_PATH

RUNS_PER_CLIP = 3


def model_size_mb(model_path: str) -> float:
    return os.path.getsize(model_path) / (1024 * 1024)


def benchmark_clip(input_path: str, results_dir: str, model_path: str = DEFAULT_MODEL_PATH,
                    runs: int = RUNS_PER_CLIP):
    fps_runs = []
    stem = os.path.splitext(os.path.basename(input_path))[0]
    # Run 0 writes its blurred output into results_dir so you can actually watch it;
    # the pipeline is deterministic, so the extra timing-only runs reuse a throwaway temp file.
    saved_output_path = os.path.join(results_dir, f"{stem}_blurred.mp4")
    stats = process_video(input_path, saved_output_path, model_path)
    fps_runs.append(stats["fps"])

    with tempfile.TemporaryDirectory() as tmp:
        tmp_out = os.path.join(tmp, "out.mp4")
        for _ in range(runs - 1):
            stats = process_video(input_path, tmp_out, model_path)
            fps_runs.append(stats["fps"])

    return {
        "clip": os.path.basename(input_path),
        "output_video": saved_output_path,
        "fps_runs": fps_runs,
        "fps_avg": sum(fps_runs) / len(fps_runs),
    }


def benchmark_dir(data_dir: str, model_path: str = DEFAULT_MODEL_PATH, results_dir: str = "results"):
    clips = [
        os.path.join(data_dir, f)
        for f in sorted(os.listdir(data_dir))
        if f.lower().endswith((".mp4", ".mov", ".avi"))
    ]
    if not clips:
        raise FileNotFoundError(f"No video clips found in {data_dir}")

    os.makedirs(results_dir, exist_ok=True)
    results = [benchmark_clip(clip, results_dir, model_path) for clip in clips]

    size_mb = model_size_mb(model_path)
    print(f"Model: {model_path} ({size_mb:.2f} MB)")
    print(f"{'Clip':<30} {'Avg FPS':>10}")
    for r in results:
        print(f"{r['clip']:<30} {r['fps_avg']:>10.2f}")

    overall_avg = sum(r["fps_avg"] for r in results) / len(results)
    print(f"\nOverall average FPS across {len(results)} clip(s): {overall_avg:.2f}")

    csv_path = os.path.join(results_dir, "benchmark_results.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["clip", "model_size_mb", "fps_avg"] + [f"fps_run{i+1}" for i in range(RUNS_PER_CLIP)])
        for r in results:
            writer.writerow([r["clip"], f"{size_mb:.4f}", f"{r['fps_avg']:.2f}"] +
                             [f"{v:.2f}" for v in r["fps_runs"]])

    print(f"\nBlurred output videos: {results_dir}/*_blurred.mp4")
    print(f"Metrics CSV: {csv_path}")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Phase 1.1 baseline benchmark harness")
    parser.add_argument("--data", default="data", help="Directory of evaluation video clips")
    parser.add_argument("--model", default=DEFAULT_MODEL_PATH, help="Path to YuNet ONNX model")
    parser.add_argument("--results-dir", default="results", help="Where to save blurred videos + metrics CSV")
    args = parser.parse_args()

    benchmark_dir(args.data, args.model, args.results_dir)
