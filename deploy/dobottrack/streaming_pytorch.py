"""Replay an RGB sequence using the native PyTorch policy and StreamingVision."""

if __package__ in (None, ""):
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from pathlib import Path
import time

import numpy as np
from PIL import Image
import torch

from deploy.dobottrack.common import StreamingVision, load, model_parser, write_json


def frame_paths(directory, limit=None):
    """Use lexicographic order; callers supply one ordered, contiguous episode."""
    paths = sorted(
        path
        for path in directory.iterdir()
        if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )
    if limit is not None:
        paths = paths[:limit]
    if not paths:
        raise ValueError(f"No RGB images found in {directory}")
    return paths


def summarize(records, warmup, history_start):
    """Separate warm-up and full-history statistics from individual decisions."""
    def latency(rows):
        if not rows:
            return None
        times = np.asarray([row["latency_ms"] for row in rows])
        return {
            "count": len(times),
            "median_ms": float(np.median(times)),
            "p95_ms": float(np.percentile(times, 95)),
        }

    return {
        "steady": latency(records[warmup:]),
        "full_history": latency(records[max(warmup, history_start) :]),
    }


def compare(baseline, cached):
    """Compare predictions, not task accuracy (no trajectory labels required)."""
    if [r["frame"] for r in baseline] != [r["frame"] for r in cached]:
        raise ValueError("Comparison requires matching ordered frames")
    error = np.abs(
        np.asarray([r["trajectory"] for r in baseline], dtype=np.float64)
        - np.asarray([r["trajectory"] for r in cached], dtype=np.float64)
    )
    return {
        "trajectory_mean_abs_error": error.mean(axis=(0, 1)).tolist(),
        "trajectory_max_abs_error": error.max(axis=(0, 1)).tolist(),
    }


def replay(model, agent, paths, instruction, use_cache, warmup):
    agent.reset()
    # Restore the hooks when the episode ends, including on failure.
    preprocess = agent._internvl_pixel_values
    encoder = model.internvl.get_image_features
    cache = None
    records = []
    try:
        if use_cache:
            cache = StreamingVision(model, agent)
        torch.cuda.reset_peak_memory_stats()
        for path in paths:
            with Image.open(path) as image:
                rgb = np.asarray(image.convert("RGB"))
            torch.cuda.synchronize()
            start = time.perf_counter()
            agent.observe(rgb)
            _, trajectory = agent.predict(instruction)
            torch.cuda.synchronize()
            elapsed = (time.perf_counter() - start) * 1000
            if trajectory.shape != (8, 3) or not np.isfinite(trajectory).all():
                raise ValueError(f"Invalid trajectory for {path.name}")
            records.append(
                {
                    "frame": path.name,
                    "latency_ms": elapsed,
                    "trajectory": trajectory.tolist(),
                    "bbox_cxcywh": agent.last_grounding_bbox,
                    "visibility": agent.last_grounding_visibility,
                }
            )
        report = summarize(
            records, warmup, (agent.history_size - 1) * agent.history_stride
        )
        report.update(
            records=records,
            peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
            encoded_frames=cache.new_frames if cache is not None else None,
        )
        return report
    finally:
        if cache is not None:
            cache.clear()
        agent._internvl_pixel_values = preprocess
        model.internvl.get_image_features = encoder
        agent.reset()


def main():
    p = model_parser(__doc__)
    p.add_argument("--frames-dir", required=True, type=Path)
    p.add_argument("--instruction", required=True)
    p.add_argument("--mode", choices=["baseline", "cached", "compare"], default="compare")
    p.add_argument("--warmup", type=int, default=4)
    p.add_argument("--max-frames", type=int)
    args = p.parse_args()
    if args.warmup < 0 or (args.max_frames is not None and args.max_frames <= 0):
        p.error("warmup must be nonnegative and max-frames must be positive")
    if not args.instruction.strip():
        p.error("instruction must not be empty")
    paths = frame_paths(args.frames_dir, args.max_frames)
    if len(paths) <= args.warmup:
        p.error("the episode must contain more frames than warmup")
    if (args.work / "streaming_pytorch.json").exists():
        p.error("report already exists; use a fresh work directory")
    root, _, model, agent = load(args)
    report = {
        "instruction": args.instruction,
        "warmup_frames": args.warmup,
        "device": torch.cuda.get_device_name(),
        "torch_version": str(torch.__version__),
        "dtype": str(agent.dtype),
        "history_size": agent.history_size,
        "history_stride": agent.history_stride,
        "results": {},
    }
    modes = ["baseline", "cached"] if args.mode == "compare" else [args.mode]
    for mode in modes:
        # The model is loaded once. Each replay starts with empty episode state.
        torch.cuda.empty_cache()
        result = replay(model, agent, paths, args.instruction, mode == "cached", args.warmup)
        report["results"][mode] = result
        print(mode, result["steady"], flush=True)
    if args.mode == "compare":
        baseline = report["results"]["baseline"]
        cached = report["results"]["cached"]
        report["comparison"] = compare(baseline["records"], cached["records"])
        report["comparison"]["median_speedup"] = (
            baseline["steady"]["median_ms"] / cached["steady"]["median_ms"]
        )
    output = root / "streaming_pytorch.json"
    write_json(output, report)
    print("WROTE", output, flush=True)


if __name__ == "__main__":
    main()
