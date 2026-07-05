"""
baseline_benchmark.py  —  Phase 1 measurement harness
=======================================================

Measures three things about a model, the same way every time:
    1. parameter count        (how big the model is, in raw numbers)
    2. size on disk (MB)      (what the saved weights actually weigh)
    3. inference latency (ms) (how long one prediction takes, averaged)
...and derives throughput (predictions/second) from the latency.

WHY THIS EXISTS
---------------
This is the "before" picture. In Phase 2 you'll quantize a model and run these
SAME functions on the optimized version, then compare. So this file is the
backbone of the whole project, not a throwaway. Keep it.

HOW TO RUN
----------
    python baseline_benchmark.py                      # sensible defaults
    python baseline_benchmark.py --label dell-laptop  # tag the run
    python baseline_benchmark.py --label rpi4 --runs 50

Each run prints a summary AND appends one row to baseline_results.csv, so when
you later run this on the Raspberry Pi you can put both rows side by side.

NOTE ON FAIRNESS
----------------
The thread count is printed on purpose. Your laptop has more CPU cores than the
Pi's four, so it WILL look faster — that's expected. The point of this phase
isn't "laptop beats Pi", it's learning to produce honest, repeatable numbers.
"""

import os
import csv
import time
import argparse
import platform
import statistics

import torch
import torchvision.models as models


# ----------------------------------------------------------------------
# 1. Load a small, edge-relevant model.
#    MobileNetV2 is designed for mobile/edge, ~3.5M params, ~14 MB — a
#    realistic thing to later optimize for the Pi.
# ----------------------------------------------------------------------
def load_model(name="mobilenet_v2"):
    if name == "mobilenet_v2":
        weights = models.MobileNet_V2_Weights.DEFAULT
        model = models.mobilenet_v2(weights=weights)
    elif name == "resnet18":
        weights = models.ResNet18_Weights.DEFAULT
        model = models.resnet18(weights=weights)
    else:
        raise ValueError(f"Unknown model '{name}'. Try 'mobilenet_v2' or 'resnet18'.")
    model.eval()  # eval mode: turns off dropout/batchnorm-update — required for inference
    return model


# ----------------------------------------------------------------------
# 2. Count parameters. This is hardware-independent.
# ----------------------------------------------------------------------
def count_parameters(model):
    return sum(p.numel() for p in model.parameters())


# ----------------------------------------------------------------------
# 3. Measure size on disk: save the weights, then read the file size.
#    This is the number quantization will shrink.
# ----------------------------------------------------------------------
def measure_size_mb(model, tmp_path="_tmp_weights.pt"):
    torch.save(model.state_dict(), tmp_path)
    size_bytes = os.path.getsize(tmp_path)
    os.remove(tmp_path)  # clean up the temp file
    return size_bytes / (1024 * 1024)  # bytes -> MB


# ----------------------------------------------------------------------
# 4. Measure latency: run inference many times and average.
#    - warmup runs are NOT counted (first runs are always slower)
#    - we time each real run individually so we can report spread, not
#      just the mean (a stable benchmark has low spread)
# ----------------------------------------------------------------------
def measure_latency(model, input_tensor, warmup=10, runs=100):
    # Warm-up: let caches/initialization settle. Results discarded.
    with torch.inference_mode():
        for _ in range(warmup):
            model(input_tensor)

    # Timed runs.
    timings_ms = []
    with torch.inference_mode():
        for _ in range(runs):
            start = time.perf_counter()
            model(input_tensor)
            end = time.perf_counter()
            timings_ms.append((end - start) * 1000.0)  # seconds -> milliseconds

    timings_ms.sort()
    mean_ms = statistics.mean(timings_ms)
    return {
        "mean_ms": mean_ms,
        "std_ms": statistics.stdev(timings_ms) if runs > 1 else 0.0,
        "p50_ms": timings_ms[int(0.50 * (runs - 1))],   # median
        "p90_ms": timings_ms[int(0.90 * (runs - 1))],   # 90th percentile
        "throughput_per_s": 1000.0 / mean_ms,
    }


def main():
    parser = argparse.ArgumentParser(description="Phase 1 baseline benchmark.")
    parser.add_argument("--model", default="mobilenet_v2",
                        help="mobilenet_v2 (default) or resnet18")
    parser.add_argument("--label", default=platform.node(),
                        help="a name for this run, e.g. dell-laptop or rpi4")
    parser.add_argument("--batch", type=int, default=1,
                        help="batch size (1 = single-image latency, most edge-relevant)")
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--runs", type=int, default=100)
    args = parser.parse_args()

    print(f"Loading {args.model} ...")
    model = load_model(args.model)

    # A synthetic input of the right shape. For LATENCY/SIZE we don't need real
    # images — inference time doesn't depend on the picture's content, only its
    # shape. (Real images come back in Phase 2, when we measure accuracy.)
    input_tensor = torch.randn(args.batch, 3, 224, 224)

    n_params = count_parameters(model)
    size_mb = measure_size_mb(model)
    lat = measure_latency(model, input_tensor, warmup=args.warmup, runs=args.runs)
    threads = torch.get_num_threads()

    # ---- pretty print ----
    print("\n" + "=" * 48)
    print(f"  BASELINE  ·  {args.label}")
    print("=" * 48)
    print(f"  model              : {args.model}")
    print(f"  parameters         : {n_params:,}")
    print(f"  size on disk       : {size_mb:.2f} MB")
    print(f"  batch size         : {args.batch}")
    print(f"  CPU threads used   : {threads}")
    print("-" * 48)
    print(f"  latency  mean      : {lat['mean_ms']:.2f} ms")
    print(f"  latency  median    : {lat['p50_ms']:.2f} ms")
    print(f"  latency  p90       : {lat['p90_ms']:.2f} ms")
    print(f"  latency  std dev   : {lat['std_ms']:.2f} ms")
    print(f"  throughput         : {lat['throughput_per_s']:.1f} inferences/sec")
    print("=" * 48 + "\n")

    # ---- append a row so laptop vs Pi can be compared later ----
    results_file = "baseline_results.csv"
    new_file = not os.path.exists(results_file)
    with open(results_file, "a", newline="") as f:
        writer = csv.writer(f)
        if new_file:
            writer.writerow(["label", "model", "params", "size_mb", "batch",
                             "threads", "mean_ms", "p50_ms", "p90_ms",
                             "std_ms", "throughput_per_s"])
        writer.writerow([args.label, args.model, n_params, f"{size_mb:.2f}",
                         args.batch, threads, f"{lat['mean_ms']:.2f}",
                         f"{lat['p50_ms']:.2f}", f"{lat['p90_ms']:.2f}",
                         f"{lat['std_ms']:.2f}", f"{lat['throughput_per_s']:.1f}"])
    print(f"Appended a row to {results_file}\n")


if __name__ == "__main__":
    main()
