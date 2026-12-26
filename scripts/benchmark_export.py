"""Time a fresh export and a caption-only revision of the bundled example."""
import argparse
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter

from autolora.config import static_dir
from autolora.recipe import export_dataset
from autolora.studio import Studio
from autolora.tasks import TaskContext


class CPUStudio(Studio):
    """Keep GPU detection and optional background ML out of the benchmark."""

    def gpu_vram_mb(self):
        return None

    def queue_subject_scan(self, project_id):
        return None


def timed_export(studio, pid, expected_reuse):
    ctx = TaskContext(studio.tasks, {"id": "benchmark", "project_id": pid})
    start = perf_counter()
    result = export_dataset(studio, ctx, pid)
    elapsed_ms = (perf_counter() - start) * 1000
    if result["count"] != 3 or result["reused"] != expected_reuse:
        raise RuntimeError(f"Expected 3 images and {expected_reuse} reused crops, got {result}")
    return elapsed_ms


def run_pair():
    with TemporaryDirectory(prefix="autolora-benchmark-") as root:
        studio = CPUStudio(Path(root))
        try:
            pid = studio.example_project(static_dir() / "example")["id"]
            fresh = timed_export(studio, pid, 0)
            photo = studio.db.images(pid)[0]
            studio.update_image(pid, photo["id"], {"caption": "ohwx_fastback car in daylight"})
            return fresh, timed_export(studio, pid, 3)
        finally:
            studio.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=int, default=7, help="Number of paired exports (default 7)")
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("--runs must be positive")
    pairs = [run_pair() for _ in range(args.runs)]
    fresh, revised = map(median, zip(*pairs))
    print(f"Fastback example · 3 PNGs · CPU · median of {args.runs} pairs")
    print(f"Fresh export       {fresh:8.1f} ms")
    print(f"Caption edit       {revised:8.1f} ms  (3 verified crops reused)")
    print(f"Ratio              {fresh / revised:8.1f}×")


if __name__ == "__main__":
    main()
