"""Benchmark image loading settings for the weld YOLO dataset on macOS."""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

import psutil
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


class ImageDecodeDataset(Dataset):
    """Small dataset that approximates YOLO image decode and tensor conversion."""

    def __init__(self, paths: list[Path], cache_ram: bool = False) -> None:
        self.paths = paths
        self.cache_ram = cache_ram
        self.cached_images: list[Image.Image] = []
        if cache_ram:
            for path in self.paths:
                with Image.open(path) as image:
                    self.cached_images.append(image.convert("RGB").copy())

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int) -> torch.Tensor:
        if self.cache_ram:
            image = self.cached_images[index]
        else:
            with Image.open(self.paths[index]) as opened:
                image = opened.convert("RGB")
        import numpy as np
        raw = torch.from_numpy(np.frombuffer(image.tobytes(), dtype=np.uint8))
        return raw.view(image.height, image.width, 3).permute(2, 0, 1).float().div_(255.0)


def benchmark_once(
    paths: list[Path],
    workers: int,
    pin_memory: bool,
    persistent_workers: bool,
    prefetch_factor: int | None,
    cache: str,
    batch_size: int,
) -> dict[str, object]:
    dataset = ImageDecodeDataset(paths, cache_ram=cache == "ram")
    loader_kwargs: dict[str, object] = {
        "batch_size": batch_size,
        "shuffle": False,
        "num_workers": workers,
        "pin_memory": pin_memory,
        "persistent_workers": persistent_workers and workers > 0,
    }
    if workers > 0:
        loader_kwargs["prefetch_factor"] = prefetch_factor
    loader = DataLoader(dataset, **loader_kwargs)

    process = psutil.Process()
    process.cpu_percent(None)
    cpu_samples: list[float] = []
    rss_samples: list[float] = []
    first_batch_latency = None
    image_count = 0
    started = time.perf_counter()
    for batch in loader:
        if first_batch_latency is None:
            first_batch_latency = time.perf_counter() - started
        image_count += int(batch.shape[0])
        cpu_samples.append(process.cpu_percent(None))
        rss_samples.append(process.memory_info().rss / 1024 / 1024)
    elapsed = time.perf_counter() - started

    return {
        "workers": workers,
        "pin_memory": pin_memory,
        "persistent_workers": persistent_workers and workers > 0,
        "prefetch_factor": prefetch_factor if workers > 0 else None,
        "cache": cache,
        "batch_size": batch_size,
        "images": image_count,
        "seconds": elapsed,
        "images_per_sec": image_count / elapsed if elapsed else 0.0,
        "first_batch_latency_s": first_batch_latency,
        "avg_cpu_percent_process": statistics.mean(cpu_samples) if cpu_samples else 0.0,
        "max_rss_mb": max(rss_samples) if rss_samples else 0.0,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--image-dir", type=Path, default=Path("data_processed/yolo_detection/images/train"))
    parser.add_argument("--limit", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--output", type=Path, default=Path("optimization_report/dataloader_benchmark.json"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    paths = sorted(path for path in args.image_dir.rglob("*") if path.suffix.lower() in IMAGE_EXTENSIONS)
    paths = paths[: args.limit]
    results: list[dict[str, object]] = []
    for cache in ("False", "ram"):
        for workers in (0, 2, 4, 6, 8):
            for pin_memory in (False, True):
                persistent_options = (False, True) if workers > 0 else (False,)
                prefetch_options = (2, 4) if workers > 0 else (None,)
                for persistent_workers in persistent_options:
                    for prefetch_factor in prefetch_options:
                        try:
                            result = benchmark_once(
                                paths,
                                workers,
                                pin_memory,
                                persistent_workers,
                                prefetch_factor,
                                cache,
                                args.batch_size,
                            )
                        except Exception as exc:
                            result = {
                                "workers": workers,
                                "pin_memory": pin_memory,
                                "persistent_workers": persistent_workers and workers > 0,
                                "prefetch_factor": prefetch_factor if workers > 0 else None,
                                "cache": cache,
                                "error": repr(exc),
                            }
                        results.append(result)
                        print(result, flush=True)

    valid = [result for result in results if "images_per_sec" in result]
    best = max(valid, key=lambda item: float(item["images_per_sec"])) if valid else None
    payload = {"sample_size": len(paths), "results": results, "best": best}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps({"best": best}, indent=2), flush=True)


if __name__ == "__main__":
    main()
