from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from src import consts
from src.config import setup_logger

logger = setup_logger()

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff"}


@dataclass
class ResolutionAnalysisConfig:
    image_root: Path = consts.IMAGES_PATH
    output_dir: Path = consts.OUTPUTS_PATH / "images_analysis"
    max_images: int | None = None


def _iter_image_paths(image_root: Path) -> Iterable[Path]:
    for path in image_root.rglob("*"):
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS:
            yield path


def _describe(values: np.ndarray) -> Dict[str, float]:
    return {
        "count": int(values.size),
        "mean": float(np.mean(values)),
        "std": float(np.std(values)),
        "min": float(np.min(values)),
        "p01": float(np.percentile(values, 1)),
        "p05": float(np.percentile(values, 5)),
        "p25": float(np.percentile(values, 25)),
        "median": float(np.median(values)),
        "p75": float(np.percentile(values, 75)),
        "p95": float(np.percentile(values, 95)),
        "p99": float(np.percentile(values, 99)),
        "max": float(np.max(values)),
    }


def _ratio_dict(counter: Dict[str, int], total: int) -> Dict[str, float]:
    if total <= 0:
        return {k: 0.0 for k in counter}
    return {k: float(v / total) for k, v in counter.items()}


def _aspect_ratio_bucket(width: int, height: int) -> str:
    ratio = width / max(height, 1)
    if abs(ratio - 1.0) <= 0.05:
        return "1:1"
    if abs(ratio - (4.0 / 3.0)) <= 0.06:
        return "4:3"
    if abs(ratio - (3.0 / 4.0)) <= 0.06:
        return "3:4"
    if abs(ratio - (16.0 / 9.0)) <= 0.08:
        return "16:9"
    if abs(ratio - (9.0 / 16.0)) <= 0.08:
        return "9:16"
    if ratio > 1.0:
        return "landscape_other"
    return "portrait_other"


def _hist_plot(values: np.ndarray, bins: int, title: str, xlabel: str, output_path: Path) -> None:
    plt.figure(figsize=(10, 6))
    plt.hist(values, bins=bins, color="#4C72B0", alpha=0.85, edgecolor="black")
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel("Czestotliwosc")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close()


def _bar_plot(data: Dict[str, int], title: str, xlabel: str, output_path: Path) -> None:
    plt.figure(figsize=(12, 6))
    plt.bar(list(data.keys()), list(data.values()), color="#55A868", alpha=0.85)
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel("Liczba")
    plt.xticks(rotation=35, ha="right")
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close()


def _hexbin_plot(
    x_values: np.ndarray,
    y_values: np.ndarray,
    gridsize: int,
    title: str,
    xlabel: str,
    ylabel: str,
    output_path: Path,
) -> None:
    plt.figure(figsize=(10, 7))
    hb = plt.hexbin(x_values, y_values, gridsize=gridsize, mincnt=1, cmap="viridis")
    plt.colorbar(hb, label="Liczba obrazow")
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close()


def analyze_image_resolutions(config: ResolutionAnalysisConfig | None = None) -> Dict[str, object]:
    config = config or ResolutionAnalysisConfig()

    image_root = Path(config.image_root)
    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    image_paths = sorted(_iter_image_paths(image_root))
    if config.max_images is not None:
        image_paths = image_paths[: config.max_images]

    if not image_paths:
        raise FileNotFoundError(f"No images found in: {image_root}")

    widths: List[int] = []
    heights: List[int] = []
    megapixels: List[float] = []
    aspect_ratios: List[float] = []
    resolution_counts: Dict[str, int] = {}
    aspect_ratio_counts: Dict[str, int] = {}
    skipped = 0

    for idx, image_path in enumerate(image_paths, start=1):
        try:
            with Image.open(image_path) as img:
                width, height = img.size
        except Exception as exc:
            skipped += 1
            logger.warning("Skipping unreadable image %s (%s)", image_path, exc)
            continue

        widths.append(width)
        heights.append(height)
        megapixels.append((width * height) / 1_000_000.0)
        aspect_ratios.append(width / max(height, 1))

        resolution_label = f"{width}x{height}"
        resolution_counts[resolution_label] = resolution_counts.get(resolution_label, 0) + 1

        ratio_bucket = _aspect_ratio_bucket(width, height)
        aspect_ratio_counts[ratio_bucket] = aspect_ratio_counts.get(ratio_bucket, 0) + 1

        if idx % 1000 == 0:
            logger.info("Processed %s/%s images for resolution analysis", idx, len(image_paths))

    if not widths:
        raise RuntimeError("All images failed to process. Check image files and formats.")

    width_arr = np.array(widths, dtype=np.int32)
    height_arr = np.array(heights, dtype=np.int32)
    megapixel_arr = np.array(megapixels, dtype=np.float32)
    aspect_ratio_arr = np.array(aspect_ratios, dtype=np.float32)
    total_processed = int(width_arr.size)

    top_resolutions = sorted(resolution_counts.items(), key=lambda kv: kv[1], reverse=True)[:20]
    top_resolution_counts = {k: int(v) for k, v in top_resolutions}

    aspect_ratio_order = ["1:1", "4:3", "3:4", "16:9", "9:16", "landscape_other", "portrait_other"]
    aspect_ratio_counts = {k: aspect_ratio_counts.get(k, 0) for k in aspect_ratio_order if k in aspect_ratio_counts}

    stats = {
        "input": {
            "image_root": str(image_root),
            "num_images_discovered": len(image_paths),
            "num_images_processed": total_processed,
            "num_images_skipped": skipped,
        },
        "resolution": {
            "width_px": _describe(width_arr),
            "height_px": _describe(height_arr),
            "megapixels": _describe(megapixel_arr),
            "aspect_ratio": _describe(aspect_ratio_arr),
            "unique_resolutions": int(len(resolution_counts)),
            "top_resolutions_by_image": {
                "counts": top_resolution_counts,
                "ratios": _ratio_dict(top_resolution_counts, total_processed),
            },
            "aspect_ratio_buckets": {
                "counts": aspect_ratio_counts,
                "ratios": _ratio_dict(aspect_ratio_counts, total_processed),
            },
        },
    }

    json_output = output_dir / "images_resolution_statistics.json"
    with open(json_output, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)

    _hist_plot(
        values=width_arr.astype(np.float32),
        bins=60,
        title="Rozklad szerokosci obrazow",
        xlabel="Szerokosc (piksele)",
        output_path=output_dir / "hist_image_width_px.png",
    )

    _hist_plot(
        values=height_arr.astype(np.float32),
        bins=60,
        title="Rozklad wysokosci obrazow",
        xlabel="Wysokosc (piksele)",
        output_path=output_dir / "hist_image_height_px.png",
    )

    _hist_plot(
        values=megapixel_arr,
        bins=60,
        title="Rozklad liczby megapikseli obrazow",
        xlabel="Megapixels",
        output_path=output_dir / "hist_image_megapixels.png",
    )

    _bar_plot(
        data=aspect_ratio_counts,
        title="Koszyki proporcji bokow obrazow",
        xlabel="Koszyk proporcji bokow",
        output_path=output_dir / "bar_aspect_ratio_buckets.png",
    )

    _bar_plot(
        data=top_resolution_counts,
        title="20 najczestszych rozdzielczosci",
        xlabel="Resolution (WxH)",
        output_path=output_dir / "bar_top_resolutions.png",
    )

    _hexbin_plot(
        x_values=width_arr.astype(np.float32),
        y_values=height_arr.astype(np.float32),
        gridsize=50,
        title="Gestosc rozdzielczosci obrazow (szerokosc vs wysokosc)",
        xlabel="Szerokosc (piksele)",
        ylabel="Wysokosc (piksele)",
        output_path=output_dir / "resolution_density_hexbin.png",
    )

    logger.info("Saved resolution analysis outputs to %s", output_dir)
    logger.info("Resolution statistics JSON: %s", json_output)

    return stats


if __name__ == "__main__":
    analyze_image_resolutions()