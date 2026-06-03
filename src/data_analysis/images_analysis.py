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
class AnalysisConfig:
    image_root: Path = consts.IMAGES_PATH
    output_dir: Path = consts.OUTPUTS_PATH / "images_analysis"
    max_images: int | None = None
    sample_pixels_per_image: int = 5000
    random_seed: int = 42


def _iter_image_paths(image_root: Path) -> Iterable[Path]:
    for path in image_root.rglob("*"):
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS:
            yield path


def _rgb_to_hsv(rgb: np.ndarray) -> np.ndarray:
    rgb = rgb.astype(np.float32)
    maxc = rgb.max(axis=1)
    minc = rgb.min(axis=1)
    diff = maxc - minc

    h = np.zeros_like(maxc)
    nonzero = diff > 1e-8

    r = rgb[:, 0]
    g = rgb[:, 1]
    b = rgb[:, 2]

    idx = nonzero & (maxc == r)
    h[idx] = ((g[idx] - b[idx]) / diff[idx]) % 6.0
    idx = nonzero & (maxc == g)
    h[idx] = ((b[idx] - r[idx]) / diff[idx]) + 2.0
    idx = nonzero & (maxc == b)
    h[idx] = ((r[idx] - g[idx]) / diff[idx]) + 4.0
    h = (h * 60.0) % 360.0

    s = np.zeros_like(maxc)
    max_nonzero = maxc > 1e-8
    s[max_nonzero] = diff[max_nonzero] / maxc[max_nonzero]
    v = maxc

    return np.stack([h, s, v], axis=1)


def _classify_color_families(rgb_pixels: np.ndarray) -> np.ndarray:
    hsv = _rgb_to_hsv(rgb_pixels)
    h = hsv[:, 0]
    s = hsv[:, 1]
    v = hsv[:, 2]

    families = np.full(len(rgb_pixels), "other", dtype=object)

    black = v < 0.15
    white = (v > 0.9) & (s < 0.1)
    gray = (~black) & (~white) & (s < 0.15)

    families[black] = "black"
    families[white] = "white"
    families[gray] = "gray"

    chromatic = ~(black | white | gray)
    hc = h[chromatic]
    chromatic_idx = np.where(chromatic)[0]

    color_map = [
        ((hc < 15) | (hc >= 345), "red"),
        ((hc >= 15) & (hc < 45), "orange"),
        ((hc >= 45) & (hc < 70), "yellow"),
        ((hc >= 70) & (hc < 170), "green"),
        ((hc >= 170) & (hc < 200), "cyan"),
        ((hc >= 200) & (hc < 255), "blue"),
        ((hc >= 255) & (hc < 290), "purple"),
        ((hc >= 290) & (hc < 345), "magenta"),
    ]

    for mask, label in color_map:
        families[chromatic_idx[mask]] = label

    return families


def _lightness_from_rgb(rgb_pixels: np.ndarray) -> np.ndarray:
    maxc = rgb_pixels.max(axis=1)
    minc = rgb_pixels.min(axis=1)
    return (maxc + minc) * 0.5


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


def _bar_plot(data: Dict[str, int], title: str, xlabel: str, output_path: Path) -> None:
    labels = list(data.keys())
    values = list(data.values())
    plt.figure(figsize=(12, 6))
    plt.bar(labels, values, color="#4C72B0", alpha=0.85)
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel("Liczba")
    plt.xticks(rotation=35, ha="right")
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close()


def _hist_plot(values: np.ndarray, bins: int, title: str, xlabel: str, output_path: Path) -> None:
    plt.figure(figsize=(10, 6))
    plt.hist(values, bins=bins, color="#55A868", alpha=0.85, edgecolor="black")
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel("Czestotliwosc")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close()


def analyze_images_lightness_and_colors(config: AnalysisConfig | None = None) -> Dict[str, object]:
    config = config or AnalysisConfig()

    image_root = Path(config.image_root)
    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    image_paths = sorted(_iter_image_paths(image_root))
    if config.max_images is not None:
        image_paths = image_paths[: config.max_images]

    if not image_paths:
        raise FileNotFoundError(f"No images found in: {image_root}")

    rng = np.random.default_rng(config.random_seed)

    image_mean_lightness: List[float] = []
    image_dominant_families: Dict[str, int] = {}
    pixel_family_counts: Dict[str, int] = {}
    all_sampled_lightness: List[np.ndarray] = []
    skipped = 0

    for idx, image_path in enumerate(image_paths, start=1):
        try:
            with Image.open(image_path) as img:
                rgb = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
        except Exception as exc:
            skipped += 1
            logger.warning("Skipping unreadable image %s (%s)", image_path, exc)
            continue

        pixels = rgb.reshape(-1, 3)
        if pixels.shape[0] > config.sample_pixels_per_image:
            sample_idx = rng.choice(pixels.shape[0], size=config.sample_pixels_per_image, replace=False)
            sampled_pixels = pixels[sample_idx]
        else:
            sampled_pixels = pixels

        lightness = _lightness_from_rgb(sampled_pixels)
        families = _classify_color_families(sampled_pixels)

        image_mean_lightness.append(float(np.mean(lightness)))
        all_sampled_lightness.append(lightness)

        unique_families, family_counts = np.unique(families, return_counts=True)
        family_stats = dict(zip(unique_families.tolist(), family_counts.tolist()))
        dominant_family = max(family_stats, key=family_stats.get)

        image_dominant_families[dominant_family] = image_dominant_families.get(dominant_family, 0) + 1
        for family, count in family_stats.items():
            pixel_family_counts[family] = pixel_family_counts.get(family, 0) + int(count)

        if idx % 250 == 0:
            logger.info("Processed %s/%s images", idx, len(image_paths))

    if not image_mean_lightness:
        raise RuntimeError("All images failed to process. Check image files and formats.")

    image_lightness_arr = np.array(image_mean_lightness, dtype=np.float32)
    sampled_lightness_arr = np.concatenate(all_sampled_lightness).astype(np.float32)

    dark = int(np.sum(image_lightness_arr < 0.33))
    balanced = int(np.sum((image_lightness_arr >= 0.33) & (image_lightness_arr < 0.66)))
    bright = int(np.sum(image_lightness_arr >= 0.66))
    total_processed = len(image_mean_lightness)

    lightness_class_counts = {
        "dark": dark,
        "balanced": balanced,
        "bright": bright,
    }

    color_order = ["black", "gray", "white", "red", "orange", "yellow", "green", "cyan", "blue", "purple", "magenta", "other"]
    image_dominant_families = {k: image_dominant_families.get(k, 0) for k in color_order if k in image_dominant_families}
    pixel_family_counts = {k: pixel_family_counts.get(k, 0) for k in color_order if k in pixel_family_counts}

    stats = {
        "input": {
            "image_root": str(image_root),
            "num_images_discovered": len(image_paths),
            "num_images_processed": total_processed,
            "num_images_skipped": skipped,
            "sample_pixels_per_image": config.sample_pixels_per_image,
        },
        "lightness": {
            "per_image_mean": _describe(image_lightness_arr),
            "sampled_pixel_lightness": _describe(sampled_lightness_arr),
            "image_lightness_classes": {
                "counts": lightness_class_counts,
                "ratios": _ratio_dict(lightness_class_counts, total_processed),
            },
        },
        "dominant_colors": {
            "by_image": {
                "counts": image_dominant_families,
                "ratios": _ratio_dict(image_dominant_families, total_processed),
            },
            "by_sampled_pixels": {
                "counts": pixel_family_counts,
                "ratios": _ratio_dict(pixel_family_counts, int(np.sum(list(pixel_family_counts.values())))),
            },
        },
    }

    json_output = output_dir / "images_lightness_color_statistics.json"
    with open(json_output, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)

    _hist_plot(
        values=image_lightness_arr,
        bins=40,
        title="Rozklad sredniej jasnosci obrazow",
        xlabel="Srednia jasnosc",
        output_path=output_dir / "hist_mean_image_lightness.png",
    )

    _hist_plot(
        values=sampled_lightness_arr,
        bins=60,
        title="Rozklad jasnosci probkowanych pikseli",
        xlabel="Jasnosc piksela",
        output_path=output_dir / "hist_sampled_pixel_lightness.png",
    )

    _bar_plot(
        data=image_dominant_families,
        title="Dominujaca rodzina kolorow na obraz",
        xlabel="Dominujaca rodzina kolorow",
        output_path=output_dir / "bar_dominant_colors_by_image.png",
    )

    _bar_plot(
        data=pixel_family_counts,
        title="Rozklad rodzin kolorow w probkowanych pikselach",
        xlabel="Rodzina kolorow",
        output_path=output_dir / "bar_color_distribution_by_pixels.png",
    )

    logger.info("Saved image analysis outputs to %s", output_dir)
    logger.info("Statistics JSON: %s", json_output)

    return stats


if __name__ == "__main__":
    analyze_images_lightness_and_colors()
