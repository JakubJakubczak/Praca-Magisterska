"""Compute a baseline with the same metrics as scripts/evaluate_50k.py.

Baseline strategy:
- Top-1 location prediction: train-set mean coordinate (lat/lon).
- Top-5 class prior: five S2 cell centers nearest to that mean coordinate.
"""

from __future__ import annotations

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.processing.data_divider import DataDivider, ProportionRatio
from src.processing.s2_cells import AdaptiveS2Partitioner
import src.consts as consts


RADIUS_LEVELS_KM = {
    "street": 1.0,
    "city": 25.0,
    "region": 200.0,
    "country": 750.0,
    "continent": 2500.0,
}


def haversine_distance_km(lat1, lon1, lat2, lon2):
    r = 6371.0
    lat1_r, lon1_r, lat2_r, lon2_r = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2_r - lat1_r
    dlon = lon2_r - lon1_r
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1_r) * np.cos(lat2_r) * np.sin(dlon / 2.0) ** 2
    return 2.0 * r * np.arctan2(np.sqrt(a), np.sqrt(1.0 - a))


def _distance_stats(errors_km: np.ndarray) -> dict[str, float]:
    return {
        "mean_km": float(np.mean(errors_km)),
        "median_km": float(np.median(errors_km)),
        "std_km": float(np.std(errors_km)),
        "min_km": float(np.min(errors_km)),
        "p25_km": float(np.percentile(errors_km, 25)),
        "p75_km": float(np.percentile(errors_km, 75)),
        "p90_km": float(np.percentile(errors_km, 90)),
        "p95_km": float(np.percentile(errors_km, 95)),
        "max_km": float(np.max(errors_km)),
    }


def _accuracy_within_radii(errors_km: np.ndarray) -> dict[str, float]:
    return {
        level: float(np.mean(errors_km <= radius_km))
        for level, radius_km in RADIUS_LEVELS_KM.items()
    }


def _error_distribution_km(
    errors_km: np.ndarray, bins_km: list[float]
) -> dict[str, list[float] | list[int] | list[str]]:
    counts, edges = np.histogram(errors_km, bins=np.array(bins_km, dtype=np.float64))
    labels = [f"({edges[i]:.0f}, {edges[i + 1]:.0f}]" for i in range(len(edges) - 1)]
    return {
        "bin_edges_km": [float(v) for v in edges.tolist()],
        "bin_labels": labels,
        "counts": [int(v) for v in counts.tolist()],
        "ratios": [float(v / len(errors_km)) for v in counts.tolist()],
    }


def _save_error_histogram(errors_km: np.ndarray, title: str, output_path):
    plt.figure(figsize=(10, 6))
    plt.hist(errors_km, bins=60, color="#6B8E23", alpha=0.85, edgecolor="black")
    plt.xlabel("Odleglosc bledu (km)")
    plt.ylabel("Liczba")
    plt.title(title)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close()


def evaluate_baseline(num_samples: int = 50000):
    mapping_path = consts.CELL_MAPPING_PATH
    if not mapping_path.exists():
        raise FileNotFoundError(f"Cell mapping not found: {mapping_path}")

    metadata_path = consts.PARTITIONED_METADATA_PATH
    if not metadata_path.exists():
        raise FileNotFoundError(f"Partitioned metadata not found: {metadata_path}")

    mapping_df = pd.read_csv(mapping_path, dtype={"s2_cell_id": str})
    cell_to_class = dict(zip(mapping_df["s2_cell_id"], mapping_df["class_idx"]))
    class_to_cell = dict(zip(mapping_df["class_idx"], mapping_df["s2_cell_id"]))

    df = pd.read_csv(metadata_path, dtype={"s2_cell_id": str})
    if num_samples < len(df):
        df = df.sample(n=num_samples, random_state=42).reset_index(drop=True)

    # Keep only rows represented in the trained class mapping.
    df = df[df["s2_cell_id"].isin(cell_to_class.keys())].copy().reset_index(drop=True)

    divider = DataDivider()
    train_df, _, test_df = divider.divide(df, ProportionRatio(0.7, 0.2, 0.1))

    if len(test_df) == 0:
        raise RuntimeError("No test samples available after split.")

    if len(train_df) == 0:
        raise RuntimeError("No training samples available to build baseline.")

    mean_lat = float(train_df["latitude"].astype(float).mean())
    mean_lon = float(train_df["longitude"].astype(float).mean())

    # Pick five class centers nearest to the mean point for Top-5-style reporting.
    candidate_classes = mapping_df["class_idx"].astype(int).to_numpy()
    candidate_cell_ids = mapping_df["s2_cell_id"].astype(str).to_list()

    center_lats = []
    center_lons = []
    for cell_id in candidate_cell_ids:
        c_lat, c_lon = AdaptiveS2Partitioner.cell_id_to_latlon(int(cell_id))
        center_lats.append(c_lat)
        center_lons.append(c_lon)

    center_lats = np.array(center_lats, dtype=np.float64)
    center_lons = np.array(center_lons, dtype=np.float64)
    dist_from_mean_to_centers = haversine_distance_km(mean_lat, mean_lon, center_lats, center_lons)
    nearest_indices = np.argsort(dist_from_mean_to_centers)[: min(5, len(candidate_classes))]
    topk_classes = [int(candidate_classes[i]) for i in nearest_indices]

    while len(topk_classes) < 5:
        topk_classes.append(topk_classes[-1])

    true_cells = test_df["s2_cell_id"].astype(str).tolist()
    true_classes = np.array([int(cell_to_class[cell]) for cell in true_cells], dtype=np.int32)
    true_lats = test_df["latitude"].astype(float).to_numpy()
    true_lons = test_df["longitude"].astype(float).to_numpy()

    pred_top1_class = int(topk_classes[0])
    pred_classes = np.full(len(true_classes), pred_top1_class, dtype=np.int32)
    top5_classes = np.tile(np.array(topk_classes, dtype=np.int32), (len(true_classes), 1))

    top1_acc = float(np.mean(pred_classes == true_classes))
    top5_acc = float(np.mean([true_classes[i] in top5_classes[i] for i in range(len(true_classes))]))

    top1_errors = []
    top5_errors = []

    # Precompute candidate centers for Top-5 distance baseline.
    top5_centers = []
    for class_idx in topk_classes:
        cell_id = class_to_cell[int(class_idx)]
        c_lat, c_lon = AdaptiveS2Partitioner.cell_id_to_latlon(int(cell_id))
        top5_centers.append((c_lat, c_lon))

    for i in range(len(true_classes)):
        top1_errors.append(haversine_distance_km(true_lats[i], true_lons[i], mean_lat, mean_lon))

        best_error = float("inf")
        for c_lat, c_lon in top5_centers:
            err = haversine_distance_km(true_lats[i], true_lons[i], c_lat, c_lon)
            if err < best_error:
                best_error = err
        top5_errors.append(best_error)

    top1_errors = np.array(top1_errors)
    top5_errors = np.array(top5_errors)

    top1_radius_acc = _accuracy_within_radii(top1_errors)
    top5_radius_acc = _accuracy_within_radii(top5_errors)
    top1_distance_stats = _distance_stats(top1_errors)
    top5_distance_stats = _distance_stats(top5_errors)

    error_bins_km = [0, 1, 5, 10, 25, 50, 100, 200, 500, 1000, 2500, 5000, 10000, 20000]
    top1_error_distribution = _error_distribution_km(top1_errors, error_bins_km)
    top5_error_distribution = _error_distribution_km(top5_errors, error_bins_km)

    print("\n" + "=" * 80)
    print("BASELINE EVALUATION RESULTS")
    print("=" * 80)
    print("Baseline: Train-set mean coordinate (Top-1) + 5 nearest class centers (Top-5)")
    print(f"Mean coordinate used: lat={mean_lat:.6f}, lon={mean_lon:.6f}")
    print(f"Top-1 accuracy: {top1_acc:.2%}")
    print(f"Top-5 accuracy: {top5_acc:.2%}")
    print(f"Top-1 mean error: {top1_distance_stats['mean_km']:.2f} km")
    print(f"Top-1 median error: {top1_distance_stats['median_km']:.2f} km")
    print(f"Top-5 mean error: {top5_distance_stats['mean_km']:.2f} km")
    print(f"Top-5 median error: {top5_distance_stats['median_km']:.2f} km")

    print("\nRadius accuracy by level (Top-1):")
    for level, radius_km in RADIUS_LEVELS_KM.items():
        print(f"  {level:>9} (<= {radius_km:>7.1f} km): {top1_radius_acc[level]:.2%}")

    print("\nRadius accuracy by level (Best-of-Top-5):")
    for level, radius_km in RADIUS_LEVELS_KM.items():
        print(f"  {level:>9} (<= {radius_km:>7.1f} km): {top5_radius_acc[level]:.2%}")

    results_df = pd.DataFrame(
        {
            "true_class": true_classes,
            "pred_class": pred_classes,
            "top1_error_km": top1_errors,
            "top5_error_km": top5_errors,
            "true_lat": true_lats,
            "true_lon": true_lons,
            "baseline_mean_lat": mean_lat,
            "baseline_mean_lon": mean_lon,
        }
    )

    for level, radius_km in RADIUS_LEVELS_KM.items():
        results_df[f"top1_within_{level}"] = top1_errors <= radius_km
        results_df[f"top5_within_{level}"] = top5_errors <= radius_km

    output_path = consts.output_path_with_model("baseline_results_50k_classifier", ".csv")
    results_df.to_csv(output_path, index=False)
    print(f"Saved detailed baseline results to: {output_path}")

    summary = {
        "baseline_name": "train_mean_coordinate",
        "num_samples_requested": int(num_samples),
        "num_test_samples_evaluated": int(len(true_classes)),
        "mean_coordinate": {
            "latitude": mean_lat,
            "longitude": mean_lon,
        },
        "top5_prior_classes": [int(v) for v in topk_classes],
        "classification": {
            "top1_accuracy": top1_acc,
            "top5_accuracy": top5_acc,
        },
        "haversine_distance_km": {
            "top1": top1_distance_stats,
            "best_of_top5": top5_distance_stats,
            "distribution": {
                "top1": top1_error_distribution,
                "best_of_top5": top5_error_distribution,
            },
        },
        "radius_levels_km": RADIUS_LEVELS_KM,
        "radius_accuracy": {
            "top1": top1_radius_acc,
            "best_of_top5": top5_radius_acc,
        },
    }

    summary_path = consts.output_path_with_model("baseline_metrics_50k_classifier", ".json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved baseline summary metrics to: {summary_path}")

    top1_hist_path = consts.output_path_with_model("baseline_top1_error_distribution_km", ".png")
    top5_hist_path = consts.output_path_with_model("baseline_top5_error_distribution_km", ".png")
    _save_error_histogram(top1_errors, "Rozklad bledu Haversine baseline Top-1", top1_hist_path)
    _save_error_histogram(top5_errors, "Rozklad bledu Haversine baseline Best-of-Top-5", top5_hist_path)
    print(f"Saved baseline Top-1 error histogram to: {top1_hist_path}")
    print(f"Saved baseline Top-5 error histogram to: {top5_hist_path}")


if __name__ == "__main__":
    import sys

    num_samples = int(sys.argv[1]) if len(sys.argv) > 1 else 50000
    evaluate_baseline(num_samples=num_samples)
