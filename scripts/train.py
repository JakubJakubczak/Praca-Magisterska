"""Train model, generate curves, and evaluate using the same split from this run."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf

import src.consts as consts
from src.processing.s2_cells import AdaptiveS2Partitioner
from src.training.training_pipeline import TrainingPipeline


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


def _error_distribution_km(errors_km: np.ndarray, bins_km: list[float]) -> dict[str, list]:
    counts, edges = np.histogram(errors_km, bins=np.array(bins_km, dtype=np.float64))
    labels = [f"({edges[i]:.0f}, {edges[i + 1]:.0f}]" for i in range(len(edges) - 1)]
    return {
        "bin_edges_km": [float(v) for v in edges.tolist()],
        "bin_labels": labels,
        "counts": [int(v) for v in counts.tolist()],
        "ratios": [float(v / len(errors_km)) for v in counts.tolist()],
    }


def _save_error_histogram(errors_km: np.ndarray, title: str, output_path: Path) -> None:
    plt.figure(figsize=(10, 6))
    plt.hist(errors_km, bins=60, color="#4C72B0", alpha=0.85, edgecolor="black")
    plt.xlabel("Odleglosc bledu (km)")
    plt.ylabel("Liczba")
    plt.title(title)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close()


def save_training_curves_from_log(log_path: Path, output_path: Path) -> None:
    if not log_path.exists():
        print(f"Training log not found, skipping plot: {log_path}")
        return

    df = pd.read_csv(log_path)
    if df.empty:
        print("Training log is empty, skipping plot")
        return

    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle("Krzywe treningowe", fontsize=16, fontweight="bold")

    ax = axes[0, 0]
    ax.plot(df["epoch"], df["accuracy"], "b-o", label="Dokladnosc treningowa", linewidth=2, markersize=6)
    ax.plot(df["epoch"], df["val_accuracy"], "r-s", label="Dokladnosc walidacyjna", linewidth=2, markersize=6)
    ax.set_xlabel("Epoka", fontsize=12)
    ax.set_ylabel("Dokladnosc", fontsize=12)
    ax.set_title("Dokladnosc Top-1", fontsize=14, fontweight="bold")
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    ax.set_ylim([0, 1.05])

    ax = axes[0, 1]
    top5_col = "top5_accuracy" if "top5_accuracy" in df.columns else "top_5_accuracy"
    val_top5_col = "val_top5_accuracy" if "val_top5_accuracy" in df.columns else "val_top_5_accuracy"
    if top5_col in df.columns and val_top5_col in df.columns:
        ax.plot(df["epoch"], df[top5_col], "b-o", label="Top-5 trening", linewidth=2, markersize=6)
        ax.plot(df["epoch"], df[val_top5_col], "r-s", label="Top-5 walidacja", linewidth=2, markersize=6)
    ax.set_xlabel("Epoka", fontsize=12)
    ax.set_ylabel("Dokladnosc Top-5", fontsize=12)
    ax.set_title("Dokladnosc Top-5", fontsize=14, fontweight="bold")
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    ax.set_ylim([0, 1.05])

    ax = axes[1, 0]
    ax.plot(df["epoch"], df["loss"], "b-o", label="Strata treningowa", linewidth=2, markersize=6)
    ax.plot(df["epoch"], df["val_loss"], "r-s", label="Strata walidacyjna", linewidth=2, markersize=6)
    ax.set_xlabel("Epoka", fontsize=12)
    ax.set_ylabel("Strata", fontsize=12)
    ax.set_title("Strata", fontsize=14, fontweight="bold")
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)

    ax = axes[1, 1]
    ax.axis("off")
    best_epoch = df.loc[df["val_accuracy"].idxmax()]
    summary_text = (
        "PODSUMOWANIE TRENINGU\n"
        "Liczba epok: "
        f"{len(df)}\n"
        f"Najlepsza walidacja (epoka {int(best_epoch['epoch'])}):\n"
        f"Top-1: {best_epoch['val_accuracy']:.2%}\n"
        f"Top-5: {best_epoch.get('val_top5_accuracy', best_epoch.get('val_top_5_accuracy', 0.0)):.2%}\n"
        f"Strata: {best_epoch['val_loss']:.4f}"
    )
    ax.text(
        0.1,
        0.5,
        summary_text,
        fontsize=11,
        family="monospace",
        verticalalignment="center",
        bbox={"boxstyle": "round", "facecolor": "wheat", "alpha": 0.3},
    )

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved training curves to: {output_path}")


def _build_eval_dataset_from_test_split(
    pipeline: TrainingPipeline,
    test_df: pd.DataFrame,
) -> tuple[tf.data.Dataset, np.ndarray, np.ndarray, np.ndarray]:
    image_paths = []
    true_classes = []
    true_lats = []
    true_lons = []

    for _, row in test_df.iterrows():
        image_id = int(row["id"])
        p = pipeline.loader.get_image_path(image_id)
        if p is None:
            continue

        image_paths.append(str(p))
        true_classes.append(int(row["cell_class_idx"]))
        true_lats.append(float(row["latitude"]))
        true_lons.append(float(row["longitude"]))

    path_ds = tf.data.Dataset.from_tensor_slices(image_paths)
    image_ds = path_ds.map(
        lambda p: pipeline.loader.load_image(p, pipeline.img_size),
        num_parallel_calls=tf.data.AUTOTUNE,
    )
    ds = image_ds.batch(pipeline.batch_size).prefetch(tf.data.AUTOTUNE)

    return ds, np.array(true_classes), np.array(true_lats), np.array(true_lons)


def evaluate_on_same_test_split(
    model: tf.keras.Model,
    pipeline: TrainingPipeline,
    test_df: pd.DataFrame,
) -> dict:
    consts.OUTPUTS_PATH.mkdir(parents=True, exist_ok=True)

    test_ds_for_geo, true_classes, true_lats, true_lons = _build_eval_dataset_from_test_split(
        pipeline, test_df
    )
    if len(true_classes) == 0:
        raise RuntimeError("No test images available for evaluation")

    predictions = model.predict(test_ds_for_geo, verbose=1)
    pred_classes = np.argmax(predictions, axis=1)
    top5_classes = np.argsort(predictions, axis=1)[:, -5:][:, ::-1]

    top1_acc = float(np.mean(pred_classes == true_classes))
    top5_acc = float(np.mean([true_classes[i] in top5_classes[i] for i in range(len(true_classes))]))

    class_to_cell = {idx: cell_id for cell_id, idx in pipeline.class_mapping.items()}

    top1_errors = []
    top5_errors = []
    for i in range(len(true_classes)):
        pred_cell_id = class_to_cell[int(pred_classes[i])]
        pred_lat, pred_lon = AdaptiveS2Partitioner.cell_id_to_latlon(int(pred_cell_id))
        top1_errors.append(haversine_distance_km(true_lats[i], true_lons[i], pred_lat, pred_lon))

        best_error = float("inf")
        for candidate_class in top5_classes[i]:
            candidate_cell = class_to_cell[int(candidate_class)]
            c_lat, c_lon = AdaptiveS2Partitioner.cell_id_to_latlon(int(candidate_cell))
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

    results_df = pd.DataFrame(
        {
            "true_class": true_classes,
            "pred_class": pred_classes,
            "top1_error_km": top1_errors,
            "top5_error_km": top5_errors,
            "true_lat": true_lats,
            "true_lon": true_lons,
        }
    )

    for level, radius_km in RADIUS_LEVELS_KM.items():
        results_df[f"top1_within_{level}"] = top1_errors <= radius_km
        results_df[f"top5_within_{level}"] = top5_errors <= radius_km

    output_path = consts.output_path_with_model("evaluation_results_train_split", ".csv")
    results_df.to_csv(output_path, index=False)

    summary = {
        "num_test_samples_evaluated": int(len(true_classes)),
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

    summary_path = consts.output_path_with_model("evaluation_metrics_train_split", ".json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    top1_hist_path = consts.output_path_with_model("evaluation_top1_error_train_split_km", ".png")
    top5_hist_path = consts.output_path_with_model("evaluation_top5_error_train_split_km", ".png")
    _save_error_histogram(top1_errors, "Rozklad bledu Haversine Top-1", top1_hist_path)
    _save_error_histogram(top5_errors, "Rozklad bledu Haversine Best-of-Top-5", top5_hist_path)

    print(f"Saved detailed results to: {output_path}")
    print(f"Saved summary metrics to: {summary_path}")
    print(f"Saved Top-1 error histogram to: {top1_hist_path}")
    print(f"Saved Top-5 error histogram to: {top5_hist_path}")

    return summary


if __name__ == "__main__":
    config = {
        "model_type": "resnet",  # "resnet" or "vit"
        "num_samples": 1000,
        "batch_size": 32,
        "epochs": 50,
        "img_size": (224, 224),
        "use_class_weight": False,
        "class_weight_power": 0.5,
    }

    print("=" * 80)
    print("TRAINING CELL CLASSIFIER WITH SPLIT-CONSISTENT EVALUATION")
    print("=" * 80)
    print(f"Model type: {config['model_type']}")
    print(f"Partitioned metadata: {consts.PARTITIONED_METADATA_PATH}")
    print(f"Samples: {config['num_samples']}")
    print(f"Batch size: {config['batch_size']}")
    print(f"Max epochs: {config['epochs']}")
    print("=" * 80)
    print()

    pipeline = TrainingPipeline(
        batch_size=config["batch_size"],
        epochs=config["epochs"],
        img_size=config["img_size"],
        num_samples=config["num_samples"],
        use_class_weight=config["use_class_weight"],
        class_weight_power=config["class_weight_power"],
        model_type=config["model_type"],
    )

    metadata = pipeline.load_metadata()
    train_df, val_df, test_df = pipeline.split_metadata(metadata)
    train_ds, val_ds, _ = pipeline.create_datasets(train_df, val_df, test_df)

    model = pipeline.build_model()
    history = pipeline.train(train_ds, val_ds, model, train_df=train_df)

    print("Saving final trained model...")
    model.save(consts.FINAL_MODEL_PATH)

    save_training_curves_from_log(
        log_path=consts.output_path_with_model("training_log", ".csv"),
        output_path=consts.output_path_with_model("training_curves_from_train", ".png"),
    )

    summary = evaluate_on_same_test_split(model, pipeline, test_df)

    best_val_top5 = max(
        history.history.get("val_top5_accuracy", history.history.get("val_top_5_accuracy", [0.0]))
    )

    print()
    print("=" * 80)
    print("TRAINING + EVALUATION COMPLETE")
    print("=" * 80)
    print(f"Best validation accuracy: {max(history.history.get('val_accuracy', [0.0])):.2%}")
    print(f"Best validation top-5 accuracy: {best_val_top5:.2%}")
    print(f"Test Top-1 accuracy: {summary['classification']['top1_accuracy']:.2%}")
    print(f"Test Top-5 accuracy: {summary['classification']['top5_accuracy']:.2%}")
    print(f"Total classes (cells): {pipeline.num_classes}")
    print("Best model:", consts.BEST_MODEL_PATH)
    print("Final model:", consts.FINAL_MODEL_PATH)
    print("Cell mapping:", consts.CELL_MAPPING_PATH)
    print("=" * 80)
