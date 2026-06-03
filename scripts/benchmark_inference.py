"""Benchmark inference performance for TensorFlow/Keras geolocation models.

Example:
    python scripts/benchmark_inference.py \
        --model-path models/finished_models/cell_classifier_best_vit_200k.keras \
        --num-samples 50000 \
        --batch-sizes 1,32,64 \
        --repeats 5
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
import keras

# Ensure local project packages (src, scripts) are importable regardless of cwd.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import src.consts as consts
from src.processing.data_divider import DataDivider, ProportionRatio
from src.processing.image_loader import ImageLoader


def load_model_compat(model_path: Path) -> tf.keras.Model:
    """Load model with compatibility patch for legacy BatchNormalization config."""
    try:
        keras.config.enable_unsafe_deserialization()
    except AttributeError:
        pass

    k_bn = keras.layers.BatchNormalization
    tf_bn = tf.keras.layers.BatchNormalization
    original_k_bn_init = k_bn.__init__
    original_tf_bn_init = tf_bn.__init__

    def _compat_bn_init(self, *args, **kwargs):
        kwargs.pop("renorm", None)
        kwargs.pop("renorm_clipping", None)
        kwargs.pop("renorm_momentum", None)
        return original_k_bn_init(self, *args, **kwargs)

    k_bn.__init__ = _compat_bn_init
    tf_bn.__init__ = _compat_bn_init

    try:
        try:
            return tf.keras.models.load_model(
                str(model_path),
                safe_mode=False,
                compile=False,
            )
        except TypeError:
            return tf.keras.models.load_model(
                str(model_path),
                compile=False,
            )
    finally:
        k_bn.__init__ = original_k_bn_init
        tf_bn.__init__ = original_tf_bn_init


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark model inference time.")
    parser.add_argument(
        "--model-path",
        type=Path,
        default=consts.BEST_MODEL_PATH,
        help="Path to a .keras model file.",
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=50000,
        help="How many rows to sample from partitioned metadata before split.",
    )
    parser.add_argument(
        "--batch-sizes",
        type=str,
        default="1,32",
        help="Comma-separated batch sizes for end-to-end benchmark.",
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=5,
        help="Number of full dataset inference repeats per batch size.",
    )
    parser.add_argument(
        "--warmup-batches",
        type=int,
        default=3,
        help="How many batches to run before timing to warm up graph/GPU.",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=42,
        help="Random seed for row sampling and split.",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=None,
        help="Optional custom output path for benchmark JSON.",
    )
    return parser.parse_args()


def parse_batch_sizes(batch_sizes_arg: str) -> list[int]:
    values: list[int] = []
    for raw in batch_sizes_arg.split(","):
        raw = raw.strip()
        if not raw:
            continue
        value = int(raw)
        if value <= 0:
            raise ValueError("Batch size must be > 0")
        values.append(value)
    if not values:
        raise ValueError("No batch sizes provided")
    return values


def load_test_split(
    *,
    num_samples: int,
    random_state: int,
) -> pd.DataFrame:
    metadata_path = consts.PARTITIONED_METADATA_PATH

    if not metadata_path.exists():
        raise FileNotFoundError(f"Partitioned metadata not found: {metadata_path}")

    df = pd.read_csv(metadata_path, dtype={"s2_cell_id": str})
    if num_samples < len(df):
        df = df.sample(n=num_samples, random_state=random_state).reset_index(drop=True)

    divider = DataDivider(random_state=random_state)
    _, _, test_df = divider.divide(df, ProportionRatio(0.7, 0.2, 0.1))

    return test_df


def build_inference_dataset(
    test_df: pd.DataFrame,
    *,
    batch_size: int,
) -> tuple[tf.data.Dataset, int]:
    loader = ImageLoader(consts.IMAGES_PATH)

    image_paths: list[str] = []
    for _, row in test_df.iterrows():
        image_id = int(row["id"])
        image_path = loader.get_image_path(image_id)
        if image_path is None:
            continue

        image_paths.append(str(image_path))

    path_ds = tf.data.Dataset.from_tensor_slices(image_paths)
    image_ds = path_ds.map(
        lambda p: loader.load_image(p, (224, 224)),
        num_parallel_calls=tf.data.AUTOTUNE,
    )
    ds = image_ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)
    return ds, len(image_paths)


def benchmark_end_to_end(
    *,
    model: tf.keras.Model,
    dataset: tf.data.Dataset,
    num_samples: int,
    repeats: int,
    warmup_batches: int,
) -> dict[str, float | list[float]]:
    if num_samples <= 0:
        raise RuntimeError("No samples available for benchmark")

    if warmup_batches > 0:
        _ = model.predict(dataset.take(warmup_batches), verbose=0)

    durations: list[float] = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        _ = model.predict(dataset, verbose=0)
        t1 = time.perf_counter()
        durations.append(t1 - t0)

    durations_arr = np.array(durations, dtype=np.float64)
    mean_s = float(np.mean(durations_arr))
    std_s = float(np.std(durations_arr))

    return {
        "repeats": int(repeats),
        "durations_s": [float(v) for v in durations],
        "mean_total_s": mean_s,
        "std_total_s": std_s,
        "latency_ms_per_sample": float((mean_s / num_samples) * 1000.0),
        "throughput_samples_per_s": float(num_samples / mean_s),
    }


def benchmark_model_only_batch(
    *,
    model: tf.keras.Model,
    dataset: tf.data.Dataset,
    repeats: int,
) -> dict[str, float | list[float]]:
    first_batch = next(iter(dataset.take(1)), None)
    if first_batch is None:
        raise RuntimeError("Dataset is empty, cannot run model-only benchmark")

    # Warm-up runs for compiled graph and kernels.
    for _ in range(10):
        y = model(first_batch, training=False)
        _ = y.numpy()

    durations: list[float] = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        y = model(first_batch, training=False)
        _ = y.numpy()
        t1 = time.perf_counter()
        durations.append(t1 - t0)

    durations_arr = np.array(durations, dtype=np.float64)
    batch_size = int(first_batch.shape[0]) if first_batch.shape[0] is not None else 0
    mean_s = float(np.mean(durations_arr))

    result: dict[str, float | list[float]] = {
        "repeats": int(repeats),
        "durations_s": [float(v) for v in durations],
        "mean_batch_s": mean_s,
        "std_batch_s": float(np.std(durations_arr)),
        "batch_size": batch_size,
    }
    if batch_size > 0:
        result["latency_ms_per_sample"] = float((mean_s / batch_size) * 1000.0)
        result["throughput_samples_per_s"] = float(batch_size / mean_s)
    return result


def resolve_output_path(model_path: Path, output_json: Path | None) -> Path:
    if output_json is not None:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        return output_json

    safe_model_name = model_path.stem.replace(" ", "_")
    output_dir = consts.OUTPUTS_PATH / "evaluation_analysis" / "inference_benchmarks"
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir / f"inference_benchmark_{safe_model_name}.json"


def main() -> None:
    args = parse_args()
    model_path = args.model_path
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")

    batch_sizes = parse_batch_sizes(args.batch_sizes)

    print(f"Loading model: {model_path}")
    model = load_model_compat(model_path)

    print("Preparing test split...")
    test_df = load_test_split(
        num_samples=args.num_samples,
        random_state=args.random_state,
    )

    report: dict[str, object] = {
        "model": {
            "path": str(model_path),
            "size_mb": float(model_path.stat().st_size / (1024.0 * 1024.0)),
            "num_parameters": int(model.count_params()),
        },
        "hardware": {
            "gpus": [gpu.name for gpu in tf.config.list_physical_devices("GPU")],
            "cpu_count": os.cpu_count(),
        },
        "config": {
            "num_samples_requested": int(args.num_samples),
            "batch_sizes": batch_sizes,
            "repeats": int(args.repeats),
            "warmup_batches": int(args.warmup_batches),
            "random_state": int(args.random_state),
        },
        "benchmarks": {},
    }

    for batch_size in batch_sizes:
        print("=" * 80)
        print(f"Benchmarking batch_size={batch_size}")
        dataset, effective_samples = build_inference_dataset(
            test_df,
            batch_size=batch_size,
        )

        print(f"Usable test samples: {effective_samples}")
        end_to_end = benchmark_end_to_end(
            model=model,
            dataset=dataset,
            num_samples=effective_samples,
            repeats=args.repeats,
            warmup_batches=args.warmup_batches,
        )
        model_only: dict[str, object]
        try:
            model_only = benchmark_model_only_batch(
                model=model,
                dataset=dataset,
                repeats=max(10, args.repeats * 5),
            )
        except tf.errors.ResourceExhaustedError as exc:
            model_only = {
                "error": "RESOURCE_EXHAUSTED",
                "message": str(exc),
            }
            print("Model-only batch skipped due to GPU OOM (RESOURCE_EXHAUSTED).")

        print(
            f"End-to-end: {end_to_end['mean_total_s']:.3f}s +- {end_to_end['std_total_s']:.3f}s | "
            f"latency={end_to_end['latency_ms_per_sample']:.3f} ms/sample | "
            f"throughput={end_to_end['throughput_samples_per_s']:.2f} samples/s"
        )
        if "error" in model_only:
            print(f"Model-only batch error: {model_only['error']}")
        else:
            print(
                f"Model-only batch: {model_only['mean_batch_s']:.5f}s | "
                f"latency={model_only.get('latency_ms_per_sample', float('nan')):.3f} ms/sample"
            )

        report["benchmarks"][str(batch_size)] = {
            "num_test_samples_evaluated": int(effective_samples),
            "end_to_end": end_to_end,
            "model_only_single_batch": model_only,
        }

    output_path = resolve_output_path(model_path, args.output_json)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("=" * 80)
    print(f"Saved benchmark report to: {output_path}")


if __name__ == "__main__":
    main()
