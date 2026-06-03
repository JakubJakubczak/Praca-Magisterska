"""
Script to predict on test samples using a trained ViT model and visualize on a geographic map.

Usage:
    python scripts/predict_and_visualize.py --num_samples 20 --model_path models/resnet_cell_classifier_best_vit.keras
"""

import argparse
import json
from pathlib import Path
from html import escape
from typing import Tuple, Dict, List

import numpy as np
import pandas as pd
import tensorflow as tf
import keras
import folium
from folium import plugins
import s2sphere

from src.consts import (
    BEST_MODEL_PATH,
    CELL_MAPPING_PATH,
    PARTITIONED_METADATA_PATH,
    IMAGES_PATH,
    OUTPUTS_PATH,
)
from src.processing.image_loader import ImageLoader


class PredictionVisualizer:
    """Predict on test samples and visualize results on a geographic map."""

    def __init__(
        self,
        model_path: Path,
        cell_mapping_path: Path,
        metadata_path: Path,
        images_path: Path,
        output_dir: Path = OUTPUTS_PATH,
    ):
        self.model_path = Path(model_path)
        self.cell_mapping_path = Path(cell_mapping_path)
        self.metadata_path = Path(metadata_path)
        self.images_path = Path(images_path)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True, parents=True)

        # Load model
        self.model = None
        self._load_model()

        # Load cell mapping
        self.cell_to_idx: Dict[str, int] = {}
        self.idx_to_cell: Dict[int, str] = {}
        self._load_cell_mapping()

        # Load metadata and image loader
        self.metadata = pd.read_csv(metadata_path)
        self.image_loader = ImageLoader(images_path)

    def _load_model(self):
        """Load the trained model."""
        print(f"Loading model from {self.model_path}...")
        try:
            # Enable unsafe deserialization for Lambda layers
            try:
                keras.config.enable_unsafe_deserialization()
            except AttributeError:
                # Older Keras versions might not have this
                pass
            
            # Keras 3 no longer accepts legacy BatchNormalization renorm kwargs.
            # Patch BN __init__ only for model deserialization, then restore.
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
                    self.model = tf.keras.models.load_model(
                        str(self.model_path),
                        safe_mode=False,
                        compile=False,
                    )
                except TypeError:
                    # Fallback for older TensorFlow versions that don't have safe_mode parameter
                    self.model = tf.keras.models.load_model(
                        str(self.model_path),
                        compile=False,
                    )
            finally:
                k_bn.__init__ = original_k_bn_init
                tf_bn.__init__ = original_tf_bn_init
            
            print(f"✓ Model loaded successfully")
        except Exception as e:
            raise RuntimeError(f"Failed to load model: {e}")

    def _load_cell_mapping(self):
        """Load S2 cell ID to class index mapping."""
        print(f"Loading cell mapping from {self.cell_mapping_path}...")
        mapping_df = pd.read_csv(self.cell_mapping_path)
        self.cell_to_idx = dict(zip(mapping_df["s2_cell_id"].astype(str), mapping_df["class_idx"]))
        self.idx_to_cell = {v: k for k, v in self.cell_to_idx.items()}
        print(f"✓ Loaded mapping for {len(self.cell_to_idx)} cells")

    def _cell_id_to_coordinates(self, cell_id: str) -> Tuple[float, float]:
        """Convert S2 cell ID to geographic coordinates (lat, lon)."""
        try:
            cell = s2sphere.CellId(int(cell_id))
            lat_lon = s2sphere.LatLng.from_point(cell.to_point())
            return float(lat_lon.lat().degrees), float(lat_lon.lng().degrees)
        except Exception as e:
            print(f"Warning: Could not convert cell {cell_id}: {e}")
            return None, None

    def _preprocess_image(self, image_path: Path) -> tf.Tensor:
        """Load and preprocess image for ViT model.
        
        The ViT preprocessor is baked into the model graph, so we only need
        to load the image as float32 0-255, exactly as done during training.
        """
        try:
            # Load image as float32 0-255 — matches training pipeline exactly
            image = self.image_loader.load_image(str(image_path), img_size=(224, 224))
            return image
        except Exception as e:
            print(f"Error preprocessing image {image_path}: {e}")
            return None

    def predict_batch(self, sample_ids: List[int]) -> pd.DataFrame:
        """Make predictions for a batch of samples."""
        results = []

        for idx, sample_id in enumerate(sample_ids):
            print(f"Processing sample {idx + 1}/{len(sample_ids)} (ID: {sample_id})...")

            # Get metadata
            row = self.metadata[self.metadata["id"] == sample_id]
            if row.empty:
                print(f"  Warning: Sample {sample_id} not found in metadata")
                continue

            row = row.iloc[0]
            true_cell_id = str(row["s2_cell_id"])
            true_lat, true_lon = row["latitude"], row["longitude"]

            # Get image
            image_path = self.image_loader.get_image_path(sample_id)
            if image_path is None or not image_path.exists():
                print(f"  Warning: Image not found for sample {sample_id}")
                continue

            image_path_str = str(image_path)

            # Preprocess and predict
            image = self._preprocess_image(image_path)
            if image is None:
                continue

            image_batch = tf.expand_dims(image, axis=0)
            prediction = self.model.predict(image_batch, verbose=0)[0]

            # Get top-5 predictions
            top_5_indices = np.argsort(prediction)[-5:][::-1]
            top_5_cells = [self.idx_to_cell.get(int(idx), "UNKNOWN") for idx in top_5_indices]
            top_5_probs = [float(prediction[idx]) for idx in top_5_indices]

            # Top-1 prediction
            top_1_idx = top_5_indices[0]
            top_1_cell = top_5_cells[0]
            top_1_prob = top_5_probs[0]

            # Convert predicted cell to coordinates
            pred_lat, pred_lon = self._cell_id_to_coordinates(top_1_cell)

            # Calculate error distance
            if pred_lat is not None and pred_lon is not None:
                from math import radians, cos, sin, asin, sqrt

                def haversine(lon1, lat1, lon2, lat2):
                    lon1, lat1, lon2, lat2 = map(radians, [lon1, lat1, lon2, lat2])
                    dlon = lon2 - lon1
                    dlat = lat2 - lat1
                    a = sin(dlat / 2) ** 2 + cos(lat1) * cos(lat2) * sin(dlon / 2) ** 2
                    c = 2 * asin(sqrt(a))
                    km = 6371 * c
                    return km

                error_km = haversine(true_lon, true_lat, pred_lon, pred_lat)
            else:
                error_km = None

            # Store result
            result = {
                "sample_id": sample_id,
                "image_path": image_path_str,
                "true_cell_id": true_cell_id,
                "true_lat": true_lat,
                "true_lon": true_lon,
                "pred_cell_id": top_1_cell,
                "pred_lat": pred_lat,
                "pred_lon": pred_lon,
                "top1_prob": top_1_prob,
                "top5_probs": ",".join(f"{p:.4f}" for p in top_5_probs),
                "top5_cells": ",".join(top_5_cells),
                "error_km": error_km,
                "correct": true_cell_id == top_1_cell,
            }
            results.append(result)
            print(f"  ✓ Top-1: {top_1_prob:.4f} | Error: {error_km:.2f} km" if error_km is not None else f"  ✓ Top-1: {top_1_prob:.4f}")

        return pd.DataFrame(results)

    def create_map(self, results: pd.DataFrame) -> folium.Map:
        """Create an interactive folium map with predictions."""
        if results.empty:
            print("No results to visualize")
            return None

        # Calculate center of map
        center_lat = results[["true_lat", "pred_lat"]].mean().mean()
        center_lon = results[["true_lon", "pred_lon"]].mean().mean()

        # Create map
        m = folium.Map(location=[center_lat, center_lon], zoom_start=4, tiles="OpenStreetMap")

        # Add markers
        for _, row in results.iterrows():
            image_path = row.get("image_path", "")
            # Backslashes in Windows paths can break JS template literals in folium HTML.
            image_path_display = str(image_path).replace("\\", "/") if pd.notna(image_path) else ""
            image_path_safe = escape(image_path_display)

            # True location marker (green)
            if pd.notna(row["true_lat"]) and pd.notna(row["true_lon"]):
                folium.CircleMarker(
                    location=[row["true_lat"], row["true_lon"]],
                    radius=6,
                    popup=(
                        f"<b>True:</b> {row['true_cell_id'][:8]}...<br>"
                        f"Lat: {row['true_lat']:.4f}, Lon: {row['true_lon']:.4f}<br>"
                        f"Image: {image_path_safe}"
                    ),
                    color="green",
                    fill=True,
                    fillColor="green",
                    fillOpacity=0.7,
                    weight=2,
                    tooltip="True Location",
                ).add_to(m)

            # Predicted location marker (red if wrong, yellow if correct)
            if pd.notna(row["pred_lat"]) and pd.notna(row["pred_lon"]):
                color = "green" if row["correct"] else "red"
                folium.CircleMarker(
                    location=[row["pred_lat"], row["pred_lon"]],
                    radius=5,
                    popup=(
                        f"<b>Predicted:</b> {row['pred_cell_id'][:8]}...<br>"
                        f"Confidence: {row['top1_prob']:.4f}<br>"
                        f"Lat: {row['pred_lat']:.4f}, Lon: {row['pred_lon']:.4f}<br>"
                        f"Error: {row['error_km']:.2f} km<br>"
                        f"Top-5: {row['top5_cells']}<br>"
                        f"Image: {image_path_safe}"
                    ),
                    color=color,
                    fill=True,
                    fillColor=color,
                    fillOpacity=0.5,
                    weight=2,
                    tooltip=f"Predicted ({row['top1_prob']:.2%})",
                ).add_to(m)

                # Draw line from true to predicted
                if row["correct"] is False:
                    folium.PolyLine(
                        locations=[
                            [row["true_lat"], row["true_lon"]],
                            [row["pred_lat"], row["pred_lon"]],
                        ],
                        color="red",
                        weight=1,
                        opacity=0.5,
                    ).add_to(m)

        # Add legend
        legend_html = """
        <div style="position: fixed; 
                    bottom: 50px; right: 50px; width: 200px; height: auto; 
                    background-color: white; border:2px solid grey; z-index:9999; 
                    font-size:14px; padding: 10px">
        <p style="margin: 0 0 10px 0;"><b>Legend</b></p>
        <p style="margin: 5px 0;"><i class="fa fa-circle" style="color:green"></i> True Location</p>
        <p style="margin: 5px 0;"><i class="fa fa-circle" style="color:red"></i> Wrong Prediction</p>
        <p style="margin: 5px 0;"><i class="fa fa-circle" style="color:green"></i> Correct Prediction</p>
        </div>
        """
        m.get_root().html.add_child(folium.Element(legend_html))

        return m

    def generate_report(self, results: pd.DataFrame) -> Dict:
        """Generate summary report."""
        if results.empty:
            return {}

        accuracy_top1 = (results["correct"] == True).sum() / len(results)
        avg_error_km = results["error_km"].mean()
        median_error_km = results["error_km"].median()

        report = {
            "num_samples": len(results),
            "top1_accuracy": float(accuracy_top1),
            "avg_error_km": float(avg_error_km),
            "median_error_km": float(median_error_km),
            "min_error_km": float(results["error_km"].min()),
            "max_error_km": float(results["error_km"].max()),
        }

        return report

    def run(self, num_samples: int = 20):
        """Main pipeline: predict and visualize."""
        print(f"\n{'='*60}")
        print(f"Predicting on {num_samples} test samples...")
        print(f"{'='*60}\n")

        # Get random samples from metadata
        sample_size = min(num_samples, len(self.metadata))
        sample_indices = self.metadata.sample(n=sample_size, random_state=42)
        sample_ids = sample_indices["id"].tolist()

        print(f"Found {len(sample_ids)} test samples\n")

        # Make predictions
        results = self.predict_batch(sample_ids)

        if results.empty:
            print("No predictions generated.")
            return

        # Save results to CSV
        results_csv_path = self.output_dir / f"predictions_{len(results)}_samples.csv"
        results.to_csv(results_csv_path, index=False)
        print(f"\n✓ Results saved to {results_csv_path}")

        # Generate report
        report = self.generate_report(results)
        report_json_path = self.output_dir / f"predictions_report_{len(results)}_samples.json"
        with open(report_json_path, "w") as f:
            json.dump(report, f, indent=2)
        print(f"✓ Report saved to {report_json_path}")

        # Create and save map
        map_obj = self.create_map(results)
        if map_obj is not None:
            map_path = self.output_dir / f"predictions_map_{len(results)}_samples.html"
            map_obj.save(str(map_path))
            print(f"✓ Map saved to {map_path}")

        # Print summary
        print(f"\n{'='*60}")
        print("SUMMARY")
        print(f"{'='*60}")
        print(f"Samples processed: {report.get('num_samples', 0)}")
        print(f"Top-1 Accuracy: {report.get('top1_accuracy', 0):.2%}")
        print(f"Average Error: {report.get('avg_error_km', 0):.2f} km")
        print(f"Median Error: {report.get('median_error_km', 0):.2f} km")
        print(f"Error Range: {report.get('min_error_km', 0):.2f} - {report.get('max_error_km', 0):.2f} km")
        print(f"{'='*60}\n")

        return results, report


def main():
    parser = argparse.ArgumentParser(
        description="Predict on test samples using trained model and visualize on map."
    )
    parser.add_argument(
        "--num_samples",
        type=int,
        default=20,
        help="Number of test samples to predict on (default: 20)",
    )
    parser.add_argument(
        "--model_path",
        type=str,
        default=str(BEST_MODEL_PATH),
        help=f"Path to trained model (default: {BEST_MODEL_PATH})",
    )
    parser.add_argument(
        "--cell_mapping_path",
        type=str,
        default=str(CELL_MAPPING_PATH),
        help=f"Path to cell mapping CSV (default: {CELL_MAPPING_PATH})",
    )
    parser.add_argument(
        "--metadata_path",
        type=str,
        default=str(PARTITIONED_METADATA_PATH),
        help=f"Path to partitioned metadata CSV (default: {PARTITIONED_METADATA_PATH})",
    )
    parser.add_argument(
        "--images_path",
        type=str,
        default=str(IMAGES_PATH),
        help=f"Path to images directory (default: {IMAGES_PATH})",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=str(OUTPUTS_PATH),
        help=f"Output directory for results (default: {OUTPUTS_PATH})",
    )

    args = parser.parse_args()

    # Validate paths exist
    for path_name, path_value in [
        ("model", args.model_path),
        ("cell mapping", args.cell_mapping_path),
        ("metadata", args.metadata_path),
    ]:
        if not Path(path_value).exists():
            print(f"Error: {path_name} file not found at {path_value}")
            return

    # Run prediction and visualization
    visualizer = PredictionVisualizer(
        model_path=args.model_path,
        cell_mapping_path=args.cell_mapping_path,
        metadata_path=args.metadata_path,
        images_path=args.images_path,
        output_dir=args.output_dir,
    )
    visualizer.run(num_samples=args.num_samples)


if __name__ == "__main__":
    main()
