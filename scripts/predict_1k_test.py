"""
Convenience script to predict on ViT 100k model.
This loads the best trained 100k ViT model and generates predictions with geographic visualization.

Usage:
    python scripts/predict_1k_test.py --num_samples 20
"""

import sys
from pathlib import Path

# Update path to predict_and_visualize
predict_script = Path(__file__).parent / "predict_and_visualize.py"
sys.path.insert(0, str(predict_script.parent.parent))

from scripts.predict_and_visualize import PredictionVisualizer
import argparse

# Paths for 100k trained ViT model
MODEL_PATH = Path(__file__).parent.parent / "models" / "finished_models" / "cell_classifier_best_vit_100k.keras"
CELL_MAPPING_PATH = Path(__file__).parent.parent / "outputs" / "evaluation_analysis" / "100k_vit" / "cell_class_mapping_vit.csv"
METADATA_PATH = Path(__file__).parent.parent / "outputs" / "partitioned_metadata_full.csv"
IMAGES_PATH = Path(__file__).parent.parent / "datasets" / "osv5m_subset" / "images" / "train"
OUTPUT_DIR = Path(__file__).parent.parent / "outputs" / "predictions_100k_vit"


def main():
    parser = argparse.ArgumentParser(
        description="Predict on test samples using 100k ViT model and visualize on map."
    )
    parser.add_argument(
        "--num_samples",
        type=int,
        default=20,
        help="Number of test samples to predict on (default: 20)",
    )
    args = parser.parse_args()

    # Check if model exists
    if not MODEL_PATH.exists():
        print(f"Error: Model not found at {MODEL_PATH}")
        print("Please ensure the 100k ViT model exists.")
        return

    # Check if cell mapping exists
    if not CELL_MAPPING_PATH.exists():
        print(f"Error: Cell mapping not found at {CELL_MAPPING_PATH}")
        print("It should be created automatically during 100k ViT training.")
        return

    print(f"\n{'='*60}")
    print("100k ViT Model - Prediction & Visualization")
    print(f"{'='*60}")
    print(f"Model: {MODEL_PATH}")
    print(f"Cell Mapping: {CELL_MAPPING_PATH}")
    print(f"Output Directory: {OUTPUT_DIR}")
    print(f"{'='*60}\n")

    # Run prediction and visualization
    visualizer = PredictionVisualizer(
        model_path=MODEL_PATH,
        cell_mapping_path=CELL_MAPPING_PATH,
        metadata_path=METADATA_PATH,
        images_path=IMAGES_PATH,
        output_dir=OUTPUT_DIR,
    )
    visualizer.run(num_samples=args.num_samples)


if __name__ == "__main__":
    main()
