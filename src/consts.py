from pathlib import Path
from src.config import MODEL_NAME, with_model_suffix

ROOT = Path(__file__).resolve().parent.parent
DATASETS = ROOT / "datasets"
IMAGES_PATH = DATASETS / "osv5m_subset" / "images" / "train"
KAGGLE_IMAGES_PATH = DATASETS / "kaggle_images"
METADATA_PATH = DATASETS / "osv5m" / "train.csv"
SAMPLE_OUTPUT_DIR= DATASETS / "selected_data"
SAMPLE_OUTPUT_FILENAME = "metadata_selected.csv"
SAMPLE_OUTPUT_PATH = SAMPLE_OUTPUT_DIR / SAMPLE_OUTPUT_FILENAME
MODELS_PATH = ROOT / "models"
BEST_MODEL_NAME = with_model_suffix("resnet_cell_classifier_best", ".keras")
BEST_MODEL_PATH = MODELS_PATH / BEST_MODEL_NAME
FINAL_MODEL_NAME = with_model_suffix("resnet_cell_classifier_final", ".keras")
FINAL_MODEL_PATH = MODELS_PATH / FINAL_MODEL_NAME

OUTPUTS_PATH = ROOT / "outputs"
PARTITIONED_METADATA_FILENAME = "partitioned_metadata_full.csv"
PARTITIONED_METADATA_PATH = OUTPUTS_PATH / PARTITIONED_METADATA_FILENAME
CELL_MAPPING_FILENAME = with_model_suffix("cell_class_mapping", ".csv")
CELL_MAPPING_PATH = OUTPUTS_PATH / CELL_MAPPING_FILENAME


def output_path_with_model(stem: str, extension: str) -> Path:
	return OUTPUTS_PATH / with_model_suffix(stem, extension)

COLUMNS_NEEDED = ["id", "latitude", "longitude", "country", "cell", "region", "sub-region", "city"]
IMAGES_EXTENSION = [".jpg", ".png"]
NUM_OF_SAMPLES = 10
NUM_OP_VISUALIZATIONS = 3
BATCH_SIZE = 32