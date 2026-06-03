import json

import numpy as np
import tensorflow as tf
import pandas as pd
from sklearn.utils.class_weight import compute_class_weight

from src.processing.image_loader import ImageLoader
from src.processing.data_divider import DataDivider, ProportionRatio
from src.config import setup_logger
import src.consts as consts

from src.models.resnet_basic_model import ResNetModel
from src.models.vit_basic_model import ViTModel


logger = setup_logger()


class TrainingPipeline:
    def __init__(
        self,
        batch_size=32,
        epochs=10,
        img_size=(224, 224),
        ratios=ProportionRatio(0.7, 0.2, 0.1),
        num_samples: int | None = None,
        random_state: int = 42,
        class_weight_clip: tuple[float, float] = (0.25, 4.0),
        use_class_weight: bool = False,
        class_weight_power: float = 0.5,
        model_type: str = "resnet",
    ):
        self.batch_size = batch_size
        self.epochs = epochs
        self.img_size = img_size
        self.ratios = ratios
        self.num_samples = num_samples
        self.random_state = random_state
        self.class_weight_clip = class_weight_clip
        self.use_class_weight = use_class_weight
        self.class_weight_power = class_weight_power
        self.model_type = model_type.lower()

        self.loader = ImageLoader(consts.IMAGES_PATH)
        self.divider = DataDivider(random_state=self.random_state)

        # Populated during load_metadata
        self.num_classes: int = 0
        self.class_mapping: dict[str, int] = {}  # cell_id_str -> class_index

    def load_metadata(self) -> pd.DataFrame:
        """Load pre-partitioned metadata and build stable cell class mapping."""
        logger.info(f"Loading partitioned metadata from {consts.PARTITIONED_METADATA_PATH}...")

        if not consts.PARTITIONED_METADATA_PATH.exists():
            raise FileNotFoundError(
                f"Partitioned metadata not found: {consts.PARTITIONED_METADATA_PATH}\n"
                "Run: py -m scripts.partition_full_dataset first."
            )

        metadata = pd.read_csv(consts.PARTITIONED_METADATA_PATH, dtype={"s2_cell_id": str})
        logger.info(f"Loaded {len(metadata)} records")

        if self.num_samples is not None and self.num_samples < len(metadata):
            metadata = metadata.sample(n=self.num_samples, random_state=self.random_state).reset_index(drop=True)
            logger.info(f"Sampled {len(metadata)} records for this run")

        # Build deterministic cell_id -> integer class index mapping
        sorted_cell_ids = sorted(metadata["s2_cell_id"].unique())
        self.class_mapping = {cell_id: idx for idx, cell_id in enumerate(sorted_cell_ids)}
        self.num_classes = len(self.class_mapping)
        logger.info(f"Class mapping built: {self.num_classes} unique S2 cells")

        # Add integer class index column used by the dataset/model
        metadata["cell_class_idx"] = metadata["s2_cell_id"].map(self.class_mapping)

        # Save mapping to disk so it can be reused at inference time
        consts.OUTPUTS_PATH.mkdir(parents=True, exist_ok=True)
        mapping_df = pd.DataFrame(
            list(self.class_mapping.items()), columns=["s2_cell_id", "class_idx"]
        )
        mapping_df.to_csv(consts.CELL_MAPPING_PATH, index=False)
        logger.info(f"Cell class mapping saved to {consts.CELL_MAPPING_PATH}")

        return metadata

    def split_metadata(self, df: pd.DataFrame):
        logger.info("Splitting metadata into train/val/test...")
        train_df, val_df, test_df = self.divider.divide(
            df,
            self.ratios,
            stratify_col="s2_cell_id",
        )
        logger.info(
            f"Splits → Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}"
        )
        return train_df, val_df, test_df

    def create_datasets(self, train_df, val_df, test_df):
        logger.info("Creating TensorFlow datasets...")

        train_ds = self.loader.create_dataset(
            train_df, batch_size=self.batch_size, img_size=self.img_size,
            label_column="cell_class_idx", shuffle=True, augment=True,
        )
        val_ds = self.loader.create_dataset(
            val_df, batch_size=self.batch_size, img_size=self.img_size,
            label_column="cell_class_idx", shuffle=False, augment=False,
        )
        test_ds = self.loader.create_dataset(
            test_df, batch_size=self.batch_size, img_size=self.img_size,
            label_column="cell_class_idx", shuffle=False, augment=False,
        )

        logger.info("Datasets created successfully.")
        return train_ds, val_ds, test_ds

    def build_model(self):
        logger.info(
            "Building %s classification model with %s classes...",
            self.model_type,
            self.num_classes,
        )

        if self.model_type == "resnet":
            model = ResNetModel(num_classes=self.num_classes).model
        elif self.model_type == "vit":
            model = ViTModel(num_classes=self.num_classes, input_shape=(*self.img_size, 3)).model
        else:
            raise ValueError(
                f"Unsupported model_type='{self.model_type}'. Supported values: 'resnet', 'vit'."
            )

        model.summary(print_fn=logger.info)
        return model

    def train(self, train_ds, val_ds, model, train_df: pd.DataFrame | None = None):
        logger.info("Training started...")

        callbacks = [
            tf.keras.callbacks.EarlyStopping(
                monitor="val_top5_accuracy",
                mode="max",
                patience=5,
                min_delta=1e-4,
                start_from_epoch=10,
                restore_best_weights=True,
            ),
            tf.keras.callbacks.ModelCheckpoint(
                filepath=str(consts.BEST_MODEL_PATH),
                save_best_only=True,
                monitor="val_top5_accuracy",
                mode="max",
            ),
            tf.keras.callbacks.ReduceLROnPlateau(
                monitor="val_loss",
                mode="min",
                patience=2,
                factor=0.5,
                min_lr=1e-6,
            ),
            tf.keras.callbacks.CSVLogger(
                str(consts.output_path_with_model("training_log", ".csv"))
            )
        ]

        class_weight = None
        if self.use_class_weight and train_df is not None:
            classes = np.unique(train_df['cell_class_idx'])
            weights = compute_class_weight(
                'balanced',
                classes=classes,
                y=train_df['cell_class_idx'].values
            )
            clip_min, clip_max = self.class_weight_clip
            weights = np.clip(weights, clip_min, clip_max)
            # Temper extreme reweighting to avoid uniform-like predictions.
            weights = np.power(weights, self.class_weight_power)
            weights = weights / np.mean(weights)
            # Keys must be real class indices, not 0..N enumeration.
            class_weight = {int(cls): float(w) for cls, w in zip(classes, weights)}
            logger.info(
                "Class weights computed (clipped to [%s, %s], power=%s): min=%.4f, max=%.4f",
                clip_min,
                clip_max,
                self.class_weight_power,
                min(class_weight.values()),
                max(class_weight.values()),
            )
        elif train_df is not None:
            logger.info("Class weights disabled for this run (use_class_weight=False).")

        history = model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=self.epochs,
            callbacks=callbacks,
            class_weight=class_weight,
        )

        logger.info("Training finished.")
        return history

    def run(self):
        metadata = self.load_metadata()
        train_df, val_df, test_df = self.split_metadata(metadata)
        train_ds, val_ds, test_ds = self.create_datasets(train_df, val_df, test_df)

        model = self.build_model()
        history = self.train(train_ds, val_ds, model, train_df=train_df)

        logger.info("Saving final trained model...")
        model.save(consts.FINAL_MODEL_PATH)

        logger.info("Pipeline completed successfully.")
        return model, history, test_ds
