import os
import pandas as pd
import random
from typing import List
from pathlib import Path
import src.consts as consts
from src.config import setup_logger

logger = setup_logger()


class MetadataHandler:
    def create_sample_metadata(self, images_path: str | Path, metadata_path: str | Path, columns_needed: List[str]) -> pd.DataFrame:
        if not os.path.exists(images_path):
            raise FileNotFoundError(f"Image folder not found: {images_path}")

        if not os.path.exists(metadata_path):
            raise FileNotFoundError(f"Image folder not found: {metadata_path}")

        image_files = [p.name for p in images_path.rglob('*') if
                       p.suffix.lower() in {'.jpg', '.jpeg', '.png'}]
        image_ids = [int(os.path.splitext(f)[0]) for f in image_files]
        df_images = pd.DataFrame({'id': image_ids})
        logger.info(f"Found {len(df_images)} images.")

        df_meta = pd.read_csv(metadata_path, usecols=columns_needed)
        logger.info(f"Full metadata shape: {df_meta.shape}")

        df_filtered = df_meta.merge(df_images, on="id", how="inner")
        logger.info(f"Filtered metadata shape: {df_filtered.shape}")

        return df_filtered

    def save_to_csv(self, df_metadata: pd.DataFrame, output_dir: str | Path, output_path: str | Path):
        os.makedirs(output_dir, exist_ok=True)
        logger.info(f"Output ready: {output_path}")

        df_metadata.to_csv(output_path, index=False)
        logger.info(f"Saved {len(df_metadata)} rows to {output_path}")

    def get_sample_metadata(self, NUM_OF_SAMPLES) -> pd.DataFrame:
        if not os.path.exists(consts.SAMPLE_OUTPUT_PATH):
            raise FileNotFoundError(f"Sample file not found: {consts.SAMPLE_OUTPUT_PATH}")

        metadata = pd.read_csv(consts.SAMPLE_OUTPUT_PATH)
        metadata_sample = metadata.sample(
            n=NUM_OF_SAMPLES,
            random_state=42
        )
        return metadata_sample

    def get_metadata(self) -> pd.DataFrame:
        if not os.path.exists(consts.SAMPLE_OUTPUT_PATH):
            raise FileNotFoundError(
                f"Sample file not found: {consts.SAMPLE_OUTPUT_PATH}")

        metadata = pd.read_csv(consts.SAMPLE_OUTPUT_PATH)
        return metadata


if __name__ == "__main__":
    # Optional one-off refresh of selected metadata.
    sampler = MetadataHandler()
    df_filtered = sampler.create_sample_metadata(
        consts.IMAGES_PATH,
        consts.METADATA_PATH,
        consts.COLUMNS_NEEDED,
    )
    sampler.save_to_csv(
        df_filtered,
        consts.SAMPLE_OUTPUT_DIR,
        consts.SAMPLE_OUTPUT_FILENAME,
    )

