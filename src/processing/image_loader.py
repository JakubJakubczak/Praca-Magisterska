from pathlib import Path
import tensorflow as tf
import pandas as pd
from src.config import setup_logger
import src.consts as consts

logger = setup_logger()


class ImageLoader:
    def __init__(self, images_root: Path):
        self.images_root = Path(images_root)
        self._image_index: dict[int, Path] | None = None

    def _build_image_index(self) -> dict[int, Path]:
        """Build a one-time index: image_id -> file path."""
        if self._image_index is not None:
            return self._image_index

        index: dict[int, Path] = {}
        files = self.list_all_images()

        for p in files:
            try:
                image_id = int(p.stem)
            except ValueError:
                continue

            # Keep first occurrence if duplicates exist.
            if image_id not in index:
                index[image_id] = p

        self._image_index = index
        logger.info("Image index built: %s files mapped", len(self._image_index))
        return self._image_index

    def get_image_path(self, image_id: int, ext: str = ".jpg") -> Path | None:
        # `ext` is kept for API compatibility; lookups are served from cache.
        index = self._build_image_index()
        return index.get(int(image_id))

    def load_image(self, image_path: Path, img_size=(224, 224)) -> tf.Tensor:
        image = tf.io.read_file(image_path)  # <-- tensor OK
        image = tf.image.decode_jpeg(image, channels=3)
        image = tf.image.resize(image, img_size)    
        image = tf.cast(image, tf.float32)
        image.set_shape((*img_size, 3))

        return image

    def augment_image(self, image: tf.Tensor) -> tf.Tensor:
        """Apply lightweight spatial/photometric augmentation for training only."""
        image = tf.image.random_brightness(image, max_delta=0.08 * 255.0)
        image = tf.image.random_contrast(image, lower=0.9, upper=1.1)
        image = tf.clip_by_value(image, 0.0, 255.0)
        return image


    def list_all_images(self) -> list[Path]:
        files = []
        for ext in consts.IMAGES_EXTENSION:
            files.extend(self.images_root.rglob(f"*{ext}"))
        return files

    def create_dataset(
        self,
        df: pd.DataFrame,
        batch_size=32,
        img_size=(224, 224),
        label_column: str = "cell_class_idx",
        shuffle: bool = True,
        augment: bool = False,
    ):
        image_paths = []
        labels = []
        missing_count = 0

        for _, row in df.iterrows():
            image_id = row["id"]
            label = row[label_column]

            p = self.get_image_path(image_id)
            if p is None:
                missing_count += 1
                continue

            image_paths.append(str(p))
            labels.append(int(label))

        path_ds = tf.data.Dataset.from_tensor_slices(image_paths)
        label_ds = tf.data.Dataset.from_tensor_slices(
            tf.constant(labels, dtype=tf.int32)
        )

        image_ds = path_ds.map(
            lambda p: self.load_image(p, img_size),
            num_parallel_calls=tf.data.AUTOTUNE,
        )

        ds = tf.data.Dataset.zip((image_ds, label_ds))

        if augment:
            ds = ds.map(
                lambda image, label: (self.augment_image(image), label),
                num_parallel_calls=tf.data.AUTOTUNE,
            )

        if shuffle:
            buffer_size = min(10000, max(256, len(image_paths) // 2))
            ds = ds.shuffle(buffer_size=buffer_size)
        ds = ds.batch(batch_size)
        ds = ds.prefetch(tf.data.AUTOTUNE)

        if missing_count > 0:
            logger.warning("Skipped %s rows due to missing images.", missing_count)

        return ds
