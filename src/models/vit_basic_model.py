import tensorflow as tf

try:
    from keras_hub.models import ViTBackbone, ViTImageClassifierPreprocessor
    KERAS_HUB_AVAILABLE = True
except ImportError:
    KERAS_HUB_AVAILABLE = False


class ViTModel:
    """Vision Transformer model with pretrained ImageNet weights and frozen backbone."""

    def __init__(
        self,
        num_classes: int,
        input_shape=(224, 224, 3),
        learning_rate=3e-4,
        dropout_rate=0.15,
        backbone_preset="vit_base_patch16_224_imagenet",
    ):
        if not KERAS_HUB_AVAILABLE:
            raise ImportError(
                "keras-hub is required for ViT model. "
                "Install it with: pip install keras-hub tensorflow-text"
            )

        self.num_classes = num_classes
        self.input_shape = input_shape
        self.learning_rate = learning_rate
        self.dropout_rate = dropout_rate
        self.backbone_preset = backbone_preset
        self.model = self.build_model()

    def build_model(self):
        """Build ViT model with preprocessing and custom classification head."""
        inputs = tf.keras.Input(shape=self.input_shape)

        preprocessor = ViTImageClassifierPreprocessor.from_preset(self.backbone_preset)
        preprocessed = preprocessor(inputs)
        x = preprocessed["images"] if isinstance(preprocessed, dict) else preprocessed

        base_model = ViTBackbone.from_preset(self.backbone_preset, load_weights=True)
        base_model.trainable = False

        # ViTBackbone returns token sequence with shape [batch, tokens, hidden_dim].
        # Token 0 is the CLS token used for classification in standard ViT.
        x = base_model(x)
        x = tf.keras.layers.Lambda(lambda t: t[:, 0, :], name="cls_token_pooling")(x)

        x = tf.keras.layers.Dense(512, activation="relu")(x)
        x = tf.keras.layers.Dropout(0.2)(x)
        x = tf.keras.layers.Dense(256, activation="relu")(x)
        x = tf.keras.layers.Dropout(self.dropout_rate)(x)
        outputs = tf.keras.layers.Dense(self.num_classes, activation="softmax")(x)

        model = tf.keras.Model(inputs=inputs, outputs=outputs)

        model.compile(
            optimizer=tf.keras.optimizers.Adam(self.learning_rate),
            loss=tf.keras.losses.SparseCategoricalCrossentropy(),
            metrics=[
                tf.keras.metrics.SparseCategoricalAccuracy(name="accuracy"),
                tf.keras.metrics.SparseTopKCategoricalAccuracy(k=5, name="top5_accuracy"),
            ],
        )

        return model
