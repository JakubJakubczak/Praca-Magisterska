import tensorflow as tf


class ResNetModel:
    def __init__(self, num_classes: int, input_shape=(224, 224, 3), learning_rate=3e-4):
        self.num_classes = num_classes
        self.input_shape = input_shape
        self.learning_rate = learning_rate
        self.model = self.build_model()

    def build_model(self):
        base_model = tf.keras.applications.ResNet50(
            weights="imagenet",
            include_top=False,
            input_shape=self.input_shape,
            pooling="avg",
        )

        base_model.trainable = False  # freeze backbone initially

        inputs = tf.keras.Input(shape=self.input_shape)
        x = tf.keras.applications.resnet50.preprocess_input(inputs)

        x = base_model(x)
        x = tf.keras.layers.BatchNormalization()(x)
        x = tf.keras.layers.Dense(512, activation="relu")(x)
        x = tf.keras.layers.Dropout(0.2)(x)
        x = tf.keras.layers.Dense(256, activation="relu")(x)
        x = tf.keras.layers.Dropout(0.15)(x)
        # Predict which S2 cell the image belongs to
        outputs = tf.keras.layers.Dense(self.num_classes, activation="softmax")(x)

        model = tf.keras.Model(inputs, outputs)

        model.compile(
            optimizer=tf.keras.optimizers.Adam(self.learning_rate),
            loss=tf.keras.losses.SparseCategoricalCrossentropy(),
            metrics=[
                tf.keras.metrics.SparseCategoricalAccuracy(name="accuracy"),
                tf.keras.metrics.SparseTopKCategoricalAccuracy(k=5, name="top5_accuracy"),
            ],
        )

        return model