
import tensorflow as tf
from tensorflow.keras import layers, models
from pathlib import Path
import numpy as np

# Configuration
IMG_HEIGHT = 128
IMG_WIDTH = 128
IMG_CHANNELS = 3
LEARNING_RATE = 0.001
SEED = 42

tf.keras.utils.set_random_seed(SEED)


# ==========================================
# Dice coefficient
# ==========================================

@tf.keras.utils.register_keras_serializable(
    package="BuildingSegmentation"
)
def dice_coefficient(y_true, y_pred):

    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.cast(y_pred, tf.float32)

    intersection = tf.reduce_sum(y_true * y_pred)

    denominator = (
        tf.reduce_sum(y_true)
        + tf.reduce_sum(y_pred)
    )

    return (
        (2.0 * intersection + 1e-6)
        / (denominator + 1e-6)
    )


# ==========================================
# Dice loss
# ==========================================

@tf.keras.utils.register_keras_serializable(
    package="BuildingSegmentation"
)
def dice_loss(y_true, y_pred):

    return 1.0 - dice_coefficient(
        y_true, y_pred
    )


# ==========================================
# Combined loss function
# ==========================================

@tf.keras.utils.register_keras_serializable(
    package="BuildingSegmentation"
)
def combined_loss(y_true, y_pred):

    bce = tf.reduce_mean(
        tf.keras.losses.binary_crossentropy(
            y_true, y_pred
        )
    )

    return bce + dice_loss(y_true, y_pred)


# ==========================================
# Convolution block
# ==========================================

def conv_block(inputs, filters):

    x = layers.Conv2D(
        filters,
        kernel_size=3,
        padding="same",
        kernel_initializer="he_normal"
    )(inputs)

    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)

    x = layers.Conv2D(
        filters,
        kernel_size=3,
        padding="same",
        kernel_initializer="he_normal"
    )(x)

    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)

    return x


# ==========================================
# Encoder block
# ==========================================

def encoder_block(inputs, filters):

    features = conv_block(inputs, filters)

    pooled = layers.MaxPooling2D(
        pool_size=(2, 2)
    )(features)

    return features, pooled


# ==========================================
# Decoder block
# ==========================================

def decoder_block(inputs, skip_features, filters):

    x = layers.Conv2DTranspose(
        filters,
        kernel_size=(2, 2),
        strides=2,
        padding="same"
    )(inputs)

    x = layers.Concatenate()(
        [x, skip_features]
    )

    x = conv_block(x, filters)

    return x


# ==========================================
# Build U-Net
# ==========================================

def build_unet(
    input_shape=(128, 128, 3)
):

    inputs = layers.Input(
        shape=input_shape,
        name="aerial_image"
    )

    # Encoder
    s1, p1 = encoder_block(inputs, 16)
    s2, p2 = encoder_block(p1, 32)
    s3, p3 = encoder_block(p2, 64)

    # Bottleneck
    bottleneck = conv_block(p3, 128)

    bottleneck = layers.Dropout(
        0.3
    )(bottleneck)

    # Decoder
    d1 = decoder_block(
        bottleneck, s3, 64
    )

    d2 = decoder_block(
        d1, s2, 32
    )

    d3 = decoder_block(
        d2, s1, 16
    )

    # Binary segmentation output
    outputs = layers.Conv2D(
        1,
        kernel_size=1,
        activation="sigmoid",
        name="segmentation_mask"
    )(d3)

    model = models.Model(
        inputs,
        outputs,
        name="Lightweight_UNet"
    )

    return model


# ==========================================
# Compile model
# ==========================================

def compile_model(model):

    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=LEARNING_RATE
        ),
        loss=combined_loss,
        metrics=[
            tf.keras.metrics.BinaryAccuracy(
                name="accuracy"
            ),
            tf.keras.metrics.Precision(
                name="precision"
            ),
            tf.keras.metrics.Recall(
                name="recall"
            ),
            tf.keras.metrics.BinaryIoU(
                target_class_ids=[1],
                threshold=0.5,
                name="building_iou"
            ),
            dice_coefficient
        ]
    )

    return model


# ==========================================
# Architecture verification
# ==========================================

if __name__ == "__main__":

    print("=" * 60)
    print("BUILDING LIGHTWEIGHT U-NET")
    print("=" * 60)

    model = build_unet()

    model = compile_model(model)

    model.summary()

    print("\nModel information:")
    print("Input shape:", model.input_shape)
    print("Output shape:", model.output_shape)
    print("Total parameters:", model.count_params())

    # Test forward pass using synthetic input
    sample = np.random.rand(
        1, 128, 128, 3
    ).astype(np.float32)

    prediction = model.predict(
        sample,
        verbose=0
    )

    print("\nFORWARD PASS VERIFICATION")

    print("Test input shape:", sample.shape)

    print(
        "Prediction shape:",
        prediction.shape
    )

    print(
        "Minimum prediction:",
        float(prediction.min())
    )

    print(
        "Maximum prediction:",
        float(prediction.max())
    )

    assert prediction.shape == (
        1, 128, 128, 1
    )

    assert np.isfinite(prediction).all()

    assert prediction.min() >= 0
    assert prediction.max() <= 1

    # Save model architecture summary
    Path("results").mkdir(exist_ok=True)

    with open(
        "results/model_summary.txt",
        "w",
        encoding="utf-8"
    ) as file:

        model.summary(
            print_fn=lambda line:
            file.write(line + "\n")
        )

    # Save untrained model
    Path("models").mkdir(exist_ok=True)

    model.save(
        "models/unet_untrained.keras"
    )

    print(
        "\nSaved results/model_summary.txt"
    )

    print(
        "Saved models/unet_untrained.keras"
    )

    print(
        "\nU-Net architecture verification PASSED!"
    )
