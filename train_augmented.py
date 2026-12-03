
import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import time
from pathlib import Path

import tensorflow as tf
import pandas as pd
import matplotlib.pyplot as plt

from unet import build_unet, compile_model
from data_loader import create_dataset
from augmentation import create_augmented_dataset

# Configuration
SEED = 42
EPOCHS = 10
BATCH_SIZE = 8

tf.keras.utils.set_random_seed(SEED)

MODEL_NAME = "unet_augmented"

for folder in [
    "models", "logs", "results", "figures"
]:
    Path(folder).mkdir(exist_ok=True)


# Measure epoch duration
class EpochTimer(tf.keras.callbacks.Callback):

    def on_epoch_begin(self, epoch, logs=None):
        self.start_time = time.perf_counter()

    def on_epoch_end(self, epoch, logs=None):

        duration = (
            time.perf_counter() - self.start_time
        )

        if logs is not None:
            logs["epoch_seconds"] = duration

        print(
            f"\nEpoch {epoch + 1} duration: "
            f"{duration / 60:.2f} minutes"
        )

        if epoch == 0:
            estimated = duration * EPOCHS / 60

            print(
                f"Estimated total training time: "
                f"{estimated:.2f} minutes"
            )


# Load training and validation data
print("=" * 60)
print("AUGMENTED U-NET TRAINING")
print("=" * 60)

train_ds = create_augmented_dataset(batch_size=BATCH_SIZE)

val_ds = create_dataset(
    "val",
    batch_size=BATCH_SIZE
)

# Load the same initial weights for fair comparison
model = build_unet()

model.load_weights(
    "models/unet_untrained.keras"
)

model = compile_model(model)

print("\nTotal parameters:", model.count_params())
print("Maximum epochs:", EPOCHS)
print("Batch size:", BATCH_SIZE)
print("Data augmentation: Enabled")

# Training callbacks
callbacks = [

    EpochTimer(),

    tf.keras.callbacks.ModelCheckpoint(
        filepath="models/unet_augmented_best.keras",
        monitor="val_building_iou",
        mode="max",
        save_best_only=True,
        verbose=1
    ),

    tf.keras.callbacks.EarlyStopping(
        monitor="val_building_iou",
        mode="max",
        patience=3,
        restore_best_weights=True,
        verbose=1
    ),

    tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=2,
        min_lr=1e-6,
        verbose=1
    ),

    tf.keras.callbacks.CSVLogger(
        "logs/augmented_training.csv"
    )
]

# Train model
start_time = time.perf_counter()

history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    callbacks=callbacks,
    verbose=1
)

total_time = (
    time.perf_counter() - start_time
)

# Save training history
df = pd.DataFrame(history.history)

df.index = df.index + 1
df.index.name = "epoch"

df.to_csv(
    "results/augmented_history.csv"
)

# Save final model
model.save(
    "models/unet_augmented_final.keras"
)

# Identify best epoch
best_epoch = df["val_building_iou"].idxmax()

best = df.loc[best_epoch]

# Save training summary
summary = {
    "model": MODEL_NAME,
    "parameters": model.count_params(),
    "epochs_completed": len(df),
    "best_epoch": int(best_epoch),
    "training_minutes": total_time / 60,
    "best_val_iou": best["val_building_iou"],
    "val_accuracy": best["val_accuracy"],
    "val_precision": best["val_precision"],
    "val_recall": best["val_recall"],
    "val_soft_dice": best["val_dice_coefficient"]
}

pd.DataFrame([summary]).to_csv(
    "results/augmented_summary.csv",
    index=False
)

# Generate training graphs
metrics = [
    ("loss", "Loss"),
    ("accuracy", "Pixel Accuracy"),
    ("building_iou", "Building IoU"),
    ("dice_coefficient", "Soft Dice Coefficient")
]

for metric, title in metrics:

    plt.figure(figsize=(8, 5))

    plt.plot(
        df.index,
        df[metric],
        marker="o",
        label="Training"
    )

    plt.plot(
        df.index,
        df[f"val_{metric}"],
        marker="o",
        label="Validation"
    )

    plt.xlabel("Epoch")
    plt.ylabel(title)
    plt.title(f"Augmented U-Net - {title}")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        f"figures/augmented_{metric}.png",
        dpi=150
    )

    plt.close()

# Print final results
print("\n" + "=" * 60)
print("AUGMENTED TRAINING SUMMARY")
print("=" * 60)

print("Epochs completed:", len(df))
print("Best epoch:", best_epoch)

print(
    f"Total training time: "
    f"{total_time / 60:.2f} minutes"
)

print(
    f"Best validation IoU: "
    f"{best['val_building_iou']:.4f}"
)

print(
    f"Validation accuracy: "
    f"{best['val_accuracy']:.4f}"
)

print(
    f"Validation precision: "
    f"{best['val_precision']:.4f}"
)

print(
    f"Validation recall: "
    f"{best['val_recall']:.4f}"
)

print(
    f"Validation soft Dice: "
    f"{best['val_dice_coefficient']:.4f}"
)

print("\nSaved models and training results.")
print("Augmented training completed!")
