
import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

from pathlib import Path
import time

import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt

from PIL import Image

# Register custom model functions
import unet

PATCH_SIZE = 128
BATCH_SIZE = 8
THRESHOLD = 0.5

MODELS = {
    "Baseline": "models/unet_baseline_best.keras",
    "Augmented": "models/unet_augmented_best.keras"
}

Path("results").mkdir(exist_ok=True)
Path("figures").mkdir(exist_ok=True)

metadata = pd.read_csv(
    "results/patch_statistics.csv"
)

test_metadata = metadata[
    metadata["split"] == "test"
].copy()

source_images = sorted(
    test_metadata["source_image"].unique()
)

print("=" * 60)
print("UNSEEN TEST DATA EVALUATION")
print("=" * 60)

print("Test images:", len(source_images))
print("Test patches:", len(test_metadata))


# ==========================================
# Calculate segmentation metrics
# ==========================================

def calculate_metrics(tp, tn, fp, fn):

    def divide(a, b):
        return a / b if b else 0.0

    return {
        "accuracy": divide(
            tp + tn,
            tp + tn + fp + fn
        ),
        "precision": divide(tp, tp + fp),
        "recall": divide(tp, tp + fn),
        "specificity": divide(tn, tn + fp),
        "iou": divide(tp, tp + fp + fn),
        "dice": divide(
            2 * tp,
            2 * tp + fp + fn
        )
    }


def confusion_counts(truth, prediction, valid):

    truth = truth[valid].astype(bool)
    prediction = prediction[valid].astype(bool)

    tp = np.count_nonzero(
        truth & prediction
    )

    tn = np.count_nonzero(
        ~truth & ~prediction
    )

    fp = np.count_nonzero(
        ~truth & prediction
    )

    fn = np.count_nonzero(
        truth & ~prediction
    )

    return np.array(
        [tp, tn, fp, fn],
        dtype=np.int64
    )


# ==========================================
# Reconstruct original image and mask
# ==========================================

def reconstruct_image(group):

    height = int(
        (group["y"] + group["height"]).max()
    )

    width = int(
        (group["x"] + group["width"]).max()
    )

    image = np.zeros(
        (height, width, 3),
        dtype=np.uint8
    )

    truth = np.zeros(
        (height, width),
        dtype=np.uint8
    )

    coverage = np.zeros(
        (height, width),
        dtype=np.uint16
    )

    patches = []
    positions = []

    for row in group.itertuples(index=False):

        x = int(row.x)
        y = int(row.y)

        image_path = (
            Path("processed_data/test/images")
            / row.filename
        )

        mask_path = (
            Path("processed_data/test/masks")
            / row.filename
        )

        patch = np.array(
            Image.open(image_path).convert("RGB")
        )

        mask = np.array(
            Image.open(mask_path).convert("L")
        )

        mask = (mask > 0).astype(np.uint8)

        h, w = mask.shape

        image[y:y+h, x:x+w] = patch

        truth[y:y+h, x:x+w] = mask

        coverage[y:y+h, x:x+w] += 1

        patches.append(
            patch.astype(np.float32) / 255.0
        )

        positions.append((x, y, h, w))

    assert image.shape == (1500, 1500, 3)

    assert np.all(coverage > 0), (
        "Uncovered pixels detected."
    )

    return (
        image,
        truth,
        np.array(patches),
        positions,
        coverage
    )


# ==========================================
# Reconstruct model predictions
# ==========================================

def predict_full_image(
    model,
    patches,
    positions,
    coverage
):

    start = time.perf_counter()

    predictions = model.predict(
        patches,
        batch_size=BATCH_SIZE,
        verbose=0
    )

    inference_seconds = (
        time.perf_counter() - start
    )

    probability_sum = np.zeros(
        coverage.shape,
        dtype=np.float32
    )

    for probability, position in zip(
        predictions, positions
    ):

        x, y, h, w = position

        probability_sum[
            y:y+h, x:x+w
        ] += probability.squeeze(-1)

    # Average probabilities in overlapping areas
    probability = probability_sum / coverage

    prediction = (
        probability >= THRESHOLD
    ).astype(np.uint8)

    return prediction, inference_seconds


# ==========================================
# Load both trained models
# ==========================================

loaded_models = {}

for name, path in MODELS.items():

    print(f"\nLoading {name} model...")

    loaded_models[name] = (
        tf.keras.models.load_model(
            path,
            compile=False
        )
    )

    print(
        "Parameters:",
        loaded_models[name].count_params()
    )


# ==========================================
# Evaluate every unseen aerial image
# ==========================================

totals = {
    name: {
        "valid_pixels": np.zeros(4, dtype=np.int64),
        "all_pixels": np.zeros(4, dtype=np.int64),
        "seconds": 0.0
    }
    for name in MODELS
}

image_results = []

total_excluded = 0
total_pixels = 0

prediction_dir = Path("results/test_predictions")

prediction_dir.mkdir(
    parents=True,
    exist_ok=True
)

for index, source in enumerate(
    source_images, start=1
):

    print(
        f"\nProcessing image "
        f"{index}/{len(source_images)}: {source}"
    )

    group = test_metadata[
        test_metadata["source_image"] == source
    ]

    (
        image,
        truth,
        patches,
        positions,
        coverage
    ) = reconstruct_image(group)

    # Exact white RGB pixels are treated
    # as potentially missing imagery.
    valid = ~np.all(
        image == 255,
        axis=-1
    )

    all_pixels = np.ones(
        truth.shape,
        dtype=bool
    )

    excluded = int(
        np.count_nonzero(~valid)
    )

    total_excluded += excluded
    total_pixels += truth.size

    print(
        f"Excluded white pixels: "
        f"{excluded:,}"
    )

    stem = Path(str(source)).stem

    Image.fromarray(image).save(
        prediction_dir / f"{stem}_image.png"
    )

    Image.fromarray(truth * 255).save(
        prediction_dir / f"{stem}_truth.png"
    )

    Image.fromarray(
        valid.astype(np.uint8) * 255
    ).save(
        prediction_dir / f"{stem}_valid.png"
    )

    for name, model in loaded_models.items():

        prediction, seconds = (
            predict_full_image(
                model,
                patches,
                positions,
                coverage
            )
        )

        totals[name]["seconds"] += seconds

        Image.fromarray(
            prediction * 255
        ).save(
            prediction_dir
            / f"{stem}_{name.lower()}.png"
        )

        for scope, region in [
            ("valid_pixels", valid),
            ("all_pixels", all_pixels)
        ]:

            counts = confusion_counts(
                truth,
                prediction,
                region
            )

            totals[name][scope] += counts

            metrics = calculate_metrics(
                *counts
            )

            image_results.append({
                "model": name,
                "source_image": source,
                "evaluation_scope": scope,
                "evaluated_pixels": int(
                    region.sum()
                ),
                "tp": int(counts[0]),
                "tn": int(counts[1]),
                "fp": int(counts[2]),
                "fn": int(counts[3]),
                **metrics
            })

            if scope == "valid_pixels":

                print(
                    f"{name}: "
                    f"IoU={metrics['iou']:.4f}, "
                    f"Dice={metrics['dice']:.4f}, "
                    f"Time={seconds:.2f}s"
                )


# ==========================================
# Calculate overall test performance
# ==========================================

summary = []

for name, values in totals.items():

    for scope in [
        "valid_pixels",
        "all_pixels"
    ]:

        counts = values[scope]

        metrics = calculate_metrics(
            *counts
        )

        summary.append({
            "model": name,
            "evaluation_scope": scope,
            "test_images": len(source_images),
            "evaluated_pixels": int(counts.sum()),
            "tp": int(counts[0]),
            "tn": int(counts[1]),
            "fp": int(counts[2]),
            "fn": int(counts[3]),
            **metrics,
            "inference_seconds": values["seconds"]
        })

summary_df = pd.DataFrame(summary)

summary_df.to_csv(
    "results/test_summary.csv",
    index=False
)

pd.DataFrame(image_results).to_csv(
    "results/test_per_image.csv",
    index=False
)


# ==========================================
# Generate comparison chart
# ==========================================

primary = summary_df[
    summary_df["evaluation_scope"]
    == "valid_pixels"
].set_index("model")

metric_names = [
    "accuracy",
    "precision",
    "recall",
    "iou",
    "dice"
]

x = np.arange(len(metric_names))

width = 0.35

fig, ax = plt.subplots(
    figsize=(10, 6)
)

for i, name in enumerate(MODELS):

    values = primary.loc[
        name, metric_names
    ].to_numpy(dtype=float) * 100

    bars = ax.bar(
        x + (i - 0.5) * width,
        values,
        width,
        label=name
    )

    ax.bar_label(
        bars,
        fmt="%.1f",
        fontsize=9
    )

ax.set_xticks(x)

ax.set_xticklabels([
    "Accuracy",
    "Precision",
    "Recall",
    "IoU",
    "Dice"
])

ax.set_ylabel("Performance (%)")

ax.set_title(
    "U-Net Performance on Unseen Test Images"
)

ax.set_ylim(0, 110)
ax.legend()
ax.grid(axis="y", alpha=0.25)

plt.tight_layout()

plt.savefig(
    "figures/test_model_comparison.png",
    dpi=150
)

plt.close()


# ==========================================
# Print final results
# ==========================================

print("\n" + "=" * 60)
print("FINAL UNSEEN TEST RESULTS")
print("=" * 60)

print(
    f"Original test pixels: "
    f"{total_pixels:,}"
)

print(
    f"Excluded white pixels: "
    f"{total_excluded:,}"
)

print(
    f"Excluded percentage: "
    f"{100 * total_excluded / total_pixels:.4f}%"
)

for row in summary:

    print(
        f"\nModel: {row['model']}"
    )

    print(
        "Evaluation scope:",
        row["evaluation_scope"]
    )

    print(
        "Evaluated pixels:",
        row["evaluated_pixels"]
    )

    for metric in [
        "accuracy",
        "precision",
        "recall",
        "specificity",
        "iou",
        "dice"
    ]:

        print(
            f"{metric.capitalize()}: "
            f"{row[metric]:.4f}"
        )

    print(
        f"Inference time: "
        f"{row['inference_seconds']:.2f}s"
    )

print("\nSaved results/test_summary.csv")
print("Saved results/test_per_image.csv")
print("Saved results/test_predictions/")
print("Saved figures/test_model_comparison.png")

print("\nUnseen test evaluation completed!")
