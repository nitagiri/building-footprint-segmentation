
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from matplotlib.patches import Patch
from PIL import Image

PREDICTION_DIR = Path(
    "results/test_predictions"
)

OUTPUT_DIR = Path(
    "figures/prediction_visualizations"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

# Load actual per-image test metrics
metrics = pd.read_csv(
    "results/test_per_image.csv"
)

metrics = metrics[
    metrics["evaluation_scope"]
    == "valid_pixels"
]

sources = sorted(
    metrics["source_image"].unique()
)

print("=" * 60)
print("PREDICTION VISUALIZATION")
print("=" * 60)

print("Test images:", len(sources))


# ==========================================
# Load RGB images and binary masks
# ==========================================

def load_rgb(path):

    with Image.open(path) as image:

        return np.array(
            image.convert("RGB")
        )


def load_mask(path):

    with Image.open(path) as image:

        return np.array(
            image.convert("L")
        ) > 0


# ==========================================
# Create segmentation error maps
# ==========================================

def create_error_map(truth, prediction, valid):

    error_map = np.zeros(
        (*truth.shape, 3),
        dtype=np.uint8
    )

    tp = truth & prediction & valid

    fp = ~truth & prediction & valid

    fn = truth & ~prediction & valid

    tn = ~truth & ~prediction & valid

    # True positives: green
    error_map[tp] = [34, 197, 94]

    # False positives: red
    error_map[fp] = [239, 68, 68]

    # False negatives: blue
    error_map[fn] = [59, 130, 246]

    # True negatives: black
    error_map[tn] = [23, 23, 23]

    # Excluded pixels: gray
    error_map[~valid] = [156, 163, 175]

    return error_map


# ==========================================
# Retrieve per-image IoU
# ==========================================

def get_iou(source, model):

    row = metrics[
        (metrics["source_image"] == source)
        & (metrics["model"] == model)
    ]

    return float(row.iloc[0]["iou"])


# ==========================================
# Load complete image results
# ==========================================

def load_results(source):

    stem = Path(str(source)).stem

    image = load_rgb(
        PREDICTION_DIR / f"{stem}_image.png"
    )

    truth = load_mask(
        PREDICTION_DIR / f"{stem}_truth.png"
    )

    baseline = load_mask(
        PREDICTION_DIR / f"{stem}_baseline.png"
    )

    augmented = load_mask(
        PREDICTION_DIR / f"{stem}_augmented.png"
    )

    valid = load_mask(
        PREDICTION_DIR / f"{stem}_valid.png"
    )

    assert image.shape == (1500, 1500, 3)

    assert (
        truth.shape
        == baseline.shape
        == augmented.shape
        == valid.shape
    )

    return image, truth, baseline, augmented, valid


# ==========================================
# Error map legend
# ==========================================

legend = [

    Patch(
        facecolor="#22c55e",
        label="True Positive"
    ),

    Patch(
        facecolor="#ef4444",
        label="False Positive"
    ),

    Patch(
        facecolor="#3b82f6",
        label="False Negative"
    ),

    Patch(
        facecolor="#171717",
        label="True Negative"
    ),

    Patch(
        facecolor="#9ca3af",
        label="Excluded Pixels"
    )
]


# ==========================================
# Generate visualization for each image
# ==========================================

for index, source in enumerate(
    sources,
    start=1
):

    print(
        f"\nProcessing {index}/{len(sources)}: "
        f"{source}"
    )

    (
        image,
        truth,
        baseline,
        augmented,
        valid
    ) = load_results(source)

    baseline_iou = get_iou(
        source, "Baseline"
    )

    augmented_iou = get_iou(
        source, "Augmented"
    )

    baseline_error = create_error_map(
        truth, baseline, valid
    )

    augmented_error = create_error_map(
        truth, augmented, valid
    )

    fig, axes = plt.subplots(
        2, 3,
        figsize=(15, 11)
    )

    axes[0, 0].imshow(image)

    axes[0, 0].set_title(
        "Original Aerial Image"
    )

    axes[0, 1].imshow(
        truth,
        cmap="gray",
        vmin=0,
        vmax=1
    )

    axes[0, 1].set_title(
        "Ground Truth"
    )

    axes[0, 2].imshow(
        baseline,
        cmap="gray",
        vmin=0,
        vmax=1
    )

    axes[0, 2].set_title(
        f"Baseline Prediction\n"
        f"IoU: {baseline_iou * 100:.2f}%"
    )

    axes[1, 0].imshow(
        augmented,
        cmap="gray",
        vmin=0,
        vmax=1
    )

    axes[1, 0].set_title(
        f"Augmented Prediction\n"
        f"IoU: {augmented_iou * 100:.2f}%"
    )

    axes[1, 1].imshow(
        baseline_error
    )

    axes[1, 1].set_title(
        "Baseline Error Map"
    )

    axes[1, 2].imshow(
        augmented_error
    )

    axes[1, 2].set_title(
        "Augmented Error Map"
    )

    for ax in axes.flat:
        ax.axis("off")

    fig.suptitle(
        f"Building Footprint Segmentation\n"
        f"Test Image: {source}",
        fontsize=17
    )

    fig.legend(
        handles=legend,
        loc="lower center",
        ncol=5,
        fontsize=10
    )

    plt.tight_layout(
        rect=[0, 0.05, 1, 0.94]
    )

    output = (
        OUTPUT_DIR
        / f"comparison_{source}.png"
    )

    plt.savefig(
        output,
        dpi=150,
        bbox_inches="tight"
    )

    plt.close()

    print(
        f"Baseline IoU: "
        f"{baseline_iou:.4f}"
    )

    print(
        f"Augmented IoU: "
        f"{augmented_iou:.4f}"
    )

    print("Saved:", output)


# ==========================================
# Generate report summary figure
# ==========================================

selected = [
    ("23429080_15", "Largest baseline advantage"),
    ("23429020_15", "Largest augmentation advantage"),
    ("23729035_15", "Baseline worst case"),
    ("24179065_15", "Augmented worst case")
]

fig, axes = plt.subplots(
    4, 4,
    figsize=(16, 17)
)

for i, (source, reason) in enumerate(
    selected
):

    (
        image,
        truth,
        baseline,
        augmented,
        valid
    ) = load_results(source)

    baseline_iou = get_iou(
        source, "Baseline"
    )

    augmented_iou = get_iou(
        source, "Augmented"
    )

    axes[i, 0].imshow(image)

    axes[i, 0].set_title(
        f"{source}\n{reason}",
        fontsize=10
    )

    axes[i, 1].imshow(
        truth,
        cmap="gray",
        vmin=0,
        vmax=1
    )

    axes[i, 1].set_title(
        "Ground Truth"
    )

    axes[i, 2].imshow(
        baseline,
        cmap="gray",
        vmin=0,
        vmax=1
    )

    axes[i, 2].set_title(
        f"Baseline\n"
        f"IoU: {baseline_iou * 100:.2f}%"
    )

    axes[i, 3].imshow(
        augmented,
        cmap="gray",
        vmin=0,
        vmax=1
    )

    axes[i, 3].set_title(
        f"Augmented\n"
        f"IoU: {augmented_iou * 100:.2f}%"
    )

    for ax in axes[i]:
        ax.axis("off")

fig.suptitle(
    "Qualitative Comparison of U-Net Models",
    fontsize=19
)

plt.tight_layout(
    rect=[0, 0, 1, 0.96]
)

plt.savefig(
    "figures/qualitative_comparison.png",
    dpi=200,
    bbox_inches="tight"
)

plt.close()

print("\n" + "=" * 60)
print("VISUALIZATION SUMMARY")
print("=" * 60)

print(
    "Individual image comparisons:",
    len(sources)
)

print("Representative examples:", len(selected))

print(
    "Saved figures/prediction_visualizations/"
)

print(
    "Saved figures/qualitative_comparison.png"
)

print("\nPrediction visualization completed!")
