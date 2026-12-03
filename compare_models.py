
from pathlib import Path

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

Path("figures").mkdir(exist_ok=True)

baseline = pd.read_csv(
    "results/baseline_history.csv"
)

augmented = pd.read_csv(
    "results/augmented_history.csv"
)

test = pd.read_csv(
    "results/test_summary.csv"
)

per_image = pd.read_csv(
    "results/test_per_image.csv"
)

test = test[
    test["evaluation_scope"] == "valid_pixels"
].set_index("model")

per_image = per_image[
    per_image["evaluation_scope"] == "valid_pixels"
]

BASELINE_COLOR = "#2563eb"
AUGMENTED_COLOR = "#0d9488"


# ==========================================
# 1. Compare validation learning curves
# ==========================================

metrics = [
    ("val_loss", "Validation Loss"),
    ("val_building_iou", "Validation IoU"),
    ("val_accuracy", "Validation Accuracy"),
    ("val_dice_coefficient", "Validation Soft Dice")
]

fig, axes = plt.subplots(
    2, 2,
    figsize=(12, 9)
)

for ax, (metric, title) in zip(
    axes.flat, metrics
):

    ax.plot(
        baseline["epoch"],
        baseline[metric],
        marker="o",
        color=BASELINE_COLOR,
        label="Baseline"
    )

    ax.plot(
        augmented["epoch"],
        augmented[metric],
        marker="s",
        color=AUGMENTED_COLOR,
        label="Augmented"
    )

    ax.set_title(title)
    ax.set_xlabel("Epoch")
    ax.set_ylabel(title)
    ax.set_xticks(range(1, 11))
    ax.grid(alpha=0.25)
    ax.legend()

fig.suptitle(
    "U-Net Validation Learning Curves",
    fontsize=16
)

plt.tight_layout()

plt.savefig(
    "figures/validation_learning_curves.png",
    dpi=200,
    bbox_inches="tight"
)

plt.close()


# ==========================================
# 2. Compare individual test images
# ==========================================

iou_table = per_image.pivot(
    index="source_image",
    columns="model",
    values="iou"
)

iou_table = iou_table.sort_index()

x = np.arange(len(iou_table))

width = 0.36

fig, ax = plt.subplots(
    figsize=(12, 6)
)

ax.bar(
    x - width / 2,
    iou_table["Baseline"] * 100,
    width,
    label="Baseline",
    color=BASELINE_COLOR
)

ax.bar(
    x + width / 2,
    iou_table["Augmented"] * 100,
    width,
    label="Augmented",
    color=AUGMENTED_COLOR
)

ax.set_xticks(x)

ax.set_xticklabels([
    f"Image {i + 1}"
    for i in range(len(iou_table))
])

ax.set_ylabel("Building IoU (%)")

ax.set_title(
    "Per-Image Performance on Unseen Aerial Images"
)

ax.set_ylim(0, 100)
ax.grid(axis="y", alpha=0.25)
ax.legend()

plt.tight_layout()

plt.savefig(
    "figures/per_image_iou_comparison.png",
    dpi=200,
    bbox_inches="tight"
)

plt.close()


# ==========================================
# 3. Confusion matrices
# ==========================================

fig, axes = plt.subplots(
    1, 2,
    figsize=(12, 5)
)

for ax, model in zip(
    axes,
    ["Baseline", "Augmented"]
):

    row = test.loc[model]

    matrix = np.array([
        [row["tn"], row["fp"]],
        [row["fn"], row["tp"]]
    ], dtype=np.int64)

    normalized = (
        matrix /
        matrix.sum(axis=1, keepdims=True)
    ) * 100

    ax.imshow(
        normalized,
        cmap="Blues",
        vmin=0,
        vmax=100
    )

    for i in range(2):
        for j in range(2):

            color = (
                "white"
                if normalized[i, j] > 50
                else "black"
            )

            ax.text(
                j, i,
                f"{matrix[i, j]:,}\n"
                f"({normalized[i, j]:.2f}%)",
                ha="center",
                va="center",
                color=color,
                fontsize=11
            )

    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])

    ax.set_xticklabels([
        "Background",
        "Building"
    ])

    ax.set_yticklabels([
        "Background",
        "Building"
    ])

    ax.set_xlabel("Predicted class")
    ax.set_ylabel("Actual class")
    ax.set_title(f"{model} U-Net")

fig.suptitle(
    "Test Dataset Confusion Matrices",
    fontsize=16
)

plt.tight_layout()

plt.savefig(
    "figures/test_confusion_matrices.png",
    dpi=200,
    bbox_inches="tight"
)

plt.close()


# ==========================================
# 4. Training time comparison
# ==========================================

baseline_summary = pd.read_csv(
    "results/baseline_summary.csv"
)

augmented_summary = pd.read_csv(
    "results/augmented_summary.csv"
)

times = [
    baseline_summary.loc[0, "training_minutes"],
    augmented_summary.loc[0, "training_minutes"]
]

fig, ax = plt.subplots(
    figsize=(7, 5)
)

bars = ax.bar(
    ["Baseline", "Augmented"],
    times,
    color=[
        BASELINE_COLOR,
        AUGMENTED_COLOR
    ],
    width=0.5
)

ax.bar_label(
    bars,
    fmt="%.2f min",
    padding=4
)

ax.set_ylabel("Training time (minutes)")
ax.set_title("Model Training Time Comparison")
ax.set_ylim(0, max(times) * 1.2)
ax.grid(axis="y", alpha=0.25)

plt.tight_layout()

plt.savefig(
    "figures/training_time_comparison.png",
    dpi=200,
    bbox_inches="tight"
)

plt.close()


# ==========================================
# 5. Individual image statistics
# ==========================================

iou_table["difference"] = (
    iou_table["Augmented"]
    - iou_table["Baseline"]
)

baseline_wins = int(
    (iou_table["difference"] < 0).sum()
)

augmented_wins = int(
    (iou_table["difference"] > 0).sum()
)

ties = int(
    (iou_table["difference"] == 0).sum()
)

iou_table.to_csv(
    "results/per_image_comparison.csv"
)

print("=" * 60)
print("DETAILED MODEL COMPARISON")
print("=" * 60)

print("\nPer-image IoU results:")

print(
    iou_table.round(4).to_string()
)

print("\nBaseline wins:", baseline_wins)
print("Augmented wins:", augmented_wins)
print("Ties:", ties)

for model in ["Baseline", "Augmented"]:

    values = iou_table[model]

    print(f"\n{model} statistics:")

    print(f"Mean IoU: {values.mean():.4f}")
    print(f"Median IoU: {values.median():.4f}")
    print(f"Std IoU: {values.std():.4f}")
    print(f"Minimum IoU: {values.min():.4f}")
    print(f"Maximum IoU: {values.max():.4f}")

print("\nGenerated files:")

print("figures/validation_learning_curves.png")
print("figures/per_image_iou_comparison.png")
print("figures/test_confusion_matrices.png")
print("figures/training_time_comparison.png")
print("results/per_image_comparison.csv")

print("\nModel comparison completed!")
