
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

DATASET_DIR = Path("dataset")

df = pd.read_csv("results/dataset_statistics.csv")

affected = df[
    df["white_pixel_percentage"] > 1
].sort_values(
    "white_pixel_percentage",
    ascending=False
)

print("=" * 60)
print("WHITE REGION ANALYSIS")
print("=" * 60)

print("\nAffected images by split:")
print(affected.groupby("split").size())

print("\nTop 10 affected images:")

print(
    affected[
        [
            "split",
            "filename",
            "white_pixel_percentage",
            "building_percentage"
        ]
    ].head(10).to_string(index=False)
)

print("\nWhite pixel thresholds:")

for threshold in [1, 10, 25, 50, 75, 90]:
    count = (
        df["white_pixel_percentage"] > threshold
    ).sum()

    print(f"Over {threshold}% white pixels: {count}")

# Use training images only for visual inspection
samples = affected[
    affected["split"] == "train"
].head(6)

if not samples.empty:

    fig, axes = plt.subplots(
        2, 3,
        figsize=(15, 10)
    )

    for ax in axes.flat:
        ax.axis("off")

    for ax, (_, row) in zip(
        axes.flat, samples.iterrows()
    ):

        folder = (
            DATASET_DIR
            / row["split"]
            / "images"
        )

        path = next(
            folder.glob(row["filename"] + ".*")
        )

        with Image.open(path) as img:
            image = np.array(img.convert("RGB"))

        ax.imshow(image)

        ax.set_title(
            f"{row['filename']}\n"
            f"White pixels: "
            f"{row['white_pixel_percentage']:.2f}%"
        )

    plt.tight_layout()

    plt.savefig(
        "figures/white_region_analysis.png",
        dpi=150,
        bbox_inches="tight"
    )

    plt.close()

    print(
        "\nSaved figures/white_region_analysis.png"
    )

affected.to_csv(
    "results/white_region_statistics.csv",
    index=False
)

print("\nWhite region analysis completed!")
