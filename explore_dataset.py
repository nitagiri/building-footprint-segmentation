
from pathlib import Path
from collections import Counter
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from tqdm import tqdm
import pandas as pd

DATASET_DIR = Path("dataset")
FIGURES_DIR = Path("figures")
RESULTS_DIR = Path("results")

FIGURES_DIR.mkdir(exist_ok=True)
RESULTS_DIR.mkdir(exist_ok=True)

SPLITS = ["train", "val", "test"]
EXTENSIONS = {".tif", ".tiff", ".png", ".jpg", ".jpeg"}

EXPECTED_COUNTS = {
    "train": 137,
    "val": 4,
    "test": 10
}

records = []
errors = []


def get_files(folder):
    return {
        f.stem: f
        for f in folder.iterdir()
        if f.suffix.lower() in EXTENSIONS
    }


for split in SPLITS:

    print("\n" + "=" * 50)
    print(f"EXPLORING {split.upper()} DATASET")
    print("=" * 50)

    images = get_files(
        DATASET_DIR / split / "images"
    )

    masks = get_files(
        DATASET_DIR / split / "masks"
    )

    matched = sorted(
        set(images) & set(masks)
    )

    missing_masks = set(images) - set(masks)
    missing_images = set(masks) - set(images)

    print("Images:", len(images))
    print("Masks:", len(masks))
    print("Matched pairs:", len(matched))
    print("Missing masks:", len(missing_masks))
    print("Missing images:", len(missing_images))

    if len(matched) != EXPECTED_COUNTS[split]:
        errors.append(
            f"{split}: Unexpected number of matched pairs"
        )

    image_shapes = Counter()
    mask_shapes = Counter()
    mask_values = set()

    total_pixels = 0
    building_pixels = 0
    valid_pairs = 0

    for name in tqdm(matched, unit="pair"):

        try:
            with Image.open(images[name]) as img:
                image = np.array(img.convert("RGB"))

            with Image.open(masks[name]) as msk:
                mask = np.array(msk.convert("L"))

            image_shapes[image.shape] += 1
            mask_shapes[mask.shape] += 1

            values = np.unique(mask)
            mask_values.update(values.tolist())

            if image.shape[:2] != mask.shape:
                raise ValueError(
                    "Image and mask dimensions differ"
                )

            # Check that mask is binary
            if not set(values.tolist()).issubset(
                {0, 1, 76, 255}
            ):
                raise ValueError(
                    f"Unexpected mask values: {values}"
                )

            binary_mask = (mask > 0).astype(np.uint8)

            pixels = binary_mask.size
            buildings = int(binary_mask.sum())

            total_pixels += pixels
            building_pixels += buildings
            valid_pairs += 1

            records.append({
                "split": split,
                "filename": name,
                "width": image.shape[1],
                "height": image.shape[0],
                "channels": image.shape[2],
                "total_pixels": pixels,
                "building_pixels": buildings,
                "background_pixels": pixels - buildings,
                "building_percentage": (
                    buildings / pixels * 100
                ),
                "white_pixel_percentage": (
                    np.all(image == 255, axis=2).mean()
                    * 100
                )
            })

        except Exception as error:
            errors.append(
                f"{split}/{name}: {error}"
            )

    background_pixels = (
        total_pixels - building_pixels
    )

    print("\nValid pairs:", valid_pairs)
    print("Image shapes:", dict(image_shapes))
    print("Mask shapes:", dict(mask_shapes))
    print("Mask pixel values:", sorted(mask_values))
    print(f"Total pixels: {total_pixels:,}")
    print(f"Building pixels: {building_pixels:,}")
    print(f"Background pixels: {background_pixels:,}")

    if total_pixels > 0:
        print(
            f"Building coverage: "
            f"{building_pixels / total_pixels * 100:.2f}%"
        )

        print(
            f"Background coverage: "
            f"{background_pixels / total_pixels * 100:.2f}%"
        )


# Save dataset statistics

df = pd.DataFrame(records)

if df.empty:
    raise RuntimeError("No valid image-mask pairs found")

df.to_csv(
    RESULTS_DIR / "dataset_statistics.csv",
    index=False
)

print("\n" + "=" * 50)
print("OVERALL DATASET STATISTICS")
print("=" * 50)

print("Valid image-mask pairs:", len(df))
print("Total pixels:", f"{df['total_pixels'].sum():,}")

print(
    "Overall building coverage:",
    round(
        df["building_pixels"].sum()
        / df["total_pixels"].sum() * 100,
        2
    ),
    "%"
)

print(
    "Images containing over 1% pure white pixels:",
    int((df["white_pixel_percentage"] > 1).sum())
)

print("Errors detected:", len(errors))

if errors:
    for error in errors[:10]:
        print(error)

    (RESULTS_DIR / "dataset_errors.txt").write_text(
        "\n".join(errors)
    )

print("\nStatistics saved to results/dataset_statistics.csv")


# Visualize three training samples

images = get_files(
    DATASET_DIR / "train" / "images"
)

masks = get_files(
    DATASET_DIR / "train" / "masks"
)

valid_train = df[df["split"] == "train"]

if len(valid_train) == 0:
    raise RuntimeError("No valid training samples")

sample_names = valid_train.sample(
    n=min(3, len(valid_train)),
    random_state=42
)["filename"].tolist()

fig, axes = plt.subplots(
    len(sample_names), 3,
    figsize=(12, 4 * len(sample_names)),
    squeeze=False
)

for i, name in enumerate(sample_names):

    with Image.open(images[name]) as img:
        image = np.array(img.convert("RGB"))

    with Image.open(masks[name]) as msk:
        mask = np.array(msk.convert("L"))

    binary_mask = mask > 0

    overlay = image.copy()

    overlay[binary_mask] = (
        0.5 * image[binary_mask]
        + 0.5 * np.array([255, 0, 0])
    ).astype(np.uint8)

    axes[i, 0].imshow(image)
    axes[i, 0].set_title("Aerial Image")

    axes[i, 1].imshow(binary_mask, cmap="gray")
    axes[i, 1].set_title("Ground Truth Mask")

    axes[i, 2].imshow(overlay)
    axes[i, 2].set_title("Building Overlay")

    for ax in axes[i]:
        ax.axis("off")

plt.tight_layout()

plt.savefig(
    FIGURES_DIR / "dataset_samples.png",
    dpi=150,
    bbox_inches="tight"
)

plt.close()

print("Saved figures/dataset_samples.png")


# Generate pixel distribution chart using training data

building = valid_train["building_pixels"].sum()
background = valid_train["background_pixels"].sum()

plt.figure(figsize=(7, 6))

plt.pie(
    [building, background],
    labels=["Building", "Background"],
    autopct="%1.2f%%",
    startangle=90
)

plt.title("Training Dataset Pixel Distribution")

plt.savefig(
    FIGURES_DIR / "pixel_distribution.png",
    dpi=150,
    bbox_inches="tight"
)

plt.close()

print("Saved figures/pixel_distribution.png")

print("\nDataset exploration completed!")
