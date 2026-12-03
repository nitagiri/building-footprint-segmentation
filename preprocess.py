
from pathlib import Path
from PIL import Image
from tqdm import tqdm
import numpy as np
import pandas as pd
import random

# Configuration
PATCH_SIZE = 128
STRIDE = 128
MAX_WHITE_RATIO = 0.05
MAX_TRAIN_PATCHES = 3000
SEED = 42

DATASET_DIR = Path("dataset")
OUTPUT_DIR = Path("processed_data")

SPLITS = ["train", "val", "test"]

EXTENSIONS = {
    ".tif", ".tiff", ".png", ".jpg", ".jpeg"
}

random.seed(SEED)
np.random.seed(SEED)


def get_files(folder):
    return {
        f.stem: f
        for f in folder.iterdir()
        if f.suffix.lower() in EXTENSIONS
    }


def get_positions(length):
    positions = list(
        range(0, length - PATCH_SIZE + 1, STRIDE)
    )

    last = length - PATCH_SIZE

    if positions[-1] != last:
        positions.append(last)

    return positions


# Create output folders
for split in SPLITS:
    for folder in ["images", "masks"]:
        (OUTPUT_DIR / split / folder).mkdir(
            parents=True,
            exist_ok=True
        )


all_records = []

for split in SPLITS:

    print("\n" + "=" * 60)
    print(f"PROCESSING {split.upper()} DATASET")
    print("=" * 60)

    images = get_files(
        DATASET_DIR / split / "images"
    )

    masks = get_files(
        DATASET_DIR / split / "masks"
    )

    names = sorted(set(images) & set(masks))

    candidates = []
    total_generated = 0
    rejected_white = 0

    # Identify eligible patches
    for name in tqdm(names, desc="Scanning images"):

        with Image.open(images[name]) as img:
            image = np.array(img.convert("RGB"))

        height, width = image.shape[:2]

        for y in get_positions(height):
            for x in get_positions(width):

                patch = image[
                    y:y + PATCH_SIZE,
                    x:x + PATCH_SIZE
                ]

                white_ratio = np.mean(
                    np.all(patch == 255, axis=2)
                )

                total_generated += 1

                if (
                    split == "train"
                    and white_ratio > MAX_WHITE_RATIO
                ):
                    rejected_white += 1
                    continue

                candidates.append({
                    "source": name,
                    "x": x,
                    "y": y,
                    "white_ratio": float(white_ratio)
                })

    eligible_count = len(candidates)

    # Limit training patches for CPU training
    if (
        split == "train"
        and len(candidates) > MAX_TRAIN_PATCHES
    ):
        candidates = random.sample(
            candidates,
            MAX_TRAIN_PATCHES
        )

    # Group patches by original image
    grouped = {}

    for item in candidates:
        grouped.setdefault(
            item["source"], []
        ).append(item)

    saved_count = 0
    building_pixels = 0
    total_pixels = 0

    for name, items in tqdm(
        grouped.items(),
        desc="Saving patches"
    ):

        with Image.open(images[name]) as img:
            image = np.array(img.convert("RGB"))

        with Image.open(masks[name]) as msk:
            mask = np.array(msk.convert("L"))

        # Convert original mask to binary
        mask = (mask > 0).astype(np.uint8)

        for item in items:

            x = item["x"]
            y = item["y"]

            image_patch = image[
                y:y + PATCH_SIZE,
                x:x + PATCH_SIZE
            ]

            mask_patch = mask[
                y:y + PATCH_SIZE,
                x:x + PATCH_SIZE
            ]

            patch_name = f"{name}_y{y}_x{x}.png"

            image_path = (
                OUTPUT_DIR / split
                / "images" / patch_name
            )

            mask_path = (
                OUTPUT_DIR / split
                / "masks" / patch_name
            )

            Image.fromarray(image_patch).save(
                image_path
            )

            Image.fromarray(
                mask_patch * 255
            ).save(mask_path)

            buildings = int(mask_patch.sum())

            building_pixels += buildings
            total_pixels += mask_patch.size
            saved_count += 1

            all_records.append({
                "split": split,
                "filename": patch_name,
                "source_image": name,
                "x": x,
                "y": y,
                "width": PATCH_SIZE,
                "height": PATCH_SIZE,
                "white_percentage":
                    item["white_ratio"] * 100,
                "building_percentage":
                    buildings / mask_patch.size * 100
            })

    print("\nOriginal images:", len(names))
    print("Total candidate patches:", total_generated)
    print("Rejected white patches:", rejected_white)
    print("Eligible patches:", eligible_count)
    print("Saved patches:", saved_count)

    if total_pixels:
        print(
            f"Building coverage: "
            f"{building_pixels / total_pixels * 100:.2f}%"
        )


# Save patch metadata
df = pd.DataFrame(all_records)

Path("results").mkdir(exist_ok=True)

df.to_csv(
    "results/patch_statistics.csv",
    index=False
)

print("\n" + "=" * 60)
print("PREPROCESSING SUMMARY")
print("=" * 60)

print(df.groupby("split").size())

print("\nTotal saved patches:", len(df))

print(
    "\nPatch statistics saved to "
    "results/patch_statistics.csv"
)

print("\nPreprocessing completed successfully!")
