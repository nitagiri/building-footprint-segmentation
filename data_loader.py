
from pathlib import Path
import tensorflow as tf
import pandas as pd

PATCH_SIZE = 128
BATCH_SIZE = 8
SEED = 42

DATA_DIR = Path("processed_data")


def load_image_mask(image_path, mask_path):

    # Load RGB image
    image = tf.io.read_file(image_path)

    image = tf.io.decode_png(
        image,
        channels=3
    )

    image = tf.cast(
        image,
        tf.float32
    ) / 255.0

    # Load binary segmentation mask
    mask = tf.io.read_file(mask_path)

    mask = tf.io.decode_png(
        mask,
        channels=1
    )

    mask = tf.cast(
        mask > 0,
        tf.float32
    )

    image.set_shape(
        (PATCH_SIZE, PATCH_SIZE, 3)
    )

    mask.set_shape(
        (PATCH_SIZE, PATCH_SIZE, 1)
    )

    return image, mask


def create_dataset(
    split,
    batch_size=BATCH_SIZE,
    shuffle=False
):

    metadata = pd.read_csv(
        "results/patch_statistics.csv"
    )

    filenames = metadata.loc[
        metadata["split"] == split,
        "filename"
    ].tolist()

    image_dir = DATA_DIR / split / "images"
    mask_dir = DATA_DIR / split / "masks"

    image_paths = [
        str(image_dir / name)
        for name in filenames
    ]

    mask_paths = [
        str(mask_dir / name)
        for name in filenames
    ]

    if not image_paths:
        raise RuntimeError(
            f"No images found for {split}"
        )

    for path in image_paths + mask_paths:
        if not Path(path).is_file():
            raise FileNotFoundError(path)

    dataset = tf.data.Dataset.from_tensor_slices(
        (image_paths, mask_paths)
    )

    if shuffle:
        dataset = dataset.shuffle(
            buffer_size=len(image_paths),
            seed=SEED,
            reshuffle_each_iteration=True
        )

    dataset = dataset.map(
        load_image_mask,
        num_parallel_calls=2
    )

    dataset = dataset.batch(batch_size)

    dataset = dataset.prefetch(1)

    print(
        f"{split}: {len(image_paths)} image-mask pairs"
    )

    return dataset


if __name__ == "__main__":

    train_ds = create_dataset(
        "train",
        shuffle=True
    )

    val_ds = create_dataset("val")

    for images, masks in train_ds.take(1):

        print("\nDATA LOADER VERIFICATION")

        print("Image batch shape:", images.shape)
        print("Mask batch shape:", masks.shape)

        print(
            "Image minimum:",
            float(tf.reduce_min(images))
        )

        print(
            "Image maximum:",
            float(tf.reduce_max(images))
        )

        print(
            "Mask values:",
            tf.unique(
                tf.reshape(masks, [-1])
            ).y.numpy()
        )

    print("\nData loader verification PASSED!")
