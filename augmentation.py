
import tensorflow as tf
import matplotlib.pyplot as plt
from pathlib import Path

from data_loader import create_dataset

SEED = 42


def augment_image_mask(image, mask, seed):

    # Combine image and mask to ensure
    # identical geometric transformations
    combined = tf.concat(
        [image, mask],
        axis=-1
    )

    seeds = tf.random.experimental.stateless_split(
        seed,
        num=3
    )

    # Random horizontal flip
    combined = tf.image.stateless_random_flip_left_right(
        combined,
        seed=seeds[0]
    )

    # Random vertical flip
    combined = tf.image.stateless_random_flip_up_down(
        combined,
        seed=seeds[1]
    )

    # Random rotation: 0, 90, 180, 270 degrees
    k = tf.random.stateless_uniform(
        shape=[],
        seed=seeds[2],
        minval=0,
        maxval=4,
        dtype=tf.int32
    )

    combined = tf.image.rot90(
        combined,
        k=k
    )

    # Separate image and mask
    image = combined[:, :, :3]
    mask = combined[:, :, 3:4]

    image.set_shape((128, 128, 3))
    mask.set_shape((128, 128, 1))

    return image, mask


def create_augmented_dataset(
    batch_size=8
):

    # Reuse the original training dataset
    dataset = create_dataset(
        "train",
        batch_size=batch_size,
        shuffle=True
    )

    dataset = dataset.unbatch()

    # Generate new reproducible seeds
    # for each training iteration
    seeds = tf.data.Dataset.random(
        seed=SEED,
        rerandomize_each_iteration=True
    )

    dataset = tf.data.Dataset.zip(
        (dataset, seeds)
    )

    def apply_augmentation(pair, random_seed):

        image, mask = pair

        seed = tf.stack([
            tf.cast(SEED, tf.int64),
            random_seed
        ])

        return augment_image_mask(
            image,
            mask,
            seed
        )

    dataset = dataset.map(
        apply_augmentation,
        num_parallel_calls=2
    )

    dataset = dataset.batch(batch_size)

    dataset = dataset.apply(
        tf.data.experimental.assert_cardinality(
            3000 // batch_size
            + int(3000 % batch_size != 0)
        )
    )

    dataset = dataset.prefetch(1)

    return dataset


# ==========================================
# Verify augmentation
# ==========================================

if __name__ == "__main__":

    tf.keras.utils.set_random_seed(SEED)

    dataset = create_dataset(
        "train",
        batch_size=8,
        shuffle=False
    )

    # Find a sample containing buildings
    found = False

    for images, masks in dataset:

        for image, mask in zip(images, masks):

            ratio = float(tf.reduce_mean(mask))

            if 0.05 < ratio < 0.50:
                found = True
                break

        if found:
            break

    if not found:
        raise RuntimeError(
            "No suitable building sample found."
        )

    print("=" * 60)
    print("DATA AUGMENTATION VERIFICATION")
    print("=" * 60)

    print("Original image shape:", image.shape)
    print("Original mask shape:", mask.shape)

    original_pixels = int(
        tf.reduce_sum(mask).numpy()
    )

    print(
        "Original building pixels:",
        original_pixels
    )

    fig, axes = plt.subplots(
        2, 5,
        figsize=(16, 7)
    )

    axes[0, 0].imshow(image.numpy())
    axes[0, 0].set_title("Original image")

    axes[1, 0].imshow(
        mask.numpy().squeeze(),
        cmap="gray",
        vmin=0,
        vmax=1
    )

    axes[1, 0].set_title("Original mask")

    for i in range(1, 5):

        augmented_image, augmented_mask = (
            augment_image_mask(
                image,
                mask,
                seed=tf.constant(
                    [SEED, i],
                    dtype=tf.int64
                )
            )
        )

        augmented_pixels = int(
            tf.reduce_sum(
                augmented_mask
            ).numpy()
        )

        unique_values = tf.unique(
            tf.reshape(
                augmented_mask,
                [-1]
            )
        ).y.numpy()

        print(f"\nAugmentation {i}")

        print(
            "Image shape:",
            augmented_image.shape
        )

        print(
            "Mask shape:",
            augmented_mask.shape
        )

        print(
            "Mask values:",
            unique_values
        )

        print(
            "Building pixels:",
            augmented_pixels
        )

        assert augmented_pixels == original_pixels

        assert augmented_image.shape == (
            128, 128, 3
        )

        assert augmented_mask.shape == (
            128, 128, 1
        )

        assert set(unique_values).issubset(
            {0.0, 1.0}
        )

        axes[0, i].imshow(
            augmented_image.numpy()
        )

        axes[0, i].set_title(
            f"Augmentation {i}"
        )

        axes[1, i].imshow(
            augmented_mask.numpy().squeeze(),
            cmap="gray",
            vmin=0,
            vmax=1
        )

        axes[1, i].set_title(
            f"Augmented mask {i}"
        )

    for ax in axes.flat:
        ax.axis("off")

    plt.tight_layout()

    Path("figures").mkdir(exist_ok=True)

    plt.savefig(
        "figures/augmentation_samples.png",
        dpi=150
    )

    plt.close()

    # Verify augmented training pipeline
    augmented_ds = create_augmented_dataset()

    for images, masks in augmented_ds.take(1):

        print("\nAugmented batch verification")

        print("Image batch shape:", images.shape)
        print("Mask batch shape:", masks.shape)

    print(
        "Batches per epoch:",
        tf.data.experimental.cardinality(
            augmented_ds
        ).numpy()
    )

    print(
        "\nSaved figures/augmentation_samples.png"
    )

    print(
        "Data augmentation verification PASSED!"
    )
