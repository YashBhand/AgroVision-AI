
from pathlib import Path
import json
import tensorflow as tf
from sklearn.model_selection import train_test_split

# Configuration
DATASET_DIR = Path("data/PlantVillage/PlantVillage")
IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32
SEED = 42

def prepare_dataset():
    print("\n========== AGROVISION AI PREPROCESSING ==========\n")

    if not DATASET_DIR.exists():
        raise FileNotFoundError(f"Dataset not found: {DATASET_DIR}")

    # Collect image paths and class labels
    image_paths = []
    labels = []
    class_names = sorted(
        folder.name for folder in DATASET_DIR.iterdir()
        if folder.is_dir()
    )

    for label, class_name in enumerate(class_names):
        class_folder = DATASET_DIR / class_name

        for image_path in class_folder.iterdir():
            if image_path.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                image_paths.append(str(image_path))
                labels.append(label)

    print("Total images:", len(image_paths))
    print("Total classes:", len(class_names))

    # Split: 70% training, 15% validation, 15% testing
    train_paths, temp_paths, train_labels, temp_labels = train_test_split(
        image_paths,
        labels,
        test_size=0.30,
        random_state=SEED,
        stratify=labels
    )

    val_paths, test_paths, val_labels, test_labels = train_test_split(
        temp_paths,
        temp_labels,
        test_size=0.50,
        random_state=SEED,
        stratify=temp_labels
    )

    print("\nDataset split:")
    print("Training images:", len(train_paths))
    print("Validation images:", len(val_paths))
    print("Testing images:", len(test_paths))

    # Decode, resize and normalize images
    def load_image(image_path, label):
        image = tf.io.read_file(image_path)
        image = tf.io.decode_image(
            image, channels=3, expand_animations=False
        )
        image.set_shape([None, None, 3])

        image = tf.image.resize(image, IMAGE_SIZE)
        image = tf.cast(image, tf.float32) / 255.0

        return image, label

    def create_pipeline(paths, targets, training=False):
        dataset = tf.data.Dataset.from_tensor_slices(
            (paths, targets)
        )

        if training:
            dataset = dataset.shuffle(
                buffer_size=len(paths),
                seed=SEED
            )

        dataset = dataset.map(
            load_image,
            num_parallel_calls=tf.data.AUTOTUNE
        )

        dataset = dataset.batch(BATCH_SIZE)
        dataset = dataset.prefetch(tf.data.AUTOTUNE)

        return dataset

    train_dataset = create_pipeline(
        train_paths, train_labels, training=True
    )

    val_dataset = create_pipeline(
        val_paths, val_labels
    )

    test_dataset = create_pipeline(
        test_paths, test_labels
    )

    # Save class names for later prediction
    Path("models").mkdir(exist_ok=True)

    with open("models/class_names.json", "w") as file:
        json.dump(class_names, file, indent=4)

    print("\nClass names saved to models/class_names.json")

    # Verify one batch
    images, batch_labels = next(iter(train_dataset))

    print("\nBatch verification:")
    print("Image batch shape:", images.shape)
    print("Label batch shape:", batch_labels.shape)
    print("Pixel value range:",
          float(tf.reduce_min(images)),
          "to",
          float(tf.reduce_max(images)))

    print("\nPreprocessing completed successfully!")

    return train_dataset, val_dataset, test_dataset, class_names


if __name__ == "__main__":
    prepare_dataset()
