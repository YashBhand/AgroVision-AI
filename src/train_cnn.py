
import tensorflow as tf
import json
from pathlib import Path

from src.preprocess_data import prepare_dataset

# Configuration
IMAGE_SIZE = (224, 224)
NUM_CLASSES = 15
EPOCHS = 10
BATCH_SIZE = 32

def build_cnn_model():
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(224, 224, 3)),

        # Convolution block 1
        tf.keras.layers.Conv2D(32, (3, 3), activation="relu"),
        tf.keras.layers.MaxPooling2D((2, 2)),

        # Convolution block 2
        tf.keras.layers.Conv2D(64, (3, 3), activation="relu"),
        tf.keras.layers.MaxPooling2D((2, 2)),

        # Convolution block 3
        tf.keras.layers.Conv2D(128, (3, 3), activation="relu"),
        tf.keras.layers.MaxPooling2D((2, 2)),

        # Classification layers
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(128, activation="relu"),
        tf.keras.layers.Dropout(0.5),
        tf.keras.layers.Dense(NUM_CLASSES, activation="softmax")
    ])

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    return model


def train_model():
    print("\n========== AGROVISION AI CNN TRAINING ==========\n")

    # Load datasets
    train_dataset, val_dataset, test_dataset, class_names = (
        prepare_dataset()
    )

    model = build_cnn_model()

    print("\nModel architecture:")
    model.summary()

    # Save best model during training
    Path("models").mkdir(exist_ok=True)

    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            "models/best_cnn_model.keras",
            monitor="val_accuracy",
            save_best_only=True,
            mode="max",
            verbose=1
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=3,
            restore_best_weights=True,
            verbose=1
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.2,
            patience=2,
            min_lr=0.00001,
            verbose=1
        )
    ]

    # Train
    history = model.fit(
        train_dataset,
        validation_data=val_dataset,
        epochs=EPOCHS,
        callbacks=callbacks
    )

    # Evaluate on test data
    print("\n========== TEST EVALUATION ==========")

    test_loss, test_accuracy = model.evaluate(test_dataset)

    print(f"\nTest Loss: {test_loss:.4f}")
    print(f"Test Accuracy: {test_accuracy * 100:.2f}%")

    # Save final model
    model.save("models/final_cnn_model.keras")

    print("\nModel saved successfully!")
    print("Best model: models/best_cnn_model.keras")
    print("Final model: models/final_cnn_model.keras")


if __name__ == "__main__":
    train_model()
