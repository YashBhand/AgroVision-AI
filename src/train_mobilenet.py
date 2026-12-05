
import tensorflow as tf
from pathlib import Path

from src.preprocess_data import prepare_dataset


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

IMAGE_SIZE = (224, 224)
EPOCHS = 5

# Save separately to protect the existing model
MODEL_PATH = "models/best_mobilenet_augmented_model.keras"
FINAL_MODEL_PATH = "models/final_mobilenet_augmented_model.keras"


# --------------------------------------------------
# LOAD DATASETS
# --------------------------------------------------

print("Loading dataset...")

train_dataset, val_dataset, test_dataset, class_names = prepare_dataset()

print("Number of classes:", len(class_names))
print("Classes:", class_names)


# --------------------------------------------------
# LOAD PRETRAINED MOBILENETV2
# --------------------------------------------------

print("\nLoading MobileNetV2...")

base_model = tf.keras.applications.MobileNetV2(
    input_shape=(224, 224, 3),
    include_top=False,
    weights="imagenet"
)

# Freeze pretrained layers
base_model.trainable = False


# --------------------------------------------------
# DATA AUGMENTATION
# --------------------------------------------------

data_augmentation = tf.keras.Sequential(
    [
        tf.keras.layers.RandomFlip("horizontal"),
        tf.keras.layers.RandomRotation(0.08),
        tf.keras.layers.RandomZoom(0.10),
        tf.keras.layers.RandomTranslation(
            height_factor=0.10,
            width_factor=0.10
        ),
        tf.keras.layers.RandomContrast(0.10)
    ],
    name="data_augmentation"
)


# --------------------------------------------------
# BUILD MODEL
# --------------------------------------------------

inputs = tf.keras.Input(shape=(224, 224, 3))

# Apply augmentation during training only
x = data_augmentation(inputs)

# Convert pixel values from [0, 1] to [-1, 1]
x = tf.keras.layers.Rescaling(
    scale=2.0,
    offset=-1.0
)(x)

# MobileNetV2 feature extraction
x = base_model(x, training=False)

x = tf.keras.layers.GlobalAveragePooling2D()(x)

x = tf.keras.layers.Dropout(0.2)(x)

outputs = tf.keras.layers.Dense(
    len(class_names),
    activation="softmax"
)(x)

model = tf.keras.Model(inputs, outputs)


# --------------------------------------------------
# COMPILE MODEL
# --------------------------------------------------

model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.001
    ),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()


# --------------------------------------------------
# CALLBACKS
# --------------------------------------------------

callbacks = [

    tf.keras.callbacks.ModelCheckpoint(
        filepath=MODEL_PATH,
        monitor="val_accuracy",
        save_best_only=True,
        verbose=1
    ),

    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=2,
        restore_best_weights=True,
        verbose=1
    ),

    tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.2,
        patience=1,
        verbose=1
    )
]


# --------------------------------------------------
# TRAIN MODEL
# --------------------------------------------------

print("\nStarting MobileNetV2 training with augmentation...")

history = model.fit(
    train_dataset,
    validation_data=val_dataset,
    epochs=EPOCHS,
    callbacks=callbacks
)


# --------------------------------------------------
# SAVE FINAL MODEL
# --------------------------------------------------

model.save(FINAL_MODEL_PATH)

print("\nFinal augmented model saved successfully!")


# --------------------------------------------------
# EVALUATE MODEL
# --------------------------------------------------

print("\nEvaluating augmented MobileNetV2...")

# Load the best checkpoint from this training run
best_model = tf.keras.models.load_model(MODEL_PATH)

test_loss, test_accuracy = best_model.evaluate(test_dataset)

print("\n========== AUGMENTED MOBILENETV2 RESULTS ==========")

print(f"Test Accuracy: {test_accuracy * 100:.2f}%")
print(f"Test Loss: {test_loss:.4f}")

print("\nMobileNetV2 training completed!")
