
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path
from sklearn.metrics import classification_report, confusion_matrix

from src.preprocess_data import prepare_dataset


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

REPORTS_DIR = Path("reports")
REPORTS_DIR.mkdir(exist_ok=True)

MODELS = {
    "Original MobileNetV2": {
        "path": "models/best_mobilenet_model.keras",
        "prefix": "mobilenet"
    },
    "Augmented MobileNetV2": {
        "path": "models/best_mobilenet_augmented_model.keras",
        "prefix": "mobilenet_augmented"
    }
}


# --------------------------------------------------
# LOAD TEST DATASET
# --------------------------------------------------

print("\nLoading test dataset...")

train_dataset, val_dataset, test_dataset, class_names = prepare_dataset()

print("\nNumber of classes:", len(class_names))
print("Test dataset loaded successfully!")


# --------------------------------------------------
# GET TRUE LABELS
# --------------------------------------------------

y_true = np.concatenate([
    labels.numpy() for images, labels in test_dataset
])


# --------------------------------------------------
# EVALUATE EACH MODEL
# --------------------------------------------------

comparison_results = []

for model_name, config in MODELS.items():

    print("\n" + "=" * 60)
    print("EVALUATING:", model_name)
    print("=" * 60)

    model_path = config["path"]
    prefix = config["prefix"]

    if not Path(model_path).exists():
        print("Model file not found:", model_path)
        continue

    # Load model
    print("\nLoading model...")

    model = tf.keras.models.load_model(model_path)

    # Evaluate
    print("\nEvaluating model...")

    test_loss, test_accuracy = model.evaluate(
        test_dataset,
        verbose=1
    )

    print(f"\nTest Accuracy: {test_accuracy * 100:.2f}%")
    print(f"Test Loss: {test_loss:.4f}")

    # Generate predictions
    print("\nGenerating predictions...")

    y_prob = model.predict(test_dataset, verbose=1)
    y_pred = np.argmax(y_prob, axis=1)

    # Classification report
    report = classification_report(
        y_true,
        y_pred,
        labels=np.arange(len(class_names)),
        target_names=class_names,
        digits=4,
        zero_division=0
    )

    print("\nCLASSIFICATION REPORT")
    print(report)

    # Save classification report
    report_path = REPORTS_DIR / f"{prefix}_classification_report.txt"

    with open(report_path, "w", encoding="utf-8") as file:
        file.write(report)

    # Confusion matrix
    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=np.arange(len(class_names))
    )

    plt.figure(figsize=(16, 13))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names
    )

    plt.title(f"{model_name} Confusion Matrix")
    plt.xlabel("Predicted Label")
    plt.ylabel("Actual Label")
    plt.xticks(rotation=90)
    plt.yticks(rotation=0)
    plt.tight_layout()

    matrix_path = REPORTS_DIR / f"{prefix}_confusion_matrix.png"

    plt.savefig(
        matrix_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    # Save metrics
    comparison_results.append({
        "model": model_name,
        "accuracy": test_accuracy * 100,
        "loss": test_loss
    })

    print("\nSaved:")
    print(report_path)
    print(matrix_path)

    del model


# --------------------------------------------------
# MODEL COMPARISON
# --------------------------------------------------

print("\n" + "=" * 60)
print("MOBILENETV2 MODEL COMPARISON")
print("=" * 60)

comparison_text = "MOBILENETV2 MODEL COMPARISON\n\n"

for result in comparison_results:

    line = (
        f"{result['model']}: "
        f"Accuracy = {result['accuracy']:.2f}%, "
        f"Loss = {result['loss']:.4f}"
    )

    print(line)
    comparison_text += line + "\n"

if len(comparison_results) == 2:

    accuracy_difference = (
        comparison_results[1]["accuracy"]
        - comparison_results[0]["accuracy"]
    )

    comparison_text += (
        f"\nAccuracy difference (Augmented - Original): "
        f"{accuracy_difference:+.2f} percentage points\n"
    )

    print(
        f"\nAccuracy difference (Augmented - Original): "
        f"{accuracy_difference:+.2f} percentage points"
    )

    if accuracy_difference > 0:
        print("\nAugmented model achieved higher accuracy.")
    elif accuracy_difference < 0:
        print("\nOriginal model achieved higher accuracy.")
    else:
        print("\nBoth models achieved equal accuracy.")

else:
    print("\nBoth model evaluations were not completed.")

# Save comparison
with open(
    REPORTS_DIR / "mobilenet_model_comparison.txt",
    "w",
    encoding="utf-8"
) as file:
    file.write(comparison_text)


# --------------------------------------------------
# COMPLETION
# --------------------------------------------------

print("\nEvaluation completed successfully!")
print("All reports saved in the reports folder.")
