
import json
from pathlib import Path

import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score
)

from src.preprocess_data import prepare_dataset


def evaluate_model():
    print("\n========== CNN MODEL EVALUATION ==========\n")

    model_path = Path("models/best_cnn_model.keras")

    if not model_path.exists():
        raise FileNotFoundError("Trained CNN model not found!")

    # Load the saved model
    model = tf.keras.models.load_model(model_path)

    # Load test dataset
    _, _, test_dataset, class_names = prepare_dataset()

    # Get actual labels
    y_true = np.concatenate([
        labels.numpy() for _, labels in test_dataset
    ])

    # Generate predictions
    predictions = model.predict(test_dataset)
    y_pred = np.argmax(predictions, axis=1)

    # Calculate accuracy
    accuracy = accuracy_score(y_true, y_pred)

    print(f"\nTest Accuracy: {accuracy * 100:.2f}%")

    # Classification report
    report = classification_report(
        y_true,
        y_pred,
        target_names=class_names,
        zero_division=0
    )

    print("\nClassification Report:\n")
    print(report)

    # Save report
    Path("reports").mkdir(exist_ok=True)

    with open("reports/cnn_classification_report.txt", "w") as file:
        file.write(f"Test Accuracy: {accuracy * 100:.2f}%\n\n")
        file.write(report)

    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred)

    plt.figure(figsize=(16, 13))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names
    )

    plt.title("AgroVision AI - CNN Confusion Matrix")
    plt.xlabel("Predicted Category")
    plt.ylabel("Actual Category")
    plt.xticks(rotation=90)
    plt.yticks(rotation=0)
    plt.tight_layout()

    plt.savefig("reports/cnn_confusion_matrix.png")
    plt.close()

    print("\nEvaluation files saved:")
    print("reports/cnn_classification_report.txt")
    print("reports/cnn_confusion_matrix.png")


if __name__ == "__main__":
    evaluate_model()
