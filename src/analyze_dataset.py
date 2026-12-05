
import os
from pathlib import Path
from collections import Counter

import matplotlib.pyplot as plt
from PIL import Image

# Dataset location
DATASET_DIR = Path("data/PlantVillage/PlantVillage")

def analyze_dataset():
    if not DATASET_DIR.exists():
        print("Error: Dataset folder not found!")
        return

    class_counts = {}
    image_extensions = {".jpg", ".jpeg", ".png"}

    print("\n========== AGROVISION AI DATASET ANALYSIS ==========\n")

    for class_folder in sorted(DATASET_DIR.iterdir()):
        if not class_folder.is_dir():
            continue

        images = [
            file for file in class_folder.iterdir()
            if file.suffix.lower() in image_extensions
        ]

        class_counts[class_folder.name] = len(images)

        print(f"{class_folder.name}: {len(images)} images")

    total_images = sum(class_counts.values())

    print("\n----------------------------------------------------")
    print(f"Total categories: {len(class_counts)}")
    print(f"Total images: {total_images}")
    print("----------------------------------------------------")

    # Inspect a sample image
    for class_folder in sorted(DATASET_DIR.iterdir()):
        if class_folder.is_dir():
            sample_images = [
                file for file in class_folder.iterdir()
                if file.suffix.lower() in image_extensions
            ]

            if sample_images:
                with Image.open(sample_images[0]) as img:
                    print("\nSample image:", sample_images[0].name)
                    print("Image dimensions:", img.size)
                    print("Image format:", img.format)
                break

    # Plot category distribution
    plt.figure(figsize=(14, 7))
    plt.bar(
        class_counts.keys(),
        class_counts.values()
    )

    plt.title("PlantVillage Dataset Class Distribution")
    plt.xlabel("Plant Disease Categories")
    plt.ylabel("Number of Images")
    plt.xticks(rotation=90)
    plt.tight_layout()

    os.makedirs("reports", exist_ok=True)
    plt.savefig("reports/class_distribution.png")

    print("\nChart saved to reports/class_distribution.png")

if __name__ == "__main__":
    analyze_dataset()
