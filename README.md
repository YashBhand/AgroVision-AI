# 🌱 AgroVision AI

### AI-Powered Plant Disease Detection Using Deep Learning

AgroVision AI is an AI-powered plant disease detection application that analyzes plant leaf images and predicts their health category using **MobileNetV2 Transfer Learning**.

The application provides disease predictions, confidence scores, disease information, general management guidance, prediction history, and visual explanations using **Grad-CAM**.

🌐 **Live Application:** https://agrovision-ai-yash.streamlit.app

📂 **GitHub Repository:** https://github.com/YashBhand/AgroVision-AI

> **Disclaimer:** This project is an educational prototype. Its predictions are not a substitute for professional agricultural diagnosis.

---

## 🚀 Key Features

- **Plant Disease Classification:** Identifies 15 plant health categories across Pepper, Potato, and Tomato.
- **Deep Learning:** Uses a pretrained MobileNetV2 model with transfer learning.
- **Prediction Confidence:** Displays prediction confidence and the top three predictions.
- **Explainable AI:** Uses Grad-CAM heatmaps to visualize image regions contributing to predictions.
- **Disease Information:** Provides general information about predicted conditions.
- **Management Guidance:** Displays general educational management recommendations.
- **Prediction History:** Maintains prediction history during the current application session.
- **Interactive Dashboard:** Provides an easy-to-use Streamlit interface.

---

## 🖥️ Application Screenshots

### 1. Dashboard

![AgroVision AI Dashboard](screenshots/dashboard.png)

### 2. Disease Detection

![Disease Detection](screenshots/disease_detection.png)

### 3. Prediction Result

![Prediction Result](screenshots/prediction_result.png)

### 4. Grad-CAM Visualization

![Grad-CAM Visualization](screenshots/gradcam.png)

---

## 🧠 Model Performance

The selected original MobileNetV2 model was evaluated on a held-out PlantVillage test dataset.

| Evaluation Metric | Result |
|---|---:|
| Test Accuracy | **91.38%** |
| Macro Precision | 90.43% |
| Macro Recall | 91.35% |
| Macro F1-Score | 90.77% |
| Input Image Size | 224 × 224 |
| Number of Classes | 15 |

The original MobileNetV2 model was selected over the augmented training experiment because it achieved higher test accuracy.

**Important:** These metrics represent performance on the PlantVillage test split. They do not guarantee equivalent performance on real-world plant photographs.

---

## 🌿 Supported Plant Categories

The model supports 15 categories across three plant types.

### Pepper
- Bacterial Spot
- Healthy

### Potato
- Early Blight
- Late Blight
- Healthy

### Tomato
- Bacterial Spot
- Early Blight
- Late Blight
- Leaf Mold
- Septoria Leaf Spot
- Spider Mites
- Target Spot
- Yellow Leaf Curl Virus
- Mosaic Virus
- Healthy

---

## 🛠️ Technology Stack

| Technology | Purpose |
|---|---|
| Python 3.11 | Main programming language |
| TensorFlow / Keras | Deep learning framework |
| MobileNetV2 | Transfer learning model |
| Streamlit | Interactive web application |
| OpenCV | Image processing |
| NumPy | Numerical operations |
| Pandas | Data handling |
| Scikit-learn | Model evaluation |
| Matplotlib / Seaborn | Data visualization |
| Grad-CAM | Model explainability |
| Git / GitHub | Version control and source code hosting |
| Streamlit Community Cloud | Application deployment |

---

## 📂 Project Structure

```text
AgroVision-AI/
│
├── app/
│   └── app.py
│
├── models/
│   ├── best_mobilenet_model.keras
│   └── class_names.json
│
├── reports/
│   ├── class_distribution.png
│   ├── mobilenet_classification_report.txt
│   ├── mobilenet_confusion_matrix.png
│   ├── mobilenet_model_comparison.txt
│   ├── cnn_classification_report.txt
│   ├── cnn_confusion_matrix.png
│   ├── mobilenet_augmented_classification_report.txt
│   └── mobilenet_augmented_confusion_matrix.png
│
├── screenshots/
│   ├── dashboard.png
│   ├── disease_detection.png
│   ├── prediction_result.png
│   └── gradcam.png
│
├── src/
│   ├── analyze_dataset.py
│   ├── evaluate_cnn.py
│   ├── evaluate_mobilenet.py
│   ├── gradcam.py
│   ├── preprocess_data.py
│   ├── train_cnn.py
│   └── train_mobilenet.py
│
├── .gitignore
├── README.md
└── requirements.txt
```

The PlantVillage dataset and virtual environment are excluded from the GitHub repository to avoid uploading large files.

---

## ⚙️ Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/YashBhand/AgroVision-AI.git
cd AgroVision-AI
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

### 3. Activate the environment

**Windows:**

```bash
venv\Scripts\activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Download the dataset

This project uses the PlantVillage dataset.

**Dataset source:**  
https://www.kaggle.com/datasets/emmarex/plantdisease

For training and evaluation, extract the dataset so that the class folders are available under:

```text
data/PlantVillage/PlantVillage/
```

The dataset is not included in this repository.

### 6. Run the application

```bash
streamlit run app/app.py
```

Open the application in your browser:

```text
http://localhost:8501
```

The trained MobileNetV2 model and class names are already included in the repository. Therefore, the application does not need to retrain the model to make predictions.

---

## 📊 Model Evaluation Reports

The `reports/` directory contains evaluation results and visualizations, including:

- CNN classification report
- CNN confusion matrix
- MobileNetV2 classification report
- MobileNetV2 confusion matrix
- Augmented MobileNetV2 evaluation results
- Model comparison results
- Dataset class distribution visualization

These reports provide insights into model performance across the supported plant categories.

---

## 🧠 Explainable AI — Grad-CAM

AgroVision AI integrates **Gradient-weighted Class Activation Mapping (Grad-CAM)** to provide visual explanations of model predictions.

Grad-CAM generates heatmaps that highlight image regions contributing positively to the selected prediction.

This feature helps users inspect model behavior. However, highlighted regions do not prove that a particular area is infected or that the prediction is correct.

---

## ⚠️ Limitations and Disclaimer

- The model is trained using PlantVillage images.
- Only 15 predefined plant health categories are supported.
- Predictions on unfamiliar plant species may be incorrect.
- Real-world photographs may differ from training images in lighting, background, image quality, and leaf orientation.
- Confidence scores do not guarantee prediction correctness.
- Management guidance is general educational information.
- The application is not a replacement for professional agricultural diagnosis.

Always consult a qualified agricultural expert before making treatment decisions.

---

## 👨‍💻 Author

**Yash Bhand**

GitHub: https://github.com/YashBhand

---

⭐ If you find this project interesting, consider giving the repository a star!