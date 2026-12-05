\# 🌱 AgroVision AI

\### AI-Powered Plant Disease Detection Using Deep Learning



AgroVision AI is a deep-learning-based plant disease classification application that analyzes leaf images and predicts one of 15 selected plant health categories using MobileNetV2 transfer learning.



The application also provides prediction confidence, disease information, general management guidance, prediction history, and Grad-CAM visual explanations.



\*\*This is an educational prototype, not a substitute for professional agricultural diagnosis.\*\*



\---



\## 🚀 Key Features



\- \*\*Plant Disease Classification:\*\* Predicts 15 plant disease and healthy-leaf categories.

\- \*\*Deep Learning:\*\* Uses MobileNetV2 with transfer learning.

\- \*\*Prediction Confidence:\*\* Displays model confidence and top predictions.

\- \*\*Explainable AI:\*\* Generates Grad-CAM heatmaps to visualize regions contributing to predictions.

\- \*\*Disease Information:\*\* Provides general information and management guidance.

\- \*\*Prediction History:\*\* Keeps predictions during the current application session.

\- \*\*Interactive Dashboard:\*\* Built with Streamlit.



\## 🧠 Model Performance



The selected original MobileNetV2 model achieved the following results on the held-out PlantVillage test dataset:



| Metric | Result |

|---|---:|

| Test Accuracy | 91.38% |

| Macro Precision | 90.43% |

| Macro Recall | 91.35% |

| Macro F1-Score | 90.77% |

| Input Image Size | 224 × 224 |

| Number of Classes | 15 |



The original MobileNetV2 model was selected over the augmented experiment based on its higher test accuracy.



These results represent performance on the PlantVillage test split and do not guarantee equivalent performance on real-world photographs.



\## 🌿 Supported Plant Categories



The model supports 15 categories covering three plant types:



\*\*Pepper\*\*

\- Bacterial Spot

\- Healthy



\*\*Potato\*\*

\- Early Blight

\- Late Blight

\- Healthy



\*\*Tomato\*\*

\- Bacterial Spot

\- Early Blight

\- Late Blight

\- Leaf Mold

\- Septoria Leaf Spot

\- Spider Mites

\- Target Spot

\- Yellow Leaf Curl Virus

\- Mosaic Virus

\- Healthy



\## 🛠️ Technology Stack



\- Python 3.11

\- TensorFlow and Keras

\- MobileNetV2

\- Streamlit

\- OpenCV

\- NumPy

\- Pandas

\- Scikit-learn

\- Matplotlib and Seaborn

\- Grad-CAM



\## 📂 Project Structure



```text

AgroVision-AI/

│

├── app/

│   └── app.py

│

├── data/

│   └── PlantVillage/

│

├── models/

│   ├── best\_mobilenet\_model.keras

│   └── class\_names.json

│

├── notebooks/

│

├── reports/

│   ├── class\_distribution.png

│   ├── mobilenet\_classification\_report.txt

│   ├── mobilenet\_confusion\_matrix.png

│   └── mobilenet\_model\_comparison.txt

│

├── src/

│   ├── analyze\_dataset.py

│   ├── evaluate\_cnn.py

│   ├── evaluate\_mobilenet.py

│   ├── gradcam.py

│   ├── preprocess\_data.py

│   ├── train\_cnn.py

│   └── train\_mobilenet.py

│

├── .gitignore

├── README.md

└── requirements.txt

```



\## ⚙️ Installation and Setup



\### 1. Clone the repository



```bash

git clone https://github.com/YashBhand/AgroVision-AI.git

cd AgroVision-AI

```



\### 2. Create a virtual environment



```bash

python -m venv venv

```



\### 3. Activate the environment



\*\*Windows:\*\*



```bash

venv\\Scripts\\activate

```



\### 4. Install dependencies



```bash

pip install -r requirements.txt

```



\### 5. Download the dataset



The project uses the PlantVillage dataset.



Dataset source:



https://www.kaggle.com/datasets/emmarex/plantdisease



For training and evaluation, extract the dataset so that the class folders are available under:



```text

data/PlantVillage/PlantVillage/

```



The dataset is not included in this GitHub repository.



\### 6. Run the application



```bash

streamlit run app/app.py

```



Open the local application at:



```text

http://localhost:8501

```



The selected trained model and class names are included in the repository, so the application does not need to retrain the model to make predictions.



\## 📊 Model Evaluation Reports



The `reports/` directory contains:



\- MobileNetV2 classification report

\- MobileNetV2 confusion matrix

\- CNN classification report

\- CNN confusion matrix

\- Model comparison results

\- Dataset class distribution visualization



\## 🧠 Explainable AI — Grad-CAM



Grad-CAM (Gradient-weighted Class Activation Mapping) generates heatmaps that highlight image regions contributing positively to the selected prediction.



These visualizations help inspect model behavior but do not prove that a highlighted region is infected.



\## ⚠️ Limitations and Disclaimer



\- The model is trained on PlantVillage images.

\- Only 15 predefined categories are supported.

\- Predictions on unfamiliar plants may be incorrect.

\- Real-world photographs may differ from training images in lighting, background, image quality, and leaf orientation.

\- Confidence scores are not guarantees of prediction correctness.

\- Management guidance is general educational information.



Always consult a qualified agricultural expert before making treatment decisions.



\## 👨‍💻 Author



\*\*Yash Bhand\*\*



GitHub: https://github.com/YashBhand



\---



⭐ If you find this project interesting, consider giving the repository a star!

