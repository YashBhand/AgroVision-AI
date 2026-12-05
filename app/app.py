
import streamlit as st
import tensorflow as tf
import numpy as np
import json
import hashlib
import html
import sys

from pathlib import Path
from PIL import Image, ImageOps
from datetime import datetime

# --------------------------------------------------
# PROJECT PATH AND IMPORTS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.gradcam import generate_gradcam, create_gradcam_overlay


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="AgroVision AI",
    page_icon="🌱",
    layout="wide",
    initial_sidebar_state="expanded"
)


# --------------------------------------------------
# CUSTOM CSS
# --------------------------------------------------

st.markdown("""
<style>
.main .block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
    max-width: 1200px;
}

.metric-card {
    background: rgba(40, 150, 80, 0.08);
    border: 1px solid rgba(40, 150, 80, 0.2);
    border-radius: 12px;
    padding: 18px;
    text-align: center;
    margin-bottom: 12px;
}

.metric-value {
    font-size: 28px;
    font-weight: 700;
    color: #239653;
}

.metric-label {
    font-size: 14px;
    opacity: 0.8;
}

.info-card {
    background: rgba(40, 150, 80, 0.07);
    border-left: 4px solid #239653;
    padding: 16px;
    border-radius: 8px;
    margin: 12px 0;
}

.result-card {
    background: rgba(40, 150, 80, 0.08);
    border: 1px solid rgba(40, 150, 80, 0.25);
    border-radius: 12px;
    padding: 22px;
    margin: 12px 0;
}

.warning-card {
    background: rgba(255, 170, 0, 0.10);
    border-left: 4px solid #e6a700;
    border-radius: 8px;
    padding: 16px;
    margin: 12px 0;
}

.low-confidence-card {
    background: rgba(220, 70, 70, 0.08);
    border-left: 4px solid #dc4646;
    border-radius: 8px;
    padding: 16px;
    margin: 12px 0;
}

.success-card {
    background: rgba(40, 150, 80, 0.08);
    border-left: 4px solid #239653;
    border-radius: 8px;
    padding: 16px;
    margin: 12px 0;
}

.stProgress > div > div > div > div {
    background-color: #239653;
}

div[data-testid="stMetricValue"] {
    color: #239653;
}
</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# MODEL AND CLASS LOADING
# --------------------------------------------------

@st.cache_resource
def load_model():

    model_path = PROJECT_ROOT / "models" / "best_mobilenet_model.keras"

    if not model_path.exists():
        raise FileNotFoundError(
            "Model file not found: models/best_mobilenet_model.keras"
        )

    return tf.keras.models.load_model(model_path)


@st.cache_data
def load_class_names():

    class_path = PROJECT_ROOT / "models" / "class_names.json"

    if not class_path.exists():
        raise FileNotFoundError(
            "Class names file not found: models/class_names.json"
        )

    with open(class_path, "r", encoding="utf-8") as file:
        return json.load(file)


try:

    model = load_model()
    class_names = load_class_names()

    if model.output_shape[-1] != len(class_names):

        st.error(
            "Model output classes do not match class_names.json. "
            "Please check the saved model and class names."
        )

        st.stop()

except Exception as error:

    st.error(f"Unable to load the model: {error}")
    st.stop()


# --------------------------------------------------
# DISEASE INFORMATION
# --------------------------------------------------

DISEASE_INFO = {

    "Pepper__bell___Bacterial_spot": {
        "name": "Bacterial Spot",
        "description": "A bacterial disease that causes small, dark, water-soaked spots on pepper leaves.",
        "guidance": "Remove severely infected leaves, avoid overhead watering, maintain good airflow, and use clean gardening tools."
    },

    "Pepper__bell___healthy": {
        "name": "Healthy Leaf",
        "description": "The model identifies this pepper leaf as belonging to the healthy category.",
        "guidance": "Continue regular watering, balanced nutrition, and routine monitoring for early signs of disease."
    },

    "Potato___Early_blight": {
        "name": "Early Blight",
        "description": "A fungal disease that often causes brown spots with concentric rings on potato leaves.",
        "guidance": "Remove infected leaves, improve airflow, avoid wetting foliage, and follow locally recommended disease-management practices."
    },

    "Potato___Late_blight": {
        "name": "Late Blight",
        "description": "A serious potato disease that can cause dark, water-soaked lesions on leaves and rapidly spread in cool, wet conditions.",
        "guidance": "Remove affected plant material, avoid overhead irrigation, monitor nearby plants, and consult an agricultural expert promptly."
    },

    "Potato___healthy": {
        "name": "Healthy Leaf",
        "description": "The model identifies this potato leaf as belonging to the healthy category.",
        "guidance": "Maintain balanced watering and nutrition, and inspect plants regularly for changes."
    },

    "Tomato__Target_Spot": {
        "name": "Target Spot",
        "description": "A fungal disease that can produce brown circular lesions with visible concentric patterns.",
        "guidance": "Remove affected leaves, improve air circulation, avoid excessive leaf moisture, and monitor the plant regularly."
    },

    "Tomato__Tomato_mosaic_virus": {
        "name": "Tomato Mosaic Virus",
        "description": "A viral disease that may cause mottled leaf patterns, discoloration, and distorted plant growth.",
        "guidance": "Remove infected plants when confirmed, sanitize tools, wash hands after handling plants, and control possible sources of transmission."
    },

    "Tomato__Tomato_YellowLeaf__Curl_Virus": {
        "name": "Tomato Yellow Leaf Curl Virus",
        "description": "A viral disease associated with yellowing, upward curling leaves, and stunted plant growth.",
        "guidance": "Monitor whitefly populations, remove confirmed infected plants, control weeds, and seek local agricultural guidance."
    },

    "Tomato_Bacterial_spot": {
        "name": "Bacterial Spot",
        "description": "A bacterial disease that causes dark spots on tomato leaves and may affect stems and fruits.",
        "guidance": "Remove infected plant material, avoid overhead watering, maintain airflow, and disinfect gardening tools."
    },

    "Tomato_Early_blight": {
        "name": "Early Blight",
        "description": "A fungal disease that often causes brown spots with concentric rings on tomato leaves.",
        "guidance": "Remove infected leaves, improve airflow, avoid wetting foliage, and follow locally recommended disease-management practices."
    },

    "Tomato_healthy": {
        "name": "Healthy Leaf",
        "description": "The model identifies this tomato leaf as belonging to the healthy category.",
        "guidance": "Continue regular watering, balanced fertilization, and routine inspection for early signs of disease."
    },

    "Tomato_Late_blight": {
        "name": "Late Blight",
        "description": "A serious tomato disease that can cause dark lesions on leaves and spread quickly in favorable conditions.",
        "guidance": "Remove affected plant material, avoid overhead watering, monitor nearby plants, and consult an agricultural expert."
    },

    "Tomato_Leaf_Mold": {
        "name": "Leaf Mold",
        "description": "A fungal disease that commonly causes yellow patches on upper leaf surfaces and mold growth underneath.",
        "guidance": "Improve ventilation, reduce leaf moisture, remove affected leaves, and avoid overcrowding plants."
    },

    "Tomato_Septoria_leaf_spot": {
        "name": "Septoria Leaf Spot",
        "description": "A fungal disease that causes small circular spots with dark borders and lighter centers on tomato leaves.",
        "guidance": "Remove infected lower leaves, avoid splashing water onto foliage, maintain spacing, and keep the growing area clean."
    },

    "Tomato_Spider_mites_Two_spotted_spider_mite": {
        "name": "Spider Mites",
        "description": "Tiny pests that feed on leaves and may cause yellow speckling, discoloration, and fine webbing.",
        "guidance": "Inspect the undersides of leaves, remove heavily affected foliage, reduce dust, and seek locally suitable pest-management advice."
    }
}


# --------------------------------------------------
# PLANT AND DISEASE LABEL HELPERS
# --------------------------------------------------

def get_disease_info(class_name):

    return DISEASE_INFO.get(
        class_name,
        {
            "name": class_name.replace("_", " ").replace("__", " "),
            "description": "No detailed information is currently available for this category.",
            "guidance": "Monitor the plant carefully and consult a local agricultural expert for further assessment."
        }
    )


def get_plant_name(class_name):

    if class_name.startswith("Potato"):
        return "Potato"

    elif class_name.startswith("Tomato"):
        return "Tomato"

    elif class_name.startswith("Pepper"):
        return "Pepper"

    return "Unknown Plant"


def format_prediction_label(class_name):

    plant_name = get_plant_name(class_name)
    disease_name = get_disease_info(class_name)["name"]

    return f"{plant_name} — {disease_name}"


# --------------------------------------------------
# CONFIDENCE LEVEL
# --------------------------------------------------

def get_confidence_level(confidence):

    if confidence >= 80:

        return {
            "label": "Higher Model Confidence",
            "message": (
                "The model shows higher confidence in this prediction. "
                "However, this result is not a confirmed plant diagnosis."
            ),
            "type": "success"
        }

    elif confidence >= 60:

        return {
            "label": "Moderate Model Confidence",
            "message": (
                "The model shows moderate confidence. Consider uploading "
                "a clearer image with the affected leaf visible from "
                "a different angle."
            ),
            "type": "warning"
        }

    else:

        return {
            "label": "Low Model Confidence",
            "message": (
                "The model is uncertain about this prediction. Try "
                "uploading a clearer, well-lit image with the leaf "
                "in focus. You can also try another angle."
            ),
            "type": "low"
        }


# --------------------------------------------------
# SESSION STATE
# --------------------------------------------------

if "history" not in st.session_state:
    st.session_state.history = []

if "latest_result" not in st.session_state:
    st.session_state.latest_result = None

if "uploaded_image_id" not in st.session_state:
    st.session_state.uploaded_image_id = None


# --------------------------------------------------
# NAVIGATION CALLBACK
# --------------------------------------------------

def go_to_detection():

    st.session_state.page = "Disease Detection"


# --------------------------------------------------
# SIDEBAR NAVIGATION
# --------------------------------------------------

with st.sidebar:

    st.markdown("# 🌱 AgroVision AI")

    st.caption("AI-Powered Plant Disease Detection")

    st.divider()

    page = st.radio(
        "Navigation",
        [
            "Dashboard",
            "Disease Detection",
            "Prediction History",
            "About Project"
        ],
        key="page"
    )

    st.divider()

    st.markdown("### Model Information")

    st.write("**Architecture:** MobileNetV2")
    st.write("**Classes:** 15")
    st.write("**Test Accuracy:** 91.38%")

    st.caption("Educational plant disease prediction system.")


# --------------------------------------------------
# DASHBOARD
# --------------------------------------------------

if page == "Dashboard":

    st.title("🌱 AgroVision AI")

    st.subheader("AI-Powered Plant Disease Detection")

    st.markdown("""
    Upload a plant leaf image to get an AI-generated disease prediction
    and general management guidance.

    This tool provides an educational prediction, not a confirmed
    agricultural diagnosis.
    """)

    st.divider()

    col1, col2, col3 = st.columns(3)

    with col1:

        st.markdown("""
        <div class="metric-card">
            <div class="metric-value">15</div>
            <div class="metric-label">Plant Disease Classes</div>
        </div>
        """, unsafe_allow_html=True)

    with col2:

        st.markdown("""
        <div class="metric-card">
            <div class="metric-value">91.38%</div>
            <div class="metric-label">Test Accuracy</div>
        </div>
        """, unsafe_allow_html=True)

    with col3:

        st.markdown("""
        <div class="metric-card">
            <div class="metric-value">MobileNetV2</div>
            <div class="metric-label">Deep Learning Model</div>
        </div>
        """, unsafe_allow_html=True)

    st.divider()

    st.subheader("✨ Key Features")

    feature1, feature2 = st.columns(2)

    with feature1:

        st.markdown("""
        <div class="info-card">
            <h4>🔍 Plant Disease Detection</h4>
            Upload a leaf image and receive an AI-generated prediction.
        </div>
        """, unsafe_allow_html=True)

        st.markdown("""
        <div class="info-card">
            <h4>📊 Prediction Confidence</h4>
            View the model's confidence score and top predictions.
        </div>
        """, unsafe_allow_html=True)

        st.markdown("""
        <div class="info-card">
            <h4>🧠 Explainable AI</h4>
            Visualize image regions that influenced the model's prediction.
        </div>
        """, unsafe_allow_html=True)

    with feature2:

        st.markdown("""
        <div class="info-card">
            <h4>📖 Disease Information</h4>
            Explore general information about predicted plant conditions.
        </div>
        """, unsafe_allow_html=True)

        st.markdown("""
        <div class="info-card">
            <h4>📜 Prediction History</h4>
            Review predictions made during the current app session.
        </div>
        """, unsafe_allow_html=True)

    st.divider()

    st.subheader("🚀 Get Started")

    st.write(
        "Upload a clear plant leaf image to begin the disease detection process."
    )

    st.button(
        "Start Disease Detection",
        type="primary",
        on_click=go_to_detection
    )


# --------------------------------------------------
# DISEASE DETECTION
# --------------------------------------------------

elif page == "Disease Detection":

    st.title("🔍 Plant Disease Detection")

    st.write(
        "Upload a clear image of a plant leaf to analyze its condition."
    )

    st.markdown("""
    **Image guidelines:**
    - Use a clear, focused leaf image.
    - Ensure sufficient lighting.
    - Keep the leaf visible in the image.
    - Avoid blurry or heavily obstructed images.
    """)

    uploaded_file = st.file_uploader(
        "Choose a plant leaf image",
        type=["jpg", "jpeg", "png"],
        help="Upload a JPG, JPEG, or PNG image."
    )

    if uploaded_file is not None:

        image_bytes = uploaded_file.getvalue()

        image_id = hashlib.md5(image_bytes).hexdigest()

        if image_id != st.session_state.uploaded_image_id:

            st.session_state.latest_result = None
            st.session_state.uploaded_image_id = image_id

        try:

            image = Image.open(uploaded_file)
            image = ImageOps.exif_transpose(image).convert("RGB")

            col1, col2 = st.columns([1, 1])

            with col1:

                st.subheader("Uploaded Plant Image")

                st.image(
                    image,
                    caption=uploaded_file.name,
                    use_container_width=True
                )

            with col2:

                st.subheader("Image Details")

                st.write(f"**File name:** {uploaded_file.name}")

                st.write(
                    f"**Image dimensions:** {image.size[0]} × {image.size[1]}"
                )

                st.write("**Status:** Image uploaded successfully")

            st.divider()

            if st.button(
                "🔬 Analyze Plant Image",
                type="primary",
                use_container_width=True
            ):

                with st.spinner(
                    "Analyzing the plant image and generating Grad-CAM..."
                ):

                    # IMAGE PREPROCESSING

                    resized_image = image.resize((224, 224))

                    image_array = np.array(
                        resized_image,
                        dtype=np.float32
                    )

                    image_array = image_array / 255.0

                    image_array = np.expand_dims(
                        image_array,
                        axis=0
                    )

                    # MODEL PREDICTION

                    predictions = model.predict(
                        image_array,
                        verbose=0
                    )[0]

                    predicted_index = int(np.argmax(predictions))

                    confidence = (
                        float(predictions[predicted_index]) * 100
                    )

                    predicted_class = class_names[predicted_index]

                    disease_info = get_disease_info(predicted_class)

                    plant_name = get_plant_name(predicted_class)

                    display_name = format_prediction_label(
                        predicted_class
                    )

                    # GRAD-CAM GENERATION

                    heatmap = generate_gradcam(
                        model,
                        image_array
                    )

                    gradcam_overlay = create_gradcam_overlay(
                        image,
                        heatmap
                    )

                    # TOP 3 PREDICTIONS

                    top_indices = np.argsort(
                        predictions
                    )[::-1][:3]

                    top_predictions = []

                    for index in top_indices:

                        current_class = class_names[index]

                        current_info = get_disease_info(
                            current_class
                        )

                        top_predictions.append({

                            "class": current_class,

                            "plant_name": get_plant_name(
                                current_class
                            ),

                            "name": current_info["name"],

                            "display_name": format_prediction_label(
                                current_class
                            ),

                            "confidence": (
                                float(predictions[index]) * 100
                            )
                        })

                    # SAVE RESULT

                    result = {

                        "filename": uploaded_file.name,

                        "date": datetime.now().strftime(
                            "%d-%m-%Y %H:%M"
                        ),

                        "predicted_class": predicted_class,

                        "plant_name": plant_name,

                        "disease_name": disease_info["name"],

                        "display_name": display_name,

                        "confidence": confidence,

                        "description": disease_info["description"],

                        "guidance": disease_info["guidance"],

                        "top_predictions": top_predictions,

                        "gradcam_heatmap": heatmap,

                        "gradcam_overlay": gradcam_overlay
                    }

                    st.session_state.latest_result = result

                    st.session_state.history.insert(
                        0,
                        result
                    )

            # DISPLAY PREDICTION RESULTS

            if st.session_state.latest_result is not None:

                result = st.session_state.latest_result

                st.divider()

                st.subheader("🌱 Predicted Plant Category")

                st.markdown(
                    f"## {html.escape(result['display_name'])}"
                )

                st.caption(
                    f"Plant: {result['plant_name']} | "
                    f"Condition: {result['disease_name']}"
                )

                confidence = result["confidence"]

                confidence_info = get_confidence_level(
                    confidence
                )

                st.markdown("### Prediction Confidence")

                st.progress(
                    min(max(confidence / 100, 0.0), 1.0)
                )

                st.metric(
                    "Model Confidence",
                    f"{confidence:.2f}%"
                )

                if confidence_info["type"] == "success":

                    st.markdown(
                        f"""
                        <div class="success-card">
                            <h4>✅ {confidence_info['label']}</h4>
                            <p>{confidence_info['message']}</p>
                        </div>
                        """,
                        unsafe_allow_html=True
                    )

                elif confidence_info["type"] == "warning":

                    st.markdown(
                        f"""
                        <div class="warning-card">
                            <h4>⚠️ {confidence_info['label']}</h4>
                            <p>{confidence_info['message']}</p>
                        </div>
                        """,
                        unsafe_allow_html=True
                    )

                else:

                    st.markdown(
                        f"""
                        <div class="low-confidence-card">
                            <h4>⚠️ {confidence_info['label']}</h4>
                            <p>{confidence_info['message']}</p>
                        </div>
                        """,
                        unsafe_allow_html=True
                    )

                st.divider()

                st.markdown("### Detected Category")

                st.success(result["display_name"])

                st.markdown("### 📖 About This Condition")

                st.write(result["description"])

                st.markdown("### 💡 General Management Guidance")

                st.write(result["guidance"])

                # EXPLAINABLE AI - GRAD-CAM

                st.divider()

                st.subheader("🧠 Explainable AI — Grad-CAM")

                st.write(
                    "Grad-CAM creates a visual explanation showing "
                    "which image regions contributed positively to "
                    "the model's selected prediction."
                )

                gradcam_col1, gradcam_col2 = st.columns(2)

                with gradcam_col1:

                    st.markdown("**Original Leaf Image**")

                    st.image(
                        image,
                        use_container_width=True
                    )

                with gradcam_col2:

                    st.markdown("**Grad-CAM Heatmap Overlay**")

                    st.image(
                        result["gradcam_overlay"],
                        use_container_width=True
                    )

                with st.expander(
                    "🔎 View Grad-CAM Heatmap Separately"
                ):

                    st.image(
                        result["gradcam_heatmap"],
                        caption="Grad-CAM attention heatmap",
                        clamp=True,
                        use_container_width=True
                    )

                st.info(
                    "How to read this visualization: warmer colors "
                    "such as red and yellow represent stronger positive "
                    "contributions to the selected prediction. Cooler "
                    "colors represent weaker contributions. Grad-CAM "
                    "is an explanation aid, not proof that a region is "
                    "infected or that the prediction is correct."
                )

                # TOP 3 PREDICTIONS

                with st.expander("📊 View Top 3 Predictions"):

                    for index, prediction in enumerate(
                        result["top_predictions"],
                        start=1
                    ):

                        st.write(
                            f"**{index}. {prediction['display_name']}**"
                        )

                        st.progress(
                            min(
                                max(
                                    prediction["confidence"] / 100,
                                    0.0
                                ),
                                1.0
                            )
                        )

                        st.caption(
                            f"{prediction['confidence']:.2f}% model confidence"
                        )

                st.divider()

                st.caption(
                    f"Analyzed image: {result['filename']}"
                )

                st.caption(
                    f"Prediction date: {result['date']}"
                )

                st.info(
                    "This result is an AI-generated prediction for "
                    "educational purposes. Model confidence is not a "
                    "guarantee of diagnostic accuracy. Actual plant "
                    "conditions may differ. Consult a qualified "
                    "agricultural expert before taking treatment decisions."
                )

        except Exception as error:

            st.error(
                f"Error processing the uploaded image: {error}"
            )

    else:

        st.info(
            "Please upload a plant leaf image to begin analysis."
        )


# --------------------------------------------------
# PREDICTION HISTORY
# --------------------------------------------------

elif page == "Prediction History":

    st.title("📜 Prediction History")

    st.write(
        "View the predictions made during your current app session."
    )

    if len(st.session_state.history) > 0:

        st.write(
            f"**{len(st.session_state.history)} prediction(s) found**"
        )

        if st.button("🗑️ Clear Prediction History"):

            st.session_state.history = []

            st.session_state.latest_result = None

            st.success(
                "Prediction history cleared successfully."
            )

            st.rerun()

        st.divider()

        for index, result in enumerate(
            st.session_state.history,
            start=1
        ):

            # Fallback also supports results created before this update.
            display_name = result.get(
                "display_name",
                format_prediction_label(result["predicted_class"])
            )

            with st.expander(
                f"{index}. {display_name} — "
                f"{result['confidence']:.2f}%"
            ):

                st.write(f"**File:** {result['filename']}")

                st.write(f"**Date:** {result['date']}")

                st.write(
                    f"**Plant:** {result.get('plant_name', get_plant_name(result['predicted_class']))}"
                )

                st.write(
                    f"**Predicted Category:** {display_name}"
                )

                st.write(
                    f"**Model Confidence:** {result['confidence']:.2f}%"
                )

                confidence_info = get_confidence_level(
                    result["confidence"]
                )

                st.write(
                    f"**Confidence Level:** {confidence_info['label']}"
                )

                st.write(
                    f"**About:** {result['description']}"
                )


    else:

        st.info(
            "No predictions available in this session yet. "
            "Go to Disease Detection to analyze a plant image."
        )


# --------------------------------------------------
# ABOUT PROJECT
# --------------------------------------------------

elif page == "About Project":

    st.title("🌿 About AgroVision AI")

    st.markdown("""
    **AgroVision AI** is an AI-powered plant disease detection
    application that uses deep learning to analyze plant leaf images.

    The project aims to demonstrate how computer vision and
    machine learning can support early plant disease screening.
    """)

    st.divider()

    st.subheader("🎯 Project Objective")

    st.write("""
    The objective is to develop an image-based plant disease
    classification system that can identify selected plant leaf
    categories and provide general information about them.
    """)

    st.subheader("🧠 Model Information")

    st.write("**Model:** MobileNetV2")

    st.write("**Learning approach:** Transfer Learning")

    st.write("**Input image size:** 224 × 224 pixels")

    st.write("**Output classes:** 15")

    st.write("**Test accuracy:** 91.38%")

    st.write("""
    MobileNetV2 uses a pretrained convolutional neural network
    architecture. A custom classification layer was trained to
    recognize the plant categories in the dataset.
    """)

    st.divider()

    st.subheader("🧠 Explainable AI")

    st.write("""
    AgroVision AI uses Grad-CAM (Gradient-weighted Class Activation
    Mapping) to generate visual explanations of model predictions.

    The heatmap highlights image regions that contributed positively
    to the selected classification. These visualizations help users
    inspect model behavior but do not establish a confirmed diagnosis.
    """)

    st.divider()

    st.subheader("🗂️ Dataset")

    st.write("""
    The project uses the PlantVillage dataset for training,
    validation, and testing.

    The dataset contains images from 15 plant disease and healthy
    leaf categories covering pepper, potato, and tomato plants.
    """)

    st.divider()

    st.subheader("🛠️ Technology Stack")

    st.write("""
    Python | TensorFlow | Keras | MobileNetV2 | Grad-CAM |
    OpenCV | NumPy | Pandas | Scikit-learn | Matplotlib | Streamlit
    """)

    st.divider()

    st.subheader("⚠️ Important Disclaimer")

    st.warning("""
    AgroVision AI is an educational prototype. Its predictions are
    not confirmed agricultural diagnoses and should not be treated
    as a substitute for professional agricultural advice.

    The reported test accuracy comes from a held-out PlantVillage
    dataset split. Performance on real-world field images may differ
    due to lighting, backgrounds, camera quality, and other factors.
    """)
