import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

from lime import lime_image
from skimage.segmentation import mark_boundaries


# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="DR-XAI",
    page_icon="🩺",
    layout="wide"
)


# ==========================================
# WEBSITE DESIGN
# ==========================================

st.markdown("""
<style>

.main-title {
    font-size: 42px;
    font-weight: bold;
    text-align: center;
}

.subtitle {
    text-align: center;
    font-size: 20px;
}

.result-box {
    padding: 18px;
    border-radius: 12px;
    border: 1px solid #d9d9d9;
    background-color: #f7f9fc;
    margin-top: 15px;
    margin-bottom: 20px;
}

.result-title {
    font-size: 20px;
    font-weight: bold;
    margin-bottom: 10px;
}

.result-text {
    font-size: 16px;
    line-height: 1.6;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# LOAD MODEL
# ==========================================

model = tf.keras.models.load_model("dr_model.keras")

classes = [
    "No DR",
    "Mild DR",
    "Moderate DR",
    "Severe DR",
    "Proliferative DR"
]


# ==========================================
# SIDEBAR
# ==========================================

with st.sidebar:

    st.header("🩺 DR-XAI")

    st.write(
        "Diabetic Retinopathy "
        "Explainable AI"
    )

    st.divider()

    st.subheader("📌 About Project")

    st.write(
        "DR-XAI is an AI-based system designed "
        "to classify diabetic retinopathy from "
        "retinal images and provide an explanation "
        "for the model prediction."
    )

    st.subheader("🗂️ Dataset")

    st.write(
        "RetinaMNIST dataset"
    )

    st.subheader("🤖 AI Model")

    st.write(
        "Convolutional Neural Network (CNN)"
    )

    st.subheader("🧠 Explainability")

    st.write(
        "LIME (Local Interpretable Model-agnostic "
        "Explanations)"
    )

    st.divider()

    st.subheader("⚙️ Technologies")

    st.write("• Python")
    st.write("• TensorFlow / CNN")
    st.write("• RetinaMNIST Dataset")
    st.write("• LIME Explainable AI")
    st.write("• Streamlit")

    st.divider()

    st.info(
        "⚠️ This application is for educational "
        "and research purposes only."
    )


# ==========================================
# MAIN TITLE
# ==========================================

st.markdown(
    '<div class="main-title">🩺 DR-XAI</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">Diabetic Retinopathy Explainable AI</div>',
    unsafe_allow_html=True
)


# ==========================================
# HOW DR-XAI WORKS
# ==========================================

st.subheader("🔄 How DR-XAI Works")

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.markdown("### 1️⃣")
    st.write("Upload Retinal Image")

with col2:
    st.markdown("### 2️⃣")
    st.write("CNN Prediction")

with col3:
    st.markdown("### 3️⃣")
    st.write("Probability Analysis")

with col4:
    st.markdown("### 4️⃣")
    st.write("LIME Explanation")


# ==========================================
# DISCLAIMER
# ==========================================

st.subheader("⚠️ Disclaimer")

st.write(
    "This application is developed for academic "
    "and research purposes only. It should not be "
    "used as a substitute for professional medical "
    "diagnosis."
)


# ==========================================
# DESCRIPTION
# ==========================================

st.write(
    "Upload a retinal image to obtain an AI-based "
    "diabetic retinopathy prediction and explanation."
)

st.warning(
    "⚠️ This is a student/research prototype and "
    "not a medical diagnostic tool."
)


# ==========================================
# UPLOAD IMAGE
# ==========================================

uploaded_file = st.file_uploader(
    "📤 Upload a retinal image",
    type=["jpg", "jpeg", "png"]
)


# ==========================================
# RESET BUTTON
# ==========================================

if st.button("🔄 Reset"):
    st.rerun()


# ==========================================
# PREDICTION
# ==========================================

if uploaded_file is not None:

    # --------------------------------------
    # Open Image
    # --------------------------------------

    image = Image.open(
        uploaded_file
    ).convert("RGB")


    # --------------------------------------
    # Display Original Image
    # --------------------------------------

    st.subheader(
        "🖼️ Uploaded Retinal Image"
    )

    st.image(
        image,
        caption="Original Retinal Image",
        width=400
    )


    # --------------------------------------
    # Resize Image
    # --------------------------------------

    processed_image = image.resize(
        (128, 128)
    )


    # --------------------------------------
    # Convert to NumPy
    # --------------------------------------

    image_array = np.array(
        processed_image
    ).astype("float32")


    # --------------------------------------
    # Normalize
    # --------------------------------------

    image_normalized = (
        image_array / 255.0
    )


    # --------------------------------------
    # Add Batch Dimension
    # --------------------------------------

    model_input = np.expand_dims(
        image_normalized,
        axis=0
    )


    # ======================================
    # AI PREDICTION
    # ======================================

    prediction = model.predict(
        model_input,
        verbose=0
    )

    predicted_class = np.argmax(
        prediction
    )

    confidence = (
        np.max(prediction) * 100
    )


    # ======================================
    # DISPLAY PREDICTION
    # ======================================

    st.divider()

    st.subheader(
        "🔍 AI Prediction"
    )

    col1, col2 = st.columns(2)

    with col1:

        st.metric(
            "Diagnosis",
            classes[predicted_class]
        )

    with col2:

        st.metric(
            "Confidence",
            f"{confidence:.2f}%"
        )


    # ======================================
    # PREDICTION PROBABILITIES
    # ======================================

    st.subheader(
        "📊 Prediction Probabilities"
    )

    probabilities = (
        prediction[0] * 100
    )

    for i in range(len(classes)):

        st.write(
            f"**{classes[i]}:** "
            f"{probabilities[i]:.2f}%"
        )

        st.progress(
            min(
                int(probabilities[i]),
                100
            )
        )


    # ======================================
    # LIME EXPLAINABILITY
    # ======================================

    st.divider()

    st.subheader(
        "🧠 LIME Explainability"
    )

    st.write(
        "LIME highlights image regions that "
        "influenced the model's prediction."
    )


    # --------------------------------------
    # Generate LIME Explanation
    # --------------------------------------

    with st.spinner(
        "Generating LIME explanation..."
    ):

        explainer = (
            lime_image.LimeImageExplainer()
        )


        def predict_fn(images):

            images = np.array(
                images
            ).astype("float32") / 255.0

            return model.predict(
                images,
                verbose=0
            )


        explanation = (
            explainer.explain_instance(
                image_array.astype("uint8"),
                predict_fn,
                top_labels=5,
                hide_color=0,
                num_samples=500
            )
        )


        temp, mask = (
            explanation.get_image_and_mask(
                predicted_class,
                positive_only=False,
                num_features=10,
                hide_rest=False
            )
        )


        # ==================================
        # CREATE LIME FIGURE
        # ==================================

        fig, axes = plt.subplots(
            1,
            2,
            figsize=(10, 5)
        )


        # ----------------------------------
        # Original Image
        # ----------------------------------

        axes[0].imshow(
            image_array.astype("uint8")
        )

        axes[0].set_title(
            "Original Image"
        )

        axes[0].axis("off")


        # ----------------------------------
        # LIME Explanation
        # ----------------------------------

        axes[1].imshow(
            mark_boundaries(
                temp / 255.0,
                mask
            )
        )

        axes[1].set_title(
            "LIME Explanation"
        )

        axes[1].axis("off")


        # ----------------------------------
        # Layout
        # ----------------------------------

        plt.tight_layout()


        # ----------------------------------
        # Display Figure
        # ----------------------------------

        st.pyplot(fig)


        # ----------------------------------
        # Save LIME Explanation
        # ----------------------------------

        fig.savefig(
            "lime_web_explanation.png",
            bbox_inches="tight"
        )


        # ----------------------------------
        # Download Button
        # ----------------------------------

        with open(
            "lime_web_explanation.png",
            "rb"
        ) as file:

            st.download_button(
                label="⬇️ Download LIME Explanation",
                data=file,
                file_name="lime_explanation.png",
                mime="image/png"
            )


    # ======================================
    # SUCCESS MESSAGE
    # ======================================

    st.success(
        "✅ Prediction and LIME explanation completed!"
    )