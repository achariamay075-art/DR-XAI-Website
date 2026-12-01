import os
from pathlib import Path

import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image

# -------------------- App configuration --------------------
st.set_page_config(
    page_title="DR-XAI | Retinal Image Analysis",
    page_icon="👁️",
    layout="wide",
    initial_sidebar_state="expanded",
)

MODEL_PATH = Path(os.getenv("DR_MODEL_PATH", "best_dr_model.keras"))
CLASS_NAMES = [
    "No DR",
    "Mild DR",
    "Moderate DR",
    "Severe DR",
    "Proliferative DR",
]

# The project training notes indicate 128x128 RGB images scaled to [0, 1].
# If your train.py used a different preprocessing method, update this function
# to match it exactly before publishing the website.
IMAGE_SIZE = (128, 128)


# -------------------- Styling --------------------
st.markdown(
    """
    <style>
      .stApp { background: #f5f8fc; }
      [data-testid="stSidebar"] { background: #10233f; }
      [data-testid="stSidebar"] * { color: #ffffff !important; }
      .hero {
        padding: 1.6rem 1.8rem;
        border-radius: 18px;
        background: linear-gradient(120deg, #102b50, #176b87);
        color: white;
        margin-bottom: 1.2rem;
      }
      .hero h1 { color: white; margin: 0 0 .35rem 0; }
      .hero p { color: #e5f3fa; margin: 0; font-size: 1.02rem; }
      .small-note { color: #526174; font-size: .9rem; }
      div[data-testid="stMetric"] {
        background: white; padding: 14px; border-radius: 12px;
        border: 1px solid #e4eaf2;
      }
      .disclaimer {
        padding: 1rem; border-left: 5px solid #d97706;
        background: #fff7e8; border-radius: 8px; color: #633d0a;
      }
    </style>
    """,
    unsafe_allow_html=True,
)


# -------------------- Model loading --------------------
@st.cache_resource(show_spinner="Loading the DR-XAI model...")
def load_model(model_path: str):
    return tf.keras.models.load_model(model_path, compile=False)


def get_model_dimensions(model):
    """Read expected height/width from the saved Keras model."""
    shape = model.input_shape
    if isinstance(shape, list):
        shape = shape[0]
    height = int(shape[1]) if shape[1] is not None else IMAGE_SIZE[0]
    width = int(shape[2]) if shape[2] is not None else IMAGE_SIZE[1]
    channels = int(shape[3]) if len(shape) > 3 and shape[3] is not None else 3
    return height, width, channels


def preprocess_pil(image: Image.Image, model):
    """Convert an uploaded image to the model's expected RGB tensor."""
    height, width, channels = get_model_dimensions(model)
    image = image.convert("RGB").resize((width, height))
    array = np.asarray(image, dtype=np.float32)
    if channels == 1:
        array = np.mean(array, axis=2, keepdims=True)
    # IMPORTANT: Keep this consistent with train.py preprocessing.
    array = array / 255.0
    return np.expand_dims(array, axis=0)


def as_probabilities(raw_output):
    """Return normalized class probabilities whether model emits softmax or logits."""
    output = np.asarray(raw_output, dtype=np.float32)
    output = np.squeeze(output)
    if output.ndim == 1:
        output = output[None, :]
    row_sums = output.sum(axis=1, keepdims=True)
    looks_like_probabilities = (
        np.all(output >= 0)
        and np.all(output <= 1)
        and np.allclose(row_sums, 1.0, atol=1e-2)
    )
    if looks_like_probabilities:
        return output
    exp_values = np.exp(output - np.max(output, axis=1, keepdims=True))
    return exp_values / np.sum(exp_values, axis=1, keepdims=True)

def predict_image(image: Image.Image, model):
    batch = preprocess_pil(image, model)

    st.write("Input shape:", batch.shape)
    st.write("Input minimum:", float(batch.min()))
    st.write("Input maximum:", float(batch.max()))

    raw = model.predict(batch, verbose=0)

    st.write("Raw model output:", raw)

    probabilities = as_probabilities(raw)[0]

    st.write("Processed class scores:", probabilities)

    return probabilities


def lime_predict(batch_images, model):
    """Prediction callback used by LIME; input images are RGB pixel arrays."""
    height, width, channels = get_model_dimensions(model)
    batch = np.asarray(batch_images, dtype=np.float32)
    if batch.ndim == 3:
        batch = np.expand_dims(batch, axis=0)
    batch = tf.image.resize(batch, (height, width)).numpy()
    if channels == 1:
        batch = np.mean(batch, axis=3, keepdims=True)
    # LIME passes image pixel values in the 0-255 range.
    if np.max(batch) > 1.5:
        batch = batch / 255.0
    raw = model.predict(batch, verbose=0)
    return as_probabilities(raw)


# -------------------- Sidebar --------------------
with st.sidebar:
    st.markdown("## 👁️ DR-XAI")
    st.caption("Explainable AI for diabetic retinopathy research")
    page = st.radio("Navigate", ["Home", "Analyze retinal image", "About project"])
    st.divider()
    st.caption("Academic mini-project prototype")


# -------------------- Header --------------------
st.markdown(
    """
    <div class="hero">
      <h1>DR-XAI Retinal Image Analysis</h1>
      <p>AI-assisted classification with an explainability view using LIME</p>
    </div>
    """,
    unsafe_allow_html=True,
)

if page == "Home":
    st.subheader("Welcome")
    st.write(
        "DR-XAI is an academic prototype that explores deep-learning-based "
        "classification of retinal fundus images into five diabetic-retinopathy "
        "severity categories."
    )
    c1, c2, c3 = st.columns(3)
    c1.metric("Output classes", "5")
    c2.metric("Image input", "RGB")
    c3.metric("Explainability", "LIME")
    st.markdown("### How it works")
    st.markdown(
        """
        1. Upload a retinal fundus photograph.
        2. The trained CNN processes the image.
        3. The website displays the predicted class and model confidence.
        4. Generate a LIME explanation to inspect image regions that influenced
           the model output.
        """
    )
    st.info("Choose **Analyze retinal image** from the sidebar to begin.")

elif page == "Analyze retinal image":
    st.subheader("Upload a retinal fundus image")
    st.write("Supported formats: JPG, JPEG and PNG.")
    if "upload_key" not in st.session_state:
        st.session_state.upload_key = 0
    if "analysis" not in st.session_state:
        st.session_state.analysis = None
    if "lime_result" not in st.session_state:
        st.session_state.lime_result = None

    uploaded = st.file_uploader(
        "Choose an eye image",
        type=["jpg", "jpeg", "png"],
        key=f"retina_upload_{st.session_state.upload_key}",
    )

    if uploaded is not None:
        image = Image.open(uploaded).convert("RGB")
        left, right = st.columns([1, 1])
        with left:
            st.image(image, caption="Uploaded retinal image", use_container_width=True)
        with right:
            st.markdown("#### Image details")
            st.write(f"Dimensions: {image.width} × {image.height} pixels")
            st.write("Colour mode: RGB")

        b1, b2 = st.columns(2)
        with b1:
            analyze_clicked = st.button("🔍 Analyze image", type="primary", use_container_width=True)
        with b2:
            reset_clicked = st.button("↻ Reset", use_container_width=True)

        if reset_clicked:
            st.session_state.analysis = None
            st.session_state.lime_result = None
            st.session_state.upload_key += 1
            st.rerun()

        if analyze_clicked:
            if not MODEL_PATH.exists():
                st.error(
                    f"Model file not found: {MODEL_PATH}. Add your trained "
                    "`best_dr_model.keras` file to the repository root."
                )
            else:
                try:
                    model = load_model(str(MODEL_PATH))
                    with st.spinner("Analyzing image..."):
                        probabilities = predict_image(image, model)
                    if len(probabilities) != len(CLASS_NAMES):
                        st.error(
                            f"The model returned {len(probabilities)} outputs, "
                            f"but this website expects 5 classes. Check your model "
                            f"output layer and class order."
                        )
                    else:
                        pred_index = int(np.argmax(probabilities))
                        st.session_state.analysis = {
                            "image": image.copy(),
                            "probabilities": probabilities,
                            "pred_index": pred_index,
                        }
                        st.session_state.lime_result = None
                except Exception as exc:
                    st.error("The model could not analyze this image.")
                    st.exception(exc)

    if st.session_state.analysis is not None:
        result = st.session_state.analysis
        probabilities = result["probabilities"]
        pred_index = result["pred_index"]
        st.divider()
        st.subheader("Prediction result")
        r1, r2 = st.columns([1, 1])
        with r1:
            st.markdown(f"### {CLASS_NAMES[pred_index]}")
            st.metric("Model confidence", f"{probabilities[pred_index] * 100:.2f}%")
            st.caption("Confidence is the model's output score, not a clinical probability.")
        with r2:
            st.markdown("#### Class scores")
            chart_data = {
                "Class": CLASS_NAMES,
                "Score": probabilities * 100,
            }
            st.bar_chart(
                {name: float(score) for name, score in zip(chart_data["Class"], chart_data["Score"])},
                horizontal=True,
            )

        st.markdown("### LIME explanation")
        st.write(
            "LIME perturbs image regions and observes how the model's output changes. "
            "Highlighted regions are an approximation of the model's local behaviour."
        )
        if st.button("✨ Generate LIME explanation", type="secondary"):
            try:
                from lime import lime_image
                from skimage.segmentation import mark_boundaries

                model = load_model(str(MODEL_PATH))
                lime_image_array = np.asarray(result["image"].convert("RGB"))
                explainer = lime_image.LimeImageExplainer()
                with st.spinner("Generating LIME explanation. This may take a little time..."):
                    explanation = explainer.explain_instance(
                        lime_image_array,
                        classifier_fn=lambda batch: lime_predict(batch, model),
                        top_labels=5,
                        hide_color=0,
                        num_samples=500,
                    )
                    temp, mask = explanation.get_image_and_mask(
                        pred_index,
                        positive_only=False,
                        num_features=10,
                        hide_rest=False,
                    )
                    display_image = temp.astype(np.float32)
                    if display_image.max() > 1.5:
                        display_image = display_image / 255.0
                    visual = mark_boundaries(
                        np.clip(display_image, 0, 1),
                        mask,
                        color=(1, 1, 0),
                    )
                    st.session_state.lime_result = visual
            except Exception as exc:
                st.error("LIME could not generate an explanation.")
                st.exception(exc)

        if st.session_state.lime_result is not None:
            st.image(
                st.session_state.lime_result,
                caption="LIME explanation for the predicted class",
                use_container_width=True,
            )
            st.caption(
                "Interpretation note: LIME is an approximate explanation, not proof "
                "that a region contains a clinical lesion."
            )

    st.markdown(
        """
        <div class="disclaimer">
        <b>Medical safety notice:</b> This website is an academic demonstration only.
        It is not clinically validated and must not be used for diagnosis, screening,
        triage, treatment, or medical decisions. Consult a qualified eye-care
        professional for medical assessment.
        </div>
        """,
        unsafe_allow_html=True,
    )

elif page == "About project":
    st.subheader("About DR-XAI")
    st.write(
        "DR-XAI (Diabetic Retinopathy Detection using Explainable Artificial "
        "Intelligence) is a student mini-project exploring a CNN classifier and "
        "LIME-based local explanations for retinal fundus images."
    )
    st.markdown("### Classification categories")
    for name in CLASS_NAMES:
        st.markdown(f"- {name}")
    st.markdown("### Project team")
    st.markdown(
        """
        - Akash Gowda GC — 4MK24CD002
        - Akshay HR — 4MK24CD003
        - Amay Achari — 4MK24CD005
        - Bharath HH — 4MK24CD013
        """
    )
    st.markdown("### Technology")
    st.markdown("- Python and TensorFlow/Keras")
    st.markdown("- Streamlit web interface")
    st.markdown("- LIME and scikit-image for explainability")
    st.warning(
        "Reported test accuracy from the project experiments was 48.75%. "
        "Performance varied substantially across classes, so predictions are "
        "research outputs only and are not suitable for clinical use."
    )

st.markdown("---")
st.caption("DR-XAI | Academic prototype | Not for clinical use")
