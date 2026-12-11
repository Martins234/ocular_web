
import os
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

import torch
import torch.nn as nn
import torch.nn.functional as F

from PIL import Image
from torchvision import models, transforms


# ============================================================
# MODEL CONFIGURATION
# ============================================================

#CLASSIFIER_MODEL_PATH = (
    #r"C:\Users\DR. MARTINS\Desktop\ML_Codes\ocular"
    #r"\ocular_densenet121_results\densenet121_ocular_best.pt"
#)


BASE_DIR = Path(__file__).resolve().parent

MODEL_DIR = BASE_DIR / "ocular_densenet121_results"

CLASSIFIER_MODEL_PATH = MODEL_DIR / "densenet121_ocular_best.pt"


NUM_CLASSES = 8
CLASSIFIER_IMAGE_SIZE = 224

EXPECTED_CLASS_NAMES = [
    "ageDegeneration",
    "cataract",
    "diabetes",
    "glaucoma",
    "hypertension",
    "myopia",
    "normal",
    "others",
]

SUPPORTED_EXTENSIONS = {
    ".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"
}


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Ocular Disease Classification",
    page_icon="👁️",
    layout="wide",
)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ============================================================
# MODEL LOADING
# ============================================================

@st.cache_resource(show_spinner="Loading ocular classification model...")
def load_model(model_path):

    if not os.path.isfile(model_path):
        raise FileNotFoundError(
            f"Ocular DenseNet121 checkpoint not found:\n{model_path}"
        )

    try:
        checkpoint = torch.load(
            model_path,
            map_location=DEVICE,
            weights_only=False,
        )
    except TypeError:
        checkpoint = torch.load(
            model_path,
            map_location=DEVICE,
        )

    if not isinstance(checkpoint, dict):
        raise ValueError(
            "Unrecognised checkpoint format. "
            "Expected a dictionary containing the model weights."
        )

    # Retrieve the class order saved during training.
    checkpoint_classes = checkpoint.get("class_names")

    if checkpoint_classes is not None:
        checkpoint_classes = list(checkpoint_classes)

        if checkpoint_classes != EXPECTED_CLASS_NAMES:
            raise ValueError(
                "The class order in the checkpoint does not match "
                "the expected ocular class order.\n\n"
                f"Expected: {EXPECTED_CLASS_NAMES}\n"
                f"Found: {checkpoint_classes}"
            )

    class_names = EXPECTED_CLASS_NAMES.copy()

    # Retrieve model weights.
    if "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]

    elif "state_dict" in checkpoint:
        state_dict = checkpoint["state_dict"]

    else:
        state_dict = checkpoint

    # Remove DataParallel prefixes where applicable.
    cleaned_state_dict = {}

    for key, value in state_dict.items():
        new_key = (
            key.replace("module.", "", 1)
            if key.startswith("module.")
            else key
        )
        cleaned_state_dict[new_key] = value

    # Construct DenseNet121 with an eight-class classifier.
    classifier = models.densenet121(weights=None)

    classifier.classifier = nn.Linear(
        classifier.classifier.in_features,
        NUM_CLASSES,
    )

    classifier.load_state_dict(
        cleaned_state_dict,
        strict=True,
    )

    classifier.to(DEVICE)
    classifier.eval()

    return classifier, class_names


# ============================================================
# IMAGE PREPROCESSING
# Must match the training preprocessing.
# ============================================================

classifier_transform = transforms.Compose([
    transforms.Resize(
        (CLASSIFIER_IMAGE_SIZE, CLASSIFIER_IMAGE_SIZE)
    ),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    ),
])


# ============================================================
# OCULAR IMAGE CLASSIFICATION
# Eight-class single-label classification using Softmax.
# ============================================================

@torch.inference_mode()
def classify_image(image, classifier):

    tensor = classifier_transform(
        image.convert("RGB")
    )

    tensor = tensor.unsqueeze(0).to(DEVICE)

    logits = classifier(tensor)

    probabilities = torch.softmax(
        logits,
        dim=1,
    ).squeeze(0).cpu().numpy()

    return probabilities


# ============================================================
# GRAD-CAM++ VISUALISATION
# ============================================================

def generate_gradcam_plus_plus(
    image,
    classifier,
    target_class_index,
):

    activation_store = {}

    target_layer = classifier.features.denseblock4

    def forward_hook(_module, _inputs, output):
        activation_store["features"] = output

    hook_handle = target_layer.register_forward_hook(
        forward_hook
    )

    try:
        classifier.zero_grad(set_to_none=True)

        input_tensor = classifier_transform(
            image.convert("RGB")
        )

        input_tensor = input_tensor.unsqueeze(0).to(DEVICE)

        with torch.enable_grad():

            logits = classifier(input_tensor)

            activations = activation_store["features"]

            gradients = torch.autograd.grad(
                outputs=logits[0, target_class_index],
                inputs=activations,
                retain_graph=False,
                create_graph=False,
            )[0]

        gradients_squared = gradients.pow(2)
        gradients_cubed = gradients.pow(3)

        activation_sum = activations.sum(
            dim=(2, 3),
            keepdim=True,
        )

        denominator = (
            2.0 * gradients_squared
            + activation_sum * gradients_cubed
            + 1e-8
        )

        alpha = gradients_squared / denominator

        positive_gradients = torch.relu(gradients)

        weights = (
            alpha * positive_gradients
        ).sum(
            dim=(2, 3),
            keepdim=True,
        )

        cam = torch.relu(
            (weights * activations).sum(
                dim=1,
                keepdim=True,
            )
        )

        cam = F.interpolate(
            cam,
            size=(image.height, image.width),
            mode="bilinear",
            align_corners=False,
        )

        cam = cam[0, 0].detach().cpu().numpy()

        cam_min = float(cam.min())
        cam_max = float(cam.max())

        if cam_max > cam_min:
            cam = (cam - cam_min) / (cam_max - cam_min)
        else:
            cam = np.zeros_like(cam, dtype=np.float32)

        # JET-style heatmap.
        heatmap = np.stack([
            np.clip(
                1.5 - np.abs(4.0 * cam - 3.0),
                0.0, 1.0
            ),
            np.clip(
                1.5 - np.abs(4.0 * cam - 2.0),
                0.0, 1.0
            ),
            np.clip(
                1.5 - np.abs(4.0 * cam - 1.0),
                0.0, 1.0
            ),
        ], axis=-1)

        heatmap = (heatmap * 255).astype(np.uint8)

        original = np.asarray(
            image.convert("RGB"),
            dtype=np.float32,
        )

        overlay = (
            0.60 * original
            + 0.40 * heatmap.astype(np.float32)
        )

        overlay = np.clip(
            overlay, 0, 255
        ).astype(np.uint8)

        return Image.fromarray(overlay)

    finally:
        hook_handle.remove()
        classifier.zero_grad(set_to_none=True)


# ============================================================
# PREDICTION TABLE
# ============================================================

def display_prediction_table(
    probabilities,
    class_names,
):

    df = pd.DataFrame({
        "Ocular Class": class_names,
        "Probability": probabilities,
        "Probability (%)": probabilities * 100.0,
    })

    df = df.sort_values(
        "Probability",
        ascending=False,
    ).reset_index(drop=True)

    display_df = df[
        ["Ocular Class", "Probability (%)"]
    ].copy()

    display_df["Probability (%)"] = (
        display_df["Probability (%)"].map(
            lambda value: f"{value:.2f}%"
        )
    )

    st.dataframe(
        display_df,
        use_container_width=True,
        hide_index=True,
    )

    return df


# ============================================================
# PROCESS ONE IMAGE
# ============================================================

def process_one_image(
    image,
    image_name,
    classifier,
    class_names,
):

    st.markdown(f"### {image_name}")

    image = image.convert("RGB")

    with st.spinner("Classifying ocular image..."):

        probabilities = classify_image(
            image,
            classifier,
        )

    # Highest Softmax probability.
    top_index = int(np.argmax(probabilities))

    predicted_class = class_names[top_index]

    confidence = float(probabilities[top_index] * 100)

    st.markdown("#### Classification result")

    result_cols = st.columns(3)

    with result_cols[0]:
        st.metric(
            "Predicted class",
            predicted_class,
        )

    with result_cols[1]:
        st.metric(
            "Confidence score",
            f"{confidence:.2f}%",
        )

    #with result_cols[2]:
        #st.metric(
            #str(len(class_names)),
        #)

    st.success(
        f"Predicted ocular class: **{predicted_class}**"
    )

    # --------------------------------------------------------
    # Grad-CAM++ class selection
    # --------------------------------------------------------

    st.markdown(
        "#### Original image and Grad-CAM++ visualisation"
    )

    explanation_class = st.selectbox(
        "Select the class to explain",
        options=list(range(len(class_names))),
        index=top_index,
        format_func=lambda idx: (
            f"{class_names[idx]} "
            f"({probabilities[idx] * 100:.2f}%)"
        ),
        key=f"gradcam_class_{image_name}",
    )

    with st.spinner("Generating Grad-CAM++ visualisation..."):

        gradcam_overlay = generate_gradcam_plus_plus(
            image=image,
            classifier=classifier,
            target_class_index=explanation_class,
        )

    image_cols = st.columns(2)

    with image_cols[0]:
        st.image(
            image,
            caption="Original ocular image",
            use_container_width=True,
        )

    with image_cols[1]:
        st.image(
            gradcam_overlay,
            caption=(
                f"Grad-CAM++: "
                f"{class_names[explanation_class]}"
            ),
            use_container_width=True,
        )

    # --------------------------------------------------------
    # Probability table
    # --------------------------------------------------------

    st.markdown("#### Class probabilities")

    display_prediction_table(
        probabilities,
        class_names,
    )

    # Return a summary for batch processing.
    summary = {
        "Image": image_name,
        "Status": "Processed successfully",
        "Predicted class": predicted_class,
        "Confidence (%)": round(confidence, 2),
    }

    # Include the probability of every class in the CSV.
    for index, class_name in enumerate(class_names):
        summary[f"{class_name} (%)"] = round(
            float(probabilities[index] * 100),
            2,
        )

    return summary


# ============================================================
# STREAMLIT INTERFACE
# ============================================================

st.title("👁️ Ocular Disease Classification")

st.write(
    """
    Upload ocular images for classification using the
    DenseNet121 deep learning model. The application
    evaluates each image across eight ocular classes and
    provides a Grad-CAM++ visualisation.
    """
)

st.info(
    """
    **Research prototype:** This application is intended
    for research and educational purposes. Its predictions
    are not a medical diagnosis and must not replace
    examination by a qualified eye-care professional.
    """
)


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:

    st.header("Model information")

    st.write("**Architecture:** DenseNet121")

    st.write("**Task:** Eight-class ocular classification")

    st.write("**Output activation:** Softmax")

    st.write("**Input size:** 224 × 224 pixels")

    st.write("**Explainability:** Grad-CAM++")

    st.divider()

    st.caption(f"Compute device: {DEVICE}")

    st.markdown("#### Classification classes")

    for class_name in EXPECTED_CLASS_NAMES:
        st.write(f"• {class_name}")


# ============================================================
# LOAD MODEL
# ============================================================

try:

    classifier, class_names = load_model(
        CLASSIFIER_MODEL_PATH
    )

except Exception as error:

    st.error("The ocular model could not be loaded.")

    st.exception(error)

    st.stop()


# ============================================================
# IMAGE UPLOAD
# ============================================================

st.subheader("Upload ocular image(s)")

uploaded_files = st.file_uploader(
    "Upload one or multiple ocular images",
    type=[
        "png", "jpg", "jpeg",
        "bmp", "tif", "tiff"
    ],
    accept_multiple_files=True,
    help=(
        "Upload a single ocular image or multiple images "
        "for batch classification."
    ),
)


# ============================================================
# IMAGE PROCESSING
# ============================================================

if uploaded_files:

    valid_files = [
        file for file in uploaded_files
        if Path(file.name).suffix.lower()
        in SUPPORTED_EXTENSIONS
    ]

    if not valid_files:

        st.warning(
            "No supported image files were found."
        )

    else:

        st.write(
            f"Images queued: **{len(valid_files)}**"
        )

        if st.button(
            "Run ocular classification",
            type="primary",
        ):

            summaries = []

            progress = st.progress(0)

            status = st.empty()

            for index, uploaded_file in enumerate(valid_files):

                status.write(
                    f"Processing image {index + 1} "
                    f"of {len(valid_files)}: "
                    f"{uploaded_file.name}"
                )

                try:

                    uploaded_file.seek(0)

                    image = Image.open(
                        uploaded_file
                    ).convert("RGB")

                    with st.container(border=True):

                        summary = process_one_image(
                            image=image,
                            image_name=uploaded_file.name,
                            classifier=classifier,
                            class_names=class_names,
                        )

                        summaries.append(summary)

                except Exception as error:

                    st.error(
                        f"Could not process "
                        f"{uploaded_file.name}: {error}"
                    )

                    summaries.append({
                        "Image": uploaded_file.name,
                        "Status": f"Processing error: {error}",
                        "Predicted class": "",
                        "Confidence (%)": "",
                    })

                progress.progress(
                    (index + 1) / len(valid_files)
                )

            status.success(
                "Ocular image processing completed."
            )

            
            # ------------------------------------------------
            # BATCH SUMMARY
            # ------------------------------------------------

            st.subheader("Batch classification summary")

            summary_df = pd.DataFrame(summaries)

            st.dataframe(
                summary_df,
                use_container_width=True,
                hide_index=True,
            )

            # Generate formatted TXT output.
            txt_lines = []

            txt_lines.append("=" * 75)
            txt_lines.append("OCULAR DISEASE CLASSIFICATION - BATCH RESULTS")
            txt_lines.append("=" * 75)
            txt_lines.append("")

            for index, row in summary_df.iterrows():

                txt_lines.append(f"IMAGE {index + 1}: {row['Image']}")
                txt_lines.append("-" * 75)

                txt_lines.append(
                    f"Status: {row['Status']}"
                )

                if row["Status"] == "Processed successfully":

                    txt_lines.append(
                        f"Predicted Class: {row['Predicted class']}"
                    )

                    txt_lines.append(
                        f"Confidence Score: {row['Confidence (%)']:.2f}%"
                    )

                    txt_lines.append("")
                    txt_lines.append("CLASS PROBABILITIES:")

                    for class_name in class_names:

                        probability_column = f"{class_name} (%)"

                        if probability_column in row.index:

                            txt_lines.append(
                                f"  {class_name}: "
                                f"{row[probability_column]:.2f}%"
                            )

                txt_lines.append("")
                txt_lines.append("=" * 75)
                txt_lines.append("")

            # Combine all lines into one text file.
            txt_data = "\n".join(txt_lines).encode("utf-8")

            st.download_button(
                "Download batch results (TXT)",
                data=txt_data,
                file_name="ocular_classification_results.txt",
                mime="text/plain",
            )

else:

    st.caption(
        "Upload one or more ocular images to begin."
    )
