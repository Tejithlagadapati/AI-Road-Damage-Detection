from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, UnidentifiedImageError
from ultralytics import YOLO


PROJECT_ROOT = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_ROOT / "models" / "best.pt"
OUTPUT_DIR = PROJECT_ROOT / "outputs"


def load_model(model_path: Path) -> YOLO | None:
    """Load a trained YOLOv8 model if it exists."""
    if not model_path.exists():
        return None

    try:
        return YOLO(str(model_path))
    except Exception as error:
        st.error(f"Could not load model: {error}")
        return None


def read_uploaded_image(uploaded_file) -> tuple[Image.Image | None, str | None]:
    """Validate and read an uploaded image file."""
    if uploaded_file is None:
        return None, "Please upload an image first."

    try:
        image = Image.open(uploaded_file).convert("RGB")
        return image, None
    except UnidentifiedImageError:
        return None, "Invalid image file. Please upload a JPG, JPEG, or PNG image."


def run_detection(model: YOLO, image: Image.Image):
    """Run YOLOv8 inference and return the annotated image plus detections."""
    image_array = np.array(image)
    results = model(image_array, conf=0.25)
    result = results[0]

    annotated_bgr = result.plot()
    annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)

    detections = []
    names = result.names

    for box in result.boxes:
        class_id = int(box.cls[0])
        confidence = float(box.conf[0])
        detections.append(
            {
                "Class": names.get(class_id, str(class_id)),
                "Confidence": round(confidence, 3),
            }
        )

    return annotated_rgb, detections


def save_detected_image(image_array: np.ndarray, original_name: str) -> Path:
    """Save the annotated detection result inside outputs/."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    safe_name = Path(original_name).stem.replace(" ", "_")
    output_path = OUTPUT_DIR / f"{safe_name}_detected.jpg"

    image_bgr = cv2.cvtColor(image_array, cv2.COLOR_RGB2BGR)
    cv2.imwrite(str(output_path), image_bgr)

    return output_path


def main() -> None:
    st.set_page_config(page_title="AI Road Damage Detection", layout="wide")
    st.title("AI Road Damage Detection")

    st.sidebar.header("Upload image")
    uploaded_file = st.sidebar.file_uploader(
        "Choose a road image",
        type=["jpg", "jpeg", "png"],
    )
    detect_button = st.sidebar.button("Detect Damage", use_container_width=True)

    image, image_error = read_uploaded_image(uploaded_file)
    model = load_model(MODEL_PATH)

    if model is None:
        st.warning(
            "Trained model not found at models/best.pt. Train the model with "
            "python train.py or place your trained YOLOv8 weights in the models folder."
        )

    if image is not None:
        st.subheader("Original image")
        st.image(image, use_container_width=True)

    if detect_button:
        if image_error:
            st.error(image_error)
            return

        if model is None:
            st.error("Detection cannot run until models/best.pt is available.")
            return

        with st.spinner("Detecting road damage..."):
            detected_image, detections = run_detection(model, image)
            output_path = save_detected_image(detected_image, uploaded_file.name)

        left_column, right_column = st.columns(2)

        with left_column:
            st.subheader("Original image")
            st.image(image, use_container_width=True)

        with right_column:
            st.subheader("Detected image")
            st.image(detected_image, use_container_width=True)
            st.caption(f"Saved to {output_path}")

        st.subheader("Detection results")
        if detections:
            st.table(pd.DataFrame(detections))
        else:
            st.info("No road damage detected in this image.")

        pothole_count = sum(
            1 for detection in detections if detection["Class"].lower() == "pothole"
        )
        st.markdown(f"### Potholes detected: {pothole_count}")
        st.markdown(f"### Total damages detected: {len(detections)}")


if __name__ == "__main__":
    main()
