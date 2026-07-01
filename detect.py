from pathlib import Path

import cv2
from ultralytics import YOLO


PROJECT_ROOT = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_ROOT / "models" / "best.pt"
DEFAULT_IMAGE_PATH = PROJECT_ROOT / "dataset" / "images" / "sample.jpg"
OUTPUT_DIR = PROJECT_ROOT / "outputs"


def load_model(model_path: Path) -> YOLO:
    """Load trained YOLOv8 weights from disk."""
    if not model_path.exists():
        raise FileNotFoundError(
            f"Model not found: {model_path}\n"
            "Train the model using python train.py, then copy best.pt to models/best.pt."
        )

    return YOLO(str(model_path))


def load_image(image_path: Path):
    """Read an image with OpenCV and validate it."""
    if not image_path.exists():
        raise FileNotFoundError(
            f"Image not found: {image_path}\n"
            "Place a test image at dataset/images/sample.jpg or edit DEFAULT_IMAGE_PATH."
        )

    image = cv2.imread(str(image_path))
    if image is None:
        raise ValueError("Invalid image file. Please use a JPG, JPEG, or PNG image.")

    return image


def detect_damage(model: YOLO, image):
    """Run YOLOv8 detection on one image."""
    return model(image, conf=0.25)[0]


def print_detections(result) -> None:
    """Print detected class names and confidence scores."""
    if len(result.boxes) == 0:
        print("No road damage detected.")
        return

    print("Detected objects:")
    for box in result.boxes:
        class_id = int(box.cls[0])
        confidence = float(box.conf[0])
        class_name = result.names.get(class_id, str(class_id))
        print(f"- {class_name}: {confidence:.2f}")


def save_output_image(result, image_path: Path) -> Path:
    """Draw bounding boxes and save the result image."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output_path = OUTPUT_DIR / f"{image_path.stem}_detected.jpg"

    annotated_image = result.plot()
    cv2.imwrite(str(output_path), annotated_image)

    return output_path


def main() -> None:
    image_path = DEFAULT_IMAGE_PATH

    try:
        model = load_model(MODEL_PATH)
        image = load_image(image_path)
        result = detect_damage(model, image)
        print_detections(result)
        output_path = save_output_image(result, image_path)
        print(f"Detected image saved at: {output_path}")
    except (FileNotFoundError, ValueError) as error:
        print(error)
    except Exception as error:
        print(f"Unexpected error during detection: {error}")


if __name__ == "__main__":
    main()
