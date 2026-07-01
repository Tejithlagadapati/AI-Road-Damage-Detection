from pathlib import Path

from ultralytics import YOLO


PROJECT_ROOT = Path(__file__).resolve().parent
DATASET_YAML = PROJECT_ROOT / "dataset" / "data.yaml"
MODEL_OUTPUT_DIR = PROJECT_ROOT / "models"

# Beginner-friendly training settings.
# Increase epochs for better accuracy when you have a proper dataset and GPU.
EPOCHS = 50
BATCH_SIZE = 8
IMAGE_SIZE = 640
BASE_MODEL = "yolov8n.pt"


def validate_dataset_config(data_yaml: Path) -> None:
    """Check that dataset/data.yaml is available before training."""
    if not data_yaml.exists():
        raise FileNotFoundError(
            "dataset/data.yaml not found. Create it using the format shown in README.md."
        )


def train_model() -> Path:
    """Train YOLOv8 and save the best model to models/best.pt."""
    validate_dataset_config(DATASET_YAML)
    MODEL_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    model = YOLO(BASE_MODEL)
    results = model.train(
        data=str(DATASET_YAML),
        epochs=EPOCHS,
        batch=BATCH_SIZE,
        imgsz=IMAGE_SIZE,
        project=str(MODEL_OUTPUT_DIR),
        name="road_damage_training",
        exist_ok=True,
    )

    best_model_path = Path(results.save_dir) / "weights" / "best.pt"
    final_model_path = MODEL_OUTPUT_DIR / "best.pt"

    if best_model_path.exists():
        final_model_path.write_bytes(best_model_path.read_bytes())
        print(f"Training completed. Best model saved to: {final_model_path}")
    else:
        print("Training finished, but best.pt was not found. Check the training logs.")

    return final_model_path


def main() -> None:
    try:
        train_model()
    except FileNotFoundError as error:
        print(error)
    except Exception as error:
        print(f"Unexpected error during training: {error}")


if __name__ == "__main__":
    main()
