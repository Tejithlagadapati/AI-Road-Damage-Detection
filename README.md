# AI-Powered Road Surface Damage and Pothole Detection System

This is a beginner-friendly B.Tech final-year project prototype that detects road surface damage such as potholes and cracks from uploaded images using YOLOv8.

The project runs locally on Windows with Python 3.11, VS Code, Streamlit, OpenCV, Pandas, NumPy, Pillow, and Ultralytics YOLOv8.

## Project Features

- Upload a road image from the Streamlit sidebar
- Run YOLOv8 damage detection
- Display the original image and detected image
- Show detected damage classes and confidence scores
- Save detected output images inside `outputs/`
- Display the total number of damages detected

This is a prototype, not a production application. It does not include login, database, GPS, cloud services, or real-time video processing.

## Folder Structure

```text
AI-pothole-detection/
    dataset/
        images/
        labels/
        data.yaml
    models/
    outputs/
    dashboard/
    app.py
    detect.py
    train.py
    requirements.txt
    README.md
    .gitignore
```

## Installation

Open the project folder in VS Code, then run these commands in the terminal:

```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

## Dataset Setup

This project follows the Road Damage Dataset RDD2022 style. The dataset is not included because it is large.

Download RDD2022 from one of these official sources:

- RDD2022 GitHub repository: https://github.com/sekilab/RoadDamageDetector
- RDD2022 paper/project links are also commonly referenced from the IEEE BigData road damage detection challenge pages.

After downloading, convert or arrange the dataset into YOLO format:

```text
dataset/
    images/
        train/
        val/
    labels/
        train/
        val/
    data.yaml
```

Each image must have a matching label file with the same filename:

```text
dataset/images/train/road_001.jpg
dataset/labels/train/road_001.txt
```

YOLO label format:

```text
class_id x_center y_center width height
```

All coordinates must be normalized between 0 and 1.

The included `dataset/data.yaml` uses common RDD-style classes:

```yaml
path: ./dataset
train: images/train
val: images/val

names:
  0: longitudinal_crack
  1: transverse_crack
  2: alligator_crack
  3: pothole
```

If your dataset uses different class IDs, update `dataset/data.yaml` before training.

## Training

Edit these values inside `train.py` if needed:

```python
EPOCHS = 50
BATCH_SIZE = 8
IMAGE_SIZE = 640
```

Start training:

```bash
python train.py
```

The script uses YOLOv8 nano pretrained weights:

```text
yolov8n.pt
```

Ultralytics downloads this file automatically the first time it is used. After training, the best model is copied to:

```text
models/best.pt
```

## Detection

Place a test image at:

```text
dataset/images/sample.jpg
```

Run:

```bash
python detect.py
```

The script loads:

```text
models/best.pt
```

It saves the detected image in:

```text
outputs/
```

It also prints detected objects and confidence scores in the terminal.

## Running Dashboard

Start the Streamlit dashboard:

```bash
streamlit run app.py
```

Then upload a road image from the sidebar and click **Detect Damage**.

If `models/best.pt` is missing, the dashboard will open but detection will not run until a trained model is available.

## Screenshots

Add screenshots here after running the dashboard:

```text
screenshots/dashboard_home.png
screenshots/detection_result.png
```

## Error Handling

The project handles:

- Missing trained model
- Missing dataset configuration
- Missing test image
- Invalid image uploads
- Empty uploads
- Images with no detected damage

## Future Improvements

- Train with a larger road damage dataset
- Add video detection support
- Add model evaluation metrics
- Add confusion matrix visualization
- Add damage severity classification
- Add map/GPS integration
- Export detection reports as CSV or PDF

## Commands From Scratch

```bash
cd AI-pothole-detection
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

Download and arrange RDD2022 in YOLO format:

```text
dataset/images/train
dataset/images/val
dataset/labels/train
dataset/labels/val
```

Train the model:

```bash
python train.py
```

Run command-line detection:

```bash
python detect.py
```

Run the dashboard:

```bash
streamlit run app.py
```
