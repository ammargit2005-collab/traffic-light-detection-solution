# 🚦 Traffic Light Detection & State Classification

**Route Academy — AI/ML Final Project (Project 3.9)**

## Project Description
An end-to-end Computer Vision system that detects traffic lights in dashcam images, videos, and webcam captures, and classifies their active state (**RED**, **YELLOW**, or **GREEN**) in real time.

### How It Works (2-Stage High-Performance Pipeline)
1. **Preprocessing (`model/preprocess.py`)**: Resizes frames while preserving aspect ratio (`max_width=1280`) for fast inference and optionally applies CLAHE contrast enhancement in LAB color space for low-light/night scenes.
2. **Stage 1 — Object Detection (`model/predict.py`)**: Uses **YOLOv8** (`yolov8n.pt` / `yolov8s.pt` or custom fine-tuned `.pt`/`.onnx` weights) to locate all traffic lights in the frame.
3. **Stage 2 — State Classification (`model/predict.py`)**: Crops each detected traffic light and applies **HSV color masking + vertical spatial zone weighting** (top = Red, middle = Yellow, bottom = Green) to classify the active state with high accuracy and compute a driving recommendation (`STOP`, `CAUTION`, `GO`).

## Demo
- **Deployed Streamlit App**: _[Add your Streamlit Community Cloud URL here after deployment]_

## Project Structure
```text
solution/
├── app.py                              # Streamlit web application (Image, Video, Webcam)
├── model/
│   ├── __init__.py
│   ├── preprocess.py                   # Resizing, BGR conversion, CLAHE enhancement
│   └── predict.py                      # YOLO detector, HSV/spatial classifier, inference()
├── notebooks/
│   └── traffic_light_detection.ipynb   # EDA, preprocessing, training, evaluation, export
├── requirements.txt
├── CONTRIBUTIONS.md
├── README.md
└── .gitignore
```

## Running Locally
1. **Create and activate a virtual environment** (Python 3.10+ recommended):
   ```bash
   python -m venv .venv
   # Windows PowerShell:
   .\.venv\Scripts\Activate.ps1
   # macOS / Linux:
   source .venv/bin/activate
   ```
2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```
3. **Run the Streamlit app**:
   ```bash
   streamlit run app.py
   ```
4. **Open the Jupyter Notebook** (optional, for experiments & training):
   ```bash
   jupyter notebook notebooks/traffic_light_detection.ipynb
   ```

## Dataset Used
- **Pretrained Object Detection**: COCO (`traffic light` class ID `9`) via Ultralytics YOLOv8.
- **Recommended Fine-Tuning Datasets**: [Bosch Small Traffic Lights Dataset (BSTLD)](https://hci.iwr.uni-heidelberg.de/content/bosch-small-traffic-lights-dataset) and [LISA Traffic Light Dataset](https://www.kaggle.com/datasets/mbornoe/lisa-traffic-light-dataset).

## Team Contributions
See [CONTRIBUTIONS.md](CONTRIBUTIONS.md) for each team member's role and deliverables.
