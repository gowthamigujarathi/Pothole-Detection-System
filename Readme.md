# Pothole Detection System using YOLOv8

An automated pothole detection system built using **YOLOv8, Python, and OpenCV** to identify potholes in road images. The project uses a fine-tuned deep learning model and provides an application for image-based pothole detection.

## Project Overview

- Detect potholes in road images using YOLOv8.
- Fine-tune a pre-trained YOLOv8 model on a custom pothole dataset.
- Perform object detection with bounding boxes and confidence scores.
- Provide an application for uploading images and viewing detection results.
- Display the number of detected potholes and save processed images.

## Tech Stack

- **Language:** Python
- **Deep Learning:** YOLOv8
- **Framework:** PyTorch, Ultralytics
- **Image Processing:** OpenCV
- **Web Application:** Streamlit (if used in app.py)

## Dataset

- **Dataset Name:** Pothole Detection
- **Source:** Kaggle
- **Images:** Road images containing potholes
- **Annotations:** Original annotation files converted into YOLO format for model training (if applicable).
- **Purpose:** Used for fine-tuning the pre-trained YOLOv8 model.

The dataset is not included in this repository due to its size.

## Model Training

- **Base Model:** Pre-trained YOLOv8
- **Training Approach:** Transfer Learning / Fine-tuning
- **Task:** Object Detection
- **Number of Classes:** 1 (Pothole)
- **Model Weights:** best.pt

The model was fine-tuned using a custom pothole dataset to improve its ability to identify potholes in road images.

## Model Performance

The model was evaluated on a validation dataset.

| Metric | Score |
|---|---:|
| Precision | 0.91 |
| Recall | 0.775 |
| mAP@50 | 0.859 |
| mAP@50-95 | 0.505 |

## Application Features

- Upload road images for pothole detection.
- Detect potholes using the trained YOLOv8 model.
- Display bounding boxes and confidence scores.
- Show the total number of detected potholes.
- Download the processed output image.

## Project Structure

```text
Pothole-Detection-System/
│
├── app.py
├── predict.py
├── train.ipynb
├── best.pt
├── index.html
├── output.jpg
├── test.webp
├── requirements.txt
├── Readme.md
└── .gitignore
```

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/gowthamigujarathi/Pothole-Detection-System.git

cd Pothole-Detection-System
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

Activate it:

Windows:
```bash
venv\\Scripts\\activate
```

Linux/macOS:
```bash
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

## Run the Application

If the application is built using Streamlit:

```bash
streamlit run app.py
```

## Run Prediction Script

```bash
python predict.py
```

## Future Enhancements

- Real-time pothole detection using mobile cameras.
- GPS-based pothole location mapping.
- Integration with smart road monitoring systems.
- Video-based pothole detection.
