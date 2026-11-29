# Baby Facial Expression Recognition

An end-to-end computer vision and deep learning pipeline that detects faces and classifies facial expressions into three categories (**Distress**, **Laugh**, and **Normal**) in real time using TensorFlow/Keras and OpenCV.

## Project Structure

- `1_prepare_faces.py` — Detects and crops facial regions from raw images to build a clean training dataset.
- `2_train_model.py` — Fine-tunes a convolutional neural network (ResNet50V2 / MobileNetV2) on the cropped facial dataset and exports the trained model weights (`baby_expression_model.keras`) and class mappings (`class_names.json`).
- `3_live_webcam.py` — Captures live webcam frames using OpenCV, detects faces, and runs real-time expression inference.
- `main.py` — Main entry point for running the project workflow.
- `class_names.json` — Label mapping for the three target expression classes (`Distress`, `Laugh`, `Normal`).
- `pyproject.toml` & `uv.lock` — Dependency configuration and locked package versions managed with `uv`.

## Tech Stack

- **Language:** Python 3.12+
- **Deep Learning:** TensorFlow / Keras (ResNet50V2 / MobileNetV2)
- **Computer Vision:** OpenCV (`cv2`)
- **Environment & Packaging:** `uv`

## Setup & Usage

1. **Install dependencies:**
   ```bash
   uv sync
