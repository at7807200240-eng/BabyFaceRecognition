Baby Facial Expression Recognition (Distress Monitor API)
A real-time infant facial expression recognition system built with a hybrid EfficientNetV2B0 + XGBoost architecture and served via FastAPI and Docker. The system classifies infant facial expressions into Distress vs. Normal, prioritizing high distress recall for reliable monitoring.

Model Architecture & Performance
Instead of relying solely on an end-to-end softmax layer on limited infant facial data, this pipeline decouples representation learning from tabular classification:

Feature Extraction (EfficientNetV2B0): Pretrained ImageNet backbone (include_top=False, global average pooling) extracts dense spatial embeddings from preprocessed face crops.

Classification (XGBoost): Gradient-boosted decision trees trained on the extracted embeddings output calibrated class probabilities (distress vs. normal).

Validation Accuracy: ~81%

Distress Recall: 94% (tuned to minimize false negatives on distress events)

Project Structure
Plaintext
BabyFaceRecognition/
├── 2_train_model.py           # Hybrid EfficientNetV2B0 + XGBoost training pipeline
├── main.py                    # FastAPI application (/predict image endpoint & /video_feed MJPEG stream)
├── xgb_baby_classifier.json   # Trained XGBoost model weights
├── class_names.json           # Binary class label mapping
├── Dockerfile                 # Container definition (Python 3.12-slim)
├── requirements.txt           # Version-locked dependencies
├── .dockerignore
├── .gitignore
└── README.md
(Note: feature_extractor.keras is excluded from Git due to file size limits. Running 2_train_model.py generates both feature_extractor.keras and xgb_baby_classifier.json from binary_dataset/distress/ and binary_dataset/normal/, or you can run the pre-built image directly from Docker Hub below.)

Quick Start with Docker (Recommended)
Run the pre-built container directly from Docker Hub with zero Python or dependency setup:

Bash
docker pull at7807200240/baby-distress-api:v1
docker run -d -p 8000:8000 --name baby-monitor at7807200240/baby-distress-api:v1
(Replace at7807200240 above with your exact Docker Hub username if different.)

Once running, open the interactive Swagger UI in your browser:

API Docs: [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)

Example POST /predict Request
Bash
curl -X POST "http://127.0.0.1:8000/predict" \
  -H "accept: application/json" \
  -H "Content-Type: multipart/form-data" \
  -F "file=@sample_face.jpg"
Sample Response:

JSON
{
  "prediction": "distress",
  "confidence": 0.8787,
  "probabilities": {
    "distress": 0.8787,
    "normal": 0.1213
  }
}
Local Setup & Training
Create a virtual environment & install dependencies:

Bash
python -m venv .venv
source .venv/bin/activate        # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
Train the model (expects pre-cropped face images in binary_dataset/):

Bash
python 2_train_model.py
Run the FastAPI server locally (supports both /predict and live webcam /video_feed):

Bash
uvicorn main:app --host 0.0.0.0 --port 8000
Tech Stack
Deep Learning & ML: TensorFlow / Keras (EfficientNetV2B0), XGBoost, Scikit-Learn

Computer Vision: OpenCV, MediaPipe

Backend & Deployment: FastAPI, Uvicorn, Docker
