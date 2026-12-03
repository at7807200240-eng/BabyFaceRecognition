import json
import cv2
import numpy as np
import tensorflow as tf
from xgboost import XGBClassifier
from collections import deque
from fastapi import FastAPI, File, UploadFile
from fastapi.responses import HTMLResponse, StreamingResponse

EXTRACTOR_PATH = "feature_extractor.keras"
XGB_PATH = "xgb_baby_classifier.json"
CLASSES_PATH = "class_names.json"
IMG_SIZE = (224, 224)
DISTRESS_THRESHOLD = 0.62
SMOOTHING_WINDOW = 5
PROCESS_EVERY_N_FRAMES = 2

app = FastAPI(title="Baby Distress Monitor API")

# Load models once at server startup
extractor = tf.keras.models.load_model(EXTRACTOR_PATH)
xgb_clf = XGBClassifier()
xgb_clf.load_model(XGB_PATH)

with open(CLASSES_PATH, "r") as f:
    classes = json.load(f)  # ['distress', 'normal']

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)


def classify_face_crop(bgr_crop: np.ndarray):
    rgb = cv2.cvtColor(bgr_crop, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, IMG_SIZE)
    tensor = np.expand_dims(resized, axis=0)
    embedding = extractor.predict(tensor, verbose=0)
    probs = xgb_clf.predict_proba(embedding)[0]
    return probs


def generate_video_frames():
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    pred_history = deque(maxlen=SMOOTHING_WINDOW)
    frame_count = 0
    current_label = "Scanning..."
    current_conf = 0.0
    is_alert = False

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame_count += 1
            h, w, _ = frame.shape
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(
                gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60)
            )

            if len(faces) > 0:
                x, y, fw, fh = max(faces, key=lambda b: b[2] * b[3])
                pad_w = int(fw * 0.15)
                pad_h = int(fh * 0.15)

                x1 = max(0, x - pad_w)
                y1 = max(0, y - pad_h)
                x2 = min(w, x + fw + pad_w)
                y2 = min(h, y + fh + pad_h)

                if frame_count % PROCESS_EVERY_N_FRAMES == 0:
                    face_crop = frame[y1:y2, x1:x2]
                    if face_crop.size > 0:
                        probs = classify_face_crop(face_crop)
                        pred_history.append(probs)

                        avg_preds = np.mean(pred_history, axis=0)
                        distress_idx = classes.index("distress") if "distress" in classes else 0
                        normal_idx = 1 - distress_idx

                        distress_prob = float(avg_preds[distress_idx])
                        normal_prob = float(avg_preds[normal_idx])

                        if distress_prob >= DISTRESS_THRESHOLD:
                            current_label = "Distress"
                            current_conf = distress_prob
                            is_alert = True
                        else:
                            current_label = "Normal"
                            current_conf = normal_prob
                            is_alert = False

                color = (0, 0, 255) if is_alert else (50, 220, 100)
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

                label_text = f"{current_label.upper()} ({current_conf * 100:.0f}%)"
                cv2.rectangle(frame, (x1, max(0, y1 - 30)), (x1 + 240, y1), color, -1)
                cv2.putText(
                    frame,
                    label_text,
                    (x1 + 6, max(20, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (255, 255, 255),
                    2,
                )
            else:
                pred_history.clear()

            _, buffer = cv2.imencode(".jpg", frame)
            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n" + buffer.tobytes() + b"\r\n"
            )
    finally:
        cap.release()


@app.get("/", response_class=HTMLResponse)
def index():
    return """
    <!DOCTYPE html>
    <html lang="en">
    <head>
        <meta charset="UTF-8" />
        <title>Baby Distress Monitor</title>
        <style>
            body { background: #0f172a; color: #f8fafc; font-family: system-ui, sans-serif;
                   display: flex; flex-direction: column; align-items: center; padding: 32px; margin: 0; }
            h2 { margin-bottom: 16px; font-weight: 600; }
            .viewer { position: relative; width: 640px; max-width: 100%; border-radius: 12px;
                      overflow: hidden; border: 2px solid #334155; background: #020617; }
            video { width: 100%; display: block; }
            canvas { position: absolute; top: 0; left: 0; width: 100%; height: 100%; pointer-events: none; }
            #status { margin-top: 16px; font-size: 1.25rem; font-weight: 600; padding: 10px 22px;
                      border-radius: 8px; background: #1e293b; border: 1px solid #334155; }
            .distress { color: #f87171; border-color: #ef4444 !important; }
            .normal { color: #4ade80; border-color: #22c55e !important; }
            .links { margin-top: 14px; font-size: 0.9rem; color: #94a3b8; }
            .links a { color: #38bdf8; text-decoration: none; }
        </style>
    </head>
    <body>
        <h2>Baby Distress Monitor (EfficientNetV2B0 + XGBoost)</h2>
        <div class="viewer">
            <video id="webcam" autoplay playsinline muted></video>
            <canvas id="overlay"></canvas>
        </div>
        <div id="status">Requesting camera access...</div>
        <div class="links">Testing static images? Open <a href="/docs">/docs</a></div>

        <script>
            const video = document.getElementById("webcam");
            const overlay = document.getElementById("overlay");
            const ctx = overlay.getContext("2d");
            const statusBox = document.getElementById("status");
            const captureCanvas = document.createElement("canvas");
            let inFlight = false;

            navigator.mediaDevices.getUserMedia({ video: { width: 640, height: 480 } })
                .then((stream) => {
                    video.srcObject = stream;
                    statusBox.textContent = "Scanning...";
                    setInterval(sendFrame, 450);
                })
                .catch(() => {
                    statusBox.textContent = "Camera unavailable — use /docs to upload images";
                });

            async function sendFrame() {
                if (inFlight || !video.videoWidth) return;
                inFlight = true;

                captureCanvas.width = video.videoWidth;
                captureCanvas.height = video.videoHeight;
                overlay.width = video.videoWidth;
                overlay.height = video.videoHeight;
                captureCanvas.getContext("2d").drawImage(video, 0, 0);

                captureCanvas.toBlob(async (blob) => {
                    const formData = new FormData();
                    formData.append("file", blob, "frame.jpg");
                    try {
                        const res = await fetch("/predict", { method: "POST", body: formData });
                        const data = await res.json();
                        const pct = (data.confidence * 100).toFixed(1);
                        const isDistress = data.prediction === "distress";

                        statusBox.textContent = `${data.prediction.toUpperCase()} (${pct}%)`;
                        statusBox.className = isDistress ? "distress" : "normal";

                        ctx.clearRect(0, 0, overlay.width, overlay.height);
                        if (data.box) {
                            const [x, y, w, h] = data.box;
                            const color = isDistress ? "#ef4444" : "#22c55e";
                            ctx.strokeStyle = color;
                            ctx.lineWidth = 3;
                            ctx.strokeRect(x, y, w, h);

                            ctx.fillStyle = color;
                            ctx.fillRect(x, Math.max(0, y - 28), 210, 28);
                            ctx.fillStyle = "#ffffff";
                            ctx.font = "bold 15px system-ui, sans-serif";
                            ctx.fillText(`${data.prediction.toUpperCase()} (${pct}%)`, x + 8, Math.max(19, y - 9));
                        }
                    } catch (err) {
                    } finally {
                        inFlight = false;
                    }
                }, "image/jpeg", 0.85);
            }
        </script>
    </body>
    </html>
    """


@app.get("/video_feed")
def video_feed():
    return StreamingResponse(
        generate_video_frames(),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )


@app.post("/predict")
async def predict_image(file: UploadFile = File(...)):
    contents = await file.read()
    np_arr = np.frombuffer(contents, np.uint8)
    img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(40, 40))

    box = None
    if len(faces) > 0:
        x, y, fw, fh = max(faces, key=lambda b: b[2] * b[3])
        pad_w = int(fw * 0.15)
        pad_h = int(fh * 0.15)
        h, w, _ = img.shape
        x1 = max(0, x - pad_w)
        y1 = max(0, y - pad_h)
        x2 = min(w, x + fw + pad_w)
        y2 = min(h, y + fh + pad_h)
        crop = img[y1:y2, x1:x2]
        box = [int(x1), int(y1), int(x2 - x1), int(y2 - y1)]
    else:
        crop = img

    probs = classify_face_crop(crop)
    distress_idx = classes.index("distress") if "distress" in classes else 0
    normal_idx = 1 - distress_idx

    distress_prob = float(probs[distress_idx])
    normal_prob = float(probs[normal_idx])

    if distress_prob >= DISTRESS_THRESHOLD:
        pred_label = "distress"
        conf = distress_prob
    else:
        pred_label = "normal"
        conf = normal_prob

    return {
        "prediction": pred_label,
        "confidence": round(conf, 4),
        "probabilities": {
            "distress": round(distress_prob, 4),
            "normal": round(normal_prob, 4),
        },
        "box": box,
    }
