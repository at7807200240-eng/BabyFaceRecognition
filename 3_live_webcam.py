import json
import cv2
import numpy as np
import tensorflow as tf
from collections import deque

MODEL_PATH = "baby_expression_model.keras"
CLASSES_PATH = "class_names.json"
IMG_SIZE = (160, 160)
CONFIDENCE_THRESHOLD = 0.50
SMOOTHING_WINDOW = 10
PROCESS_EVERY_N_FRAMES = 3

def run_live_detector():
    # Load trained model and class order
    model = tf.keras.models.load_model(MODEL_PATH)
    with open(CLASSES_PATH, "r") as f:
        classes = json.load(f)

    # Built-in OpenCV face detector
    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )

    pred_history = deque(maxlen=SMOOTHING_WINDOW)
    frame_count = 0
    current_label = "Scanning..."
    current_conf = 0.0
    is_alert = False

    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    if not cap.isOpened():
        print("Error: Could not open laptop webcam.")
        return

    print("Webcam active. Press 'Q' on the video window to quit.")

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
            # Track the primary/largest face in view
            x, y, fw, fh = max(faces, key=lambda b: b[2] * b[3])
            pad_w = int(fw * 0.15)
            pad_h = int(fh * 0.15)

            x1 = max(0, x - pad_w)
            y1 = max(0, y - pad_h)
            x2 = min(w, x + fw + pad_w)
            y2 = min(h, y + fh + pad_h)

            # Run prediction every 3rd frame for smooth CPU FPS
            if frame_count % PROCESS_EVERY_N_FRAMES == 0:
                face_crop = frame[y1:y2, x1:x2]
                if face_crop.size > 0:
                    face_rgb = cv2.cvtColor(face_crop, cv2.COLOR_BGR2RGB)
                    resized = cv2.resize(face_rgb, IMG_SIZE)
                    input_tensor = np.expand_dims(resized, axis=0)

                    preds = model.predict(input_tensor, verbose=0)[0]
                    pred_history.append(preds)

                    # Average across the last 10 predictions to eliminate flicker
                    avg_preds = np.mean(pred_history, axis=0)
                    best_idx = int(np.argmax(avg_preds))
                    current_conf = float(avg_preds[best_idx])

                    if current_conf >= CONFIDENCE_THRESHOLD:
                        current_label = classes[best_idx]
                        is_alert = current_label.lower() in {"distress", "cry", "crying", "angry"}
                    else:
                        current_label = "Uncertain"
                        is_alert = False

            # Red bounding box for Distress, green for Laugh/Normal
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
                2
            )
        else:
            pred_history.clear()

        cv2.imshow("Live Baby Emotion Detector (Press Q to Quit)", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    run_live_detector()