import os
import cv2

RAW_DIR = "raw_dataset"
CROPPED_DIR = "cropped_dataset"
IMG_SIZE = 224

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

def crop_all_faces():
    if not os.path.exists(RAW_DIR):
        print(f"Error: '{RAW_DIR}' not found inside {os.getcwd()}")
        return

    total_saved = 0
    for class_name in sorted(os.listdir(RAW_DIR)):
        src_folder = os.path.join(RAW_DIR, class_name)
        if not os.path.isdir(src_folder):
            continue

        dst_folder = os.path.join(CROPPED_DIR, class_name)
        os.makedirs(dst_folder, exist_ok=True)

        saved_in_class = 0
        for filename in os.listdir(src_folder):
            img_path = os.path.join(src_folder, filename)
            img = cv2.imread(img_path)
            if img is None:
                continue

            h, w, _ = img.shape
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(
                gray, scaleFactor=1.1, minNeighbors=4, minSize=(40, 40)
            )

            if len(faces) > 0:
                x, y, fw, fh = max(faces, key=lambda b: b[2] * b[3])

                pad_w = int(fw * 0.15)
                pad_h = int(fh * 0.15)
                x1 = max(0, x - pad_w)
                y1 = max(0, y - pad_h)
                x2 = min(w, x + fw + pad_w)
                y2 = min(h, y + fh + pad_h)

                face = img[y1:y2, x1:x2]
                if face.size > 0:
                    face_resized = cv2.resize(face, (IMG_SIZE, IMG_SIZE))
                    out_path = os.path.join(dst_folder, f"crop_{saved_in_class}_{filename}")
                    cv2.imwrite(out_path, face_resized)
                    saved_in_class += 1
                    total_saved += 1

        print(f"[{class_name}] Cropped & saved {saved_in_class} faces.")

    print(f"\nDone! Total cropped faces saved: {total_saved}")

if __name__ == "__main__":
    crop_all_faces()