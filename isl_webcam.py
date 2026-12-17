import os
import json
from collections import deque
import cv2
import numpy as np
from tensorflow import keras

MODEL_PATH = "isl_90_finetuned_final.keras"
LABELS_PATH = "class_names_90.json"
IMG_SIZE = (160, 160)

CONF_THRESHOLD = 0.60      # Minimum confidence (60%) to accept a sign
PREDICT_EVERY_N_FRAMES = 3 # Keeps webcam video smooth on CPU
SMOOTH_WINDOW = 5          # Averages probabilities over last 5 predictions
HOLD_STEPS = 5             # Hold the same sign steady to append it to output

assert os.path.exists(MODEL_PATH), f"Model file not found: {MODEL_PATH}"
assert os.path.exists(LABELS_PATH), f"Labels file not found: {LABELS_PATH}"

print("Loading ISL model...")
model = keras.models.load_model(MODEL_PATH)
with open(LABELS_PATH, "r") as f:
    class_names = json.load(f)
print(f"Loaded {len(class_names)} classes.")


def get_category(label: str) -> str:
    clean = label.strip()
    if clean.isdigit():
        return "NUMBER"
    if len(clean) == 1 and clean.isalpha():
        return "ALPHABET"
    return "WORD / SIGN"


def center_square_crop(frame):
    h, w, _ = frame.shape
    side = min(h, w)
    x1 = (w - side) // 2
    y1 = (h - side) // 2
    return frame[y1:y1 + side, x1:x1 + side], (x1, y1, x1 + side, y1 + side)


cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
if not cap.isOpened():
    cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise RuntimeError("Could not open webcam. Close any other app using the camera.")

prob_buffer = deque(maxlen=SMOOTH_WINDOW)
detected_sequence = []

frame_count = 0
current_label = "Waiting..."
current_category = ""
current_conf = 0.0
top3_display = []

candidate_label = None
candidate_streak = 0
last_locked_label = None
mirror_feed = False

print("Camera started! Click the video window and press 'Q' to quit.")

try:
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to grab camera frame.")
            break

        if mirror_feed:
            frame = cv2.flip(frame, 1)

        crop_bgr, (x1, y1, x2, y2) = center_square_crop(frame)
        frame_count += 1

        if frame_count % PREDICT_EVERY_N_FRAMES == 0:
            crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
            resized = cv2.resize(crop_rgb, IMG_SIZE, interpolation=cv2.INTER_AREA)
            img_batch = np.expand_dims(resized.astype("float32"), axis=0)

            probs = model(img_batch, training=False).numpy()[0]
            prob_buffer.append(probs)

            avg_probs = np.mean(prob_buffer, axis=0)
            top3_idx = np.argsort(avg_probs)[::-1][:3]
            best_idx = top3_idx[0]
            best_conf = float(avg_probs[best_idx])
            best_label = class_names[best_idx]

            top3_display = [
                f"{class_names[i]}: {avg_probs[i]*100:.0f}%"
                for i in top3_idx
            ]

            if best_conf >= CONF_THRESHOLD:
                current_label = best_label
                current_category = get_category(best_label)
                current_conf = best_conf

                if best_label == candidate_label:
                    candidate_streak += 1
                else:
                    candidate_label = best_label
                    candidate_streak = 1

                if candidate_streak == HOLD_STEPS and best_label != last_locked_label:
                    detected_sequence.append(best_label)
                    last_locked_label = best_label
            else:
                current_label = "Uncertain"
                current_category = ""
                current_conf = best_conf
                candidate_label = None
                candidate_streak = 0
                last_locked_label = None

        h, w, _ = frame.shape
        box_color = (0, 220, 0) if current_conf >= CONF_THRESHOLD else (0, 180, 255)
        cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, 2)

        cv2.rectangle(frame, (0, 0), (w, 82), (25, 25, 25), -1)
        if current_category:
            header_text = f"[{current_category}]  {current_label}  ({current_conf*100:.1f}%)"
        else:
            header_text = f"{current_label}  ({current_conf*100:.1f}%)"

        cv2.putText(frame, header_text, (15, 36),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, box_color, 2, cv2.LINE_AA)

        if top3_display:
            cv2.putText(frame, "Top 3: " + " | ".join(top3_display), (15, 68),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (210, 210, 210), 1, cv2.LINE_AA)

        cv2.rectangle(frame, (0, h - 75), (w, h), (25, 25, 25), -1)
        sentence_text = " ".join(detected_sequence[-10:]) if detected_sequence else "(Hold a sign steady to add text)"
        cv2.putText(frame, f"Output: {sentence_text}", (15, h - 42),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(frame, "Keys: [Q] Quit | [C] Clear | [Backspace] Undo | [M] Mirror", (15, h - 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, (180, 180, 180), 1, cv2.LINE_AA)

        cv2.imshow("ISL Live Sign-to-Text (MobileNetV2)", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("c"):
            detected_sequence.clear()
            last_locked_label = None
        elif key == 8 and detected_sequence:
            detected_sequence.pop()
            last_locked_label = None
        elif key == ord("m"):
            mirror_feed = not mirror_feed

finally:
    cap.release()
    cv2.destroyAllWindows()
    print("Webcam closed cleanly.")
