import os
import json
from collections import deque
import cv2
import numpy as np
from tensorflow import keras
from isl_features import create_detectors, extract_features, draw_skeleton_bgr

MODEL_PATH = "isl_landmark_cnn.keras"
LABELS_PATH = "class_names_landmark.json"

CONF_THRESHOLD = 0.65   # Minimum confidence for Top-1 lock
SMOOTH_WINDOW = 6       # Smooths probabilities over last 6 frames
HOLD_STEPS = 8          # Hold steady briefly to add to output text

assert os.path.exists(MODEL_PATH), f"Model not found: {MODEL_PATH}"
assert os.path.exists(LABELS_PATH), f"Labels not found: {LABELS_PATH}"

print("Loading Landmark 1D-CNN model...")
model = keras.models.load_model(MODEL_PATH)
with open(LABELS_PATH, "r") as f:
    class_names = json.load(f)
print(f"Loaded {len(class_names)} ISL classes.")

hand_det, pose_det = create_detectors(hand_conf=0.45, pose_conf=0.40)


def get_category(label: str) -> str:
    clean = label.strip()
    if clean.isdigit():
        return "NUMBER"
    if len(clean) == 1 and clean.isalpha():
        return "ALPHABET"
    return "WORD / SIGN"


cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
if not cap.isOpened():
    cap = cv2.VideoCapture(0)
if not cap.isOpened():
    hand_det.close()
    pose_det.close()
    raise RuntimeError("Could not open webcam. Close any other app using the camera.")

prob_buffer = deque(maxlen=SMOOTH_WINDOW)
detected_sequence = []

candidate_label = None
candidate_streak = 0
last_locked_label = None
mirror_preview = True  # Preview looks like a mirror; model always sees unmirrored dataset view

print("Webcam started! Press 'Q' inside the camera window to quit.")

try:
    while True:
        ret, raw_bgr = cap.read()
        if not ret:
            break

        # 1. Run MediaPipe on unmirrored frame (matches dataset orientation)
        raw_rgb = cv2.cvtColor(raw_bgr, cv2.COLOR_BGR2RGB)
        feat, hand_res, pose_res = extract_features(raw_rgb, hand_det, pose_det)

        # Draw skeleton on a copy of the frame
        vis_bgr = raw_bgr.copy()
        draw_skeleton_bgr(vis_bgr, hand_res, pose_res)
        if mirror_preview:
            vis_bgr = cv2.flip(vis_bgr, 1)

        # 2. Predict ONLY when at least one hand is detected
        if feat is None:
            prob_buffer.clear()
            candidate_label = None
            candidate_streak = 0
            last_locked_label = None
            header_text = "Show hand(s) to sign"
            top3_text = "Waiting for MediaPipe hand detection..."
            banner_color = (0, 200, 255)
        else:
            probs = model(np.expand_dims(feat, axis=0), training=False).numpy()[0]
            prob_buffer.append(probs)
            avg_probs = np.mean(prob_buffer, axis=0)

            top3_idx = np.argsort(avg_probs)[::-1][:3]
            best_idx = top3_idx[0]
            best_conf = float(avg_probs[best_idx])
            best_label = class_names[best_idx]

            top3_text = "Top 3: " + " | ".join(
                f"{class_names[i]} ({avg_probs[i]*100:.0f}%)" for i in top3_idx
            )

            if best_conf >= CONF_THRESHOLD:
                cat = get_category(best_label)
                header_text = f"[{cat}]  {best_label}  ({best_conf*100:.1f}%)"
                banner_color = (0, 230, 0)

                if best_label == candidate_label:
                    candidate_streak += 1
                else:
                    candidate_label = best_label
                    candidate_streak = 1

                if candidate_streak == HOLD_STEPS and best_label != last_locked_label:
                    detected_sequence.append(best_label)
                    last_locked_label = best_label
            else:
                header_text = f"Uncertain -> {best_label}? ({best_conf*100:.1f}%)"
                banner_color = (0, 180, 255)
                candidate_label = None
                candidate_streak = 0

        # 3. Draw HUD overlay
        h, w = vis_bgr.shape[:2]
        cv2.rectangle(vis_bgr, (0, 0), (w, 82), (20, 20, 20), -1)
        cv2.putText(vis_bgr, header_text, (15, 36),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.85, banner_color, 2, cv2.LINE_AA)
        cv2.putText(vis_bgr, top3_text, (15, 68),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (220, 220, 220), 1, cv2.LINE_AA)

        cv2.rectangle(vis_bgr, (0, h - 75), (w, h), (20, 20, 20), -1)
        seq_text = " ".join(detected_sequence[-10:]) if detected_sequence else "(Hold any ISL sign steady to add text)"
        cv2.putText(vis_bgr, f"Output: {seq_text}", (15, h - 42),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(vis_bgr, "[Q] Quit | [C] Clear | [Backspace] Undo | [M] Mirror Preview", (15, h - 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.46, (180, 180, 180), 1, cv2.LINE_AA)

        cv2.imshow("ISL Sign-to-Text (MediaPipe + 1D CNN)", vis_bgr)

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
            mirror_preview = not mirror_preview

finally:
    cap.release()
    hand_det.close()
    pose_det.close()
    cv2.destroyAllWindows()
    print("Webcam closed cleanly.")
