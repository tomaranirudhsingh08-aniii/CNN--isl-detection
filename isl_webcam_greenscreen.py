import os
import json
import urllib.request
from collections import deque
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
from tensorflow import keras

# --- Settings ---
MODEL_PATH = "isl_90_finetuned_final.keras"
LABELS_PATH = "class_names_90.json"
SEG_MODEL_PATH = "selfie_segmenter.tflite"
SEG_URLS = [
    "https://huggingface.co/litert-community/MediaPipe-ImageSegmenter-Selfie-Square/resolve/main/selfie_segmenter.tflite",
    "https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_segmenter/float16/latest/selfie_segmenter.tflite",
]

IMG_SIZE = (160, 160)
GREEN_RGB = np.array([76, 178, 72], dtype=np.uint8)  # Matches Img-ISL-PICT green screen

CONF_THRESHOLD = 0.78      # Higher cutoff reduces random background guesses
PREDICT_EVERY_N_FRAMES = 3
SMOOTH_WINDOW = 5
HOLD_STEPS = 6

assert os.path.exists(MODEL_PATH), f"Model file not found: {MODEL_PATH}"
assert os.path.exists(LABELS_PATH), f"Labels file not found: {LABELS_PATH}"

# Download MediaPipe selfie segmenter once if missing
if not os.path.exists(SEG_MODEL_PATH):
    print("Downloading MediaPipe selfie_segmenter.tflite (~250 KB)...")
    downloaded = False
    for url in SEG_URLS:
        try:
            urllib.request.urlretrieve(url, SEG_MODEL_PATH)
            downloaded = True
            break
        except Exception as exc:
            print(f"Download attempt failed ({url}): {exc}")
    if not downloaded:
        raise RuntimeError("Could not download selfie_segmenter.tflite. Check internet access.")

print("Loading ISL CNN model...")
model = keras.models.load_model(MODEL_PATH)
with open(LABELS_PATH, "r") as f:
    class_names = json.load(f)
print(f"Loaded {len(class_names)} ISL classes.")

# Initialize MediaPipe ImageSegmenter (Tasks API)
seg_options = vision.ImageSegmenterOptions(
    base_options=mp_python.BaseOptions(model_asset_path=SEG_MODEL_PATH),
    running_mode=vision.RunningMode.IMAGE,
    output_category_mask=False,
    output_confidence_masks=True,
)
segmenter = vision.ImageSegmenter.create_from_options(seg_options)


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


def apply_virtual_green_screen(crop_rgb, invert_mask=False):
    mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(crop_rgb))
    result = segmenter.segment(mp_img)

    # selfie_segmenter.tflite outputs person confidence (0 = background, 1 = person)
    masks = result.confidence_masks
    person_prob = np.squeeze(masks[0].numpy_view() if len(masks) == 1 else masks[-1].numpy_view())

    h_c, w_c = crop_rgb.shape[:2]
    if person_prob.shape[:2] != (h_c, w_c):
        person_prob = cv2.resize(person_prob, (w_c, h_c), interpolation=cv2.INTER_LINEAR)

    person_prob = cv2.GaussianBlur(person_prob, (5, 5), 0)
    fg_mask = person_prob > 0.5
    if invert_mask:
        fg_mask = ~fg_mask

    mask_3ch = np.repeat(fg_mask[:, :, np.newaxis], 3, axis=2)
    green_bg = np.broadcast_to(GREEN_RGB, crop_rgb.shape)
    return np.where(mask_3ch, crop_rgb, green_bg)


cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
if not cap.isOpened():
    cap = cv2.VideoCapture(0)
if not cap.isOpened():
    segmenter.close()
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

mirror_feed = True       # Natural selfie view (press M to flip if left/right signs look reversed)
use_green_screen = True  # Press G to toggle virtual green screen
invert_mask = False      # Press I only if background & person look swapped
paused = False           # Press P to pause output typing while resting hands

print("Camera started! Center yourself inside the square. Press 'Q' to quit.")

try:
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if mirror_feed:
            frame = cv2.flip(frame, 1)

        crop_bgr, (x1, y1, x2, y2) = center_square_crop(frame)
        crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)

        if use_green_screen:
            processed_rgb = apply_virtual_green_screen(crop_rgb, invert_mask=invert_mask)
            # Show the virtual green screen live inside the box so you see what the CNN sees
            frame[y1:y2, x1:x2] = cv2.cvtColor(processed_rgb, cv2.COLOR_RGB2BGR)
        else:
            processed_rgb = crop_rgb

        frame_count += 1

        if not paused and frame_count % PREDICT_EVERY_N_FRAMES == 0:
            resized = cv2.resize(processed_rgb, IMG_SIZE, interpolation=cv2.INTER_AREA)
            img_batch = np.expand_dims(resized.astype("float32"), axis=0)

            probs = model(img_batch, training=False).numpy()[0]
            prob_buffer.append(probs)

            avg_probs = np.mean(prob_buffer, axis=0)
            top3_idx = np.argsort(avg_probs)[::-1][:3]
            best_idx = top3_idx[0]
            best_conf = float(avg_probs[best_idx])
            best_label = class_names[best_idx]

            top3_display = [f"{class_names[i]}: {avg_probs[i]*100:.0f}%" for i in top3_idx]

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

        # --- Draw UI Overlay ---
        h, w, _ = frame.shape
        box_color = (0, 220, 0) if (current_conf >= CONF_THRESHOLD and not paused) else (0, 180, 255)
        cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, 2)

        cv2.rectangle(frame, (0, 0), (w, 82), (25, 25, 25), -1)
        if paused:
            header_text = "PAUSED (Press P to resume)"
        elif current_category:
            header_text = f"[{current_category}]  {current_label}  ({current_conf*100:.1f}%)"
        else:
            header_text = f"{current_label}  ({current_conf*100:.1f}%)"

        cv2.putText(frame, header_text, (15, 36),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.85, box_color, 2, cv2.LINE_AA)

        status_tag = f"GreenBG: {'ON' if use_green_screen else 'OFF'}"
        sub_text = ("Top 3: " + " | ".join(top3_display) + f"   [{status_tag}]") if top3_display else status_tag
        cv2.putText(frame, sub_text, (15, 68),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (210, 210, 210), 1, cv2.LINE_AA)

        cv2.rectangle(frame, (0, h - 75), (w, h), (25, 25, 25), -1)
        sentence_text = " ".join(detected_sequence[-10:]) if detected_sequence else "(Hold an ISL sign steady to add text)"
        cv2.putText(frame, f"Output: {sentence_text}", (15, h - 42),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(frame, "[Q]Quit [P]Pause [G]GreenBG [I]Invert [M]Mirror [C]Clear [Bksp]Undo", (15, h - 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.44, (180, 180, 180), 1, cv2.LINE_AA)

        cv2.imshow("ISL Live Sign-to-Text (Virtual Green Screen)", frame)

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
            prob_buffer.clear()
        elif key == ord("g"):
            use_green_screen = not use_green_screen
            prob_buffer.clear()
        elif key == ord("i"):
            invert_mask = not invert_mask
            prob_buffer.clear()
        elif key == ord("p"):
            paused = not paused
            prob_buffer.clear()

finally:
    cap.release()
    segmenter.close()
    cv2.destroyAllWindows()
    print("Webcam closed cleanly.")
