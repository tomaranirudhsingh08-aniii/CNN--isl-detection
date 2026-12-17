import os
import urllib.request
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

HAND_MODEL_PATH = "hand_landmarker.task"
POSE_MODEL_PATH = "pose_landmarker_lite.task"

HAND_URLS = [
    "https://huggingface.co/litert-community/MediaPipe-HandLandmarker-Full/resolve/main/hand_landmarker.task",
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task",
]
POSE_URLS = [
    "https://huggingface.co/litert-community/MediaPipe-PoseLandmarker-Lite/resolve/main/pose_landmarker_lite.task",
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task",
]

# 11 upper-body anchor landmarks: nose, eyes, mouth, shoulders, elbows, wrists
POSE_IDS = [0, 2, 5, 9, 10, 11, 12, 13, 14, 15, 16]

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (0, 9), (9, 10), (10, 11), (11, 12),
    (0, 13), (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20),
    (5, 9), (9, 13), (13, 17),
]
POSE_CONNECTIONS = [
    (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
    (0, 2), (0, 5), (9, 10),
]


def _download_if_missing(path, urls):
    if os.path.exists(path):
        return
    print(f"Downloading {path}...")
    for url in urls:
        try:
            urllib.request.urlretrieve(url, path)
            print(f"Saved {path}")
            return
        except Exception as exc:
            print(f"  Attempt failed ({url}): {exc}")
    raise RuntimeError(f"Could not download {path}. Check internet connection.")


def create_detectors(hand_conf=0.35, pose_conf=0.35):
    _download_if_missing(HAND_MODEL_PATH, HAND_URLS)
    _download_if_missing(POSE_MODEL_PATH, POSE_URLS)

    hand_opts = vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=HAND_MODEL_PATH),
        running_mode=vision.RunningMode.IMAGE,
        num_hands=2,
        min_hand_detection_confidence=hand_conf,
        min_hand_presence_confidence=hand_conf,
    )
    pose_opts = vision.PoseLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=POSE_MODEL_PATH),
        running_mode=vision.RunningMode.IMAGE,
        num_poses=1,
        min_pose_detection_confidence=pose_conf,
        min_pose_presence_confidence=pose_conf,
    )
    return (
        vision.HandLandmarker.create_from_options(hand_opts),
        vision.PoseLandmarker.create_from_options(pose_opts),
    )


def extract_features(rgb_img, hand_detector, pose_detector):
    """
    Returns (features, hand_res, pose_res) where features has shape (53, 6):
      - rows 0..20  : Left slot hand  [x_body, y_body, z_body, x_local, y_local, z_local]
      - rows 21..41 : Right slot hand [x_body, y_body, z_body, x_local, y_local, z_local]
      - rows 42..52 : Upper-body pose [x_body, y_body, z_body, 0, 0, 0]
    Returns (None, hand_res, None) if no hand is detected.
    """
    h, w = rgb_img.shape[:2]
    mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb_img))

    hand_res = hand_detector.detect(mp_img)
    if not hand_res.hand_landmarks:
        return None, hand_res, None

    pose_res = pose_detector.detect(mp_img)

    # 1. Body anchor & scale in aspect-ratio-safe pixel coordinates
    pose_feat = np.zeros((len(POSE_IDS), 6), dtype=np.float32)
    if pose_res.pose_landmarks:
        plm = pose_res.pose_landmarks[0]
        ls = np.array([plm[11].x * w, plm[11].y * h, plm[11].z * w], dtype=np.float32)
        rs = np.array([plm[12].x * w, plm[12].y * h, plm[12].z * w], dtype=np.float32)
        origin = (ls + rs) * 0.5
        scale = max(float(np.linalg.norm(ls[:2] - rs[:2])), 0.05 * max(w, h))

        for i, pid in enumerate(POSE_IDS):
            pt = np.array([plm[pid].x * w, plm[pid].y * h, plm[pid].z * w], dtype=np.float32)
            pose_feat[i, :3] = (pt - origin) / scale
    else:
        origin = np.array([0.5 * w, 0.5 * h, 0.0], dtype=np.float32)
        scale = 0.25 * max(w, h)

    # 2. Hands (both body-relative position AND wrist-relative finger shape)
    slots = {"Left": np.zeros((21, 6), dtype=np.float32), "Right": np.zeros((21, 6), dtype=np.float32)}
    filled = {"Left": False, "Right": False}

    for h_lms, h_info in zip(hand_res.hand_landmarks, hand_res.handedness):
        label = h_info[0].category_name if h_info else "Left"
        if label not in slots:
            label = "Left"
        if filled[label]:
            other = "Right" if label == "Left" else "Left"
            if not filled[other]:
                label = other
            else:
                continue

        pts = np.array([[lm.x * w, lm.y * h, lm.z * w] for lm in h_lms], dtype=np.float32)
        body_pts = (pts - origin) / scale

        wrist = pts[0]
        palm_size = max(float(np.linalg.norm(pts[9, :2] - wrist[:2])), 1e-3 * max(w, h))
        local_pts = (pts - wrist) / palm_size

        slots[label] = np.concatenate([body_pts, local_pts], axis=1)
        filled[label] = True

    features = np.concatenate([slots["Left"], slots["Right"], pose_feat], axis=0)
    features = np.clip(features, -5.0, 5.0)
    return features, hand_res, pose_res


def draw_skeleton_bgr(frame_bgr, hand_res, pose_res):
    """Draws hand and upper-body landmarks onto a BGR frame for live feedback."""
    h, w = frame_bgr.shape[:2]

    if pose_res and pose_res.pose_landmarks:
        plm = pose_res.pose_landmarks[0]
        for a, b in POSE_CONNECTIONS:
            p1 = (int(plm[a].x * w), int(plm[a].y * h))
            p2 = (int(plm[b].x * w), int(plm[b].y * h))
            cv2.line(frame_bgr, p1, p2, (200, 180, 0), 2, cv2.LINE_AA)
        for pid in POSE_IDS:
            pt = (int(plm[pid].x * w), int(plm[pid].y * h))
            cv2.circle(frame_bgr, pt, 3, (255, 220, 0), -1)

    if hand_res and hand_res.hand_landmarks:
        for h_lms in hand_res.hand_landmarks:
            for a, b in HAND_CONNECTIONS:
                p1 = (int(h_lms[a].x * w), int(h_lms[a].y * h))
                p2 = (int(h_lms[b].x * w), int(h_lms[b].y * h))
                cv2.line(frame_bgr, p1, p2, (0, 255, 100), 2, cv2.LINE_AA)
            for lm in h_lms:
                pt = (int(lm.x * w), int(lm.y * h))
                cv2.circle(frame_bgr, pt, 3, (0, 120, 255), -1)
