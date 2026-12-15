from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO

# Custom-trained detection weights (not a depth model).
MODEL_PATH = Path(__file__).resolve().parent / "best.pt"
YOLO_CONFIDENCE = 0.25
YOLO_IMAGE_SIZE = 640

# Training labels are normalized (e.g. "ball red" -> "ball_red").
# The "pillar" class is intentionally ignored.
CLASS_MAP = {
    "ball_red": "red",
    "ball_blue": "blue",
}

_model = None
_class_roles = {}
_device = 0 if torch.cuda.is_available() else "cpu"


def initializeDetector():
    global _model, _class_roles

    if _model is not None:
        return
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

    model = YOLO(str(MODEL_PATH))
    if model.task != "detect":
        raise ValueError(f"Expected a YOLO detection model, got {model.task!r}")

    print("YOLO classes:", model.names)
    roles = {}
    for class_id, name in model.names.items():
        key = str(name).strip().lower().replace(" ", "_").replace("-", "_")
        role = CLASS_MAP.get(key)
        if role in ("red", "blue", "ball"):
            roles[int(class_id)] = role

    if not roles:
        raise ValueError("No ball classes mapped. Edit CLASS_MAP using YOLO classes above.")
    if "ball" not in roles.values() and not {"red", "blue"}.issubset(roles.values()):
        raise ValueError("Map both ball colors, or use 'ball' for a color-independent class.")

    # Warm up before opening the drone connection.
    model.predict(np.zeros((720, 960, 3), dtype=np.uint8),
                  imgsz=YOLO_IMAGE_SIZE, conf=YOLO_CONFIDENCE,
                  device=_device, verbose=False)
    _class_roles = roles
    _model = model
    print(f"YOLO ready. Device: {_device}")


def getBallColor(roi):
    """Color vote inside the central ellipse of a YOLO box."""
    if roi.size == 0:
        return None
    h, w = roi.shape[:2]
    if min(h, w) < 3:
        return None

    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    yy, xx = np.ogrid[:h, :w]
    inner = (((xx - (w - 1) / 2) / (0.40 * w)) ** 2
             + ((yy - (h - 1) / 2) / (0.40 * h)) ** 2 <= 1)

    hue, sat, val = cv2.split(hsv)
    chromatic = inner & (sat >= 60) & (val >= 35)
    red = np.count_nonzero(chromatic & ((hue <= 12) | (hue >= 165)))
    blue = np.count_nonzero(chromatic & (hue >= 90) & (hue <= 135))
    minimum = max(3, 0.10 * np.count_nonzero(inner))

    if red >= minimum and red > 1.5 * blue:
        return "red"
    if blue >= minimum and blue > 1.5 * red:
        return "blue"
    return None


def detectBalls(frame):
    """Return the same object structure as the previous OpenCV detector."""
    initializeDetector()
    result = _model.predict(frame, imgsz=YOLO_IMAGE_SIZE,
                            conf=YOLO_CONFIDENCE, device=_device,
                            verbose=False)[0]
    height, width = frame.shape[:2]
    objects = []
    if result.boxes is None:
        return objects

    coords = result.boxes.xyxy.cpu().numpy()
    classes = result.boxes.cls.cpu().numpy()
    scores = result.boxes.conf.cpu().numpy()

    for box, class_id, confidence in zip(coords, classes, scores):
        role = _class_roles.get(int(class_id))
        if role is None or not np.all(np.isfinite(box)) or not np.isfinite(confidence):
            continue
        x1 = max(0, min(width, int(np.floor(box[0]))))
        y1 = max(0, min(height, int(np.floor(box[1]))))
        x2 = max(0, min(width, int(np.ceil(box[2]))))
        y2 = max(0, min(height, int(np.ceil(box[3]))))
        if x2 <= x1 or y2 <= y1:
            continue

        color = getBallColor(frame[y1:y2, x1:x2]) if role == "ball" else role
        if color is None:
            continue
        objects.append({
            "bbox": (x1, y1, x2, y2),
            "center": ((x1 + x2) // 2, (y1 + y2) // 2),
            "color": color,
            "confidence": float(confidence),
        })
    return objects
