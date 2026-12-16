from pathlib import Path

import numpy as np
import torch
from ultralytics import YOLO

# YOLO parameters
MODEL_PATH = Path(__file__).resolve().parent / "best.pt"
YOLO_CONFIDENCE = 0.25
YOLO_IMAGE_SIZE = 640

# Map normalized training labels to ball colors; ignore all other classes.
CLASS_MAP = {
    "ball_red": "red",
    "ball_blue": "blue",
}

_model = None
_class_roles = {}
_device = 0 if torch.cuda.is_available() else "cpu"


# Load and warm up the custom YOLO model once before inference.
def initializeDetector():
    global _model, _class_roles

    # Reuse the initialized model instead of loading the weights again.
    if _model is not None:
        return

    # Stop initialization if the trained weights are missing.
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

    model = YOLO(str(MODEL_PATH))

    # Bounding box geometry requires an object detection model.
    if model.task != "detect":
        raise ValueError(f"Expected a YOLO detection model, got {model.task!r}")

    print("YOLO classes:", model.names)
    roles = {}

    # Resolve class IDs from the actual model labels rather than fixed indices.
    for class_id, name in model.names.items():
        key = str(name).strip().lower().replace(" ", "_").replace("-", "_")
        role = CLASS_MAP.get(key)

        # Keep only the red and blue ball classes.
        if role in ("red", "blue"):
            roles[int(class_id)] = role

    # Both colors must be available to calculate the virtual wall.
    if not {"red", "blue"}.issubset(roles.values()):
        raise ValueError("Both ball colors must be mapped. Check CLASS_MAP and YOLO classes.")

    # Warm up inference before opening the drone connection.
    model.predict(np.zeros((720, 960, 3), dtype=np.uint8),
                  imgsz=YOLO_IMAGE_SIZE, conf=YOLO_CONFIDENCE,
                  device=_device, verbose=False)
    _class_roles = roles
    _model = model
    print(f"YOLO ready. Device: {_device}")


# Run YOLO inference and convert ball detections into the geometry input format.
def detectBalls(frame):
    """Return red and blue YOLO detections for wall geometry."""
    initializeDetector()
    result = _model.predict(frame, imgsz=YOLO_IMAGE_SIZE,
                            conf=YOLO_CONFIDENCE, device=_device,
                            verbose=False)[0]
    height, width = frame.shape[:2]
    objects = []

    # Return an empty list when no bounding box data is available.
    if result.boxes is None:
        return objects

    # Transfer the model outputs to NumPy for geometric processing.
    coords = result.boxes.xyxy.cpu().numpy()
    classes = result.boxes.cls.cpu().numpy()
    scores = result.boxes.conf.cpu().numpy()

    # Convert each valid ball detection into an object dictionary.
    for box, class_id, confidence in zip(coords, classes, scores):
        role = _class_roles.get(int(class_id))

        # Ignore unrelated classes and non-finite detection values.
        if role is None or not np.all(np.isfinite(box)) or not np.isfinite(confidence):
            continue

        # Round and clip the bounding box coordinates to the image dimensions.
        x1 = max(0, min(width, int(np.floor(box[0]))))
        y1 = max(0, min(height, int(np.floor(box[1]))))
        x2 = max(0, min(width, int(np.ceil(box[2]))))
        y2 = max(0, min(height, int(np.ceil(box[3]))))

        # Reject empty or inverted bounding boxes after clipping.
        if x2 <= x1 or y2 <= y1:
            continue

        objects.append({
            "bbox": (x1, y1, x2, y2),
            "center": ((x1 + x2) // 2, (y1 + y2) // 2),
            "color": role,
            "confidence": float(confidence),
        })
      
    return objects


# Temporal filtering parameters
previous_objects = []
MIN_FRAMES = 4  # Required consecutive detections.
MAX_MOVEMENT = 35  # Exclusive maximum matching distance in pixels.


# Confirm objects that persist across consecutive processed frames.
def filterObjects(objects):
    global previous_objects

    confirmed_objects = []
    current_objects = []
    unmatched = previous_objects.copy()

    # Match each current detection to the nearest unused previous detection.
    for obj in objects:
        cx, cy = obj["center"]
        count = 1
        best_match = None
        best_distance = MAX_MOVEMENT

        # Search previous detections of the same color within the movement limit.
        for previous in unmatched:
            # Different colors cannot belong to the same tracked object.
            if obj["color"] != previous["color"]:
                continue

            px, py = previous["center"]
            distance = np.hypot(cx - px, cy - py)

            # Keep the closest candidate strictly below the current distance limit.
            if distance < best_distance:
                best_distance = distance
                best_match = previous

        # Continue the detection count and prevent duplicate matches.
        if best_match is not None:
            count = best_match["count"] + 1
            unmatched.remove(best_match)

        obj["count"] = count
        current_objects.append(obj)

        # Confirm a detection only after the required number of consecutive frames.
        if count >= MIN_FRAMES:
            confirmed_objects.append(obj)

    # Keep only current detections so missing objects lose their previous count.
    previous_objects = current_objects
  
    return confirmed_objects
