from pathlib import Path

import numpy as np
import torch
from ultralytics import YOLO

# Custom-trained detection weights (not a depth model).
MODEL_PATH = Path(__file__).resolve().parent / "best.pt"
# Minimum confidence required for YOLO detections.
YOLO_CONFIDENCE = 0.25
# Input image size used during YOLO inference.
YOLO_IMAGE_SIZE = 640

# Training labels are normalized (e.g. "ball red" -> "ball_red").
# All other classes (pillar, hand, robot) are intentionally ignored.
CLASS_MAP = {
    "ball_red": "red",
    "ball_blue": "blue",
}

# Cache the loaded model and its class mapping.
_model = None
_class_roles = {}
# Use the GPU when CUDA is available; otherwise use the CPU.
_device = 0 if torch.cuda.is_available() else "cpu"


# Load, validate and warm up the custom YOLO model once.
def initializeDetector():
    global _model, _class_roles

    # Reuse the model if initialization has already completed.
    if _model is not None:
        return
    # Stop initialization if the trained weights are missing.
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

    model = YOLO(str(MODEL_PATH))
    # Require a detection model that returns bounding boxes.
    if model.task != "detect":
        raise ValueError(f"Expected a YOLO detection model, got {model.task!r}")

    print("YOLO classes:", model.names)
    roles = {}
    # Map the trained class IDs to the internal ball colors.
    for class_id, name in model.names.items():
        key = str(name).strip().lower().replace(" ", "_").replace("-", "_")
        role = CLASS_MAP.get(key)
        # Keep only the red and blue ball classes.
        if role in ("red", "blue"):
            roles[int(class_id)] = role

    # Require both ball colors for virtual wall detection.
    if not {"red", "blue"}.issubset(roles.values()):
        raise ValueError("Both ball colors must be mapped. Check CLASS_MAP and YOLO classes.")

    # Warm up before opening the drone connection.
    model.predict(np.zeros((720, 960, 3), dtype=np.uint8),
                  imgsz=YOLO_IMAGE_SIZE, conf=YOLO_CONFIDENCE,
                  device=_device, verbose=False)
    _class_roles = roles
    _model = model
    print(f"YOLO ready. Device: {_device}")


# Detect balls in a frame and return their geometry and confidence.
def detectBalls(frame):
    """Return red and blue YOLO detections for wall geometry."""
    initializeDetector()
    # Run inference with the configured image size and confidence threshold.
    result = _model.predict(frame, imgsz=YOLO_IMAGE_SIZE,
                            conf=YOLO_CONFIDENCE, device=_device,
                            verbose=False)[0]
    height, width = frame.shape[:2]
    objects = []
    # Return an empty list if no bounding box data is available.
    if result.boxes is None:
        return objects

    # Transfer bounding boxes, class IDs and confidence scores to NumPy.
    coords = result.boxes.xyxy.cpu().numpy()
    classes = result.boxes.cls.cpu().numpy()
    scores = result.boxes.conf.cpu().numpy()

    # Process each detection returned by the model.
    for box, class_id, confidence in zip(coords, classes, scores):
        role = _class_roles.get(int(class_id))
        # Ignore unrelated classes and non-finite detection values.
        if role is None or not np.all(np.isfinite(box)) or not np.isfinite(confidence):
            continue
        # Round and clamp bounding box coordinates to the image boundaries.
        x1 = max(0, min(width, int(np.floor(box[0]))))
        y1 = max(0, min(height, int(np.floor(box[1]))))
        x2 = max(0, min(width, int(np.ceil(box[2]))))
        y2 = max(0, min(height, int(np.ceil(box[3]))))
        # Reject bounding boxes without positive width or height.
        if x2 <= x1 or y2 <= y1:
            continue

        # Store the detection in the format expected by the geometry functions.
        objects.append({
            "bbox": (x1, y1, x2, y2),
            "center": ((x1 + x2) // 2, (y1 + y2) // 2),
            "color": role,
            "confidence": float(confidence),
        })
    return objects


# ==========================================
# TEMPORAL FILTERING
# ==========================================

# Store detections from the immediately preceding frame.
previous_objects = []

# Require this many consecutive matching frames before confirmation.
MIN_FRAMES = 4
# Maximum permitted center displacement between frames in pixels.
MAX_MOVEMENT = 35


# Confirm detections by matching same-color objects across consecutive frames.
def filterObjects(objects):

    global previous_objects

    confirmed_objects = []
    current_objects = []
    # Copy previous detections so each can be matched at most once.
    unmatched = previous_objects.copy()

    # Find the best previous match for each current detection.
    for obj in objects:

        cx, cy = obj["center"]
        count = 1

        # Compare with previous detections
        best_match = None
        best_distance = MAX_MOVEMENT

        # Compare the current detection with all unmatched previous detections.
        for previous in unmatched:

            # Only associate detections of the same color.
            if obj["color"] != previous["color"]:
                continue

            px, py = previous["center"]

            # Calculate the Euclidean distance between the two image centers.
            distance = np.hypot(cx - px, cy - py)

            # Keep the closest candidate within the movement threshold.
            if distance < best_distance:
                best_distance = distance
                best_match = previous

        # Extend the detection count and prevent duplicate matches.
        if best_match is not None:
            count = best_match["count"] + 1
            unmatched.remove(best_match)

        # Save the count for the next frame.
        obj["count"] = count
        current_objects.append(obj)

        # Confirm stable detections
        if count >= MIN_FRAMES:
            confirmed_objects.append(obj)

    # Replace the detection history with the current frame.
    previous_objects = current_objects

    return confirmed_objects
