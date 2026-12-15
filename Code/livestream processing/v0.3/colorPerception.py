import cv2
import numpy as np


# Blue HSV color limits
#L_blue = np.array([90, 40, 30])
#U_blue = np.array([145, 255, 255])

# HSV color limits (optimized test values)
#L_blue = np.array([90, 40, 30])
#U_blue = np.array([145, 255, 255])

#L_red1 = np.array([0, 100, 10])
#U_red1 = np.array([10, 255, 255])

#L_red2 = np.array([160, 100, 100])
#U_red2 = np.array([179, 255, 255])

# Red HSV limits (optimized test values)
#L_red1 = np.array([0, 110, 50])
#U_red1 = np.array([10, 255, 255])

#L_red2 = np.array([170, 110, 50])
#U_red2 = np.array([179, 255, 255])

L_blue = np.array([95, 160, 40])
U_blue = np.array([115, 255, 255])

L_red1 = np.array([0, 170, 50])
U_red1 = np.array([10, 255, 255])

L_red2 = np.array([170, 170, 50])
U_red2 = np.array([179, 255, 255])

def detectColors(frame):

    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    blue_mask = cv2.inRange(hsv, L_blue, U_blue)

    red1_mask = cv2.inRange(hsv, L_red1, U_red1)
    red2_mask = cv2.inRange(hsv, L_red2, U_red2)

    red_mask = cv2.bitwise_or(red1_mask, red2_mask)

    candidates = []

    for color, mask in [
        ("red", red_mask),
        ("blue", blue_mask)
    ]:

        kernel = np.ones((3, 3), np.uint8)

        mask = cv2.morphologyEx(
            mask,
            cv2.MORPH_CLOSE,
            kernel
        )
        contours, _ = cv2.findContours(
            mask,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )

        for contour in contours:

            area = cv2.contourArea(contour)

            if area < 7 :
                continue

            perimeter = cv2.arcLength(contour, True)

            if perimeter == 0:
                continue

            circularity = (
                4 * np.pi * area / perimeter**2
            )

            if circularity < 0.55:
                continue

            x, y, w, h = cv2.boundingRect(contour)

            aspect_ratio = min(w, h) / max(w, h)

            min_aspect_ratio = 0.60 if color == "red" else 0.70

            if aspect_ratio < min_aspect_ratio:
                continue

            # Check circle filling ratio
            (_, _), radius = cv2.minEnclosingCircle(contour)

            if radius <= 0:
                continue

            circle_area = np.pi * radius**2

            fill_ratio = area / circle_area

            if fill_ratio < 0.55:
                continue
            
            candidates.append({
                "bbox": (x, y, x + w, y + h),
                "center": (x + w // 2, y + h // 2),
                "color": color,
                "circularity": circularity
            })

    return candidates

# ==========================================
# TEMPORAL FILTERING
# ==========================================

previous_objects = []

MIN_FRAMES = 4
MAX_MOVEMENT = 35


def filterObjects(objects):

    global previous_objects

    confirmed_objects = []
    current_objects = []
    unmatched = previous_objects.copy()

    for obj in objects:

        cx, cy = obj["center"]
        count = 1

        # Compare with previous detections
        best_match = None
        best_distance = MAX_MOVEMENT

        for previous in unmatched:

            if obj["color"] != previous["color"]:
                continue

            px, py = previous["center"]

            distance = np.hypot(cx - px, cy - py)

            if distance < best_distance:
                best_distance = distance
                best_match = previous

        if best_match is not None:
            count = best_match["count"] + 1
            unmatched.remove(best_match)

        obj["count"] = count
        current_objects.append(obj)

        # Confirm stable detections
        if count >= MIN_FRAMES:
            confirmed_objects.append(obj)

    previous_objects = current_objects

    return confirmed_objects
