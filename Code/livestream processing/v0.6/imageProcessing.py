import cv2
import time

from objectDetection import detectBalls, filterObjects
from metricDepth import getGeometricDistance, getWallGeometry
from droneControl import MAX_SEARCH_POSITIONS, calculateOrbitRadius, getAlignmentError, getApproachError


# Draw a status line using the common OpenCV text settings.
def drawStatus(frame, text, y, color=(0, 255, 0)):
    cv2.putText(frame, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)


# Detect balls, draw wall geometry and update search statistics when enabled.
def process_frame(frame, wall_search, measure=True, phase="GROUND TEST"):
    start = time.perf_counter()
    height, width = frame.shape[:2]
    # Run YOLO and keep only detections confirmed by the temporal filter.
    objects = filterObjects(detectBalls(frame))

    # Estimate the distance of each ball and draw its bounding box and label.
    for obj in objects:
        x1, y1, x2, y2 = obj["bbox"]
        cx, cy = obj["center"]
        color = obj["color"]
        distance = getGeometricDistance(obj, width, height)
        obj["distance_m"] = distance
        # Use OpenCV BGR colors and show unknown if the distance cannot be estimated.
        display_color = (0, 0, 255) if color == "red" else (255, 0, 0)
        distance_text = f"{distance:.2f} m" if distance is not None else "unknown"
        label = f"{color}: {distance_text} | {obj['confidence']:.0%}"
        cv2.rectangle(frame, (x1, y1), (x2, y2), display_color, 2)
        cv2.circle(frame, (cx, cy), 4, display_color, -1)
        cv2.putText(frame, label, (x1, max(20, y1 - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, display_color, 2)

    # Build the virtual wall and update statistics only when measuring.
    wall = getWallGeometry(objects, width)
    search_state = wall_search.update(wall) if measure else wall_search.state

    # Draw the virtual wall only when both balls form a valid wall geometry.
    if wall is not None:
        drawStatus(frame, f"Wall width: {wall['width_m']:.2f} m", 60)
        drawStatus(frame, f"Wall distance: {wall['distance_m']:.2f} m", 90)
        drawStatus(frame, f"Wall angle: {wall['angle_deg']:.1f} deg", 120)
        red = next(obj for obj in objects if obj["color"] == "red")
        blue = next(obj for obj in objects if obj["color"] == "blue")
        cv2.line(frame, red["center"], blue["center"], (0, 255, 255), 2)

    drawStatus(frame, f"Search position: {wall_search.position + 1}/{MAX_SEARCH_POSITIONS}", 150)
    drawStatus(frame, f"Match: {wall_search.valid_ratio * 100:.1f} %", 180)
    drawStatus(frame, f"State: {search_state if measure else phase}", 210)
  
    # Display the statistically estimated width only once it is available.
    if wall_search.stable_width is not None:
        drawStatus(frame, f"Stable width: {wall_search.stable_width:.2f} m", 240)

    # Show the nominal orbit radius and alignment errors after wall confirmation.
    if wall_search.state == "FOUND":
        radius = calculateOrbitRadius(wall_search.stable_width)
      
        # Show the nominal radius only when the confirmed width is valid.
        if radius is not None:
            drawStatus(frame, f"Orbit radius: {radius:.2f} m", 270)
        error = getAlignmentError(wall, wall_search.stable_width)
        text = f"Alignment error: {error:+.1f} deg" if error is not None else "Alignment: wall unavailable"
        drawStatus(frame, text, 300, (0, 255, 0) if error is not None else (0, 165, 255))
      
        # Show the remaining distance relative to the nominal orbit radius, if measurable.
        distance_error = getApproachError(wall, wall_search.stable_width)
        if distance_error is not None:
            drawStatus(frame, f"Distance error: {distance_error:+.2f} m", 330)

    # Display processing speed and the center of the camera image.
    fps = 1 / max(time.perf_counter() - start, 0.000001)
    drawStatus(frame, f"Processing FPS: {fps:.1f}", 30)
    cv2.drawMarker(frame, (width // 2, height // 2), (0, 255, 0),
                   markerType=cv2.MARKER_CROSS, markerSize=20, thickness=1)
  
    return frame, wall
