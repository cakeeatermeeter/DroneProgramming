import numpy as np
import time

from collections import deque

# ==========================================
# CALIBRATION
# ==========================================

GEOMETRIC_CALIBRATION_FACTOR = 44.5

# Actual ball diameter in meters
BALL_DIAMETER_M = 0.05
# Maximum permitted wall width in meters
MAX_WALL_WIDTH = 1.0

# ==========================================
# TEMPORAL WALL VALIDATION
# ==========================================

MEASUREMENT_DURATION = 4.0
MEASUREMENT_INTERVAL = 0.1

MIN_MEASUREMENTS = 20
MIN_VALID_RATIO = 0.75
MAX_WIDTH_DEVIATION = 0.10

MAX_FRAME_GAP = 0.5

wall_measurements = deque()

measurement_start = None
last_measurement = None
last_frame_time = None

# ==========================================
# GEOMETRIC DISTANCE
# ==========================================

def getGeometricDistance(obj, width, height):

    x1, y1, x2, y2 = obj["bbox"]

    diameter_px = x2 - x1

    # Reject invalid or clipped objects
    if (
        diameter_px <= 0
        or x1 <= 0
        or y1 <= 0
        or x2 >= width
        or y2 >= height
    ):
        return None

    return GEOMETRIC_CALIBRATION_FACTOR / diameter_px


# ==========================================
# OBJECT POSITION
# ==========================================

def getObjectPosition(obj, width):

    if BALL_DIAMETER_M is None or BALL_DIAMETER_M <= 0:
        return None

    focal_length = (
        GEOMETRIC_CALIBRATION_FACTOR / BALL_DIAMETER_M
    )

    cx, cy = obj["center"]

    z = obj.get("distance_m")

    if z is None or not np.isfinite(z) or z <= 0:
        return None

    camera_center_x = (width - 1) / 2

    x = (cx - camera_center_x) * z / focal_length

    return np.array([x, z])


# ==========================================
# WALL GEOMETRY
# ==========================================

def getWallGeometry(objects, width):

    red_objects = [
        obj for obj in objects
        if obj["color"] == "red"
    ]

    blue_objects = [
        obj for obj in objects
        if obj["color"] == "blue"
    ]

    # Require exactly one object per color
    if len(red_objects) != 1 or len(blue_objects) != 1:
        return None

    red_position = getObjectPosition(
        red_objects[0], width
    )

    blue_position = getObjectPosition(
        blue_objects[0], width
    )

    if red_position is None or blue_position is None:
        return None

    # Distance between both balls
    wall_vector = red_position - blue_position

    wall_width = np.linalg.norm(wall_vector)

    # Reject invalid wall geometry
    if (
        not np.isfinite(wall_width)
        or wall_width <= 0
        or wall_width > MAX_WALL_WIDTH
    ):
        return None
    
    # Center of the virtual wall
    wall_center = (
        red_position + blue_position
    ) / 2

    # Distance from camera to wall center
    wall_distance = np.linalg.norm(wall_center)

    # Wall orientation relative to camera X-axis
    wall_angle = np.degrees(
        np.arctan2(wall_vector[1], wall_vector[0])
    )

    wall_angle = (wall_angle + 90) % 180 - 90

    return {
        "width_m": float(wall_width),
        "distance_m": float(wall_distance),
        "center_x": float(wall_center[0]),
        "center_z": float(wall_center[1]),
        "angle_deg": float(wall_angle),
        "red_position": red_position,
        "blue_position": blue_position
    }

def getStableWallWidth(wall):

    global measurement_start
    global last_measurement
    global last_frame_time

    now = time.perf_counter()

    # Reset measurement history after a camera interruption
    if (
        last_frame_time is not None
        and now - last_frame_time > MAX_FRAME_GAP
    ):
        wall_measurements.clear()
        measurement_start = None
        last_measurement = None

    last_frame_time = now

    # Initialize measurement window
    if measurement_start is None:
        measurement_start = now

    # Collect a measurement approximately every 100 ms
    if (
        last_measurement is None
        or now - last_measurement >= MEASUREMENT_INTERVAL
    ):

        last_measurement = now

        width = None

        if wall is not None:

            candidate = wall["width_m"]

            if (
                np.isfinite(candidate)
                and 0 < candidate <= MAX_WALL_WIDTH
            ):
                width = candidate

        # Store valid and invalid measurements
        wall_measurements.append((now, width))

    # Remove measurements older than four seconds
    while (
        wall_measurements
        and now - wall_measurements[0][0]
        > MEASUREMENT_DURATION
    ):
        wall_measurements.popleft()

    # Wait until the initial measurement window is complete
    if now - measurement_start < MEASUREMENT_DURATION:
        return None

    total_count = len(wall_measurements)

    if total_count < MIN_MEASUREMENTS:
        return None

    # Extract valid measurements
    valid_widths = [
        width
        for timestamp, width in wall_measurements
        if width is not None
    ]

    if not valid_widths:
        return None

    # Calculate median wall width
    median_width = np.median(valid_widths)

    # Reject outliers
    filtered_widths = [
        width
        for width in valid_widths
        if abs(width - median_width)
        <= MAX_WIDTH_DEVIATION
    ]

    # Calculate ratio of reliable measurements
    valid_ratio = len(filtered_widths) / total_count

    if valid_ratio < MIN_VALID_RATIO:
        return None

    # Do not confirm an invalid current wall
    if wall is None:
        return None

    if abs(wall["width_m"] - median_width) > MAX_WIDTH_DEVIATION:
        return None

    return float(np.median(filtered_widths))
