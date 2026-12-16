import numpy as np
import time

from collections import deque

# ==========================================
# CALIBRATION
# ==========================================

# Empirical distance calibration factor in meter-pixels.
GEOMETRIC_CALIBRATION_FACTOR = 44.5

# Actual ball diameter in meters
BALL_DIAMETER_M = 0.05
# Maximum permitted wall width in meters
MAX_WALL_WIDTH = 1.0

# ==========================================
# TEMPORAL WALL VALIDATION
# ==========================================

# Duration of the rolling measurement window in seconds.
MEASUREMENT_DURATION = 4.0
# Minimum time between stored measurements in seconds.
MEASUREMENT_INTERVAL = 0.1

# Require enough samples before confirming the wall.
MIN_MEASUREMENTS = 20
# Minimum fraction of reliable samples in the window.
MIN_VALID_RATIO = 0.75
# Maximum permitted deviation from the median wall width in meters.
MAX_WIDTH_DEVIATION = 0.10

# Reset the measurement window after a longer frame gap.
MAX_FRAME_GAP = 0.5

# Store timestamped wall-width measurements in a rolling queue.
wall_measurements = deque()

# Track the start of the window and the latest sample and frame times.
measurement_start = None
last_measurement = None
last_frame_time = None

# ==========================================
# GEOMETRIC DISTANCE
# ==========================================

# Estimate ball depth in meters from its apparent bounding box width.
def getGeometricDistance(obj, width, height):

    x1, y1, x2, y2 = obj["bbox"]

    # Use the horizontal bounding box size as the apparent ball diameter.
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

    # Convert the measured pixel diameter into estimated depth.
    return GEOMETRIC_CALIBRATION_FACTOR / diameter_px


# ==========================================
# OBJECT POSITION
# ==========================================

# Estimate the horizontal camera-relative position of a ball as [x, z].
def getObjectPosition(obj, width):

    # Reject a missing or non-positive physical ball diameter.
    if BALL_DIAMETER_M is None or BALL_DIAMETER_M <= 0:
        return None

    # Derive the effective focal length in pixels from the calibration.
    focal_length = (
        GEOMETRIC_CALIBRATION_FACTOR / BALL_DIAMETER_M
    )

    cx, cy = obj["center"]

    # Read the depth estimate calculated from the bounding box.
    z = obj.get("distance_m")

    # Reject missing, non-finite or non-positive depth values.
    if z is None or not np.isfinite(z) or z <= 0:
        return None

    # Use the horizontal image midpoint as the camera principal point.
    camera_center_x = (width - 1) / 2

    # Project the pixel offset into a horizontal position in meters.
    x = (cx - camera_center_x) * z / focal_length

    return np.array([x, z])


# ==========================================
# WALL GEOMETRY
# ==========================================

# Calculate wall width, midpoint, distance and orientation from both balls.
def getWallGeometry(objects, width):

    # Separate the detections by ball color.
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

    # Estimate the camera-relative positions of the red and blue balls.
    red_position = getObjectPosition(
        red_objects[0], width
    )

    blue_position = getObjectPosition(
        blue_objects[0], width
    )

    # Require valid positions for both endpoints of the virtual wall.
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

    # Normalize the wall orientation to the range [-90, 90) degrees.
    wall_angle = (wall_angle + 90) % 180 - 90

    # Return all geometry values needed for display and flight planning.
    return {
        "width_m": float(wall_width),
        "distance_m": float(wall_distance),
        "center_x": float(wall_center[0]),
        "center_z": float(wall_center[1]),
        "angle_deg": float(wall_angle),
        "red_position": red_position,
        "blue_position": blue_position
    }

# Confirm a stable wall width using a rolling window and median filtering.
def getStableWallWidth(wall):

    global measurement_start
    global last_measurement
    global last_frame_time

    # Use a monotonic clock for measurement timing.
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

        # Read a width candidate only when a wall is available.
        if wall is not None:

            candidate = wall["width_m"]

            # Accept only finite widths within the permitted wall range.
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

    # Require a minimum number of stored samples.
    if total_count < MIN_MEASUREMENTS:
        return None

    # Extract valid measurements
    valid_widths = [
        width
        for timestamp, width in wall_measurements
        if width is not None
    ]

    # Reject a window with no valid width measurements.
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

    # Reject the window if too few samples agree with the median.
    if valid_ratio < MIN_VALID_RATIO:
        return None

    # Do not confirm an invalid current wall
    if wall is None:
        return None

    # Require the current wall width to agree with the measured median.
    if abs(wall["width_m"] - median_width) > MAX_WIDTH_DEVIATION:
        return None

    # Return the median of the reliable width measurements.
    return float(np.median(filtered_widths))
