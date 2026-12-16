import numpy as np

# Calibration parameters
GEOMETRIC_CALIBRATION_FACTOR = 44.5  # Empirical distance factor in pixel-meters.
BALL_DIAMETER_M = 0.05  # Actual ball diameter in meters.
MAX_WALL_WIDTH = 1.0  # Maximum permitted wall width in meters.


# Estimate the forward distance from the apparent ball diameter.
def getGeometricDistance(obj, width, height):
    x1, y1, x2, y2 = obj["bbox"]
    diameter_px = x2 - x1

    # Reject invalid diameters and boxes clipped by the image boundaries.
    if (diameter_px <= 0 or x1 <= 0 or y1 <= 0
            or x2 >= width or y2 >= height):
        return None

    return GEOMETRIC_CALIBRATION_FACTOR / diameter_px


# Convert the image center and estimated depth into camera-relative X/Z coordinates.
def getObjectPosition(obj, width):
    # A positive physical ball diameter is required to estimate the focal length.
    if BALL_DIAMETER_M is None or BALL_DIAMETER_M <= 0:
        return None

    focal_length = GEOMETRIC_CALIBRATION_FACTOR / BALL_DIAMETER_M
    cx, cy = obj["center"]
    z = obj.get("distance_m")

    # Reject missing, non-finite or non-positive depth measurements.
    if z is None or not np.isfinite(z) or z <= 0:
        return None

    # Project the horizontal pixel offset into meters using the estimated focal length.
    camera_center_x = (width - 1) / 2
    x = (cx - camera_center_x) * z / focal_length
    return np.array([x, z])


# Calculate the width, center, distance and orientation of the virtual wall.
def getWallGeometry(objects, width):
    red_objects = [obj for obj in objects if obj["color"] == "red"]
    blue_objects = [obj for obj in objects if obj["color"] == "blue"]

    # Require exactly one detection per color to avoid ambiguous wall geometry.
    if len(red_objects) != 1 or len(blue_objects) != 1:
        return None

    red_position = getObjectPosition(red_objects[0], width)
    blue_position = getObjectPosition(blue_objects[0], width)

    # Both balls must have valid camera-relative coordinates.
    if red_position is None or blue_position is None:
        return None

    # Calculate the distance between the two ball centers.
    wall_vector = red_position - blue_position
    wall_width = np.linalg.norm(wall_vector)

    # Reject non-finite, zero or excessively large wall widths.
    if not np.isfinite(wall_width) or wall_width <= 0 or wall_width > MAX_WALL_WIDTH:
        return None

    # Calculate the midpoint and its distance from the camera.
    wall_center = (red_position + blue_position) / 2
    wall_distance = np.linalg.norm(wall_center)

    # Normalize the wall orientation relative to the camera X-axis to [-90, 90).
    wall_angle = np.degrees(np.arctan2(wall_vector[1], wall_vector[0]))
    wall_angle = (wall_angle + 90) % 180 - 90

    # Return the geometry required for visualization, alignment and flight planning.
    return {
        "width_m": float(wall_width),
        "distance_m": float(wall_distance),
        "center_x": float(wall_center[0]),
        "center_z": float(wall_center[1]),
        "angle_deg": float(wall_angle),
        "red_position": red_position,
        "blue_position": blue_position
    }
