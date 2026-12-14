import numpy as np


# ==========================================
# CALIBRATION
# ==========================================

GEOMETRIC_CALIBRATION_FACTOR = 44.5

# Actual ball diameter in meters
BALL_DIAMETER_M = 0.05
# Maximum permitted wall width in meters
MAX_WALL_WIDTH = 1.0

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
