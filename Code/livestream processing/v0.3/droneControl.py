import time
import numpy as np


# ==========================================
# SEARCH PARAMETERS
# ==========================================

SEARCH_ROTATION = 45
MAX_SEARCH_POSITIONS = 8

SETTLE_TIME = 0.5

MIN_MEASUREMENT_TIME = 2.0
MAX_MEASUREMENT_TIME = 3.0

MEASUREMENT_FPS = 10

EARLY_VALID_RATIO = 0.95
MIN_VALID_RATIO = 0.85

MAX_WALL_WIDTH = 1.0
MAX_WIDTH_DEVIATION = 0.10

MAX_SAMPLES = int(
    MAX_MEASUREMENT_TIME * MEASUREMENT_FPS
)


# ==========================================
# ORBIT AND ALIGNMENT PARAMETERS
# ==========================================

ORBIT_CLEARANCE_M = 0.40
MIN_ORBIT_RADIUS_M = 0.55  # SDK minimum is 0.50 m; allow rounding
MAX_PLANNED_RADIUS_CM = 150  # Indoor test envelope
ORBIT_SPEED = 20
ORBIT_COUNT = 1
ALIGN_TOLERANCE_DEG = 5.0
DISTANCE_TOLERANCE_M = 0.05
MAX_LATERAL_SPEED = 10
MAX_FORWARD_SPEED = 10
MAX_YAW_SPEED = 15

ALIGN_MAX_STEP_DEG = 10
ALIGN_CONFIRM_TIME = 0.5
ALIGN_MAX_SAMPLE_GAP = 0.25
ALIGN_TIMEOUT = 15.0


# ==========================================
# WALL SEARCH
# ==========================================

class WallSearch:

    def __init__(self):

        self.position = 0
        self.resetMeasurements()


    def resetMeasurements(self):

        self.samples = np.full(
            (MAX_SAMPLES, 5),
            np.nan
        )

        self.last_slot = -1
        self.start_time = None

        self.settle_until = (
            time.perf_counter() + SETTLE_TIME
        )

        self.valid_ratio = 0.0
        self.stable_width = None

        self.state = "SETTLE"


    # ======================================
    # NEXT SEARCH POSITION
    # ======================================

    def nextPosition(self):

        if self.state != "NEXT_POSITION":
            return

        self.position += 1

        self.resetMeasurements()


    # ======================================
    # MEASUREMENT
    # ======================================

    def update(self, wall):

        now = time.perf_counter()

        # Keep completed search decisions
        if self.state in [
            "FOUND",
            "NEXT_POSITION",
            "FAILED"
        ]:
            return self.state

        # Ignore frames during settling
        if now < self.settle_until:
            return self.state

        self.state = "MEASURE"

        if self.start_time is None:
            self.start_time = now

        elapsed = now - self.start_time

        slot = int(elapsed * MEASUREMENT_FPS)

        # Store at most one measurement per slot
        if slot < MAX_SAMPLES and slot > self.last_slot:

            self.last_slot = slot

            if wall is not None:

                width = wall["width_m"]

                if (
                    np.isfinite(width)
                    and 0 < width <= MAX_WALL_WIDTH
                ):

                    self.samples[slot] = [
                        width,
                        wall["distance_m"],
                        wall["center_x"],
                        wall["center_z"],
                        wall.get("angle_deg", np.nan)
                    ]

        # Evaluate completed measurement slots
        completed_slots = min(slot, MAX_SAMPLES)

        self.evaluateMeasurements(completed_slots)

        # Check current wall before confirming
        current_valid = (
            wall is not None
            and self.stable_width is not None
            and 0 < wall["width_m"] <= MAX_WALL_WIDTH
            and abs(
                wall["width_m"] - self.stable_width
            ) <= MAX_WIDTH_DEVIATION
        )

        # Early confirmation
        if (
            elapsed >= MIN_MEASUREMENT_TIME
            and self.valid_ratio >= EARLY_VALID_RATIO
            and current_valid
        ):

            self.state = "FOUND"

        # Final evaluation
        elif elapsed >= MAX_MEASUREMENT_TIME:

            if (
                self.valid_ratio >= MIN_VALID_RATIO
                and current_valid
            ):

                self.state = "FOUND"

            elif self.position + 1 >= MAX_SEARCH_POSITIONS:

                self.state = "FAILED"

            else:

                self.state = "NEXT_POSITION"

        return self.state


    # ======================================
    # STATISTICAL EVALUATION
    # ======================================

    def evaluateMeasurements(self, completed_slots):

        self.valid_ratio = 0.0
        self.stable_width = None

        if completed_slots <= 0:
            return

        widths = self.samples[:completed_slots, 0]

        valid_widths = widths[np.isfinite(widths)]

        if len(valid_widths) == 0:
            return

        median_width = np.median(valid_widths)

        reliable_widths = valid_widths[
            np.abs(valid_widths - median_width)
            <= MAX_WIDTH_DEVIATION
        ]

        self.valid_ratio = (
            len(reliable_widths) / completed_slots
        )

        if len(reliable_widths) > 0:

            self.stable_width = float(
                np.median(reliable_widths)
            )

# ==========================================
# ORBIT GEOMETRY AND ALIGNMENT
# ==========================================

def calculateOrbitRadius(wall_width):

    if (wall_width is None or not np.isfinite(wall_width)
            or not 0 < wall_width <= MAX_WALL_WIDTH):
        return None

    return float(max(MIN_ORBIT_RADIUS_M, wall_width / 2 + ORBIT_CLEARANCE_M))


def getAlignmentError(wall, stable_width):
    # Positive bearing: target to the right of the camera.
    if wall is None or calculateOrbitRadius(stable_width) is None:
        return None

    width = wall["width_m"]
    x = wall["center_x"]
    z = wall["center_z"]

    if (not np.all(np.isfinite([width, x, z]))
            or not 0 < width <= MAX_WALL_WIDTH
            or abs(width - stable_width) > MAX_WIDTH_DEVIATION
            or z <= 0):
        return None

    return float(np.degrees(np.arctan2(x, z)))


class WallAlignment:
    # Require consistent fresh observations before each decision.
    def __init__(self):
        self.reset()

    def reset(self):
        self.direction = None
        self.since = None
        self.last_time = None

    def update(self, wall, stable_width, now):
        error = getAlignmentError(wall, stable_width)
        if error is None:
            self.reset()
            return "WAIT", 0

        direction = 0 if abs(error) <= ALIGN_TOLERANCE_DEG else (1 if error > 0 else -1)

        if (self.last_time is None or now - self.last_time > ALIGN_MAX_SAMPLE_GAP
                or self.direction != direction):
            self.direction = direction
            self.since = now

        self.last_time = now
        if now - self.since < ALIGN_CONFIRM_TIME:
            return "WAIT", 0

        if direction == 0:
            return "ALIGNED", 0

        step = min(ALIGN_MAX_STEP_DEG, max(1, round(abs(error))))
        self.reset()
        return "ROTATE", direction * step


# ==========================================
# SIMPLE APPROACH
# ==========================================

APPROACH_SPEED = 10


def getApproachError(wall, stable_width):
    radius = calculateOrbitRadius(stable_width)
    # Reuse the existing wall plausibility check, without requiring alignment.
    if radius is None or getAlignmentError(wall, stable_width) is None:
        return None

    distance = wall["distance_m"]
    if not np.isfinite(distance) or distance <= 0:
        return None

    return float(distance - radius)


def calculateApproachDistance(wall, stable_width):
    radius = calculateOrbitRadius(stable_width)
    if radius is None or getAlignmentError(wall, stable_width) is None:
        return None

    # Plan around a center on the forward axis. Allow for residual
    # lateral alignment error and the existing 5 cm approach buffer.
    error = wall["center_z"] - abs(wall["center_x"]) - radius
    if error < 0:
        return None  # Already too close for this planned circle.
    distance_cm = int(np.floor(max(0.0, error - DISTANCE_TOLERANCE_M) * 100))
    if distance_cm <= 20:
        return 0
    if distance_cm > 500:
        return None
    return distance_cm


# ==========================================
# FIXED CIRCULAR PATH
# ==========================================

def calculateOrbitPlan(wall, stable_width):
    distance_cm = calculateApproachDistance(wall, stable_width)
    if distance_cm is None:
        return None

    # Estimated distance along forward axis after the commanded approach.
    radius_cm = int(np.ceil(wall["center_z"] * 100 - distance_cm))
    if not 55 <= radius_cm <= MAX_PLANNED_RADIUS_CM:
        return None

    # Four quarter circles, expressed as relative body-frame offsets.
    # The heading must remain unchanged; no yaw movement is commanded.
    r = radius_cm
    q = round(r / np.sqrt(2))
    a = r - q
    curves = [
        (a, q, 0, r, r, 0),
        (q, -a, 0, r, -r, 0),
        (-a, -q, 0, -r, -r, 0),
        (-q, a, 0, -r, r, 0),
    ]
    # Confirm the rounded geometry fits SDK limits.
    for x1, y1, _, x2, y2, _ in curves:
        cross = abs(x1*y2 - y1*x2)
        if cross == 0 or max(abs(x1), abs(y1)) <= 20 or max(abs(x2), abs(y2)) <= 20:
            return None
        arc_radius = (np.hypot(x1, y1) * np.hypot(x2, y2)
                      * np.hypot(x2-x1, y2-y1) / (2 * cross))
        if not 50 <= arc_radius <= 1000:
            return None

    return {"approach_cm": distance_cm, "radius_cm": radius_cm, "curves": curves}

