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

EARLY_VALID_RATIO = 0.85
MIN_VALID_RATIO = 0.7

MAX_WALL_WIDTH = 1.0
MAX_WIDTH_DEVIATION = 0.10

MAX_SAMPLES = int(
    MAX_MEASUREMENT_TIME * MEASUREMENT_FPS
)


# ==========================================
# ORBIT AND ALIGNMENT PARAMETERS
# ==========================================

ORBIT_CLEARANCE_M = 0.50
MIN_ORBIT_RADIUS_M = 0.55  # SDK minimum is 0.50 m; allow rounding
MAX_PLANNED_RADIUS_CM = 150  # Indoor test envelope
ORBIT_SPEED = 18
ORBIT_COUNT = 1
ALIGN_TOLERANCE_DEG = 5.0
DISTANCE_TOLERANCE_M = 0.05
MAX_LATERAL_SPEED = 10
MAX_FORWARD_SPEED = 18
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

APPROACH_SPEED = 20
APPROACH_EXTRA_RATIO = 0.28
ORBIT_SHIFT_RATIO = 0.40
ORBIT_DESCENT_CM = 20  # Set to 0 to disable descent.
MIN_ORBIT_HEIGHT_CM = 25  # Minimum estimated floor clearance after descent.
MIN_STRAIGHT_CM = 40  # A single go axis must exceed 20 cm.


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


def canDescend(height_cm):
    # Use the downward distance sensor over a clear, level floor.
    return (height_cm is not None
            and np.isfinite(height_cm)
            and 20 <= ORBIT_DESCENT_CM <= 500
            and height_cm >= MIN_ORBIT_HEIGHT_CM + ORBIT_DESCENT_CM)


# ==========================================
# FIXED STADIUM PATH
# ==========================================

def calculateOrbitPlan(wall, stable_width):
    base_approach_cm = calculateApproachDistance(wall, stable_width)
    if base_approach_cm is None:
        return None

    # Keep the original radius. A longer approach shifts the entire
    # planned path forward instead of making the circle smaller.
    radius_cm = int(np.ceil(wall["center_z"] * 100 - base_approach_cm))
    if not 55 <= radius_cm <= MAX_PLANNED_RADIUS_CM:
        return None

    # Limit the extra approach using the already measured ball positions.
    # This is a geometric estimate, not live collision avoidance.
    # The stadium contains the original (left) circle, so its boundary
    # is at least this far from the estimated ball centers inside it.
    balls_cm = 100 * np.asarray(
        [wall["red_position"], wall["blue_position"]], dtype=float
    )
    if balls_cm.shape != (2, 2) or not np.all(np.isfinite(balls_cm)):
        return None

    requested_extra_cm = max(0, round(base_approach_cm * APPROACH_EXTRA_RATIO))
    extra_cm = min(requested_extra_cm, 500 - base_approach_cm)
    while extra_cm >= 0:
        center = np.array([0.0, base_approach_cm + extra_cm + radius_cm])
        clearance_cm = radius_cm - np.max(np.linalg.norm(balls_cm - center, axis=1))
        if clearance_cm >= ORBIT_CLEARANCE_M * 100:
            break
        extra_cm -= 1
    if extra_cm < 0:
        return None
    distance_cm = base_approach_cm + extra_cm

    # Stretch the right half of the orbit. A matching left move at the
    # end closes the path. Set the ratio to zero to disable the stretch.
    shift_cm = (max(MIN_STRAIGHT_CM, round(stable_width * 100 * ORBIT_SHIFT_RATIO))
                if ORBIT_SHIFT_RATIO > 0 else 0)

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

    return {
        "approach_cm": distance_cm,
        "base_approach_cm": base_approach_cm,
        "requested_extra_cm": requested_extra_cm,
        "extra_approach_cm": extra_cm,
        "radius_cm": radius_cm,
        "shift_cm": shift_cm,
        "estimated_clearance_cm": float(clearance_cm),
        "curves": curves,
    }
