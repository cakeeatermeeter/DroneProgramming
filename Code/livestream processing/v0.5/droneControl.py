import time
import numpy as np

# Search parameters
SEARCH_ROTATION = 45
MAX_SEARCH_POSITIONS = 8
SETTLE_TIME = 0.5
MIN_MEASUREMENT_TIME = 2.0
MAX_MEASUREMENT_TIME = 3.0
MEASUREMENT_FPS = 5
EARLY_VALID_RATIO = 0.65
MIN_VALID_RATIO = 0.6
MAX_WALL_WIDTH = 1.0
MAX_WIDTH_DEVIATION = 0.10
MAX_SAMPLES = int(MAX_MEASUREMENT_TIME * MEASUREMENT_FPS)

# Alignment parameters
ALIGN_TOLERANCE_DEG = 5.0
ALIGN_MAX_STEP_DEG = 10
ALIGN_CONFIRM_TIME = 1
ALIGN_MAX_SAMPLE_GAP = 0.25
ALIGN_TIMEOUT = 30.0

# Flight parameters
ORBIT_CLEARANCE_M = 0.40
MIN_ORBIT_RADIUS_M = 0.55
MAX_PLANNED_RADIUS_CM = 150
DISTANCE_TOLERANCE_M = 0.1
APPROACH_SPEED = 60
APPROACH_EXTRA_RATIO = 0.28
ORBIT_SPEED = 60
ORBIT_SHIFT_RATIO = 0.40
MIN_STRAIGHT_CM = 40
ORBIT_DESCENT_CM = 30
MIN_ORBIT_HEIGHT_CM = 25

# Check whether a measured wall width is finite and within the allowed range.
def validWidth(width):
    return width is not None and np.isfinite(width) and 0 < width <= MAX_WALL_WIDTH


# Search for the wall at successive headings and confirm it statistically.
class WallSearch:
    # Initialize the search at the first heading.
    def __init__(self):
        self.position = 0
        self.resetMeasurements()

    # Clear previous measurements and allow the drone to settle before sampling.
    def resetMeasurements(self):
        # Only the width is used for statistical confirmation.
        self.samples = np.full(MAX_SAMPLES, np.nan)
        self.last_slot = -1
        self.start_time = None
        self.settle_until = time.perf_counter() + SETTLE_TIME
        self.valid_ratio = 0.0
        self.stable_width = None
        self.state = "SETTLE"

    # Advance to the next search heading only when requested by the search logic.
    def nextPosition(self):
        if self.state == "NEXT_POSITION":
            self.position += 1
            self.resetMeasurements()

    # Process the current observation and return the current search state.
    def update(self, wall):
        now = time.perf_counter()

        # Keep completed decisions and ignore observations during the settling period.
        if self.state in ("FOUND", "NEXT_POSITION", "FAILED") or now < self.settle_until:
            return self.state

        self.state = "MEASURE"
        if self.start_time is None:
            self.start_time = now
        elapsed = now - self.start_time
        slot = int(elapsed * MEASUREMENT_FPS)
        width = wall["width_m"] if wall is not None else None

        # Missing measurement slots remain NaN and count against the ratio.
        if self.last_slot < slot < MAX_SAMPLES:
            self.last_slot = slot
            if validWidth(width):
                self.samples[slot] = width

        # Evaluate completed slots and check whether the current width agrees with the median.
        self.evaluateMeasurements(min(slot, MAX_SAMPLES))
        current_valid = (validWidth(width) and self.stable_width is not None
                         and abs(width - self.stable_width) <= MAX_WIDTH_DEVIATION)
        finished = elapsed >= MAX_MEASUREMENT_TIME
        required_ratio = MIN_VALID_RATIO if finished else EARLY_VALID_RATIO

        # Confirm the wall early or decide whether to continue searching after the final window.
        if elapsed >= MIN_MEASUREMENT_TIME and current_valid and self.valid_ratio >= required_ratio:
            self.state = "FOUND"
        elif finished:
            self.state = "FAILED" if self.position + 1 >= MAX_SEARCH_POSITIONS else "NEXT_POSITION"
        return self.state

    # Calculate the reliable measurement ratio and the median of consistent widths.
    def evaluateMeasurements(self, completed_slots):
        widths = self.samples[:completed_slots]
        widths = widths[np.isfinite(widths)]
        self.valid_ratio = 0.0
        self.stable_width = None

        # Reject width outliers and include missing slots in the denominator.
        if widths.size:
            reliable = widths[np.abs(widths - np.median(widths)) <= MAX_WIDTH_DEVIATION]
            self.valid_ratio = reliable.size / completed_slots
            if reliable.size:
                self.stable_width = float(np.median(reliable))


# Calculate the nominal orbit radius in meters from the wall width and clearance.
def calculateOrbitRadius(wall_width):
    if validWidth(wall_width):
        return float(max(MIN_ORBIT_RADIUS_M, wall_width / 2 + ORBIT_CLEARANCE_M))
    return None


# Calculate the signed bearing to the wall center in degrees, or None if invalid.
def getAlignmentError(wall, stable_width):
    if wall is None or not validWidth(stable_width):
        return None
    width, x, z = (wall[key] for key in ("width_m", "center_x", "center_z"))

    # Reject inconsistent widths, invalid coordinates and targets behind the camera.
    if (not validWidth(width) or not np.all(np.isfinite([x, z]))
            or abs(width - stable_width) > MAX_WIDTH_DEVIATION or z <= 0):
        return None
    return float(np.degrees(np.arctan2(x, z)))


# Confirm the wall bearing over time and request incremental yaw corrections.
class WallAlignment:
    # Initialize the alignment controller with no previous observations.
    def __init__(self):
        self.reset()

    # Clear the current alignment direction and confirmation timestamps.
    def reset(self):
        self.direction = self.since = self.last_time = None

    # Return WAIT, ALIGNED or ROTATE with the signed rotation angle in degrees.
    def update(self, wall, stable_width, now):
        error = getAlignmentError(wall, stable_width)
        # Restart confirmation if the wall measurement is invalid.
        if error is None:
            self.reset()
            return "WAIT", 0

        # Use zero for an aligned target, positive for right and negative for left.
        direction = 0 if abs(error) <= ALIGN_TOLERANCE_DEG else (1 if error > 0 else -1)

        # Restart confirmation when the direction changes or observations are too far apart.
        if (self.last_time is None or now - self.last_time > ALIGN_MAX_SAMPLE_GAP
                or direction != self.direction):
            self.direction, self.since = direction, now
        self.last_time = now

        # Wait for a consistent direction before accepting alignment or requesting rotation.
        if now - self.since < ALIGN_CONFIRM_TIME:
            return "WAIT", 0
        if direction == 0:
            return "ALIGNED", 0
        
        # Limit each yaw correction to the configured maximum step.
        step = min(ALIGN_MAX_STEP_DEG, max(1, round(abs(error))))
        self.reset()
        return "ROTATE", direction * step


# Return the difference between the measured center distance and nominal orbit radius.
def getApproachError(wall, stable_width):
    if getAlignmentError(wall, stable_width) is not None:
        distance = wall["distance_m"]
        if np.isfinite(distance) and distance > 0:
            return float(distance - calculateOrbitRadius(stable_width))
    return None


# Calculate the base forward approach in centimeters; None means no valid approach.
def calculateApproachDistance(wall, stable_width):
    if getAlignmentError(wall, stable_width) is None:
        return None
    radius = calculateOrbitRadius(stable_width)

    # Account for residual lateral error before applying the approach buffer.
    error = wall["center_z"] - abs(wall["center_x"]) - radius

    # Reject a starting position that is already too close for the planned circle.
    if error < 0:
        return None
    
    distance = int(np.floor(max(0.0, error - DISTANCE_TOLERANCE_M) * 100))

    # Respect the SDK distance limit and skip movements of 20 cm or less.
    if distance > 500:
        return None
    return distance if distance > 20 else 0


# Check whether the requested descent leaves the configured estimated floor clearance.
def canDescend(height_cm):
    return (height_cm is not None and np.isfinite(height_cm)
            and 20 <= ORBIT_DESCENT_CM <= 500
            and height_cm >= MIN_ORBIT_HEIGHT_CM + ORBIT_DESCENT_CM)


# Calculate the complete approach and open stadium path before flight execution.
def calculateOrbitPlan(wall, stable_width):
    base = calculateApproachDistance(wall, stable_width)
    if base is None:
        return None
    # Keep the radius based on the original approach, even if extra distance is added.
    r = int(np.ceil(wall["center_z"] * 100 - base))
    if not 55 <= r <= MAX_PLANNED_RADIUS_CM:
        return None

    # Limit the extra approach to the estimated minimum clearance.
    balls = 100 * np.asarray([wall["red_position"], wall["blue_position"]], dtype=float)

    # Require two finite ball positions before estimating horizontal clearance.
    if balls.shape != (2, 2) or not np.all(np.isfinite(balls)):
        return None
    
    requested = max(0, round(base * APPROACH_EXTRA_RATIO))

    # Try the requested extra approach first, then reduce it until clearance is sufficient.
    for extra in range(min(requested, 500 - base), -1, -1):
        center = np.array([0.0, base + extra + r])
        clearance = r - np.max(np.linalg.norm(balls - center, axis=1))
        if clearance >= ORBIT_CLEARANCE_M * 100:
            break

    # Reject the plan if even the base approach fails the clearance check.
    else:
        return None

    # The second semicircle is shifted right; no return shift is planned here.
    shift = max(MIN_STRAIGHT_CM, round(stable_width * 100 * ORBIT_SHIFT_RATIO)) if ORBIT_SHIFT_RATIO > 0 else 0

    # Build four relative quarter-circle commands from the rounded 45-degree offset.
    q = round(r / np.sqrt(2))
    a = r - q
    curves = [(a, q, 0, r, r, 0), (q, -a, 0, r, -r, 0),
              (-a, -q, 0, -r, -r, 0), (-q, a, 0, -r, r, 0)]

    # All four arcs have the same geometry after rotation. Check one.
    cross = abs(a * r - q * r)

    # Reject degenerate curves or coordinates that do not meet the SDK limits.
    if cross == 0 or max(a, q) <= 20 or r <= 20:
        return None
    
    # Check the actual circumradius of the rounded curve coordinates.
    arc_radius = np.hypot(a, q) * np.hypot(r, r) * np.hypot(r-a, r-q) / (2 * cross)

    if not 50 <= arc_radius <= 1000:
        return None

    # Return the fixed flight plan and the values used for diagnostics.
    return {
        "approach_cm": base + extra,
        "base_approach_cm": base,
        "requested_extra_cm": requested,
        "extra_approach_cm": extra,
        "radius_cm": r,
        "shift_cm": shift,
        "estimated_clearance_cm": float(clearance),
        "curves": curves,
    }
