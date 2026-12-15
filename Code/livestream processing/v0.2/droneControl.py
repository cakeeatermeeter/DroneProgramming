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
