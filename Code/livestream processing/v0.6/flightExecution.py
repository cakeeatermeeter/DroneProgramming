import math

from droneControl import APPROACH_SPEED, ORBIT_SPEED, ORBIT_DESCENT_CM, MIN_ORBIT_HEIGHT_CM, canDescend

# Start the approach or skip it when the planned distance is zero.
def startApproach(tello, worker, orbit_plan):
    distance_cm = orbit_plan["approach_cm"]
    # Skip movements below the SDK minimum, as determined by the planner.
    if distance_cm == 0:
        print("Approach below SDK minimum; use current position.")
        return "DESCEND_READY", None

    print(f"Approach {distance_cm} cm at {APPROACH_SPEED} cm/s.")
    command = f"go {distance_cm} 0 0 {APPROACH_SPEED}"
    timeout = math.ceil(distance_cm / APPROACH_SPEED) + 6
    return "APPROACH", worker.submit(tello.send_control_command, command, timeout)

# Check the floor distance and submit the optional descent without blocking the GUI.
def startDescent(tello, worker):
    # A zero descent disables the movement.
    if ORBIT_DESCENT_CM == 0:
        return "ORBIT_READY", None
    # Reject invalid descent distances before sending any command.
    if not 20 <= ORBIT_DESCENT_CM <= 500:
        print("Invalid descent distance. Landing.")
        return None, None

    # Read the downward ToF sensor; unavailable telemetry prevents descent.
    try:
        height_cm = tello.get_distance_tof()
    except (KeyError, TypeError, ValueError):
        height_cm = None

    # Descend only when the estimated floor clearance is sufficient.
    if canDescend(height_cm):
        print(f"DESCEND: {ORBIT_DESCENT_CM} cm (ToF: {height_cm} cm).")
        return "DESCEND", worker.submit(tello.move_down, ORBIT_DESCENT_CM)

    print(f"Descent skipped: ToF {height_cm} cm; "
          f"need at least {MIN_ORBIT_HEIGHT_CM + ORBIT_DESCENT_CM} cm.")
    return "ORBIT_READY", None

# Submit the rightward stadium extension between arcs 2 and 3.
def startOrbitShift(tello, worker, orbit_plan):
    # Positive y is left; negative y is right.
    shift_cm = orbit_plan["shift_cm"]
    command = f"go 0 {-shift_cm} 0 {ORBIT_SPEED}"
    timeout = math.ceil(shift_cm / ORBIT_SPEED) + 6
    print(f"ORBIT right shift: {command}")
    return "ORBIT_SHIFT", worker.submit(tello.send_control_command, command, timeout)

# Submit one preplanned quarter circle with a radius-dependent timeout.
def startOrbitArc(tello, worker, orbit_plan, orbit_index):
    # Relative coordinates assume the drone maintains its heading.
    coords = orbit_plan["curves"][orbit_index]
    command = "curve " + " ".join(str(v) for v in (*coords, ORBIT_SPEED))
    timeout = math.ceil(math.pi * orbit_plan["radius_cm"] / (2 * ORBIT_SPEED)) + 6
    print(f"ORBIT {orbit_index + 1}/4: {command}")
    return "ORBIT", worker.submit(tello.send_control_command, command, timeout)

# Advance the fixed flight sequence only after a command has succeeded.
def finishPlannedMove(phase, orbit_plan, orbit_index):
    # Check descent after the forward approach.
    if phase == "APPROACH":
        print("APPROACH command acknowledged.")
        return "DESCEND_READY", orbit_index
    # Begin the orbit after descent or continue after the rightward shift.
    if phase == "DESCEND":
        print("Descent acknowledged.")
        return "ORBIT_READY", orbit_index
    if phase == "ORBIT_SHIFT":
        print("Right shift acknowledged.")
        return "ORBIT_READY", orbit_index

    # Count completed arcs and stop at the current position after the last arc.
    if phase == "ORBIT":
        orbit_index += 1
        print(f"Orbit segment {orbit_index}/4 acknowledged.")
        if orbit_index >= len(orbit_plan["curves"]):
            print("ORBIT complete. Landing at current position.")
            return None, orbit_index
        # Insert a rightward shift once, if requested by the planner.
        if orbit_index == 2 and orbit_plan["shift_cm"]:
            return "ORBIT_SHIFT_READY", orbit_index
        return "ORBIT_READY", orbit_index

    return phase, orbit_index
