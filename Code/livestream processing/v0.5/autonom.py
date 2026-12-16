import cv2
import time
import math
from concurrent.futures import ThreadPoolExecutor

from djitellopy import Tello
from objectDetection import detectBalls, filterObjects, initializeDetector
from metricDepth import getGeometricDistance, getWallGeometry
from droneControl import (
    WallSearch, MAX_SEARCH_POSITIONS, SEARCH_ROTATION, SETTLE_TIME,
    calculateOrbitRadius, getAlignmentError, WallAlignment, ALIGN_TIMEOUT,
    ALIGN_MAX_SAMPLE_GAP, getApproachError,
    APPROACH_SPEED, calculateOrbitPlan, ORBIT_SPEED,
    ORBIT_DESCENT_CM, MIN_ORBIT_HEIGHT_CM, canDescend
)

# Mission parameters: flight mode requires pressing T to take off.
ENABLE_FLIGHT = True
# Pause between successful approach, descent and orbit commands (seconds).
FLIGHT_SETTLE_TIME = 0.5
# Maximum time without a new camera frame before aborting the mission.
FRAME_TIMEOUT = 1.0
# Maximum mission duration measured from the takeoff request.
MAX_MISSION_TIME = 150.0
# Minimum battery percentage required to start a flight.
MIN_BATTERY = 30
# Abort and request landing when the battery falls below this percentage.
LAND_BATTERY = 20

# Store the statistical wall search state across successive camera frames.
wall_search = WallSearch()


# Draw a status line using the common OpenCV text settings.
def drawStatus(frame, text, y, color=(0, 255, 0)):
    cv2.putText(frame, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)


# Detect balls, draw wall geometry and update search statistics when enabled.
def process_frame(frame, measure=True, phase="GROUND TEST"):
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


# Run the mission, update the live video and execute one SDK command at a time.
def main():
    # Load the trained model before connecting to the drone.
    initializeDetector()
    tello = Tello(retry_count=1)
    # Use a single background worker so SDK commands do not block the video loop or overlap.
    worker = ThreadPoolExecutor(max_workers=1)
    # Keep the active command future and mission state; None means no command is pending.
    pending = None
    takeoff_requested = False
    mission_start = None
    # Store the fixed path after alignment and count acknowledged quarter-circle commands.
    orbit_plan = None
    orbit_index = 0
    alignment = WallAlignment()
    # Track the alignment timeout and the two independent stabilization delays.
    alignment_start = None
    settle_until = 0.0
    flight_ready_at = 0.0
    phase = "READY" if ENABLE_FLIGHT else "GROUND TEST"

    # Connect to the drone and ensure cleanup runs when the mission exits.
    try:
        tello.connect()
        print(f"Battery: {tello.get_battery()} %")
        tello.streamon()
        # Allow the video stream to initialize before reading frames.
        time.sleep(2.0)
        frame_read = tello.get_frame_read(with_queue=False)

        # Reset the statistical search to the first heading before entering the main loop.
        wall_search.position = 0
        wall_search.resetMeasurements()

        # Display the available controls for the selected mode.
        if ENABLE_FLIGHT:
            print("Flight enabled. T = start, ESC/L = abort and land.")
        else:
            print("Ground test. N = next position, R = restart, P = print plan, ESC = exit.")

        # Track the last camera frame, most recent wall observation and actual video FPS.
        last_frame_rgb = None
        last_wall = None
        last_frame_time = time.perf_counter()
        frame_counter = 0
        fps_timer = last_frame_time

        # Check safety limits, update video and execute the next mission step.
        while not frame_read.stopped:
            now = time.perf_counter()
            frame_rgb = frame_read.frame
            # Process each new frame only once.
            new_frame = frame_rgb is not None and frame_rgb is not last_frame_rgb

            # Update the camera watchdog timestamp whenever a new frame arrives.
            if new_frame:
                last_frame_rgb = frame_rgb
                last_frame_time = now

            # No further motion commands if the video stream fails.
            if now - last_frame_time > FRAME_TIMEOUT:
                print("ERROR: Camera stream interrupted.")
                break

            # Stop if a mission or alignment runs beyond its time limit.
            if mission_start is not None and now - mission_start > MAX_MISSION_TIME:
                print("ERROR: Mission timeout.")
                break

            # Abort if the wall cannot be aligned within the configured time limit.
            if alignment_start is not None and now - alignment_start > ALIGN_TIMEOUT:
                print("ERROR: Alignment timeout. Landing.")
                break

            # Monitor battery level during the mission.
            if takeoff_requested and tello.get_battery() < LAND_BATTERY:
                print("Low battery. Landing.")
                break

            # Poll the single SDK command worker without blocking the GUI.
            if pending is not None and pending.done():
                pending.result()  # Propagate command errors to cleanup.
                pending = None

                # Allow stabilization after each successful planned move.
                if orbit_plan is not None:
                    flight_ready_at = time.perf_counter() + FLIGHT_SETTLE_TIME

                # Start the airborne search only after takeoff is acknowledged.
                if phase == "TAKEOFF":
                    wall_search.position = 0
                    wall_search.resetMeasurements()
                    phase = "SEARCH"
                # Advance to the next search heading after the physical rotation.
                elif phase == "ROTATE":
                    # Start settling only AFTER the rotation succeeds.
                    wall_search.nextPosition()
                    phase = "SEARCH"
                # Discard pre-rotation alignment samples and wait for the drone to settle.
                elif phase == "ALIGN_ROTATE":
                    alignment.reset()
                    settle_until = time.perf_counter() + SETTLE_TIME
                    phase = "ALIGN_SETTLE"
                # After reaching the planned approach position, consider the optional descent.
                elif phase == "APPROACH":
                    print("APPROACH command acknowledged.")
                    phase = "DESCEND_READY"
                # Start the orbit preparation after the descent has completed.
                elif phase == "DESCEND":
                    print("Descent acknowledged.")
                    phase = "ORBIT_READY"
                # Count completed arcs and decide whether to shift, continue or land.
                elif phase == "ORBIT":
                    orbit_index += 1
                    print(f"Orbit segment {orbit_index}/4 acknowledged.")
                    # All four arcs are complete; exit the loop and land without a return shift.
                    if orbit_index >= len(orbit_plan["curves"]):
                        print("ORBIT complete. Landing at current position.")
                        break
                    # Insert the rightward stadium extension once, between arcs 2 and 3.
                    elif orbit_index == 2 and orbit_plan["shift_cm"]:
                        phase = "ORBIT_SHIFT_READY"
                    # Continue with the next arc when no additional shift is required.
                    else:
                        phase = "ORBIT_READY"
                # Resume the remaining arcs after the rightward movement is acknowledged.
                elif phase == "ORBIT_SHIFT":
                    print("Right shift acknowledged.")
                    phase = "ORBIT_READY"

            # Resume alignment measurements only after the stabilization period ends.
            if phase == "ALIGN_SETTLE" and now >= settle_until:
                phase = "ALIGN"

            wall = None
            # Convert and display each new image; keep the stream visible even after planning.
            if new_frame:
                frame = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
                # Run detection and geometry only while the flight path is still being determined.
                if orbit_plan is None:
                    # Vision is needed only until the initial path is locked.
                    measure = phase in ("GROUND TEST", "SEARCH")
                    frame, wall = process_frame(frame, measure, phase)
                    last_wall = wall
                else:
                    # Disable recognition, geometry and alignment updates after planning.
                    drawStatus(frame, f"State: {phase}", 30)
                    drawStatus(frame, "Path locked - vision not used", 60)
                    drawStatus(frame, f"Planned radius: {orbit_plan['radius_cm']} cm | Arcs: {orbit_index}/4", 90)
                cv2.imshow("Tello Talent - Live", frame)
                frame_counter += 1

                elapsed = time.perf_counter() - fps_timer
                # Report actual processed frames per second over the elapsed measurement window.
                if elapsed >= 1.0:
                    print(f"Actual FPS: {frame_counter / elapsed:.1f}")
                    frame_counter = 0
                    fps_timer = time.perf_counter()

            # Read keyboard input without blocking the live video loop.
            key = cv2.waitKey(1) & 0xFF
            # ESC or L requests mission termination and landing through the cleanup block.
            if key in (27, ord("l")):
                print("Abort requested.")
                break

            # Ground test controls do not submit any flight commands.
            if not ENABLE_FLIGHT:
                # Advance the ground-test search only if its state permits the next heading.
                if key == ord("n"):
                    wall_search.nextPosition()
                # Restart the ground-test measurement at the first heading.
                elif key == ord("r"):
                    wall_search.position = 0
                    wall_search.resetMeasurements()
                # Print a candidate path for inspection without sending flight commands.
                elif key == ord("p") and wall_search.state == "FOUND":
                    print("Ground orbit plan:", calculateOrbitPlan(last_wall, wall_search.stable_width))
                continue

            # Delay the next command while keeping video, battery checks and abort keys active.
            if orbit_plan is not None and time.perf_counter() < flight_ready_at:
                continue

            # Start only on user input and with fresh video and sufficient battery.
            if phase == "READY" and key == ord("t"):
                # Refuse takeoff if the camera has not supplied a recent frame.
                if last_frame_rgb is None or time.perf_counter() - last_frame_time > FRAME_TIMEOUT:
                    print("Start refused: no fresh camera frame.")
                    continue
                # Refuse takeoff if the battery is below the start threshold.
                if tello.get_battery() < MIN_BATTERY:
                    print("Start refused: low battery.")
                    continue

                # Even if the SDK acknowledgement is lost, attempt to land.
                takeoff_requested = True
                mission_start = time.perf_counter()
                phase = "TAKEOFF"
                pending = worker.submit(tello.takeoff)

            # Confirm the target or rotate to the next search heading.
            elif phase == "SEARCH" and new_frame:
                # A statistically confirmed wall is required before switching to alignment.
                if wall_search.state == "FOUND":
                    print(f"FOUND: width={wall_search.stable_width:.2f} m, "
                          f"match={wall_search.valid_ratio:.1%}")
                    radius = calculateOrbitRadius(wall_search.stable_width)
                    # Abort if the confirmed width cannot produce a valid nominal radius.
                    if radius is None:
                        print("Invalid orbit radius. Landing.")
                        break
                    print(f"Orbit radius: {radius:.2f} m. Starting alignment.")
                    alignment.reset()
                    alignment_start = time.perf_counter()
                    settle_until = alignment_start + SETTLE_TIME
                    phase = "ALIGN_SETTLE"
                # Stop searching when the configured number of headings is exhausted.
                elif wall_search.state == "FAILED":
                    print("FAILED: no wall found.")
                    break
                elif wall_search.state == "NEXT_POSITION":
                    # No translation commands; rotate in place only.
                    phase = "ROTATE"
                    print(f"Rotate clockwise {SEARCH_ROTATION} degrees.")
                    pending = worker.submit(tello.rotate_clockwise, SEARCH_ROTATION)

            # Check whether the optional descent can be performed before the first arc.
            elif phase == "DESCEND_READY":
                # Skip descent at zero; otherwise check height once without vision.
                if ORBIT_DESCENT_CM == 0:
                    phase = "ORBIT_READY"
                # Reject a nonzero descent outside the configured SDK movement limits.
                elif not 20 <= ORBIT_DESCENT_CM <= 500:
                    print("Invalid descent distance. Landing.")
                    break
                else:
                    # Read the downward ToF sensor and handle invalid telemetry.
                    try:
                        height_cm = tello.get_distance_tof()
                    # Skip descent if the height is unavailable.
                    except (KeyError, TypeError, ValueError):
                        height_cm = None
                    # Descend only when the measured floor distance leaves the configured clearance.
                    if canDescend(height_cm):
                        print(f"DESCEND: {ORBIT_DESCENT_CM} cm (ToF: {height_cm} cm).")
                        phase = "DESCEND"
                        pending = worker.submit(tello.move_down, ORBIT_DESCENT_CM)
                    # Keep the current altitude when the floor clearance is insufficient or unknown.
                    else:
                        print(f"Descent skipped: ToF {height_cm} cm; "
                              f"need at least {MIN_ORBIT_HEIGHT_CM + ORBIT_DESCENT_CM} cm.")
                        phase = "ORBIT_READY"

            # Prepare the straight rightward segment between the two semicircles.
            elif phase == "ORBIT_SHIFT_READY":
                # Positive y is left; negative y is right.
                shift_cm = orbit_plan["shift_cm"]
                command = f"go 0 {-shift_cm} 0 {ORBIT_SPEED}"
                timeout = math.ceil(shift_cm / ORBIT_SPEED) + 6
                print(f"ORBIT right shift: {command}")
                phase = "ORBIT_SHIFT"
                pending = worker.submit(tello.send_control_command, command, timeout)

            # Submit the next planned arc with a radius-dependent timeout.
            elif phase == "ORBIT_READY":
                # Follow the fixed arcs without vision, assuming an unchanged heading.
                coords = orbit_plan["curves"][orbit_index]
                command = "curve " + " ".join(str(v) for v in (*coords, ORBIT_SPEED))
                # Default SDK wrapper timeout (7 s) may be too short for an arc.
                timeout = math.ceil(math.pi * orbit_plan["radius_cm"] / (2 * ORBIT_SPEED)) + 6
                print(f"ORBIT {orbit_index + 1}/4: {command}")
                phase = "ORBIT"
                pending = worker.submit(tello.send_control_command, command, timeout)

            # Align using fresh observations, then lock the complete flight plan.
            elif phase == "ALIGN" and new_frame:
                sample_time = time.perf_counter()
                # Discard alignment observations when frame processing has taken too long.
                if sample_time - last_frame_time > ALIGN_MAX_SAMPLE_GAP:
                    alignment.reset()
                    continue

                # Wait, accept the heading or request a yaw correction.
                decision, step = alignment.update(wall, wall_search.stable_width, sample_time)
                # Calculate the complete path once from the confirmed wall and current alignment.
                if decision == "ALIGNED":
                    alignment_start = None
                    orbit_plan = calculateOrbitPlan(wall, wall_search.stable_width)
                    # Do not issue movement commands if the initial geometry or clearance check fails.
                    if orbit_plan is None:
                        print("Invalid initial orbit geometry, distance or estimated clearance. Landing.")
                        break
                    distance_cm = orbit_plan["approach_cm"]
                    print(f"ALIGNED: planned radius {orbit_plan['radius_cm']} cm.")
                    print("FLIGHT PLAN LOCKED. No further ball detection needed.")
                    print("Planned curves:", orbit_plan["curves"])
                    print(f"Approach: {orbit_plan['base_approach_cm']} cm + "
                          f"{orbit_plan['extra_approach_cm']} cm "
                          f"(requested extra: {orbit_plan['requested_extra_cm']} cm).")
                    print(f"Straight right shift: {orbit_plan['shift_cm']} cm after arc 2.")
                    print(f"Estimated clearance: {orbit_plan['estimated_clearance_cm']:.1f} cm.")
                    # Skip the forward command when the planned approach is below the SDK minimum.
                    if distance_cm == 0:
                        print("Approach below SDK minimum; use current position.")
                        phase = "DESCEND_READY"
                    # Submit the forward approach with a timeout based on distance and speed.
                    else:
                        phase = "APPROACH"
                        print(f"Approach {distance_cm} cm at {APPROACH_SPEED} cm/s.")
                        command = f"go {distance_cm} 0 0 {APPROACH_SPEED}"
                        timeout = math.ceil(distance_cm / APPROACH_SPEED) + 6
                        pending = worker.submit(tello.send_control_command, command, timeout)
                # Apply the signed yaw correction before measuring again.
                elif decision == "ROTATE":
                    phase = "ALIGN_ROTATE"
                    command = tello.rotate_clockwise if step > 0 else tello.rotate_counter_clockwise
                    print(f"Align: rotate {step:+d} degrees.")
                    pending = worker.submit(command, abs(step))

    # Handle Ctrl+C using the same cleanup path as a normal mission exit.
    except KeyboardInterrupt:
        print("Interrupted.")
    # Report command or program failures; cleanup will still attempt landing.
    except Exception as exc:
        print(f"ERROR: {exc}")
    finally:
        # Wait for the active SDK command to finish or time out before landing.
        try:
            worker.shutdown(wait=True, cancel_futures=True)
            # Request landing even if takeoff was sent but its acknowledgement was lost.
            if takeoff_requested:
                print("Landing requested.")
                try:
                    tello.land()
                    print("Landing acknowledged.")
                except Exception as exc:
                    print(f"WARNING: Landing not confirmed: {exc}")
        # Release the drone connection and close the display even if landing fails.
        finally:
            try:
                tello.end()
            finally:
                cv2.destroyAllWindows()
                print("Program terminated.")

# Start the mission only when this file is executed directly.
if __name__ == "__main__":
    main()
