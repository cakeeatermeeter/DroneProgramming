import cv2
import time
import math
from concurrent.futures import ThreadPoolExecutor

from djitellopy import Tello
from colorPerception import filterObjects
from objectDetection import detectBalls, initializeDetector
from metricDepth import getGeometricDistance, getWallGeometry
from droneControl import (
    WallSearch, MAX_SEARCH_POSITIONS, SEARCH_ROTATION, SETTLE_TIME,
    calculateOrbitRadius, getAlignmentError, WallAlignment, ALIGN_TIMEOUT,
    ALIGN_MAX_SAMPLE_GAP, getApproachError,
    APPROACH_SPEED, calculateOrbitPlan, ORBIT_SPEED,
    ORBIT_DESCENT_CM, MIN_ORBIT_HEIGHT_CM, canDescend
)


# ==========================================
# INITIALIZATION
# ==========================================

# Keep motors disabled until the ground test is successful.
ENABLE_FLIGHT = True
FRAME_TIMEOUT = 1.0
MAX_MISSION_TIME = 150.0
MIN_BATTERY = 30
LAND_BATTERY = 20

wall_search = WallSearch()

# ==========================================
# IMAGE PROCESSING
# ==========================================

def process_frame(frame, measure=True, phase="GROUND TEST"):

    start = time.perf_counter()
    height, width = frame.shape[:2]

    # ==========================================
    # OBJECT AND COLOR DETECTION
    # ==========================================

    objects = detectBalls(frame)
    objects = filterObjects(objects)

    # ==========================================
    # GEOMETRIC DISTANCE
    # ==========================================

    for obj in objects:

        x1, y1, x2, y2 = obj["bbox"]
        cx, cy = obj["center"]
        color = obj["color"]

        # Calculate geometric distance
        distance = getGeometricDistance(
            obj, width, height
        )

        obj["distance_m"] = distance

        # Select display color
        if color == "red":
            display_color = (0, 0, 255)
        else:
            display_color = (255, 0, 0)

        # Create distance label
        if distance is not None:
            label = f"{color}: {distance:.2f} m | {obj['confidence']:.0%}"
        else:
            label = f"{color}: unknown | {obj['confidence']:.0%}"

        # Draw bounding box
        cv2.rectangle(
            frame,
            (x1, y1),
            (x2, y2),
            display_color,
            2
        )

        # Draw object center
        cv2.circle(
            frame,
            (cx, cy),
            4,
            display_color,
            -1
        )

        # Display object information
        cv2.putText(
            frame,
            label,
            (x1, max(20, y1 - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            display_color,
            2
        )

    # ==========================================
    # WALL GEOMETRY
    # ==========================================

    wall = getWallGeometry(objects, width)

    search_state = wall_search.update(wall) if measure else wall_search.state

    if wall is not None:

        # Display distance between both balls
        cv2.putText(
            frame,
            f"Wall width: {wall['width_m']:.2f} m",
            (10, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )

        # Display distance to wall center
        cv2.putText(
            frame,
            f"Wall distance: {wall['distance_m']:.2f} m",
            (10, 90),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )

        #Display angle of wall
        cv2.putText(
            frame,
            f"Wall angle: {wall['angle_deg']:.1f} deg",
            (10, 120),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )

        # Get red and blue objects
        red = next(
            obj for obj in objects
            if obj["color"] == "red"
        )

        blue = next(
            obj for obj in objects
            if obj["color"] == "blue"
        )

        # Draw virtual wall
        cv2.line(
            frame,
            red["center"],
            blue["center"],
            (0, 255, 255),
            2
        )

    # ==========================================
    # WALL SEARCH STATUS
    # ==========================================

    cv2.putText(
        frame,
        f"Search position: {wall_search.position + 1}/{MAX_SEARCH_POSITIONS}",
        (10, 150),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 0),
        2
    )

    cv2.putText(
        frame,
        f"Match: {wall_search.valid_ratio * 100:.1f} %",
        (10, 180),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 0),
        2
    )

    cv2.putText(
        frame,
        f"State: {search_state if measure else phase}",
        (10, 210),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 0),
        2
    )

    if wall_search.stable_width is not None:

        cv2.putText(
            frame,
            f"Stable width: {wall_search.stable_width:.2f} m",
            (10, 240),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )

    # ==========================================
    # ORBIT AND ALIGNMENT DISPLAY
    # ==========================================

    if wall_search.state == "FOUND":
        radius = calculateOrbitRadius(wall_search.stable_width)
        if radius is not None:
            cv2.putText(frame, f"Orbit radius: {radius:.2f} m",
                        (10, 270), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        error = getAlignmentError(wall, wall_search.stable_width)
        text = f"Alignment error: {error:+.1f} deg" if error is not None else "Alignment: wall unavailable"
        cv2.putText(frame, text, (10, 300), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (0, 255, 0) if error is not None else (0, 165, 255), 2)

        distance_error = getApproachError(wall, wall_search.stable_width)
        if distance_error is not None:
            cv2.putText(frame, f"Distance error: {distance_error:+.2f} m",
                        (10, 330), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    # ==========================================
    # PERFORMANCE
    # ==========================================

    elapsed = time.perf_counter() - start
    fps = 1 / max(elapsed, 0.000001)

    cv2.putText(
        frame,
        f"Processing FPS: {fps:.1f}",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 0),
        2
    )

    # ==========================================
    # CROSSHAIR
    # ==========================================

    center_x = width // 2
    center_y = height // 2

    cv2.drawMarker(
        frame,
        (center_x, center_y),
        (0, 255, 0),
        markerType=cv2.MARKER_CROSS,
        markerSize=20,
        thickness=1
    )

    return frame, wall


# ==========================================
# MAIN PROGRAM
# ==========================================

def main():

    initializeDetector()
    tello = Tello(retry_count=1)
    worker = ThreadPoolExecutor(max_workers=1)
    pending = None
    takeoff_requested = False
    mission_start = None
    orbit_plan = None
    orbit_index = 0
    alignment = WallAlignment()
    alignment_start = None
    settle_until = 0.0
    phase = "READY" if ENABLE_FLIGHT else "GROUND TEST"

    try:
        tello.connect()
        print(f"Battery: {tello.get_battery()} %")
        tello.streamon()
        time.sleep(2.0)
        frame_read = tello.get_frame_read(with_queue=False)

        wall_search.position = 0
        wall_search.resetMeasurements()

        if ENABLE_FLIGHT:
            print("Flight enabled. T = start, ESC/L = abort and land.")
        else:
            print("Ground test. N = next position, R = restart, P = print plan, ESC = exit.")

        last_frame_rgb = None
        last_wall = None
        last_frame_time = time.perf_counter()
        frame_counter = 0
        fps_timer = last_frame_time

        while not frame_read.stopped:
            now = time.perf_counter()
            frame_rgb = frame_read.frame
            new_frame = frame_rgb is not None and frame_rgb is not last_frame_rgb

            if new_frame:
                last_frame_rgb = frame_rgb
                last_frame_time = now

            # No further motion commands if the video stream fails.
            if now - last_frame_time > FRAME_TIMEOUT:
                print("ERROR: Camera stream interrupted.")
                break

            if mission_start is not None and now - mission_start > MAX_MISSION_TIME:
                print("ERROR: Mission timeout.")
                break

            if alignment_start is not None and now - alignment_start > ALIGN_TIMEOUT:
                print("ERROR: Alignment timeout. Landing.")
                break

            if takeoff_requested and tello.get_battery() < LAND_BATTERY:
                print("Low battery. Landing.")
                break

            # Poll the single SDK command worker without blocking the GUI.
            if pending is not None and pending.done():
                pending.result()  # Propagate command errors to cleanup.
                pending = None

                if phase == "TAKEOFF":
                    wall_search.position = 0
                    wall_search.resetMeasurements()
                    phase = "SEARCH"
                elif phase == "ROTATE":
                    # Start settling only AFTER the rotation succeeds.
                    wall_search.nextPosition()
                    phase = "SEARCH"
                elif phase == "ALIGN_ROTATE":
                    alignment.reset()
                    settle_until = time.perf_counter() + SETTLE_TIME
                    phase = "ALIGN_SETTLE"
                elif phase == "APPROACH":
                    print("APPROACH command acknowledged.")
                    phase = "DESCEND_READY"
                elif phase == "DESCEND":
                    print("Descent acknowledged.")
                    phase = "ORBIT_READY"
                elif phase == "ORBIT":
                    orbit_index += 1
                    print(f"Orbit segment {orbit_index}/4 acknowledged.")
                    if orbit_index >= len(orbit_plan["curves"]):
                        if orbit_plan["shift_cm"]:
                            phase = "ORBIT_RETURN_READY"
                        else:
                            print("ORBIT complete. Landing.")
                            break
                    elif orbit_index == 2 and orbit_plan["shift_cm"]:
                        phase = "ORBIT_SHIFT_READY"
                    else:
                        phase = "ORBIT_READY"
                elif phase == "ORBIT_SHIFT":
                    print("Right shift acknowledged.")
                    phase = "ORBIT_READY"
                elif phase == "ORBIT_RETURN":
                    print("Left return acknowledged. ORBIT complete. Landing.")
                    break

            if phase == "ALIGN_SETTLE" and now >= settle_until:
                phase = "ALIGN"

            wall = None
            if new_frame:
                frame = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
                if orbit_plan is None:
                    # Vision is needed only until the initial path is locked.
                    measure = phase in ("GROUND TEST", "SEARCH")
                    display_frame, wall = process_frame(frame, measure, phase)
                    last_wall = wall
                else:
                    # Open-loop approach and orbit: no object recognition,
                    # wall geometry or alignment updates after planning.
                    display_frame = frame
                    cv2.putText(display_frame, f"State: {phase}",
                                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                    cv2.putText(display_frame, "Path locked - vision not used",
                                (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                    cv2.putText(display_frame,
                                f"Planned radius: {orbit_plan['radius_cm']} cm | Arcs: {orbit_index}/4",
                                (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                cv2.imshow("Tello Talent - Live", display_frame)
                frame_counter += 1

                elapsed = time.perf_counter() - fps_timer
                if elapsed >= 1.0:
                    print(f"Actual FPS: {frame_counter / elapsed:.1f}")
                    frame_counter = 0
                    fps_timer = time.perf_counter()

            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("l")):
                print("Abort requested.")
                break

            if not ENABLE_FLIGHT:
                if key == ord("n"):
                    wall_search.nextPosition()
                elif key == ord("r"):
                    wall_search.position = 0
                    wall_search.resetMeasurements()
                elif key == ord("p") and wall_search.state == "FOUND":
                    print("Ground orbit plan:", calculateOrbitPlan(last_wall, wall_search.stable_width))
                continue

            if phase == "READY" and key == ord("t"):
                if last_frame_rgb is None or time.perf_counter() - last_frame_time > FRAME_TIMEOUT:
                    print("Start refused: no fresh camera frame.")
                    continue
                if tello.get_battery() < MIN_BATTERY:
                    print("Start refused: low battery.")
                    continue

                # Even if the SDK acknowledgement is lost, attempt to land.
                takeoff_requested = True
                mission_start = time.perf_counter()
                phase = "TAKEOFF"
                pending = worker.submit(tello.takeoff)

            elif phase == "SEARCH" and new_frame:
                if wall_search.state == "FOUND":
                    print(f"FOUND: width={wall_search.stable_width:.2f} m, "
                          f"match={wall_search.valid_ratio:.1%}")
                    radius = calculateOrbitRadius(wall_search.stable_width)
                    if radius is None:
                        print("Invalid orbit radius. Landing.")
                        break
                    print(f"Orbit radius: {radius:.2f} m. Starting alignment.")
                    alignment.reset()
                    alignment_start = time.perf_counter()
                    settle_until = alignment_start + SETTLE_TIME
                    phase = "ALIGN_SETTLE"
                elif wall_search.state == "FAILED":
                    print("FAILED: no wall found.")
                    break
                elif wall_search.state == "NEXT_POSITION":
                    # No translation commands; rotate in place only.
                    phase = "ROTATE"
                    print(f"Rotate clockwise {SEARCH_ROTATION} degrees.")
                    pending = worker.submit(tello.rotate_clockwise, SEARCH_ROTATION)

            elif phase == "DESCEND_READY":
                # One height check before the optional descent; no vision needed.
                if ORBIT_DESCENT_CM == 0:
                    phase = "ORBIT_READY"
                elif not 20 <= ORBIT_DESCENT_CM <= 500:
                    print("Invalid descent distance. Landing.")
                    break
                else:
                    try:
                        height_cm = tello.get_distance_tof()
                    except (KeyError, TypeError, ValueError):
                        height_cm = None
                    if canDescend(height_cm):
                        print(f"DESCEND: {ORBIT_DESCENT_CM} cm (ToF: {height_cm} cm).")
                        phase = "DESCEND"
                        pending = worker.submit(tello.move_down, ORBIT_DESCENT_CM)
                    else:
                        print(f"Descent skipped: ToF {height_cm} cm; "
                              f"need at least {MIN_ORBIT_HEIGHT_CM + ORBIT_DESCENT_CM} cm.")
                        phase = "ORBIT_READY"

            elif phase in ("ORBIT_SHIFT_READY", "ORBIT_RETURN_READY"):
                # The same body-frame convention as the existing arcs:
                # positive y is left; negative y is right.
                shift_cm = orbit_plan["shift_cm"]
                right = phase == "ORBIT_SHIFT_READY"
                y = -shift_cm if right else shift_cm
                command = f"go 0 {y} 0 {ORBIT_SPEED}"
                timeout = math.ceil(shift_cm / ORBIT_SPEED) + 6
                print(f"ORBIT {'right shift' if right else 'left return'}: {command}")
                phase = "ORBIT_SHIFT" if right else "ORBIT_RETURN"
                pending = worker.submit(tello.send_control_command, command, timeout)

            elif phase == "ORBIT_READY":
                # No ball detection needed during the planned stadium.
                # Relative curve coordinates assume unchanged heading.
                coords = orbit_plan["curves"][orbit_index]
                command = "curve " + " ".join(str(v) for v in (*coords, ORBIT_SPEED))
                # Default SDK wrapper timeout (7 s) may be too short for an arc.
                timeout = math.ceil(math.pi * orbit_plan["radius_cm"] / (2 * ORBIT_SPEED)) + 6
                print(f"ORBIT {orbit_index + 1}/4: {command}")
                phase = "ORBIT"
                pending = worker.submit(tello.send_control_command, command, timeout)

            elif phase == "ALIGN" and new_frame:
                sample_time = time.perf_counter()
                if sample_time - last_frame_time > ALIGN_MAX_SAMPLE_GAP:
                    alignment.reset()
                    continue

                decision, step = alignment.update(wall, wall_search.stable_width, sample_time)
                if decision == "ALIGNED":
                    alignment_start = None
                    orbit_plan = calculateOrbitPlan(wall, wall_search.stable_width)
                    if orbit_plan is None:
                        print("Invalid initial orbit geometry, distance or estimated clearance. Landing.")
                        break
                    orbit_index = 0
                    distance_cm = orbit_plan["approach_cm"]
                    print(f"ALIGNED: planned radius {orbit_plan['radius_cm']} cm.")
                    print("FLIGHT PLAN LOCKED. No further ball detection needed.")
                    print("Planned curves:", orbit_plan["curves"])
                    print(f"Approach: {orbit_plan['base_approach_cm']} cm + "
                          f"{orbit_plan['extra_approach_cm']} cm "
                          f"(requested extra: {orbit_plan['requested_extra_cm']} cm).")
                    print(f"Straight shift: {orbit_plan['shift_cm']} cm each way.")
                    print(f"Estimated clearance: {orbit_plan['estimated_clearance_cm']:.1f} cm.")
                    if distance_cm == 0:
                        print("Approach below SDK minimum; use current position.")
                        phase = "DESCEND_READY"
                    else:
                        phase = "APPROACH"
                        print(f"Approach {distance_cm} cm at {APPROACH_SPEED} cm/s.")
                        command = f"go {distance_cm} 0 0 {APPROACH_SPEED}"
                        timeout = math.ceil(distance_cm / APPROACH_SPEED) + 6
                        pending = worker.submit(tello.send_control_command, command, timeout)
                elif decision == "ROTATE":
                    phase = "ALIGN_ROTATE"
                    command = tello.rotate_clockwise if step > 0 else tello.rotate_counter_clockwise
                    print(f"Align: rotate {step:+d} degrees.")
                    pending = worker.submit(command, abs(step))

    except KeyboardInterrupt:
        print("Interrupted.")
    except Exception as exc:
        print(f"ERROR: {exc}")
    finally:
        # Do not send overlapping acknowledged SDK commands. An active
        # takeoff/rotation/approach must finish or time out before attempting landing.
        try:
            worker.shutdown(wait=True, cancel_futures=True)
            if takeoff_requested:
                print("Landing requested.")
                try:
                    tello.land()
                    print("Landing acknowledged.")
                except Exception as exc:
                    print(f"WARNING: Landing not confirmed: {exc}")
        finally:
            try:
                tello.end()
            finally:
                cv2.destroyAllWindows()
                print("Program terminated.")


if __name__ == "__main__":
    main()
