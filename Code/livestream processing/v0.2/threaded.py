import cv2
import time

from djitellopy import Tello
from colorPerception import detectColors, filterObjects
from metricDepth import getGeometricDistance, getWallGeometry, getStableWallWidth
from droneControl import WallSearch

# ==========================================
# IMAGE PROCESSING
# ==========================================

def process_frame(frame):

    start = time.perf_counter()
    height, width = frame.shape[:2]

    # ==========================================
    # OBJECT AND COLOR DETECTION
    # ==========================================

    objects = detectColors(frame)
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
            label = f"{color}: {distance:.2f} m"
        else:
            label = f"{color}: unknown"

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

    stable_wall_width = getStableWallWidth(wall)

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
    # STABLE WALL WIDTH
    # ==========================================

    if stable_wall_width is not None:

        cv2.putText(
            frame,
            f"Stable wall width: {stable_wall_width:.2f} m",
            (10, 150),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )

    else:

        cv2.putText(
            frame,
            "Wall not confirmed",
            (10, 150),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 165, 255),
            2
        )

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

    return frame


# ==========================================
# MAIN PROGRAM
# ==========================================

def main():

    tello = Tello()

    try:

        # Connect to drone
        tello.connect()

        print(f"Battery: {tello.get_battery()} %")

        # Start camera stream
        tello.streamon()

        frame_read = tello.get_frame_read(
            with_queue=False
        )

        print("Camera started. Press ESC to exit.")

        last_frame_rgb = None

        frame_counter = 0
        fps_timer = time.perf_counter()

        # Main loop
        while not frame_read.stopped:

            frame_rgb = frame_read.frame

            if (
                frame_rgb is not None
                and frame_rgb is not last_frame_rgb
            ):

                last_frame_rgb = frame_rgb

                # Convert RGB to BGR for OpenCV
                frame = cv2.cvtColor(
                    frame_rgb,
                    cv2.COLOR_RGB2BGR
                )

                # Process camera image
                display_frame = process_frame(frame)

                frame_counter += 1

                elapsed = time.perf_counter() - fps_timer

                if elapsed >= 1.0:

                    actual_fps = frame_counter / elapsed

                    print(f"Actual FPS: {actual_fps:.1f}")

                    frame_counter = 0
                    fps_timer = time.perf_counter()

                # Display live camera image
                cv2.imshow(
                    "Tello Talent - Live",
                    display_frame
                )

            # ESC to exit
            if cv2.waitKey(1) & 0xFF == 27:
                break

    except KeyboardInterrupt:
        pass

    finally:

        try:
            tello.end()

        finally:
            cv2.destroyAllWindows()

        print("Program terminated.")


if __name__ == "__main__":
    main()
