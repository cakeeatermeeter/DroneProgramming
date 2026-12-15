import time
from datetime import datetime
from pathlib import Path

import cv2
from djitellopy import Tello


# Recording settings
CAPTURE_INTERVAL = 3.0  # seconds
OUTPUT_DIR = Path(__file__).resolve().parent / "dataset" / "raw"
WINDOW_NAME = "Tello Talent - Dataset Recorder"


def save_image(frame, folder, number):
    """Save the original camera image without any overlay."""
    filename = folder / f"image_{number:05d}.png"
    success, encoded = cv2.imencode(".png", frame)
    if not success:
        raise OSError(f"Could not encode {filename}")
    filename.write_bytes(encoded.tobytes())
    return filename


def main():
    tello = Tello()
    count = 0
    session_dir = None

    try:
        tello.connect()
        print(f"Battery: {tello.get_battery()} %")
        tello.streamon()
        frame_read = tello.get_frame_read(with_queue=False)

        # A separate folder for each recording session
        session = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        session_dir = OUTPUT_DIR / session
        session_dir.mkdir(parents=True, exist_ok=False)
        print(f"Saving images to: {session_dir}")
        print("SPACE: pause/resume | ESC: exit")

        cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
        last_frame_rgb = None
        frame = None
        last_frame_time = None
        next_capture = None
        saved_until = 0.0
        paused = False

        while not frame_read.stopped:
            now = time.monotonic()
            frame_rgb = frame_read.frame
            fresh = False

            if frame_rgb is not None and frame_rgb is not last_frame_rgb:
                last_frame_rgb = frame_rgb
                # Ignore the initial empty placeholder from the decoder.
                if frame is not None or frame_rgb.any():
                    frame = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
                    fresh = True
                    last_frame_time = now
                    if next_capture is None and not paused:
                        next_capture = now + CAPTURE_INTERVAL

            # Save only a newly received image, never an old frozen frame.
            if (
                fresh and not paused and next_capture is not None
                and now >= next_capture
            ):
                filename = save_image(frame, session_dir, count + 1)
                count += 1
                print(f"Saved {count}: {filename.name}")
                now = time.monotonic()
                next_capture = now + CAPTURE_INTERVAL
                saved_until = now + 0.7

            if frame is not None:
                # Draw on a copy: saved training images remain clean.
                preview = frame.copy()
                if now - last_frame_time > 1.0:
                    status = "Waiting for camera..."
                    color = (0, 165, 255)
                elif paused:
                    status = "PAUSED"
                    color = (0, 165, 255)
                else:
                    remaining = max(0.0, next_capture - now)
                    status = f"Next photo: {remaining:.1f} s"
                    color = (0, 255, 0)

                cv2.rectangle(preview, (0, 0), (preview.shape[1], 100), (25, 25, 25), -1)
                cv2.putText(preview, status, (12, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
                cv2.putText(preview, f"Images saved: {count}", (12, 62),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                cv2.putText(preview, "SPACE: Pause/Resume | ESC: Exit", (12, 88),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (220, 220, 220), 1)
                if now < saved_until:
                    cv2.putText(preview, "SAVED", (12, 135),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
                cv2.imshow(WINDOW_NAME, preview)

            key = cv2.waitKey(1) & 0xFF
            if key == 27:
                break
            if key == 32:
                paused = not paused
                next_capture = None if paused else time.monotonic() + CAPTURE_INTERVAL
                saved_until = 0.0
            # Closing the preview window also ends the recording.
            if cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                break
            time.sleep(0.005)

    except KeyboardInterrupt:
        pass
    finally:
        try:
            tello.end()
        finally:
            cv2.destroyAllWindows()
            print(f"Recording finished: {count} images.")
            if session_dir is not None:
                print(f"Folder: {session_dir}")


if __name__ == "__main__":
    main()
