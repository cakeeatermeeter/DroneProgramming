
import cv2
import numpy as np
import time
from threading import Thread
from djitellopy import Tello

# Initialize Tello
tello = Tello()
tello.connect()

print("Battery:", tello.get_battery(), "%")

# Start video stream
tello.streamon()
frame_read = tello.get_frame_read()

# Blue color detection limits (HSV)
# detects red objects
L_limit = np.array([98, 50, 50])
U_limit = np.array([139, 255, 255])

# Recording settings
keepRecording = True

def videoRecorder():
    height, width, _ = frame_read.frame.shape

    video = cv2.VideoWriter(
        'video.avi',
        cv2.VideoWriter_fourcc(*'XVID'),
        30,
        (width, height)
    )

    while keepRecording:
        frame = frame_read.frame

        if frame is not None:
            video.write(frame)

        time.sleep(1 / 30)

    video.release()


# Start recording in separate thread
recorder = Thread(target=videoRecorder)
recorder.start()

# Main OpenCV loop
try:
    while True:

        # Get frame directly from Tello
        frame = frame_read.frame

        if frame is None:
            continue

        # Make a copy to avoid modifying the original frame
        frame = frame.copy()

        # Convert BGR to HSV
        into_hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

        # Create blue mask
        b_mask = cv2.inRange(into_hsv, L_limit, U_limit)

        # Extract blue objects
        blue = cv2.bitwise_and(frame, frame, mask=b_mask)

        # Display results
        cv2.imshow('Tello Camera', frame)
        cv2.imshow('Blue Detector', blue)
        cv2.imshow('Blue Mask', b_mask)

        # ESC to exit
        if cv2.waitKey(1) & 0xFF == 27:
            break

finally:
    # Stop recording
    keepRecording = False
    recorder.join()

    # Stop Tello video stream
    tello.streamoff()
    tello.end()

    cv2.destroyAllWindows()
