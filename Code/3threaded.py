
import cv2
import numpy as np
import time
from threading import Thread, Event, Lock
from djitellopy import Tello

# ==========================================
# INITIALIZATION
# ==========================================

tello = Tello()
tello.connect()

print("Battery:", tello.get_battery(), "%")

tello.streamon()
frame_read = tello.get_frame_read()

stop_event = Event()
data_lock = Lock()

blue_position = None
red_position = None

frame_width = 0
frame_height = 0

# Select target: "blue" or "red"
target_ball = "blue"


# ==========================================
# HSV COLOR LIMITS
# ==========================================

# blue detector bounds
L_blue=np.array([98,50,50]) # setting the blue lower limit
U_blue=np.array([139,255,255]) # setting the blue upper limit
    
    
# red1 detector bounds
L_red1=np.array([0, 100, 10]) # setting the red lower limit
U_red1=np.array([10, 255, 255]) # setting the red upper limit

    
# red2 detector bounds
L_red2=np.array([160, 100, 100]) # setting the red lower limit
U_red2=np.array([179, 255, 255]) # setting the red upper limit


# ==========================================
# THREAD 2: OPENCV PROCESSING
# ==========================================

def openCVProcessing():
    
    global blue_position, red_position
    global frame_width, frame_height
    
    while not stop_event.is_set():
        # Get camera frame
        frame = frame_read.frame
        if frame is None:
            stop_event.wait(0.1)
            continue

        frame2 = frame.copy()
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        into_hsv = cv2.cvtColor(frame2, cv2.COLOR_BGR2HSV)

        red1_mask = cv2.inRange(into_hsv, L_red1, U_red1)
        red2_mask = cv2.inRange(into_hsv, L_red2, U_red2)
        r_mask = cv2.bitwise_or(red1_mask, red2_mask)

        b_mask = cv2.inRange(into_hsv, L_blue, U_blue)

        # Apply masks to original frame
        blue = cv2.bitwise_and(frame2, frame2, mask=b_mask)
        red = cv2.bitwise_and(frame2, frame2, mask=r_mask)
        
        
        
        
        
        
        # Remove small noise depending on the frame chose red or blue
        mask = cv2.GaussianBlur(red, (9, 9), 2)

        contours, _ = cv2.findContours(
            mask,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )

        if contours:
            largest = max(contours, key=cv2.contourArea)

            area = cv2.contourArea(largest)

            if area > 100:
                (x, y), radius = cv2.minEnclosingCircle(largest)

                if radius > 5:
                    center = (int(x), int(y))

                    cv2.circle(
                        frame, center,
                        int(radius), (0, 255, 0), 2
                    )

                    cv2.circle(
                        frame, center, 4,
                        (0, 0, 255), -1
                    )

                    print("Ball position:", center)

        cv2.imshow("Tello Camera", frame)
        cv2.imshow("Blue Ball Detector", blue)
        cv2.imshow("Red Ball Detector", red)

        if cv2.waitKey(1) & 0xFF == 27:
            stop_event.set()
            break


# ==========================================
# THREAD 3: DRONE CONTROL / TRACKING
# ==========================================

def droneControl():

    while not stop_event.is_set():

        with data_lock:

            if target_ball == "blue":
                target = blue_position
            else:
                target = red_position
                
            width = frame_width
            height = frame_height

        if width > 0 and height > 0:

            center_x = width // 2
            center_y = height // 2

        stop_event.wait(0.1)


# ==========================================
# MAIN PROGRAM
# ==========================================


processor = Thread(target=openCVProcessing)
controller = Thread(target=droneControl)

try:

    
    processor.start()
    controller.start()

    processor.join()

finally:

    stop_event.set()

    
    controller.join()

    tello.streamoff()
    tello.end()

    cv2.destroyAllWindows()

    print("Program terminated")
