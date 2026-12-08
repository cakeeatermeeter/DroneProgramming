import cv2
import numpy as np

cap = cv2.VideoCapture(0)

while 1:
    ret,frame =cap.read() 
    # ret will return a true value if the frame exists otherwise False
    into_hsv =cv2.cvtColor(frame,cv2.COLOR_BGR2HSV)
    # changing the color format from BGr to HSV 
    
    
    # blue detector bounds
    L_blue=np.array([98,50,50]) # setting the blue lower limit
    U_blue=np.array([139,255,255]) # setting the blue upper limit
    
    
     # red1 detector bounds
    L_red1=np.array([0, 100, 10]) # setting the red lower limit
    U_red1=np.array([10, 255, 255]) # setting the red upper limit
    red1_mask=cv2.inRange(into_hsv,L_red1,U_red1)
    
     # red2 detector bounds
    L_red2=np.array([160, 100, 100]) # setting the red lower limit
    U_red2=np.array([179, 255, 255]) # setting the red upper limit
    red2_mask=cv2.inRange(into_hsv,L_red2,U_red2)
    
    # -------------------------------
    # Create colour masks
    # -------------------------------

    r_mask = cv2.bitwise_or(red1_mask, red2_mask)

    b_mask = cv2.inRange(into_hsv, L_blue, U_blue)

    # Apply masks to original frame
    blue = cv2.bitwise_and(frame, frame, mask=b_mask)
    red = cv2.bitwise_and(frame, frame, mask=r_mask)


    # -------------------------------
    # Display results
    # -------------------------------

    cv2.imshow('Original', frame)
    cv2.imshow('Blue Detector', blue)
    cv2.imshow('Red Detector', red)

    cv2.waitKey(1)
    if cv2.waitKey(1)==27:
        break
    # this function will be triggered when the ESC key is pressed
    # and the while loop will terminate and so will the program
cap.release()

cv2.destroyAllWindows()