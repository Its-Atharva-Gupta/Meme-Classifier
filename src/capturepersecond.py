# Source - https://stackoverflow.com/a/34588758
# Posted by derricw, modified by community. See post 'Timeline' for change history
# Retrieved 2026-03-01, License - CC BY-SA 4.0

import cv2
import time

cam = cv2.VideoCapture(0)
cv2.namedWindow("test")

img_counter = 0
last_capture = time.time()
TARGET = 100

while True:
    ret, frame = cam.read()
    if not ret:
        print("failed to grab frame")
        break

    # Overlay counter on frame
    cv2.putText(frame, f"Captured: {img_counter}/{TARGET}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    cv2.imshow("test", frame)

    # Capture every 1 second
    if time.time() - last_capture >= 0.1:
        img_name = "opencv_frame_{}.png".format(img_counter)
        cv2.imwrite(img_name, frame)
        print("{} written!".format(img_name))
        img_counter += 1
        last_capture = time.time()

    if img_counter >= TARGET:
        print("100 images captured!")
        break

    k = cv2.waitKey(1)
    if k % 256 == 27:
        print("Escape hit, closing...")
        break

cam.release()
cv2.destroyAllWindows()