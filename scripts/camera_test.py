"""Check that the webcam works with OpenCV (no MediaPipe needed).

Run from the project root:
    python scripts/camera_test.py
A window shows the live camera with a speed counter. Press Q (or Esc) to close it.
"""
import time

import cv2

CAMERA_INDEX = 0   # try 1 if you have more than one camera

cap = cv2.VideoCapture(CAMERA_INDEX)
if not cap.isOpened():
    raise SystemExit("Could not open the webcam. Close other apps that use it "
                     "(Zoom, Teams, Camera) and check Windows camera privacy settings.")

last = time.perf_counter()
fps = 0.0
while True:
    ok, frame = cap.read()
    if not ok:
        print("Could not read a frame from the webcam.")
        break
    now = time.perf_counter()
    instant = 1.0 / max(now - last, 1e-6)
    fps = instant if fps == 0.0 else 0.9 * fps + 0.1 * instant
    last = now
    cv2.putText(frame, f"{fps:.0f} FPS - press Q to quit", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    cv2.imshow("Camera test", frame)
    if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
        break

cap.release()
cv2.destroyAllWindows()