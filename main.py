import time
import cv2

from camera import open_camera, read_frame, close_camera
from tracking import create_landmarker, detect, draw_hands
from gestures import check_gestures


def main():
    #cam
    cam = open_camera(0)

    start = time.time()
    print("Starting main loop")
    with create_landmarker() as landmarker:
        while True:
            frame = read_frame(cam)
            if frame is None:
                break

            result = detect(landmarker, frame, start)

            if result.hand_landmarks:
                draw_hands(result, frame)
                check_gestures(result)

            cv2.imshow('Camera', frame)
            if (cv2.waitKey(1) & 0xFF) == 27:
                break

    close_camera(cam)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()