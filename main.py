import sys
import ctypes
import cv2
import tkinter as tk
from pynput.mouse import Controller

from camera import open_camera, read_frame, close_camera
from tracking import HandTracker, draw_hands
from gestures import GestureController


def get_screen_size():
    """returns the screen width and height in pixels"""
    if sys.platform == "win32":
        ctypes.windll.shcore.SetProcessDpiAwareness(2)  # fixes cursor not reaching edges on scaled displays
    screen = tk.Tk()
    screen.withdraw()
    screen_w, screen_h = screen.winfo_screenwidth(), screen.winfo_screenheight()
    screen.destroy()
    return screen_w, screen_h


def main():
    #cam
    cam = open_camera(0)

    #input
    screen_w, screen_h = get_screen_size()
    controller = GestureController(Controller(), screen_w, screen_h)

    print("Starting main loop")
    try:
        with HandTracker() as tracker:
            while True:
                frame = read_frame(cam)
                if frame is None:
                    break

                result = tracker.detect(frame)
                controller.update(result, frame)

                if result.hand_landmarks:
                    draw_hands(result, frame)

                cv2.imshow('Camera', frame)
                if (cv2.waitKey(1) & 0xFF) == 27:
                    break
    finally:
        controller.release()
        close_camera(cam)
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
