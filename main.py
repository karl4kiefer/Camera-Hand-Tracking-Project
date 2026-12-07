import sys
import time
import ctypes
import cv2
import tkinter as tk
from pynput.mouse import Controller
from pynput.mouse import Controller, Button

from camera import open_camera, read_frame, close_camera
from tracking import create_landmarker, detect, draw_hands
from gestures import check_gestures, move_cursor, assign_hands, pinch, scroll

def main():
    #cam
    cam = open_camera(0)

    #input
    if sys.platform == "win32":
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    screen = tk.Tk()
    screen.withdraw()
    screen_w, screen_h = screen.winfo_screenwidth(), screen.winfo_screenheight()
    mouse = Controller()
    smooth = None
    cursor_pos = None
    pinching = False
    scroll_on = False
    cursor_pinching = False
    anchor = None
    carry = (0, 0)

    start = time.time()
    print("Starting main loop")
    with create_landmarker() as landmarker:
        while True:
            frame = read_frame(cam)
            if frame is None:
                break

            result = detect(landmarker, frame, start)
            cursor, gesture, cursor_pos = assign_hands(result, cursor_pos)
            scroll_on, cursor_pinching, anchor, carry = scroll(result, cursor, mouse, frame, scroll_on, cursor_pinching, anchor, carry)
            if not scroll_on:
                smooth = move_cursor(result, cursor, mouse, screen_w, screen_h, smooth)
            pinching = pinch(result, gesture, mouse, pinching)

            if result.hand_landmarks:
                draw_hands(result, frame)
                check_gestures(result)

            cv2.imshow('Camera', frame)
            if (cv2.waitKey(1) & 0xFF) == 27:
                break

    if pinching:
        mouse.release(Button.left)

    close_camera(cam)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()