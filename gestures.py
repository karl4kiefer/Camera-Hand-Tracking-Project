import math
import numpy as np
from tracking import find_hand
from pynput.mouse import Button


def check_gestures(result):
    left = find_hand(result, "Left")
    right = find_hand(result, "Right")

    if left is not None:
        left_hand = result.hand_landmarks[left]
        

    if right is not None:
        right_hand = result.hand_landmarks[right]
       

def move_cursor(result, cursor, mouse, screen_w, screen_h, smooth):
    box = (0.25, 0.75, 0.25, 0.75)  # x_min, x_max, y_min, y_max of the camera
    speed = 0.3

    if cursor is None:
        return None

    pointer = result.hand_landmarks[cursor][5]
    x = np.interp(pointer.x, [box[0], box[1]], [0, screen_w - 1])
    y = np.interp(pointer.y, [box[2], box[3]], [0, screen_h - 1])

    if smooth is None:
        smooth = (x, y)
    else:
        smooth = (smooth[0] + (x - smooth[0]) * speed, smooth[1] + (y - smooth[1]) * speed)

    mouse.position = (int(smooth[0]), int(smooth[1]))
    return smooth


def assign_hands(result, cursor_pos):
    hands = result.hand_landmarks
    if not hands:
        return None, None, None

    if cursor_pos is None:
        cursor = 0
    else:
        cursor = min(range(len(hands)), key=lambda i: math.dist((hands[i][0].x, hands[i][0].y), cursor_pos))

    gesture = None
    if len(hands) == 2:
        gesture = 1 - cursor

    cursor_pos = (hands[cursor][0].x, hands[cursor][0].y)
    return cursor, gesture, cursor_pos

def pinch(result, gesture, mouse, pinching):
    on = 0.25
    off = 0.40

    was_pinching = pinching
    if gesture is not None:
        hand = result.hand_landmarks[gesture]
        distance = math.dist((hand[4].x, hand[4].y), (hand[8].x, hand[8].y))
        palm = math.dist((hand[0].x, hand[0].y), (hand[5].x, hand[5].y))
        ratio = distance / max(palm, 0.0001)  

        if not pinching and ratio < on:
            pinching = True
        elif pinching and ratio > off:
            pinching = False
    else:
        pinching = False

    if pinching and not was_pinching:
        mouse.press(Button.left)
    elif was_pinching and not pinching:
        mouse.release(Button.left)

    return pinching