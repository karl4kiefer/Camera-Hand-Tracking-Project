import math
import cv2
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

def scroll(result, cursor, mouse, frame, scroll_on, cursor_pinching, anchor, carry):
    on = 0.25
    off = 0.40
    dead = 0.03     
    speed = 15       

    if cursor is None:
        return False, False, None, (0, 0)

    hand = result.hand_landmarks[cursor]
    distance = math.dist((hand[4].x, hand[4].y), (hand[8].x, hand[8].y))
    palm = math.dist((hand[0].x, hand[0].y), (hand[5].x, hand[5].y))
    ratio = distance / max(palm, 0.0001)

    was_pinching = cursor_pinching
    if not cursor_pinching and ratio < on:
        cursor_pinching = True
    elif cursor_pinching and ratio > off:
        cursor_pinching = False

    if cursor_pinching and not was_pinching:
        anchor = (hand[5].x, hand[5].y)
        carry = (0, 0)
    scroll_on = cursor_pinching

    if not scroll_on:
        return scroll_on, cursor_pinching, anchor, carry

    dx = hand[5].x - anchor[0]
    dy = anchor[1] - hand[5].y  # hand up = scroll up

    speed_x = math.copysign(abs(dx) - dead, dx) * speed if abs(dx) > dead else 0
    speed_y = math.copysign(abs(dy) - dead, dy) * speed if abs(dy) > dead else 0

    carry_x = carry[0] + speed_x
    carry_y = carry[1] + speed_y
    steps_x = int(carry_x)
    steps_y = int(carry_y)
    if steps_x or steps_y:
        mouse.scroll(steps_x, steps_y)
    carry = (carry_x - steps_x, carry_y - steps_y)

    h, w, _ = frame.shape
    start = (int(anchor[0] * w), int(anchor[1] * h))
    end = (int(hand[5].x * w), int(hand[5].y * h))
    cv2.circle(frame, start, int(dead * w), (0, 255, 255), 2)
    cv2.line(frame, start, end, (0, 255, 255), 2)
    cv2.putText(frame, "SCROLL", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)

    return scroll_on, cursor_pinching, anchor, carry