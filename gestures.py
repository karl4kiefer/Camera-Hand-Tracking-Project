import math
import cv2
import numpy as np
from pynput.mouse import Button


def pinch_ratio(hand):
    """thumb to index distance divided by palm size so it works at any distance from the camera"""
    distance = math.dist((hand[4].x, hand[4].y), (hand[8].x, hand[8].y))
    palm = math.dist((hand[0].x, hand[0].y), (hand[5].x, hand[5].y))
    return distance / max(palm, 0.0001)


class GestureController:
    """turns hand landmarks into mouse movement clicks and scrolling,
    the first hand in the frame moves the cursor and pinch and hold on it scrolls,
    the second hand clicks with a pinch and holding the pinch drags
    """

    def __init__(self, mouse, screen_w, screen_h):
        self.mouse = mouse
        self.screen_w = screen_w
        self.screen_h = screen_h

        self.cursor_pos = None
        self.smooth = None
        self.pinching = False
        self.scroll_on = False
        self.cursor_pinching = False
        self.anchor = None
        self.carry = (0, 0)

    def update(self, result, frame):
        """runs every gesture for one frame"""
        cursor, gesture = self.assign_hands(result)
        self.scroll(result, cursor, frame)
        if not self.scroll_on:
            self.move_cursor(result, cursor)
        self.pinch(result, gesture)

    def assign_hands(self, result):
        """returns the cursor hand index and gesture hand index where the cursor hand is the one closest to where it was last frame"""
        hands = result.hand_landmarks
        if not hands:
            self.cursor_pos = None
            return None, None

        if self.cursor_pos is None:
            cursor = 0
        else:
            cursor = min(range(len(hands)), key=lambda i: math.dist((hands[i][0].x, hands[i][0].y), self.cursor_pos))

        gesture = None
        if len(hands) == 2:
            gesture = 1 - cursor

        self.cursor_pos = (hands[cursor][0].x, hands[cursor][0].y)
        return cursor, gesture

    def move_cursor(self, result, cursor):
        """moves the mouse to follow the cursor hands index knuckle"""
        box = (0.25, 0.75, 0.25, 0.75) 
        speed = 0.3

        if cursor is None:
            self.smooth = None
            return

        pointer = result.hand_landmarks[cursor][5]
        x = np.interp(pointer.x, [box[0], box[1]], [0, self.screen_w - 1])
        y = np.interp(pointer.y, [box[2], box[3]], [0, self.screen_h - 1])

        if self.smooth is None:
            self.smooth = (x, y)
        else:
            self.smooth = (self.smooth[0] + (x - self.smooth[0]) * speed, self.smooth[1] + (y - self.smooth[1]) * speed)

        self.mouse.position = (int(self.smooth[0]), int(self.smooth[1]))

    def pinch(self, result, gesture):
        """gesture hand pinch presses left click and letting go releases it"""
        on = 0.25
        off = 0.40

        was_pinching = self.pinching
        if gesture is not None:
            ratio = pinch_ratio(result.hand_landmarks[gesture])
            if not self.pinching and ratio < on:
                self.pinching = True
            elif self.pinching and ratio > off:
                self.pinching = False
        else:
            self.pinching = False

        if self.pinching and not was_pinching:
            self.mouse.press(Button.left)
        elif was_pinching and not self.pinching:
            self.mouse.release(Button.left)

    def scroll(self, result, cursor, frame):
        """cursor hand pinch and hold scrolls by moving the hand away from where the pinch started"""
        on = 0.25
        off = 0.40
        dead = 0.03    
        gain = 15      
        if cursor is None:
            self.scroll_on = False
            self.cursor_pinching = False
            self.anchor = None
            self.carry = (0, 0)
            return

        hand = result.hand_landmarks[cursor]
        ratio = pinch_ratio(hand)

        was_pinching = self.cursor_pinching
        if not self.cursor_pinching and ratio < on:
            self.cursor_pinching = True
        elif self.cursor_pinching and ratio > off:
            self.cursor_pinching = False

        if self.cursor_pinching and not was_pinching:
            self.anchor = (hand[5].x, hand[5].y)
            self.carry = (0, 0)
        self.scroll_on = self.cursor_pinching

        if not self.scroll_on:
            return

        dx = hand[5].x - self.anchor[0]
        dy = self.anchor[1] - hand[5].y 

        speed_x = math.copysign(abs(dx) - dead, dx) * gain if abs(dx) > dead else 0
        speed_y = math.copysign(abs(dy) - dead, dy) * gain if abs(dy) > dead else 0

        carry_x = self.carry[0] + speed_x
        carry_y = self.carry[1] + speed_y
        steps_x = int(carry_x)
        steps_y = int(carry_y)
        if steps_x or steps_y:
            self.mouse.scroll(steps_x, steps_y)
        self.carry = (carry_x - steps_x, carry_y - steps_y)

        h, w, _ = frame.shape
        start = (int(self.anchor[0] * w), int(self.anchor[1] * h))
        end = (int(hand[5].x * w), int(hand[5].y * h))
        cv2.circle(frame, start, int(dead * w), (0, 255, 255), 2)
        cv2.line(frame, start, end, (0, 255, 255), 2)
        cv2.putText(frame, "SCROLL", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)

    def release(self):
        """lets go of the mouse button so it doesnt get stuck held down"""
        if self.pinching:
            self.mouse.release(Button.left)
            self.pinching = False
