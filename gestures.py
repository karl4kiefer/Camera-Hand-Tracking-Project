import math
from tracking import find_hand


def check_gestures(result):
    left = find_hand(result, "Left")
    right = find_hand(result, "Right")

    if left is not None:
        left_hand = result.hand_landmarks[left]
        

    if right is not None:
        right_hand = result.hand_landmarks[right]
       

    pass