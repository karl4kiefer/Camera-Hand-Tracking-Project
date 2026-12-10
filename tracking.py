import os
import time
import cv2
import mediapipe as mp


class HandTracker:
    """finds hand landmarks in webcam frames using mediapipe"""
    def __init__(self, model_path="hand_landmarker.task", num_hands=2):
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model file not found: {model_path}")

        BaseOptions = mp.tasks.BaseOptions
        HandLandmarker = mp.tasks.vision.HandLandmarker
        HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
        VisionRunningMode = mp.tasks.vision.RunningMode

        options = HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=model_path),
            running_mode=VisionRunningMode.VIDEO,
            num_hands=num_hands,
        )
        self.landmarker = HandLandmarker.create_from_options(options)
        self.start = time.time()

    def detect(self, frame):
        """returns the mediapipe result for one frame"""
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
        timestamp_ms = int((time.time() - self.start) * 1000)
        return self.landmarker.detect_for_video(mp_image, timestamp_ms)

    def close(self):
        self.landmarker.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


def draw_hands(result, frame):
    """draws every detected hand as a skeleton on the frame"""
    h, w, _ = frame.shape
    size = 10
    thickness = 3
    color = (125, 0, 130)

    index_pairs = [(0,1),(1,2),(2,3),(3,4),(0,5),(5,6),(6,7),(7,8),(5,9),(9,10),(10,11),(11,12),(9,13),(13,14),(14,15),(15,16),(13,17),(0,17),(17,18),(18,19),(19,20)]
    for hand in result.hand_landmarks:
        points = []
        for landmark in hand:
            points.append((int(landmark.x * w), int(landmark.y * h)))

        for a, b in index_pairs:
            cv2.line(frame, points[a], points[b], color, thickness)
        for point in points:
            cv2.circle(frame, point, size, color, -1)
