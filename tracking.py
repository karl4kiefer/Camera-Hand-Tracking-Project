import time
import cv2
import mediapipe as mp


def create_landmarker(model_path="hand_landmarker.task", num_hands=2):
    BaseOptions = mp.tasks.BaseOptions
    HandLandmarker = mp.tasks.vision.HandLandmarker
    HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
    VisionRunningMode = mp.tasks.vision.RunningMode

    options = HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=model_path),
        running_mode=VisionRunningMode.VIDEO,
        num_hands=num_hands,
    )
    return HandLandmarker.create_from_options(options)


def detect(landmarker, frame, start):
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
    timestamp_ms = int((time.time() - start) * 1000)
    return landmarker.detect_for_video(mp_image, timestamp_ms)


def draw_hands(result, frame):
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


def find_hand(result, label):
    for i, h in enumerate(result.handedness):
        if h[0].category_name == label:
            return i
    return None