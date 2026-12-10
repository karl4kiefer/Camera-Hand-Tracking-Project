import cv2


def open_camera(index=0):
    """opens the webcam"""
    cam = cv2.VideoCapture(index)
    if not cam.isOpened():
        raise RuntimeError(f"Could not open camera {index}")
    return cam


def read_frame(cam):
    """returns the next mirrored frame or none if the camera stops"""
    ret, frame = cam.read()
    if not ret:
        return None
    return cv2.flip(frame, 1)


def close_camera(cam):
    """releases the webcam"""
    cam.release()
