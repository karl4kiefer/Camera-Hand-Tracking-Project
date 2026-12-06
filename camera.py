import cv2


def open_camera(index=0):
    cam = cv2.VideoCapture(index)
    if not cam.isOpened():
        raise RuntimeError("Could not open camera")
    return cam


def read_frame(cam):
    ret, frame = cam.read()
    if not ret:
        return None
    return cv2.flip(frame, 1)


def close_camera(cam):
    cam.release()