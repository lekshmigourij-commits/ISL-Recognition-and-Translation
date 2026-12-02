import cv2


class Camera:

    def __init__(self):
        self.cap = None

    def start(self):
        self.cap = cv2.VideoCapture(0)

    def read(self):
        if self.cap is None:
            return None

        ret, frame = self.cap.read()

        if not ret:
            return None

        frame = cv2.flip(frame, 1)

        return frame

    def stop(self):
        if self.cap is not None:
            self.cap.release()
            self.cap = None