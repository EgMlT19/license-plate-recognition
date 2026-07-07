import cv2
import numpy as np


class PlateDetector:
    def __init__(self, cascade_path: str = None):
        if cascade_path is None:
            cascade_path = cv2.data.haarcascades + "haarcascade_russian_plate_number.xml"

        self.cascade = cv2.CascadeClassifier(cascade_path)
        if self.cascade.empty():
            raise FileNotFoundError(f"Не удалось загрузить каскад по пути: {cascade_path}")

    def detect(self, frame: np.ndarray) -> list:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.equalizeHist(gray)

        plates = self.cascade.detectMultiScale(
            gray,
            scaleFactor=1.05,
            minNeighbors=4,
            minSize=(80, 25),
        )
        return plates

    def crop_plate(self, frame: np.ndarray, rect, padding: int = 5) -> np.ndarray:
        x, y, w, h = rect
        y1 = max(0, y - padding)
        y2 = min(frame.shape[0], y + h + padding)
        x1 = max(0, x - padding)
        x2 = min(frame.shape[1], x + w + padding)
        return frame[y1:y2, x1:x2]
