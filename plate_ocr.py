import cv2
import numpy as np
import easyocr


class PlateOCR:
    def __init__(self, languages: list = None):
        if languages is None:
            languages = ["en"]
        self.reader = easyocr.Reader(languages, gpu=False)

    def preprocess(self, plate_img: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(plate_img, cv2.COLOR_BGR2GRAY)
        gray = cv2.resize(gray, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
        gray = cv2.bilateralFilter(gray, 11, 17, 17)
        _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        return thresh

    def recognize(self, plate_img: np.ndarray) -> str:
        processed = self.preprocess(plate_img)
        results = self.reader.readtext(processed)

        if not results:
            return ""

        best = max(results, key=lambda r: r[2])
        text = best[1].upper().replace(" ", "")
        return text
