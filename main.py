import argparse
import cv2

from plate_detector import PlateDetector
from plate_ocr import PlateOCR


def process_frame(frame, detector: PlateDetector, ocr: PlateOCR):
    plates = detector.detect(frame)

    for rect in plates:
        x, y, w, h = rect
        plate_crop = detector.crop_plate(frame, rect)

        text = ocr.recognize(plate_crop)

        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
        label = text if text else "???"
        cv2.putText(
            frame, label, (x, y - 10),
            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2
        )

        if text:
            print(f"number: {text}")

    return frame


def run_on_image(path: str, detector: PlateDetector, ocr: PlateOCR):
    frame = cv2.imread(path)
    if frame is None:
        print(f"Mistake: {path}")
        return

    result = process_frame(frame, detector, ocr)
    cv2.imshow("License Plate Recognition", result)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


def run_on_video(source, detector: PlateDetector, ocr: PlateOCR):
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"Mistake: {source}")
        return

    frame_count = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_count += 1
        if frame_count % 5 == 0:
            frame = process_frame(frame, detector, ocr)

        cv2.imshow("License Plate Recognition", frame)
        if cv2.waitKey(1) == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description="End-to-End License Plate Recognition")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--image", type=str)
    group.add_argument("--video", type=str)
    group.add_argument("--camera", action="store_true")
    args = parser.parse_args()

    detector = PlateDetector()
    ocr = PlateOCR()

    if args.image:
        run_on_image(args.image, detector, ocr)
    elif args.video:
        run_on_video(args.video, detector, ocr)
    elif args.camera:
        run_on_video(0, detector, ocr)


if __name__ == "__main__":
    main()
