"""Live helmet detection from the webcam.  Usage: python src/webcam.py [weights] [camera_index]
Keys: q = quit, s = save a snapshot to results/webcam/"""
import sys, time
from pathlib import Path
import cv2
from ultralytics import YOLO

BASE = Path(__file__).resolve().parent.parent

def main():
    weights = sys.argv[1] if len(sys.argv) > 1 else str(BASE / "models/yolo11s/weights/best.pt")
    cam = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    model = YOLO(weights)
    cap = cv2.VideoCapture(cam, cv2.CAP_DSHOW)
    if not cap.isOpened():
        sys.exit(f"Cannot open camera {cam}")
    out = BASE / "results/webcam"; out.mkdir(parents=True, exist_ok=True)
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t = time.time()
        res = model.predict(frame, conf=0.4, verbose=False)[0]
        img = res.plot()
        cv2.putText(img, f"{1/(time.time()-t):.0f} FPS  [q] quit  [s] snapshot", (10, 25), 0, 0.7, (0, 255, 255), 2)
        cv2.imshow("Helmet detection", img)
        k = cv2.waitKey(1) & 0xFF
        if k == ord("q"):
            break
        if k == ord("s"):
            p = out / f"snap_{int(time.time())}.jpg"; cv2.imwrite(str(p), img); print("saved", p)
    cap.release(); cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
