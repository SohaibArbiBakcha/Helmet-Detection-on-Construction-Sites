"""Resume an interrupted YOLO training.  Usage: python src/resume.py models/yolo11s/weights/last.pt"""
import sys
from ultralytics import YOLO

def main():
    model = YOLO(sys.argv[1])
    model.train(resume=True)
    m = model.val()
    print("mAP50:", m.box.map50, "mAP50-95:", m.box.map)

if __name__ == "__main__":
    main()
