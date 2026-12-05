"""Train YOLO on construction-site PPE (helmet focus).  Usage: python src/train.py [model] [epochs]"""
import sys
from pathlib import Path
from ultralytics import YOLO

BASE = Path(__file__).resolve().parent.parent
def main():
    model_name = sys.argv[1] if len(sys.argv) > 1 else "yolo11n.pt"   # n=fast baseline, s/m=better
    epochs = int(sys.argv[2]) if len(sys.argv) > 2 else 50

    # rewrite yaml with absolute dataset path
    yaml = (BASE/"data/helmet.yaml").read_text().replace(
        "path: raw/construction-ppe/construction-ppe",
        f"path: {(BASE/'data/raw/construction-ppe/construction-ppe').as_posix()}")
    (BASE/"data/helmet_abs.yaml").write_text(yaml)

    model = YOLO(model_name)
    model.train(data=str(BASE/"data/helmet_abs.yaml"), epochs=epochs, imgsz=640, batch=8,
                patience=15, project=str(BASE/"models"), name=Path(model_name).stem, workers=1)
    metrics = model.val()
    print("mAP50:", metrics.box.map50, "mAP50-95:", metrics.box.map)


if __name__ == "__main__":
    main()
