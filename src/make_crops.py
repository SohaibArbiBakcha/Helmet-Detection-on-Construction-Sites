"""Cut helmet / no_helmet crops out of the YOLO labels -> data/crops/{train,val}/{helmet,no_helmet}/
Each crop gets 20% context padding and is resized to SIZE x SIZE."""
from pathlib import Path
import cv2

BASE = Path(__file__).resolve().parent.parent
SRC = BASE / "data/raw/construction-ppe/construction-ppe"
OUT = BASE / "data/crops"
CLS = {0: "helmet", 6: "no_helmet"}
SIZE, PAD = 96, 0.20

def main():
    for split in ("train", "val"):
        for c in CLS.values():
            (OUT / split / c).mkdir(parents=True, exist_ok=True)
        n = {c: 0 for c in CLS.values()}
        for lf in sorted((SRC / "labels" / split).glob("*.txt")):
            lines = [l.split() for l in lf.read_text().splitlines() if l.strip()]
            lines = [l for l in lines if int(l[0]) in CLS]
            if not lines:
                continue
            img = cv2.imread(str(next((SRC / "images" / split).glob(lf.stem + ".*"))))
            h, w = img.shape[:2]
            for i, (k, x, y, bw, bh) in enumerate(lines):
                x, y, bw, bh = float(x) * w, float(y) * h, float(bw) * w, float(bh) * h
                x1, y1 = max(0, int(x - bw / 2 - PAD * bw)), max(0, int(y - bh / 2 - PAD * bh))
                x2, y2 = min(w, int(x + bw / 2 + PAD * bw)), min(h, int(y + bh / 2 + PAD * bh))
                if x2 - x1 < 4 or y2 - y1 < 4:
                    continue
                crop = cv2.resize(img[y1:y2, x1:x2], (SIZE, SIZE), interpolation=cv2.INTER_AREA)
                name = CLS[int(k)]
                cv2.imwrite(str(OUT / split / name / f"{lf.stem}_{i}.jpg"), crop)
                n[name] += 1
        print(split, n)

if __name__ == "__main__":
    main()
