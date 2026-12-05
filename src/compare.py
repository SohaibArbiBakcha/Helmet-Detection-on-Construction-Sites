"""Compare the from-scratch CNN with YOLO on the SAME validation boxes (helmet / no_helmet).

CNN : gets the ground-truth box (crop) and only classifies it.
YOLO: sees the whole image; must FIND the head and classify it (a box matches if IoU >= 0.5).
        - 'end-to-end' accuracy counts a missed box as an error
        - 'matched-only' accuracy ignores misses (pure classification, comparable to the CNN)
"""
import json
from pathlib import Path
import numpy as np
import cv2
import tensorflow as tf
from ultralytics import YOLO
from sklearn.metrics import confusion_matrix
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = Path(__file__).resolve().parent.parent
SRC = BASE / "data/raw/construction-ppe/construction-ppe"
CROPS = BASE / "data/crops/val"
CLS = {0: 0, 6: 1}            # yolo id -> binary label (0 helmet, 1 no_helmet)
NAMES = ["helmet", "no_helmet"]

def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / ((a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter + 1e-9)

def gt_boxes(stem, w, h):
    rows = [l.split() for l in (SRC/"labels/val"/f"{stem}.txt").read_text().splitlines() if l.strip()]
    rows = [r for r in rows if int(r[0]) in CLS]
    out = []
    for k, x, y, bw, bh in rows:
        x, y, bw, bh = float(x)*w, float(y)*h, float(bw)*w, float(bh)*h
        out.append((CLS[int(k)], (x-bw/2, y-bh/2, x+bw/2, y+bh/2)))
    return out

def prf(y, p, c):
    tp = int(((y == c) & (p == c)).sum()); fp = int(((y != c) & (p == c)).sum()); fn = int(((y == c) & (p != c)).sum())
    pr = tp / (tp + fp) if tp + fp else 0.0; rc = tp / (tp + fn) if tp + fn else 0.0
    return pr, rc, (2*pr*rc/(pr+rc) if pr+rc else 0.0)

def main():
    # ---- crop list (ground truth) ----
    files = sorted(CROPS.glob("*/*.jpg"))
    y_true = np.array([0 if f.parent.name == "helmet" else 1 for f in files])
    keys = []
    for f in files:
        stem, i = f.stem.rsplit("_", 1); keys.append((stem, int(i)))

    # ---- CNN ----
    cnn = tf.keras.models.load_model(BASE / "models/cnn/cnn_helmet.keras")
    X = np.stack([cv2.cvtColor(cv2.imread(str(f)), cv2.COLOR_BGR2RGB) for f in files]).astype("float32")
    p_cnn = (cnn.predict(X, batch_size=64, verbose=0).ravel() > 0.5).astype(int)

    # ---- YOLO ----
    stems = sorted({k[0] for k in keys})
    res = {}
    for name in ("yolo11n", "yolo11s"):
        w = BASE / f"models/{name}/weights/best.pt"
        if not w.exists():
            continue
        model = YOLO(str(w)); preds = {}
        for r in model.predict([str(next((SRC/"images/val").glob(s + ".*"))) for s in stems],
                               conf=0.1, verbose=False, stream=True):
            preds[Path(r.path).stem] = (r.orig_shape, [(int(c), float(s), b) for c, s, b in
                zip(r.boxes.cls.tolist(), r.boxes.conf.tolist(), r.boxes.xyxy.tolist()) if int(c) in CLS])
        p_y = np.full(len(files), -1)
        for n, (stem, i) in enumerate(keys):
            (h, w_), dets = preds[stem]
            g = gt_boxes(stem, w_, h)[i][1]
            best = max(((s, CLS[c]) for c, s, b in dets if iou(g, b) >= 0.5), default=None)
            if best: p_y[n] = best[1]
        res[name] = p_y

    # ---- report ----
    out = {"n_val_boxes": len(files), "n_helmet": int((y_true == 0).sum()), "n_no_helmet": int((y_true == 1).sum())}
    def summarize(p, y=y_true):
        ok = p >= 0; wrong_as = np.where(ok, p, 1 - y)       # a miss counts as a wrong prediction
        d = {"accuracy": float((wrong_as == y).mean()), "matched_fraction": float(ok.mean()),
             "accuracy_matched_only": float((p[ok] == y[ok]).mean())}
        for c in (0, 1):
            # a miss (-1) only hurts recall, never precision
            pr, rc, f1 = prf(y, p, c); d[NAMES[c]] = {"precision": pr, "recall": rc, "f1": f1}
        return d
    out["cnn_scratch"] = summarize(p_cnn)
    for n, p in res.items():
        out[n + "_end_to_end"] = summarize(p)
    json.dump(out, open(BASE / "results/comparison.json", "w"), indent=1)
    print(json.dumps(out, indent=1))

    # ---- figures ----
    models = {"CNN (scratch)": out["cnn_scratch"]}
    for n in res: models[n.upper().replace("YOLO", "YOLO")+" (end-to-end)"] = out[n + "_end_to_end"]
    fig, ax = plt.subplots(figsize=(9, 4.5)); wdt = 0.8 / len(models)
    metrics = [("accuracy", lambda d: d["accuracy"]), ("helmet recall", lambda d: d["helmet"]["recall"]),
               ("no_helmet recall", lambda d: d["no_helmet"]["recall"]), ("no_helmet precision", lambda d: d["no_helmet"]["precision"])]
    for j, (m, d) in enumerate(models.items()):
        ax.bar(np.arange(len(metrics)) + j*wdt, [f(d) for _, f in metrics], wdt, label=m)
    ax.set_xticks(np.arange(len(metrics)) + wdt*(len(models)-1)/2); ax.set_xticklabels([m for m, _ in metrics])
    ax.set_ylim(0, 1.25); ax.legend(ncol=3, loc="upper center"); ax.set_title("CNN from scratch vs YOLO on the same validation boxes")
    plt.tight_layout(); plt.savefig(BASE / "results/comparison.png", dpi=130)

    fig, axes = plt.subplots(1, 1 + len(res), figsize=(4.5*(1+len(res)), 4))
    axes = np.atleast_1d(axes)
    for a, (n, p) in zip(axes, [("CNN (scratch)", p_cnn)] + [(k.upper(), v) for k, v in res.items()]):
        cm = confusion_matrix(y_true, p, labels=[0, 1, -1])[:2]; a.imshow(cm, cmap="Blues"); a.set_title(n)
        a.set_xticks([0, 1, 2]); a.set_xticklabels(NAMES + ["missed"]); a.set_yticks([0, 1]); a.set_yticklabels(NAMES)
        a.set_xlabel("predicted"); a.set_ylabel("true")
        for (i, j), v in np.ndenumerate(cm): a.text(j, i, v, ha="center", va="center")
    plt.tight_layout(); plt.savefig(BASE / "results/comparison_confusion.png", dpi=130)

if __name__ == "__main__":
    main()
