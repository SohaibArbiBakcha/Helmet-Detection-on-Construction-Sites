"""Dataset exploration: class counts + sample images with boxes."""
import sys, random, collections
from pathlib import Path
import cv2
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(sys.argv[1]); OUT = Path(sys.argv[2]); OUT.mkdir(exist_ok=True, parents=True)
NAMES = ["helmet","gloves","vest","boots","goggles","Person","no_helmet","no_goggle",
         "no_gloves","no_boots","forklift","no_vest"]
for split in ("train", "val"):
    c = collections.Counter()
    for f in (ROOT/"labels"/split).glob("*.txt"):
        for l in f.read_text().split("\n"):
            if l.strip(): c[int(l.split()[0])] += 1
    n = len(list((ROOT/"images"/split).glob("*")))
    print(f"\n{split}: {n} images, {sum(c.values())} boxes")
    for k in sorted(c, key=c.get, reverse=True): print(f"  {NAMES[k]:10} {c[k]}")
    if split == "train":
        plt.figure(figsize=(9,4)); ks = sorted(c, key=c.get, reverse=True)
        plt.bar([NAMES[k] for k in ks], [c[k] for k in ks]); plt.xticks(rotation=45)
        plt.title("Train class distribution"); plt.tight_layout(); plt.savefig(OUT/"class_distribution.png", dpi=120)

random.seed(0)
imgs = random.sample(sorted((ROOT/"images"/"train").glob("*")), 6)
fig, axes = plt.subplots(2, 3, figsize=(15, 9))
for ax, p in zip(axes.ravel(), imgs):
    im = cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB); h, w = im.shape[:2]
    lf = ROOT/"labels"/"train"/(p.stem+".txt")
    for l in lf.read_text().split("\n"):
        if not l.strip(): continue
        k, x, y, bw, bh = l.split(); k = int(k); x, y, bw, bh = [float(v) for v in (x, y, bw, bh)]
        if NAMES[k] not in ("helmet", "no_helmet"): continue
        col = (0,200,0) if k == 0 else (255,0,0)
        x1, y1, x2, y2 = int((x-bw/2)*w), int((y-bh/2)*h), int((x+bw/2)*w), int((y+bh/2)*h)
        cv2.rectangle(im, (x1,y1), (x2,y2), col, max(2, w//300))
        cv2.putText(im, NAMES[k], (x1, max(15,y1-5)), 0, max(0.6, w/1200), col, 2)
    ax.imshow(im); ax.set_title(f"{p.name} {w}x{h}", fontsize=8); ax.axis("off")
plt.tight_layout(); plt.savefig(OUT/"samples.png", dpi=100); print("saved")
