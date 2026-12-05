# Helmet Detection on Construction Sites

**Projet de fin de module - Deep Learning**

- **Supervisor:** Prof. El Makrani ADIL
- **Students:** Amine TAJI, Sohaib Arbi BAKCHA

We detect safety helmets (`helmet`) and missing helmets (`no_helmet`) on construction-site images and compare two approaches:

| Approach | Model | Task |
|---|---|---|
| **CNN from scratch** (Keras, same style as the `exmple/plant-village` notebook) | 4 conv blocks, 250k params, random initial weights | classify a head crop: `helmet` / `no_helmet` |
| **YOLO11n / YOLO11s** (Ultralytics, transfer learning from COCO) | object detector | find every head in the full image **and** classify it (12 PPE classes) |

## Results (validation set, 200 images)

**YOLO detection (mAP50):**

| Model | all classes | helmet | no_helmet | mAP50-95 (all) |
|---|---|---|---|---|
| YOLO11n | 0.758 | 0.833 | 0.638 | 0.541 |
| YOLO11s | 0.794 | 0.856 | 0.681 | 0.576 |

**CNN vs YOLO on the same 473 validation boxes (294 helmet, 179 no_helmet):**

| Model | Accuracy (misses = errors) | Heads found | Accuracy on found heads | no_helmet recall |
|---|---|---|---|---|
| CNN from scratch (given the crop) | 0.928 | 100% (crop given) | 0.928 | 0.955 |
| YOLO11n (full image) | 0.744 | 78% | 0.949 | 0.620 |
| YOLO11s (full image) | 0.784 | 81% | 0.969 | 0.670 |

How to read it: the CNN cannot locate anything, so it receives the ground-truth crop; YOLO must first find the head
(IoU >= 0.5). YOLO classifies more accurately **when it finds a head**, but it misses ~19% of heads; the CNN misses none
only because the location is given. The comparison is therefore not a fully fair end-to-end one, and the validation set was
also used to pick the best epoch for every model, so the numbers are slightly optimistic.

## Project structure

```
helmet-detection/
|-- data/
|   |-- raw/construction-ppe/...   dataset (images + YOLO labels)   [downloaded, not in git]
|   |-- crops/{train,val}/{helmet,no_helmet}/   head crops for the CNN   [generated]
|   `-- helmet.yaml                dataset config (12 classes)
|-- src/
|   |-- explore_data.py   class counts + sample images        -> results/
|   |-- train.py          train YOLO   (python src/train.py yolo11s.pt 50)
|   |-- resume.py         resume an interrupted YOLO training
|   |-- make_crops.py     cut helmet / no_helmet crops from the labels
|   |-- train_cnn.py      train the CNN from scratch           -> models/cnn/
|   |-- compare.py        CNN vs YOLO on the same boxes        -> results/comparison*.{json,png}
|   |-- predict.py        run a trained YOLO on an image / video
|   `-- webcam.py         live webcam detection
|-- models/   yolo11n/  yolo11s/  cnn/        weights (best.pt, cnn_helmet.keras), curves, confusion matrices
|-- notebooks/
|   |-- 01_yolo_detection.ipynb   YOLO: data, training, evaluation, predictions
|   |-- 02_cnn_scratch.ipynb      CNN from scratch + comparison with YOLO
|   `-- report.ipynb              short report notebook
|-- results/                                  figures, logs, comparison.json
`-- requirements.txt
```

## How to run

**Notebooks (recommended):** open `notebooks/01_yolo_detection.ipynb` and `notebooks/02_cnn_scratch.ipynb` with a Python kernel
that has the packages from `requirements.txt`. Each has a `TRAIN` flag: `False` loads the saved weights in `models/`
(runs in a few minutes), `True` trains from scratch. The dataset must be downloaded first (step 1 below).

**Scripts:**

Run everything from the `helmet-detection/` folder.

```bash
# 0. install (Python 3.11+; for the GPU install the CUDA build of PyTorch, see requirements.txt)
pip install -r requirements.txt

# 1. dataset (Ultralytics Construction-PPE, CC BY 4.0, ~650 MB) -> data/raw/
mkdir -p data/raw && cd data/raw
curl -L -o construction-ppe.zip https://github.com/ultralytics/assets/releases/download/v0.0.0/construction-ppe.zip
python -c "import zipfile; zipfile.ZipFile('construction-ppe.zip').extractall('construction-ppe')"
cd ../..

# 2. explore the data
python src/explore_data.py data/raw/construction-ppe/construction-ppe results

# 3. YOLO (GPU recommended; ~25 min for yolo11n on an RTX 4060, batch 8)
python src/train.py yolo11n.pt 50
python src/train.py yolo11s.pt 50
#    if interrupted:  python src/resume.py models/yolo11s/weights/last.pt

# 4. CNN from scratch (CPU is enough, ~8 min)
python src/make_crops.py
python src/train_cnn.py

# 5. compare CNN vs YOLO
python src/compare.py

# 6. use the detector on your own image / video
python src/predict.py models/yolo11s/weights/best.pt path/to/image.jpg

# 7. live webcam (q = quit, s = save a snapshot to results/webcam/)
python src/webcam.py models/yolo11s/weights/best.pt 0
#    last argument = camera index; if the window is black try 1 (some PCs have a virtual camera at 0 or 1)
```

`train.py` uses `batch=8, workers=1`: with 2048-px images, larger settings ran out of memory on a 32 GB RAM machine (Windows).
Open `notebooks/report.ipynb` with the Python kernel where these packages are installed.

## Dataset and limitations

Ultralytics Construction-PPE (CC BY 4.0): 800 train / 200 val images, 12 classes, ~14.9k boxes, no separate test set.
The images look synthetic / AI-generated, so results may not transfer directly to real site footage. `no_helmet` is
under-represented (634 vs 1282 `helmet` training boxes), which explains its lower recall.

Future work: add real-world data (SHEL5K, Hardhat10K, Roboflow Universe), a held-out test set, a larger YOLO model,
and threshold tuning to raise `no_helmet` recall.
