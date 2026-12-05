"""Keras CNN (same style as the plant-village example) classifying head crops: helmet vs no_helmet."""
import json, time
from pathlib import Path
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = Path(__file__).resolve().parent.parent
CROPS, OUT = BASE / "data/crops", BASE / "models/cnn"
OUT.mkdir(parents=True, exist_ok=True)
SIZE, BATCH = 96, 32
tf.keras.utils.set_random_seed(42)

def load(split, shuffle):
    return tf.keras.utils.image_dataset_from_directory(
        CROPS / split, labels="inferred", label_mode="binary", class_names=["helmet", "no_helmet"],
        image_size=(SIZE, SIZE), batch_size=BATCH, shuffle=shuffle, seed=42)

train_ds, val_ds = load("train", True), load("val", False)
n_h, n_n = len(list((CROPS/"train/helmet").glob("*"))), len(list((CROPS/"train/no_helmet").glob("*")))
cw = {0: (n_h + n_n) / (2 * n_h), 1: (n_h + n_n) / (2 * n_n)}   # balance the 2:1 imbalance
print("class weights", cw)

model = models.Sequential([
    layers.Input((SIZE, SIZE, 3)),
    layers.RandomFlip("horizontal"), layers.RandomRotation(0.05), layers.RandomZoom(0.1),
    layers.RandomBrightness(0.2),
    layers.Rescaling(1 / 255),
    layers.Conv2D(32, 3, padding="same", activation="relu"), layers.BatchNormalization(), layers.MaxPooling2D(),
    layers.Conv2D(64, 3, padding="same", activation="relu"), layers.BatchNormalization(), layers.MaxPooling2D(),
    layers.Conv2D(128, 3, padding="same", activation="relu"), layers.BatchNormalization(), layers.MaxPooling2D(),
    layers.Conv2D(128, 3, padding="same", activation="relu"), layers.BatchNormalization(), layers.MaxPooling2D(),
    layers.GlobalAveragePooling2D(),
    layers.Dense(64, activation="relu"), layers.Dropout(0.4),
    layers.Dense(1, activation="sigmoid"),
])
model.summary()
model.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="binary_crossentropy", metrics=["accuracy"])
cbs = [tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=8, restore_best_weights=True),
       tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-5)]
t0 = time.time()
hist = model.fit(train_ds, validation_data=val_ds, epochs=60, class_weight=cw, callbacks=cbs, verbose=2)
minutes = (time.time() - t0) / 60

y_true = np.concatenate([y.numpy().ravel() for _, y in val_ds]).astype(int)
p = model.predict(val_ds, verbose=0).ravel()
np.save(OUT / "val_probs.npy", p); np.save(OUT / "val_true.npy", y_true)
model.save(OUT / "cnn_helmet.keras")

h = hist.history
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].plot(h["accuracy"], label="train"); ax[0].plot(h["val_accuracy"], label="val"); ax[0].set_title("Accuracy")
ax[1].plot(h["loss"], label="train"); ax[1].plot(h["val_loss"], label="val"); ax[1].set_title("Loss")
for a in ax: a.set_xlabel("epoch"); a.legend()
plt.tight_layout(); plt.savefig(OUT / "curves.png", dpi=120)
json.dump({"params": int(model.count_params()), "epochs": len(h["loss"]), "minutes": round(minutes, 1),
           "best_val_acc": float(max(h["val_accuracy"]))}, open(OUT / "info.json", "w"))
print("done", round(minutes, 1), "min")
