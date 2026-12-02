"""
train_curves.py
Re-runs the training of the four models with the SAME data, split, settings
and seed as compare_models.py, only to RECORD and PLOT training and
validation loss (compare_models.py did not save them).

Everything is saved in a NEW folder: training_curves_<date_time>.
It does NOT touch comparison_results, your trained models, or the dataset.
Takes about 5 minutes.
"""

import os
import random
import time
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_class_weight

# ==========================================
# SETTINGS (same as compare_models.py)
# ==========================================
SEED = 42
os.environ["PYTHONHASHSEED"] = str(SEED)
random.seed(SEED)
np.random.seed(SEED)
tf.keras.utils.set_random_seed(SEED)

BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "gestre_data_BACKUP_2"
OUT_DIR = BASE_DIR / f"training_curves_{datetime.now():%Y%m%d_%H%M%S}"

GESTURES = ["After", "Answer", "Form", "Interpret", "Language",
            "Place", "Question", "Read", "Sign", "Support"]
SEQUENCE_LENGTH = 30
FEATURES = 84
EPOCHS = 50
BATCH_SIZE = 16

SHOW = {"LSTM": "LSTM", "GRU": "GRU", "1D_CNN": "1D-CNN", "CNN_LSTM": "CNN-LSTM"}
TRAIN_COLOR = "#2a78d6"
VAL_COLOR = "#eb6834"
INK = "#0b0b0b"
INK2 = "#52514e"
GRID = "#e4e3df"

plt.rcParams.update({
    "font.size": 12, "axes.edgecolor": INK2, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
    "axes.spines.top": False, "axes.spines.right": False,
    "figure.facecolor": "white", "axes.facecolor": "white",
})


# ==========================================
# SUMMARY AND PLOTS (no TensorFlow needed)
# ==========================================
def summarize(name, h, seconds):
    val_loss = np.asarray(h["val_loss"])
    best = int(np.argmin(val_loss))
    return {
        "Model": SHOW[name],
        "Epochs_run": len(val_loss),
        "Best_epoch": best + 1,
        "Train_loss_at_best": round(float(h["loss"][best]), 4),
        "Val_loss_at_best": round(float(val_loss[best]), 4),
        "Gap_val_minus_train": round(float(val_loss[best] - h["loss"][best]), 4),
        "Train_acc_at_best_%": round(100 * float(h["accuracy"][best]), 2),
        "Val_acc_at_best_%": round(100 * float(h["val_accuracy"][best]), 2),
        "Training_time_s": round(seconds, 1),
    }


def plot_grid(histories, best_epochs, key, ylabel, title, path, note):
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.6))
    for ax, (name, h) in zip(axes.ravel(), histories.items()):
        epochs = np.arange(1, len(h[key]) + 1)
        ax.plot(epochs, h[key], color=TRAIN_COLOR, linewidth=2.2, label="Training")
        ax.plot(epochs, h["val_" + key], color=VAL_COLOR, linewidth=2.2, label="Validation")
        ax.axvline(best_epochs[name], color=INK2, linestyle=":", linewidth=1.4)
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.set_title(SHOW[name], loc="left", fontweight="bold")
        ax.set_xlabel("Epoch")
        ax.set_ylabel(ylabel)
    axes[0, 0].legend(frameon=False, loc="upper right")
    fig.suptitle(title, x=0.01, ha="left", fontsize=14)
    fig.text(0.01, 0.01, note, fontsize=9, color=INK2, ha="left", va="bottom")
    fig.tight_layout(rect=(0, 0.035, 1, 0.96))
    fig.savefig(path, dpi=200)
    plt.close(fig)


def make_outputs(histories, seconds, out_dir):
    out_dir = Path(out_dir)
    best_epochs = {}
    rows = []
    for name, h in histories.items():
        df = pd.DataFrame(h)
        df.insert(0, "epoch", np.arange(1, len(df) + 1))
        df.to_csv(out_dir / f"history_{name}.csv", index=False)
        row = summarize(name, h, seconds[name])
        best_epochs[name] = row["Best_epoch"]
        rows.append(row)
    summary = pd.DataFrame(rows)
    summary.to_csv(out_dir / "training_summary.csv", index=False)
    note = ("Dotted line = best epoch (lowest validation loss). "
            "Weights from that epoch were kept (early stopping).")
    plot_grid(histories, best_epochs, "loss", "Loss",
              "Training and validation loss", out_dir / "fig_loss.png", note)
    plot_grid(histories, best_epochs, "accuracy", "Accuracy",
              "Training and validation accuracy", out_dir / "fig_accuracy.png", note)
    return summary


# ==========================================
# MODELS (same as compare_models.py)
# ==========================================
def build_models(num_classes):
    L = tf.keras.layers

    def lstm():
        return tf.keras.Sequential([
            tf.keras.Input(shape=(30, 84)),
            L.LSTM(128, return_sequences=True), L.LSTM(128),
            L.Dense(128, activation="relu"), L.Dropout(0.3),
            L.Dense(num_classes, activation="softmax")])

    def gru():
        return tf.keras.Sequential([
            tf.keras.Input(shape=(30, 84)),
            L.GRU(128, return_sequences=True), L.GRU(128),
            L.Dense(128, activation="relu"), L.Dropout(0.3),
            L.Dense(num_classes, activation="softmax")])

    def cnn():
        return tf.keras.Sequential([
            tf.keras.Input(shape=(30, 84)),
            L.Conv1D(64, kernel_size=3, activation="relu", padding="same"),
            L.MaxPooling1D(pool_size=2),
            L.Conv1D(128, kernel_size=3, activation="relu", padding="same"),
            L.GlobalAveragePooling1D(),
            L.Dense(128, activation="relu"), L.Dropout(0.3),
            L.Dense(num_classes, activation="softmax")])

    def cnn_lstm():
        return tf.keras.Sequential([
            tf.keras.Input(shape=(30, 84)),
            L.Conv1D(64, kernel_size=3, activation="relu", padding="same"),
            L.MaxPooling1D(pool_size=2),
            L.Conv1D(128, kernel_size=3, activation="relu", padding="same"),
            L.LSTM(128),
            L.Dense(128, activation="relu"), L.Dropout(0.3),
            L.Dense(num_classes, activation="softmax")])

    return {"LSTM": lstm, "GRU": gru, "1D_CNN": cnn, "CNN_LSTM": cnn_lstm}


def main():
    OUT_DIR.mkdir(parents=True)
    (OUT_DIR / "models").mkdir()
    print("Results will be saved in:", OUT_DIR)

    # ---------------- load data ----------------
    X, y = [], []
    for gesture in GESTURES:
        files = sorted((DATASET_DIR / gesture).rglob("sample_*.npy"))
        print(f"{gesture}: {len(files)} samples")
        for f in files:
            d = np.load(f, allow_pickle=False)
            if d.shape != (SEQUENCE_LENGTH, FEATURES):
                raise ValueError(f"Incorrect shape in {f}: {d.shape}")
            X.append(d.astype(np.float32))
            y.append(gesture)
    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y)
    print("Total samples:", len(X))

    encoder = LabelEncoder()
    y_enc = encoder.fit_transform(y)

    # ---------------- same split as compare_models.py ----------------
    X_tv, X_test, y_tv, y_test = train_test_split(
        X, y_enc, test_size=0.20, random_state=SEED, stratify=y_enc)
    X_train, X_val, y_train, y_val = train_test_split(
        X_tv, y_tv, test_size=0.20, random_state=SEED, stratify=y_tv)
    print(f"Training: {len(X_train)}  Validation: {len(X_val)}  Testing: {len(X_test)}")

    mean = X_train.mean(axis=(0, 1), keepdims=True)
    std = X_train.std(axis=(0, 1), keepdims=True)
    std = np.where(std < 1e-7, 1.0, std)
    X_train = (X_train - mean) / std
    X_val = (X_val - mean) / std

    classes = np.unique(y_train)
    weights = compute_class_weight(class_weight="balanced", classes=classes, y=y_train)
    class_weights = {int(c): float(w) for c, w in zip(classes, weights)}

    builders = build_models(len(encoder.classes_))
    histories, seconds = {}, {}

    for name, build in builders.items():
        print("\n" + "=" * 55)
        print("TRAINING:", name)
        print("=" * 55)
        tf.keras.backend.clear_session()
        model = build()
        model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
                      loss="sparse_categorical_crossentropy", metrics=["accuracy"])
        ckpt = OUT_DIR / "models" / f"{name}.keras"
        callbacks = [
            tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=8,
                                             restore_best_weights=True),
            tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5,
                                                 patience=4, min_lr=0.00001),
            tf.keras.callbacks.ModelCheckpoint(filepath=str(ckpt), monitor="val_loss",
                                               save_best_only=True),
        ]
        start = time.perf_counter()
        hist = model.fit(X_train, y_train, validation_data=(X_val, y_val),
                         epochs=EPOCHS, batch_size=BATCH_SIZE,
                         class_weight=class_weights, callbacks=callbacks,
                         verbose=2, shuffle=True)
        seconds[name] = time.perf_counter() - start
        histories[name] = {k: [float(v) for v in vals] for k, vals in hist.history.items()
                           if k in ("loss", "val_loss", "accuracy", "val_accuracy")}

    summary = make_outputs(histories, seconds, OUT_DIR)
    print("\n" + "=" * 55)
    print("TRAINING SUMMARY")
    print("=" * 55)
    print(summary.to_string(index=False))
    print("\nSaved in:", OUT_DIR)
    print("Files: fig_loss.png, fig_accuracy.png, training_summary.csv, history_<model>.csv")


if __name__ == "__main__":
    main()