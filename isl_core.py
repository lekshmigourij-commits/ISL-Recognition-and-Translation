"""
isl_core.py
Shared code for recognition and evaluation.
It reuses the trained models, the class labels and the
training normalization. Nothing here retrains or changes them.
"""

import time
from pathlib import Path

import numpy as np
import tensorflow as tf
import mediapipe as mp

# ---------------- Paths and settings ----------------
BASE_DIR = Path(__file__).resolve().parent
RESULT_DIR = BASE_DIR / "comparison_results"
MODEL_DIR = RESULT_DIR / "models"

SEQUENCE_LENGTH = 30
FEATURES = 84
MODEL_NAMES = ["LSTM", "GRU", "1D_CNN", "CNN_LSTM"]


# ---------------- Classes and normalization ----------------
def load_classes():
    return np.load(RESULT_DIR / "gesture_classes.npy", allow_pickle=True).tolist()


def load_normalization():
    data = np.load(RESULT_DIR / "normalization.npz")
    mean = data["mean"]
    std = np.where(data["std"] == 0, 1, data["std"])
    return mean, std


# ---------------- Models ----------------
def make_fast(model):
    """Wrap a model in a compiled TensorFlow function for stable timing."""
    @tf.function(
        input_signature=[tf.TensorSpec([1, SEQUENCE_LENGTH, FEATURES], tf.float32)]
    )
    def fast(x):
        return model(x, training=False)
    return fast


def load_models(names=MODEL_NAMES):
    models = {}
    for name in names:
        print(f"Loading {name} ...")
        model = tf.keras.models.load_model(
            MODEL_DIR / f"{name}.keras", compile=False
        )
        models[name] = make_fast(model)
    return models


def warm_up(models, rounds=10):
    """Run dummy inputs so the first real prediction is not slow."""
    dummy = np.zeros((1, SEQUENCE_LENGTH, FEATURES), dtype=np.float32)
    for name, model in models.items():
        for _ in range(rounds):
            model(dummy)
    print("Warm-up finished.")


# ---------------- MediaPipe ----------------
def create_hands():
    return mp.solutions.hands.Hands(
        static_image_mode=False,
        max_num_hands=2,
        min_detection_confidence=0.7,
        min_tracking_confidence=0.7,
    )


def extract_features(results):
    """
    Same as training: wrist-relative X,Y, left hand first, right hand second,
    zeros for a missing hand. Returns 84 numbers.
    The frame must be flipped (mirrored) BEFORE MediaPipe, as in data collection.
    """
    left_hand = np.zeros((21, 2), dtype=np.float32)
    right_hand = np.zeros((21, 2), dtype=np.float32)

    if results.multi_hand_landmarks and results.multi_handedness:
        for hand_landmarks, handedness in zip(
            results.multi_hand_landmarks, results.multi_handedness
        ):
            label = handedness.classification[0].label
            coords = np.array(
                [[lm.x, lm.y] for lm in hand_landmarks.landmark],
                dtype=np.float32,
            )
            coords = coords - coords[0]
            if label == "Left":
                left_hand = coords
            elif label == "Right":
                right_hand = coords

    return np.concatenate([left_hand.flatten(), right_hand.flatten()])


# ---------------- Prediction ----------------
def predict(model, sequence, mean, std, classes):
    """
    sequence: raw (30, 84) array (NOT normalized yet).
    Returns: label, confidence_percent, inference_ms, all_probabilities
    The true label is never an input here.
    """
    x = (np.asarray(sequence, dtype=np.float32) - mean) / std
    x = x.reshape(1, SEQUENCE_LENGTH, FEATURES).astype(np.float32)

    start = time.perf_counter()
    probs = model(x).numpy()[0]
    ms = (time.perf_counter() - start) * 1000

    idx = int(np.argmax(probs))
    return classes[idx], float(probs[idx]) * 100, ms, probs


# ---------------- Self test ----------------
if __name__ == "__main__":
    classes = load_classes()
    mean, std = load_normalization()
    print("Classes:", classes)
    print("Mean shape:", mean.shape, "Std shape:", std.shape)

    models = load_models()
    warm_up(models)

    dummy = np.zeros((SEQUENCE_LENGTH, FEATURES), dtype=np.float32)
    for name, model in models.items():
        label, conf, ms, _ = predict(model, dummy, mean, std, classes)
        print(f"{name}: {label}  {conf:.2f}%  {ms:.2f} ms")

    print("\nisl_core.py works.")