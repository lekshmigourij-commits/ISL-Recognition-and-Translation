
import os
import time
import random
import numpy as np
import pandas as pd
import tensorflow as tf

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

# ==========================================
# 1. REPRODUCIBILITY
# ==========================================

SEED = 42

os.environ["PYTHONHASHSEED"] = str(SEED)
random.seed(SEED)
np.random.seed(SEED)
tf.keras.utils.set_random_seed(SEED)

# ==========================================
# 2. CONFIGURATION
# ==========================================

DATASET_DIR = Path("gestre_data")
RESULTS_DIR = Path("comparison_results")
MODEL_DIR = RESULTS_DIR / "models"

GESTURES = [
    "After",
    "Answer",
    "Form",
    "Interpret",
    "Language",
    "Place",
    "Question",
    "Read",
    "Sign",
    "Support"
]

SEQUENCE_LENGTH = 30
FEATURES = 84
EPOCHS = 50
BATCH_SIZE = 16

RESULTS_DIR.mkdir(exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)

# ==========================================
# 3. LOAD DATASET
# ==========================================

print("\n========== LOADING DATASET ==========\n")

X = []
y = []

for gesture in GESTURES:

    folder = DATASET_DIR / gesture

    files = sorted(folder.rglob("sample_*.npy"))

    print(f"{gesture}: {len(files)} samples")

    for file in files:

        data = np.load(file, allow_pickle=False)

        if data.shape != (SEQUENCE_LENGTH, FEATURES):
            raise ValueError(
                f"Incorrect shape in {file}: {data.shape}"
            )

        if not np.all(np.isfinite(data)):
            raise ValueError(f"Invalid values in {file}")

        if np.all(data == 0):
            raise ValueError(f"Empty sample: {file}")

        X.append(data.astype(np.float32))
        y.append(gesture)

X = np.asarray(X, dtype=np.float32)
y = np.asarray(y)

print("\nDataset shape:", X.shape)
print("Total samples:", len(X))

# ==========================================
# 4. LABEL ENCODING
# ==========================================

encoder = LabelEncoder()
y_encoded = encoder.fit_transform(y)

print("\nGesture labels:")
for i, label in enumerate(encoder.classes_):
    print(i, ":", label)

np.save(
    RESULTS_DIR / "gesture_classes.npy",
    encoder.classes_
)

# ==========================================
# 5. STRATIFIED DATA SPLITTING
# ==========================================

# 80% training + validation, 20% testing

X_train_val, X_test, y_train_val, y_test = train_test_split(
    X,
    y_encoded,
    test_size=0.20,
    random_state=SEED,
    stratify=y_encoded
)

# Split remaining data into 80% training and 20% validation.
# Overall: 64% training, 16% validation, 20% testing.

X_train, X_val, y_train, y_val = train_test_split(
    X_train_val,
    y_train_val,
    test_size=0.20,
    random_state=SEED,
    stratify=y_train_val
)

print("\n========== DATA SPLIT ==========")
print("Training:", X_train.shape)
print("Validation:", X_val.shape)
print("Testing:", X_test.shape)

# ==========================================
# 6. FEATURE STANDARDIZATION
# ==========================================

# Calculate statistics using training data only.

mean = X_train.mean(axis=(0, 1), keepdims=True)
std = X_train.std(axis=(0, 1), keepdims=True)

std = np.where(std < 1e-7, 1.0, std)

X_train = (X_train - mean) / std
X_val = (X_val - mean) / std
X_test = (X_test - mean) / std

np.savez(
    RESULTS_DIR / "normalization.npz",
    mean=mean,
    std=std
)

# ==========================================
# 7. CLASS WEIGHTS
# ==========================================

classes = np.unique(y_train)

weights = compute_class_weight(
    class_weight="balanced",
    classes=classes,
    y=y_train
)

class_weights = {
    int(cls): float(weight)
    for cls, weight in zip(classes, weights)
}

print("\nClass weights:", class_weights)

# ==========================================
# 8. MODEL BUILDERS
# ==========================================

NUM_CLASSES = len(encoder.classes_)

def build_lstm():

    model = tf.keras.Sequential([
        tf.keras.Input(shape=(30, 84)),
        tf.keras.layers.LSTM(128, return_sequences=True),
        tf.keras.layers.LSTM(128),
        tf.keras.layers.Dense(128, activation="relu"),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Dense(NUM_CLASSES, activation="softmax")
    ])

    return model


def build_gru():

    model = tf.keras.Sequential([
        tf.keras.Input(shape=(30, 84)),
        tf.keras.layers.GRU(128, return_sequences=True),
        tf.keras.layers.GRU(128),
        tf.keras.layers.Dense(128, activation="relu"),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Dense(NUM_CLASSES, activation="softmax")
    ])

    return model


def build_cnn():

    model = tf.keras.Sequential([
        tf.keras.Input(shape=(30, 84)),
        tf.keras.layers.Conv1D(
            64, kernel_size=3, activation="relu", padding="same"
        ),
        tf.keras.layers.MaxPooling1D(pool_size=2),
        tf.keras.layers.Conv1D(
            128, kernel_size=3, activation="relu", padding="same"
        ),
        tf.keras.layers.GlobalAveragePooling1D(),
        tf.keras.layers.Dense(128, activation="relu"),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Dense(NUM_CLASSES, activation="softmax")
    ])

    return model


def build_cnn_lstm():

    model = tf.keras.Sequential([
        tf.keras.Input(shape=(30, 84)),
        tf.keras.layers.Conv1D(
            64, kernel_size=3, activation="relu", padding="same"
        ),
        tf.keras.layers.MaxPooling1D(pool_size=2),
        tf.keras.layers.Conv1D(
            128, kernel_size=3, activation="relu", padding="same"
        ),
        tf.keras.layers.LSTM(128),
        tf.keras.layers.Dense(128, activation="relu"),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Dense(NUM_CLASSES, activation="softmax")
    ])

    return model


MODEL_BUILDERS = {
    "LSTM": build_lstm,
    "GRU": build_gru,
    "1D_CNN": build_cnn,
    "CNN_LSTM": build_cnn_lstm
}

# ==========================================
# 9. TRAINING AND EVALUATION
# ==========================================

results = []

for model_name, builder in MODEL_BUILDERS.items():

    print("\n" + "=" * 55)
    print("TRAINING MODEL:", model_name)
    print("=" * 55)

    tf.keras.backend.clear_session()

    model = builder()

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    model.summary()

    model_path = MODEL_DIR / f"{model_name}.keras"

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=8,
            restore_best_weights=True
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=4,
            min_lr=0.00001
        ),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(model_path),
            monitor="val_loss",
            save_best_only=True
        )
    ]

    start_time = time.perf_counter()

    history = model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        class_weight=class_weights,
        callbacks=callbacks,
        verbose=1,
        shuffle=True
    )

    training_time = time.perf_counter() - start_time

    # Load best validation checkpoint.
    model = tf.keras.models.load_model(model_path)

    # ======================================
    # TEST EVALUATION
    # ======================================

    probabilities = model.predict(X_test, verbose=0)
    predictions = np.argmax(probabilities, axis=1)

    accuracy = accuracy_score(y_test, predictions)

    precision = precision_score(
        y_test, predictions, average="macro", zero_division=0
    )

    recall = recall_score(
        y_test, predictions, average="macro", zero_division=0
    )

    f1 = f1_score(
        y_test, predictions, average="macro", zero_division=0
    )

    # ======================================
    # INFERENCE LATENCY
    # ======================================

    test_input = X_test[:1]

    # Warm-up
    for _ in range(5):
        model.predict(test_input, verbose=0)

    latency_times = []

    for _ in range(50):
        start = time.perf_counter()
        model.predict(test_input, verbose=0)
        latency_times.append(
            (time.perf_counter() - start) * 1000
        )

    avg_latency = float(np.mean(latency_times))
    median_latency = float(np.median(latency_times))

    # ======================================
    # MODEL SIZE
    # ======================================

    model_size_mb = model_path.stat().st_size / (1024 * 1024)

    print("\n========== RESULTS:", model_name, "==========")
    print(f"Accuracy: {accuracy * 100:.2f}%")
    print(f"Macro Precision: {precision * 100:.2f}%")
    print(f"Macro Recall: {recall * 100:.2f}%")
    print(f"Macro F1-score: {f1 * 100:.2f}%")
    print(f"Training time: {training_time:.2f} seconds")
    print(f"Average latency: {avg_latency:.2f} ms")
    print(f"Median latency: {median_latency:.2f} ms")
    print(f"Model size: {model_size_mb:.2f} MB")

    # Save classification report.
    report = classification_report(
        y_test,
        predictions,
        labels=np.arange(NUM_CLASSES),
        target_names=encoder.classes_,
        zero_division=0
    )

    with open(
        RESULTS_DIR / f"{model_name}_report.txt",
        "w",
        encoding="utf-8"
    ) as f:
        f.write(report)

    # Save confusion matrix.
    cm = confusion_matrix(
        y_test,
        predictions,
        labels=np.arange(NUM_CLASSES)
    )

    pd.DataFrame(
        cm,
        index=encoder.classes_,
        columns=encoder.classes_
    ).to_csv(RESULTS_DIR / f"{model_name}_confusion_matrix.csv")

    results.append({
        "Model": model_name,
        "Accuracy (%)": accuracy * 100,
        "Precision (%)": precision * 100,
        "Recall (%)": recall * 100,
        "Macro F1 (%)": f1 * 100,
        "Training Time (s)": training_time,
        "Average Latency (ms)": avg_latency,
        "Median Latency (ms)": median_latency,
        "Model Size (MB)": model_size_mb
    })

# ==========================================
# 10. FINAL COMPARISON
# ==========================================

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="Macro F1 (%)",
    ascending=False
)

results_df.to_csv(
    RESULTS_DIR / "model_comparison.csv",
    index=False
)

print("\n\n========== FINAL MODEL COMPARISON ==========\n")
print(results_df.to_string(index=False))

best_model = results_df.iloc[0]["Model"]

print("\n============================================")
print("BEST MODEL:", best_model)
print("Selection criterion: Highest test Macro F1-score")
print("============================================")

with open(
    RESULTS_DIR / "best_model.txt",
    "w",
    encoding="utf-8"
) as f:
    f.write(f"Best model: {best_model}\n")
    f.write("Selection criterion: Highest test Macro F1-score\n")

print("\nALL EXPERIMENTS COMPLETED!")
print("Results saved in:", RESULTS_DIR.resolve())
