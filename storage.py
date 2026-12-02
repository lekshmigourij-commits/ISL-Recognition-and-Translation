"""
storage.py
Saves captured samples and model predictions safely.
- Every program start makes a NEW session folder (no overwriting).
- Rows are appended and written immediately, so a crash loses nothing.
"""

import csv
import tempfile
from datetime import datetime
from pathlib import Path

import numpy as np

BASE_DIR = Path(__file__).resolve().parent
SESSIONS_DIR = BASE_DIR / "eval_sessions"

SAMPLE_COLUMNS = ["Sample_ID", "Date_Time", "True_Label", "Sample_File"]

PREDICTION_COLUMNS = [
    "Sample_ID", "Date_Time", "True_Label", "Model",
    "Predicted_Label", "Confidence_Percent", "Inference_Time_ms", "Correct",
]


def _now():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def create_session(base_dir=SESSIONS_DIR):
    """Create a new unique session folder and return its path."""
    base_dir = Path(base_dir)
    base_dir.mkdir(exist_ok=True)
    name = datetime.now().strftime("session_%Y%m%d_%H%M%S")
    session_dir = base_dir / name
    counter = 1
    while session_dir.exists():          # extra safety: never reuse a folder
        counter += 1
        session_dir = base_dir / f"{name}_{counter}"
    (session_dir / "samples").mkdir(parents=True)
    return session_dir


def _append_row(csv_path, columns, row):
    new_file = not csv_path.exists()
    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        if new_file:
            writer.writeheader()
        writer.writerow(row)


def save_sample(session_dir, true_label, sequence):
    """Save the exact raw (30, 84) sequence and its true label. Returns Sample_ID."""
    session_dir = Path(session_dir)
    sequence = np.asarray(sequence, dtype=np.float32)
    if sequence.shape != (30, 84):
        raise ValueError(f"Sequence must be (30, 84), got {sequence.shape}")

    number = len(list((session_dir / "samples").glob("sample_*.npy"))) + 1
    sample_id = f"S{number:04d}"
    file_name = f"sample_{number:04d}_{true_label}.npy"

    np.save(session_dir / "samples" / file_name, sequence)

    _append_row(session_dir / "samples.csv", SAMPLE_COLUMNS, {
        "Sample_ID": sample_id,
        "Date_Time": _now(),
        "True_Label": true_label,
        "Sample_File": file_name,
    })
    return sample_id


def save_prediction(session_dir, sample_id, true_label, model_name,
                    predicted_label, confidence_percent, inference_ms):
    """Save one model's prediction for one sample."""
    _append_row(Path(session_dir) / "predictions.csv", PREDICTION_COLUMNS, {
        "Sample_ID": sample_id,
        "Date_Time": _now(),
        "True_Label": true_label,
        "Model": model_name,
        "Predicted_Label": predicted_label,
        "Confidence_Percent": round(float(confidence_percent), 2),
        "Inference_Time_ms": round(float(inference_ms), 2),
        "Correct": int(predicted_label == true_label),
    })


# ---------------- Self test (uses a temporary folder, deleted afterwards) ----------------
if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        session = create_session(base_dir=tmp)
        print("Test session:", session.name)

        dummy = np.random.rand(30, 84).astype(np.float32)
        sid = save_sample(session, "Answer", dummy)
        save_prediction(session, sid, "Answer", "LSTM", "Answer", 99.5, 12.3)
        save_prediction(session, sid, "Answer", "GRU", "Place", 61.2, 15.8)

        loaded = np.load(next((session / "samples").glob("*.npy")))
        print("Saved sample shape:", loaded.shape)
        print("Identical after reload:", np.array_equal(loaded, dummy))

        print("\n--- samples.csv ---")
        print((session / "samples.csv").read_text())
        print("--- predictions.csv ---")
        print((session / "predictions.csv").read_text())

    print("storage.py works. (The test folder was temporary and is gone.)")