"""
report.py
Reads ALL sessions in eval_sessions and builds the final tables.
Each run creates a NEW folder inside eval_reports (nothing is overwritten).
It does not load any model, so it runs fast.
"""

from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix, f1_score

BASE_DIR = Path(__file__).resolve().parent
SESSIONS_DIR = BASE_DIR / "eval_sessions"
REPORTS_DIR = BASE_DIR / "eval_reports"
CLASSES_FILE = BASE_DIR / "comparison_results" / "gesture_classes.npy"

MODEL_NAMES = ["LSTM", "GRU", "1D_CNN", "CNN_LSTM"]
SHOW_NAME = {"LSTM": "LSTM", "GRU": "GRU", "1D_CNN": "1D-CNN", "CNN_LSTM": "CNN-LSTM"}


def load_all_predictions():
    frames = []
    for session_dir in sorted(SESSIONS_DIR.glob("session_*")):
        path = session_dir / "predictions.csv"
        if path.exists():
            df = pd.read_csv(path)
            if len(df) > 0:
                df.insert(0, "Session", session_dir.name)
                frames.append(df)
    if not frames:
        return None
    return pd.concat(frames, ignore_index=True)


def main():
    df = load_all_predictions()
    if df is None:
        print("No evaluation results found in eval_sessions.")
        return

    classes = np.load(CLASSES_FILE, allow_pickle=True).tolist()

    # Keep only samples that have a prediction from ALL four models
    df["n_models"] = df.groupby(["Session", "Sample_ID"])["Model"].transform("nunique")
    incomplete = int((df["n_models"] < len(MODEL_NAMES)).sum())
    df = df[df["n_models"] == len(MODEL_NAMES)].drop(columns="n_models")
    if incomplete:
        print(f"Note: {incomplete} rows ignored (sample not tested by all four models).")

    n_sessions = df["Session"].nunique()
    n_samples = df.groupby(["Session", "Sample_ID"]).ngroups

    report_dir = REPORTS_DIR / datetime.now().strftime("report_%Y%m%d_%H%M%S")
    report_dir.mkdir(parents=True)

    print("=" * 70)
    print(f"RESULTS FROM {n_sessions} session(s), {n_samples} samples")
    print("=" * 70)

    # ---------------- 1. Model summary ----------------
    rows = []
    for name in MODEL_NAMES:
        sub = df[df["Model"] == name]
        if sub.empty:
            continue
        y_true = sub["True_Label"].tolist()
        y_pred = sub["Predicted_Label"].tolist()
        present = [c for c in classes if c in set(y_true) | set(y_pred)]
        macro_f1 = f1_score(y_true, y_pred, labels=present,
                            average="macro", zero_division=0) * 100
        right = sub[sub["Correct"] == 1]
        wrong = sub[sub["Correct"] == 0]
        rows.append({
            "Model": SHOW_NAME[name],
            "Trials": len(sub),
            "Correct": len(right),
            "Incorrect": len(wrong),
            "Accuracy_%": round(100 * len(right) / len(sub), 2),
            "Macro_F1_%": round(macro_f1, 2),
            "Avg_Conf_%": round(sub["Confidence_Percent"].mean(), 2),
            "Avg_Conf_Correct_%": round(right["Confidence_Percent"].mean(), 2) if len(right) else np.nan,
            "Avg_Conf_Wrong_%": round(wrong["Confidence_Percent"].mean(), 2) if len(wrong) else np.nan,
            "Avg_Time_ms": round(sub["Inference_Time_ms"].mean(), 2),
            "Median_Time_ms": round(sub["Inference_Time_ms"].median(), 2),
        })
    summary = pd.DataFrame(rows)
    summary.to_csv(report_dir / "model_summary.csv", index=False)
    print("\nMODEL SUMMARY")
    print(summary.to_string(index=False))

    # ---------------- 2. Per-class accuracy ----------------
    per_class = (df.groupby(["True_Label", "Model"])["Correct"].mean()
                 .unstack("Model").reindex(columns=MODEL_NAMES) * 100)
    counts = df[df["Model"] == MODEL_NAMES[0]].groupby("True_Label").size()
    per_class.insert(0, "Samples", counts)
    per_class = per_class.reindex([c for c in classes if c in per_class.index])
    per_class = per_class.rename(columns=SHOW_NAME)
    per_class.insert(0, "Gesture", per_class.index)
    per_class = per_class.round(1)
    per_class.to_csv(report_dir / "per_class_accuracy.csv", index=False)
    print("\nPER-CLASS ACCURACY (%)")
    print(per_class.to_string(index=False))

    # ---------------- 3. Confusion matrix + classification report ----------------
    for name in MODEL_NAMES:
        sub = df[df["Model"] == name]
        if sub.empty:
            continue
        y_true = sub["True_Label"].tolist()
        y_pred = sub["Predicted_Label"].tolist()

        cm = confusion_matrix(y_true, y_pred, labels=classes)
        cm_df = pd.DataFrame(cm,
                             index=[f"True_{c}" for c in classes],
                             columns=[f"Pred_{c}" for c in classes])
        cm_df.to_csv(report_dir / f"confusion_matrix_{name}.csv")

        present = [c for c in classes if c in set(y_true) | set(y_pred)]
        cr = classification_report(y_true, y_pred, labels=present,
                                   zero_division=0, output_dict=True)
        pd.DataFrame(cr).transpose().round(4).to_csv(
            report_dir / f"classification_report_{name}.csv")

    # ---------------- 4. Wrong predictions ----------------
    wrong_df = df[df["Correct"] == 0][[
        "Session", "Sample_ID", "True_Label", "Model",
        "Predicted_Label", "Confidence_Percent"]]
    wrong_df.to_csv(report_dir / "wrong_predictions.csv", index=False)
    print("\nWRONG PREDICTIONS")
    if len(wrong_df):
        print(wrong_df.to_string(index=False))
    else:
        print("None.")

    df.to_csv(report_dir / "all_predictions_combined.csv", index=False)

    print("\n" + "=" * 70)
    print("Reports saved in:", report_dir)
    print("Small numbers of trials do not prove general accuracy.")
    print("Live results come from your own performance; do not claim it works "
          "for all signers or environments.")


if __name__ == "__main__":
    main()