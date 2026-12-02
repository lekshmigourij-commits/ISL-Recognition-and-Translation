"""
make_figures.py
Builds slide-ready charts and tables from the live evaluation sessions.

  python make_figures.py                            (sessions in eval_sessions,
                                                     NEW models only)
  python make_figures.py eval_sessions_OLD_models --all
                                                    (the old-model sessions)

Reads only. Never changes eval_sessions or any model.
Each run writes a NEW folder inside eval_reports.
"""

import sys
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score

BASE_DIR = Path(__file__).resolve().parent
REPORTS_DIR = BASE_DIR / "eval_reports"
CLASSES_FILE = BASE_DIR / "comparison_results" / "gesture_classes.npy"
MODEL_DIR = BASE_DIR / "comparison_results" / "models"

MODEL_NAMES = ["LSTM", "GRU", "1D_CNN", "CNN_LSTM"]
SHOW = {"LSTM": "LSTM", "GRU": "GRU", "1D_CNN": "1D-CNN", "CNN_LSTM": "CNN-LSTM"}
# One fixed colour per model (same everywhere)
COLOR = {"LSTM": "#2a78d6", "GRU": "#eb6834", "1D_CNN": "#1baf7a", "CNN_LSTM": "#eda100"}

INK = "#0b0b0b"
INK2 = "#52514e"
GRID = "#e4e3df"
SEQ = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
CMAP = LinearSegmentedColormap.from_list("seq_blue", SEQ)

plt.rcParams.update({
    "font.size": 12, "axes.edgecolor": INK2, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
    "axes.spines.top": False, "axes.spines.right": False,
    "figure.facecolor": "white", "axes.facecolor": "white",
})


# ------------------------------------------------------------------
def wilson(k, n, z=1.96):
    """95% confidence interval for an accuracy k/n (honest for small n)."""
    if n == 0:
        return 0.0, 0.0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def session_time(path):
    parts = path.name.split("_")
    try:
        return datetime.strptime(parts[1] + parts[2], "%Y%m%d%H%M%S")
    except Exception:
        return None


def load(sessions_dir, use_all):
    newest_model = None
    if not use_all:
        files = list(MODEL_DIR.glob("*.keras"))
        if files:
            newest_model = datetime.fromtimestamp(max(f.stat().st_mtime for f in files))
    frames, used, skipped = [], [], []
    for s in sorted(sessions_dir.glob("session_*")):
        p = s / "predictions.csv"
        if not p.exists():
            continue
        df = pd.read_csv(p)
        if df.empty:
            continue
        t = session_time(s)
        if newest_model is not None and t is not None and t < newest_model:
            skipped.append(s.name)
            continue
        df.insert(0, "Session", s.name)
        frames.append(df)
        used.append((s.name, df.groupby("Sample_ID").ngroups))
    return (pd.concat(frames, ignore_index=True) if frames else None), used, skipped, newest_model


def footer(fig, text):
    fig.text(0.01, 0.01, text, fontsize=9, color=INK2, ha="left", va="bottom")


def clean_axes(ax):
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


# ------------------------------------------------------------------
def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    use_all = "--all" in sys.argv
    sessions_dir = Path(args[0]) if args else BASE_DIR / "eval_sessions"
    if not sessions_dir.is_absolute():
        sessions_dir = BASE_DIR / sessions_dir

    df, used, skipped, newest_model = load(sessions_dir, use_all)
    if newest_model is not None:
        print("Newest model file saved at:", newest_model.strftime("%Y-%m-%d %H:%M:%S"))
    if skipped:
        print("\nSKIPPED (started before the newest models were saved, so they were "
              "tested on OLDER models):")
        for s in skipped:
            print("  ", s)
        print("  Move them to eval_sessions_OLD_models if you want to keep them apart.")
    if df is None:
        print("\nNo usable results found.")
        return

    classes = np.load(CLASSES_FILE, allow_pickle=True).tolist()
    df["n_models"] = df.groupby(["Session", "Sample_ID"])["Model"].transform("nunique")
    df = df[df["n_models"] == len(MODEL_NAMES)].drop(columns="n_models")
    n_samples = df.groupby(["Session", "Sample_ID"]).ngroups

    print("\nSessions used:")
    for name, n in used:
        print(f"   {name}: {n} samples")
    print(f"Total: {n_samples} samples")

    out = REPORTS_DIR / f"figures_{sessions_dir.name}_{datetime.now():%Y%m%d_%H%M%S}"
    out.mkdir(parents=True)
    note = f"Live test, {n_samples} samples, one signer. Small samples: see 95% intervals."

    # ---------------- summary table ----------------
    rows = []
    for m in MODEL_NAMES:
        s = df[df["Model"] == m]
        k, n = int(s["Correct"].sum()), len(s)
        lo, hi = wilson(k, n)
        present = [c for c in classes if c in set(s["True_Label"]) | set(s["Predicted_Label"])]
        f1 = f1_score(s["True_Label"], s["Predicted_Label"], labels=present,
                      average="macro", zero_division=0)
        right, wrong = s[s["Correct"] == 1], s[s["Correct"] == 0]
        rows.append({
            "Model": SHOW[m], "Trials": n, "Correct": k,
            "Accuracy_%": round(100 * k / n, 1),
            "CI95_low_%": round(100 * lo, 1), "CI95_high_%": round(100 * hi, 1),
            "Macro_F1_%": round(100 * f1, 1),
            "AvgConf_correct_%": round(right["Confidence_Percent"].mean(), 1) if len(right) else np.nan,
            "AvgConf_wrong_%": round(wrong["Confidence_Percent"].mean(), 1) if len(wrong) else np.nan,
            "Avg_ms": round(s["Inference_Time_ms"].mean(), 2),
            "Median_ms": round(s["Inference_Time_ms"].median(), 2),
        })
    summary = pd.DataFrame(rows)
    summary.to_csv(out / "summary_table.csv", index=False)
    print("\nSUMMARY")
    print(summary.to_string(index=False))

    # ---------------- figure 1: accuracy with 95% interval ----------------
    fig, ax = plt.subplots(figsize=(9, 5.6))
    clean_axes(ax)
    for i, m in enumerate(MODEL_NAMES):
        r = summary.iloc[i]
        acc, lo, hi = r["Accuracy_%"], r["CI95_low_%"], r["CI95_high_%"]
        ax.bar(i, acc, width=0.55, color=COLOR[m], zorder=3)
        ax.errorbar(i, acc, yerr=[[acc - lo], [hi - acc]], color=INK, capsize=5,
                    linewidth=1.3, zorder=4)
        ax.text(i + 0.33, acc, f"{acc:.1f}%", va="center", fontsize=13, fontweight="bold")
        ax.text(i, 3, f"{int(r['Correct'])}/{int(r['Trials'])}", ha="center", color="white",
                fontsize=11, fontweight="bold", zorder=5)
    ax.set_xticks(range(len(MODEL_NAMES)))
    ax.set_xticklabels([SHOW[m] for m in MODEL_NAMES])
    ax.set_ylim(0, 108)
    ax.set_ylabel("Live accuracy (%)")
    ax.set_title("Live accuracy by model (bar = result, line = 95% interval)", loc="left")
    footer(fig, note)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(out / "fig1_accuracy.png", dpi=200)
    plt.close(fig)

    # ---------------- figure 2: per-class accuracy heatmap ----------------
    present = [c for c in classes if c in set(df["True_Label"])]
    acc = np.full((len(present), len(MODEL_NAMES)), np.nan)
    txt = [["" for _ in MODEL_NAMES] for _ in present]
    for i, c in enumerate(present):
        for j, m in enumerate(MODEL_NAMES):
            s = df[(df["Model"] == m) & (df["True_Label"] == c)]
            if len(s):
                acc[i, j] = 100 * s["Correct"].mean()
                txt[i][j] = f"{int(s['Correct'].sum())}/{len(s)}"
    fig, ax = plt.subplots(figsize=(8.5, 0.6 * len(present) + 2.2))
    ax.imshow(acc, cmap=CMAP, vmin=0, vmax=100, aspect="auto")
    for i in range(len(present)):
        for j in range(len(MODEL_NAMES)):
            v = acc[i, j]
            ax.text(j, i, txt[i][j], ha="center", va="center", fontsize=11,
                    color="white" if v >= 45 else INK)
    ax.set_xticks(range(len(MODEL_NAMES)))
    ax.set_xticklabels([SHOW[m] for m in MODEL_NAMES])
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(present)))
    ax.set_yticklabels(present)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.tick_params(length=0)
    fig.suptitle("Per-sign live results (correct/tested; darker = more accurate)",
                 x=0.01, ha="left", fontsize=13)
    footer(fig, note)
    fig.tight_layout(rect=(0, 0.04, 1, 0.95))
    fig.savefig(out / "fig2_per_sign.png", dpi=200)
    plt.close(fig)
    pd.DataFrame(acc, index=present, columns=[SHOW[m] for m in MODEL_NAMES]).round(1).to_csv(
        out / "per_sign_accuracy.csv")

    # ---------------- figure 3: confusion matrices ----------------
    fig, axes = plt.subplots(2, 2, figsize=(14, 12.5))
    for ax, m in zip(axes.ravel(), MODEL_NAMES):
        s = df[df["Model"] == m]
        cm = confusion_matrix(s["True_Label"], s["Predicted_Label"], labels=classes)
        pd.DataFrame(cm, index=classes, columns=classes).to_csv(out / f"confusion_{m}.csv")
        ax.imshow(cm, cmap=CMAP, vmin=0, vmax=max(cm.max(), 1))
        for i in range(len(classes)):
            for j in range(len(classes)):
                if cm[i, j]:
                    ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=10,
                            color="white" if cm[i, j] >= 0.45 * cm.max() else INK)
        ax.set_xticks(range(len(classes)))
        ax.set_xticklabels(classes, rotation=60, ha="right", fontsize=9)
        ax.set_yticks(range(len(classes)))
        ax.set_yticklabels(classes, fontsize=9)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        ax.set_title(SHOW[m], loc="left", fontweight="bold")
        ax.tick_params(length=0)
    fig.suptitle("Confusion matrices (counts; diagonal = correct)", x=0.01, ha="left", fontsize=14)
    footer(fig, note)
    fig.tight_layout(rect=(0, 0.03, 1, 0.97))
    fig.savefig(out / "fig3_confusion.png", dpi=170)
    plt.close(fig)

    # ---------------- figure 4: speed ----------------
    fig, ax = plt.subplots(figsize=(9, 5.2))
    clean_axes(ax)
    for i, m in enumerate(MODEL_NAMES):
        v = summary.iloc[i]["Avg_ms"]
        ax.bar(i, v, width=0.55, color=COLOR[m], zorder=3)
        ax.text(i, v + 0.15, f"{v:.1f} ms", ha="center", fontsize=12, fontweight="bold")
    ax.set_xticks(range(len(MODEL_NAMES)))
    ax.set_xticklabels([SHOW[m] for m in MODEL_NAMES])
    ax.set_ylabel("Average time per prediction (ms)")
    ax.set_title("Prediction time per sample (this laptop, CPU)", loc="left")
    footer(fig, "Measured inside the evaluation program, after warm-up.")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(out / "fig4_speed.png", dpi=200)
    plt.close(fig)

    # ---------------- figure 5: how many models were right ----------------
    per = df.groupby(["Session", "Sample_ID"])["Correct"].sum()
    counts = [int((per == k).sum()) for k in range(len(MODEL_NAMES) + 1)]
    labels = ["None", "1 of 4", "2 of 4", "3 of 4", "All 4"]
    fig, ax = plt.subplots(figsize=(9, 5.2))
    clean_axes(ax)
    ax.bar(range(5), counts, width=0.55, color="#2a78d6", zorder=3)
    for i, v in enumerate(counts):
        ax.text(i, v + max(counts) * 0.015, str(v), ha="center", fontsize=12, fontweight="bold")
    ax.set_xticks(range(5))
    ax.set_xticklabels(labels)
    ax.set_xlabel("Models that predicted the sign correctly")
    ax.set_ylabel("Number of samples")
    ax.set_title("Agreement between models on the same samples", loc="left")
    footer(fig, note)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(out / "fig5_agreement.png", dpi=200)
    plt.close(fig)

    # ---------------- answer-only-when-sure rules ----------------
    rules = []
    for m in MODEL_NAMES:
        s = df[df["Model"] == m]
        for t in (0, 80, 90, 95, 99):
            a = s[s["Confidence_Percent"] >= t]
            rules.append({"Rule": f"{SHOW[m]}, confidence >= {t}%",
                          "Answered_%": round(100 * len(a) / len(s), 1),
                          "Accuracy_of_answered_%": round(100 * a["Correct"].mean(), 1) if len(a) else np.nan,
                          "Answered": len(a)})
    piv = df.pivot_table(index=["Session", "Sample_ID"], columns="Model",
                         values="Predicted_Label", aggfunc="first")
    truth = df.groupby(["Session", "Sample_ID"])["True_Label"].first()
    agree = piv.nunique(axis=1) == 1
    ok = (piv[MODEL_NAMES[0]] == truth)[agree]
    rules.append({"Rule": "All four models agree", "Answered_%": round(100 * agree.mean(), 1),
                  "Accuracy_of_answered_%": round(100 * ok.mean(), 1) if len(ok) else np.nan,
                  "Answered": int(agree.sum())})
    rules_df = pd.DataFrame(rules)
    rules_df.to_csv(out / "answer_only_when_sure.csv", index=False)
    print("\nANSWER ONLY WHEN SURE (answered = how often the system gives an answer)")
    print(rules_df.to_string(index=False))

    df.to_csv(out / "all_predictions_used.csv", index=False)
    print("\nSaved in:", out)
    print("Files: fig1_accuracy.png, fig2_per_sign.png, fig3_confusion.png, "
          "fig4_speed.png, fig5_agreement.png + CSV tables")


if __name__ == "__main__":
    main()