"""
evaluator.py
Evaluation screen.
The evaluator sets the TRUE sign. The person performs it. All four models
predict the SAME captured sequence. The true label is never given to a model.
"""

import time
from collections import deque

import cv2
import numpy as np

import isl_core as core
import storage

NO_HAND_RESET_FRAMES = 15
DISCARD_CONFIRM_SECONDS = 3.0

KEY_GESTURES = {
    ord("1"): "After", ord("2"): "Answer", ord("3"): "Form",
    ord("4"): "Interpret", ord("5"): "Language", ord("6"): "Place",
    ord("7"): "Question", ord("8"): "Read", ord("9"): "Sign",
    ord("0"): "Support",
}
SHOW_NAME = {"LSTM": "LSTM", "GRU": "GRU", "1D_CNN": "1D-CNN", "CNN_LSTM": "CNN-LSTM"}

WINDOW = "ISL Evaluation"
FONT = cv2.FONT_HERSHEY_SIMPLEX


def put(img, text, pos, scale=0.6, color=(255, 255, 255), thick=2):
    cv2.putText(img, text, pos, FONT, scale, color, thick, cv2.LINE_AA)


def timing_check(models):
    x = np.zeros((1, core.SEQUENCE_LENGTH, core.FEATURES), dtype=np.float32)
    print("\nTiming check (median of 20 runs):")
    for name, model in models.items():
        times = []
        for _ in range(20):
            t = time.perf_counter()
            model(x).numpy()
            times.append((time.perf_counter() - t) * 1000)
        print(f"  {name}: {np.median(times):.1f} ms")


def run_all_models(models, sequence, classes, mean, std):
    """Every model gets the SAME raw sequence. No true label is passed in."""
    outputs = []
    for name in core.MODEL_NAMES:
        label, conf, ms, _ = core.predict(models[name], sequence, mean, std, classes)
        outputs.append((name, label, conf, ms))
    return outputs


def print_summary(stats, total):
    print("\n" + "=" * 62)
    print(f"SESSION SUMMARY  ({total} samples)")
    print("=" * 62)
    print(f"{'Model':<10}{'Trials':>8}{'Correct':>9}{'Acc %':>8}{'AvgConf %':>11}{'AvgMs':>8}")
    for name in core.MODEL_NAMES:
        s = stats[name]
        if s["n"] == 0:
            continue
        print(f"{SHOW_NAME[name]:<10}{s['n']:>8}{s['ok']:>9}"
              f"{100 * s['ok'] / s['n']:>8.1f}{s['conf'] / s['n']:>11.2f}"
              f"{s['ms'] / s['n']:>8.2f}")
    print("Small numbers of trials do not prove general accuracy.")


def main():
    classes = core.load_classes()
    mean, std = core.load_normalization()

    print("Loading all four models...")
    models = core.load_models()
    core.warm_up(models, rounds=20)
    timing_check(models)

    session = storage.create_session()
    print("\nThis session saves to:", session)

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("ERROR: Could not open webcam.")
        return
    hands = core.create_hands()
    mp_drawing = core.mp.solutions.drawing_utils
    mp_hands = core.mp.solutions.hands

    buffer = deque(maxlen=core.SEQUENCE_LENGTH)
    st = {"label": None, "frozen": None, "evaluated": False, "outputs": None,
          "ready_at": 0.0, "no_hand": 0, "discard_asked": 0.0}
    stats = {n: {"n": 0, "ok": 0, "conf": 0.0, "ms": 0.0} for n in core.MODEL_NAMES}
    total = 0

    def reset_capture(delay):
        buffer.clear()
        st.update(frozen=None, evaluated=False, outputs=None,
                  ready_at=time.time() + delay, no_hand=0)

    print("\nKeys: 1-9,0 = set TRUE sign | S = save + evaluate | N = next sample")
    print("      R (twice) = discard unsaved sample | Q = quit")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Could not read webcam frame.")
                break

            frame = cv2.flip(frame, 1)   # same as data collection
            results = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            hand_detected = bool(results.multi_hand_landmarks)
            if hand_detected:
                for lm in results.multi_hand_landmarks:
                    mp_drawing.draw_landmarks(frame, lm, mp_hands.HAND_CONNECTIONS)

            # ---- capture 30 frames ----
            capturing = (st["label"] is not None and st["frozen"] is None
                         and time.time() >= st["ready_at"])
            if capturing:
                if hand_detected:
                    st["no_hand"] = 0
                    buffer.append(core.extract_features(results))
                    if len(buffer) == core.SEQUENCE_LENGTH:
                        st["frozen"] = np.array(buffer, dtype=np.float32).copy()
                        buffer.clear()
                        print("\n30 frames captured and frozen. Press S to save + evaluate.")
                else:
                    st["no_hand"] += 1
                    if st["no_hand"] >= NO_HAND_RESET_FRAMES:
                        buffer.clear()

            # ---- draw ----
            put(frame, "EVALUATION MODE", (20, 30), 0.7, (0, 255, 255))
            label_text = st["label"] if st["label"] else "NOT SET"
            put(frame, f"TRUE sign: {label_text}   Samples: {total}",
                (20, 60), 0.6, (255, 255, 0))

            if st["label"] is None:
                status = "Press a number key to set the TRUE sign"
            elif st["evaluated"]:
                status = "Done. Press N for the next sample"
            elif st["frozen"] is not None:
                status = "FROZEN 30/30. S = save + evaluate | R twice = discard"
            elif time.time() < st["ready_at"]:
                status = "Get ready..."
            else:
                status = f"Capturing: {len(buffer)}/{core.SEQUENCE_LENGTH}"
            put(frame, status, (20, 90), 0.55, (0, 255, 0))

            if st["outputs"] is not None:
                y = 130
                for name, label, conf, ms in st["outputs"]:
                    ok = (label == st["label"])
                    color = (0, 255, 0) if ok else (0, 0, 255)
                    put(frame, f"{SHOW_NAME[name]}: {label} {conf:.0f}% {ms:.1f}ms "
                               f"{'OK' if ok else 'WRONG'}", (20, y), 0.55, color)
                    y += 28

            y = frame.shape[0] - 20 - 22 * len(core.MODEL_NAMES)
            for name in core.MODEL_NAMES:
                s = stats[name]
                put(frame, f"{SHOW_NAME[name]}: {s['ok']}/{s['n']}",
                    (20, y), 0.5, (200, 200, 200), 1)
                y += 22

            cv2.imshow(WINDOW, frame)
            key = cv2.waitKey(1) & 0xFF

            # ---- keys ----
            if key in KEY_GESTURES:
                st["label"] = KEY_GESTURES[key]
                print("\nTRUE sign set to:", st["label"])
                if st["frozen"] is None or st["evaluated"]:
                    reset_capture(1.5)

            elif key in (ord("s"), ord("S")):
                if st["label"] is None:
                    print("Set the TRUE sign first.")
                elif st["frozen"] is None:
                    print("No frozen sample yet.")
                elif st["evaluated"]:
                    print("Already evaluated. Press N for the next sample.")
                else:
                    sample_id = storage.save_sample(session, st["label"], st["frozen"])
                    outputs = run_all_models(models, st["frozen"], classes, mean, std)
                    print(f"\n{sample_id}  TRUE: {st['label']}")
                    for name, label, conf, ms in outputs:
                        storage.save_prediction(session, sample_id, st["label"],
                                                name, label, conf, ms)
                        ok = label == st["label"]
                        s = stats[name]
                        s["n"] += 1
                        s["ok"] += int(ok)
                        s["conf"] += conf
                        s["ms"] += ms
                        print(f"  {SHOW_NAME[name]:<9} {label:<10} {conf:6.2f}%  "
                              f"{ms:6.2f} ms  {'OK' if ok else 'WRONG'}")
                    total += 1
                    st["outputs"] = outputs
                    st["evaluated"] = True

            elif key in (ord("n"), ord("N")):
                if st["evaluated"]:
                    reset_capture(2.0)
                    print("\nGet ready for the next sample...")
                elif st["frozen"] is not None:
                    print("Unsaved sample! Press S to save it, or R twice to discard.")

            elif key in (ord("r"), ord("R")):
                if st["frozen"] is not None and not st["evaluated"]:
                    if time.time() - st["discard_asked"] < DISCARD_CONFIRM_SECONDS:
                        reset_capture(2.0)
                        print("Sample discarded (not saved).")
                    else:
                        st["discard_asked"] = time.time()
                        print("Press R again within 3 seconds to discard this sample.")
                else:
                    buffer.clear()

            elif key in (ord("q"), ord("Q")):
                if st["frozen"] is not None and not st["evaluated"]:
                    print("There is an unsaved sample. Press S to save it first, "
                          "or R twice to discard it. Then press Q.")
                else:
                    break
    finally:
        cap.release()
        hands.close()
        cv2.destroyAllWindows()

    print_summary(stats, total)
    print("\nFiles are in:", session)


if __name__ == "__main__":
    main()