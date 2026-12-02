"""
recognizer.py
Demo screen: automatic sign recognition with ONE chosen algorithm.
No gesture is selected by the user. The model predicts by itself.
"""

import time
from collections import deque

import cv2
import numpy as np

import isl_core as core

# ---------------- Settings ----------------
PREDICT_EVERY = 5               # predict after every 5 new frames
VOTES_NEEDED = 3                # this many equal predictions in a row
CONFIDENCE_THRESHOLD = 90.0     # each of those must be at least this confident
NO_HAND_RESET_FRAMES = 15       # frames without a hand before full reset
COOLDOWN_SECONDS = 1.0          # quiet time after a sign is announced

MENU_KEYS = {
    ord("1"): "LSTM",
    ord("2"): "GRU",
    ord("3"): "1D_CNN",
    ord("4"): "CNN_LSTM",
}
SHOW_NAME = {"LSTM": "LSTM", "GRU": "GRU", "1D_CNN": "1D-CNN", "CNN_LSTM": "CNN-LSTM"}

WINDOW = "ISL Recognition"
FONT = cv2.FONT_HERSHEY_SIMPLEX


def put(img, text, pos, scale=0.65, color=(255, 255, 255), thick=2):
    cv2.putText(img, text, pos, FONT, scale, color, thick, cv2.LINE_AA)


# ---------------- Menu ----------------
def show_menu():
    """Show the four algorithms. Returns the chosen name, or None to quit."""
    while True:
        img = np.zeros((480, 640, 3), dtype=np.uint8)
        put(img, "SELECT AN ALGORITHM", (150, 80), 0.9, (0, 255, 255))
        put(img, "1 - LSTM", (200, 170), 0.9)
        put(img, "2 - GRU", (200, 230), 0.9)
        put(img, "3 - 1D-CNN", (200, 290), 0.9)
        put(img, "4 - CNN-LSTM", (200, 350), 0.9)
        put(img, "Q - Quit", (200, 430), 0.7, (180, 180, 180))
        cv2.imshow(WINDOW, img)

        key = cv2.waitKey(50) & 0xFF
        if key in MENU_KEYS:
            return MENU_KEYS[key]
        if key in (ord("q"), ord("Q")):
            return None


def show_loading(text):
    img = np.zeros((480, 640, 3), dtype=np.uint8)
    put(img, text, (120, 240), 0.9, (0, 255, 255))
    cv2.imshow(WINDOW, img)
    cv2.waitKey(1)


# ---------------- Recognition loop ----------------
def run_recognition(name, model, cap, hands, classes, mean, std):
    """Returns 'menu' or 'quit'."""
    mp_drawing = core.mp.solutions.drawing_utils
    mp_hands = core.mp.solutions.hands

    buffer = deque(maxlen=core.SEQUENCE_LENGTH)
    recent = deque(maxlen=VOTES_NEEDED)

    no_hand_count = 0
    frames_since_predict = 0
    locked_label = None          # last announced sign (blocks repeats)
    last_confirm_time = 0.0
    live = None                  # (label, confidence, ms) of latest prediction
    confirmed = None             # (label, confidence, ms) of last announced sign
    history = []

    print(f"\nRecognition started with {SHOW_NAME[name]}.")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Could not read webcam frame.")
            return "quit"

        # Same convention as data collection: flip BEFORE MediaPipe
        frame = cv2.flip(frame, 1)
        results = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        hand_detected = bool(results.multi_hand_landmarks)

        if hand_detected:
            for lm in results.multi_hand_landmarks:
                mp_drawing.draw_landmarks(frame, lm, mp_hands.HAND_CONNECTIONS)
            no_hand_count = 0
            buffer.append(core.extract_features(results))
            frames_since_predict += 1
        else:
            no_hand_count += 1
            if no_hand_count >= NO_HAND_RESET_FRAMES:
                buffer.clear()
                recent.clear()
                frames_since_predict = 0
                locked_label = None
                live = None

        in_cooldown = (time.time() - last_confirm_time) < COOLDOWN_SECONDS

        # ---- predict on the sliding window ----
        if (hand_detected and len(buffer) == core.SEQUENCE_LENGTH
                and frames_since_predict >= PREDICT_EVERY and not in_cooldown):

            frames_since_predict = 0
            label, conf, ms, _ = core.predict(
                model, np.array(buffer, dtype=np.float32), mean, std, classes
            )
            live = (label, conf, ms)
            recent.append((label, conf))

            stable = (
                len(recent) == VOTES_NEEDED
                and len({r[0] for r in recent}) == 1
                and all(r[1] >= CONFIDENCE_THRESHOLD for r in recent)
            )

            if stable and label != locked_label:
                confirmed = (label, conf, ms)
                locked_label = label
                history.append(label)
                last_confirm_time = time.time()
                buffer.clear()
                recent.clear()
                frames_since_predict = 0
                print(f"SIGN: {label}  ({conf:.1f}%, {ms:.1f} ms)")

        # ---- draw information ----
        put(frame, f"Algorithm: {SHOW_NAME[name]}", (20, 30), 0.7, (0, 255, 255))

        if in_cooldown:
            status = "Sign recognised - get ready for the next one"
        elif not hand_detected and not buffer:
            status = "Show your hands"
        elif len(buffer) < core.SEQUENCE_LENGTH:
            status = f"Collecting frames: {len(buffer)}/{core.SEQUENCE_LENGTH}"
        else:
            status = "Analysing..."
        put(frame, status, (20, 60), 0.6, (0, 255, 0))

        if live is not None:
            l, c, m = live
            if c >= CONFIDENCE_THRESHOLD:
                put(frame, f"Candidate: {l} ({c:.0f}%)", (20, 95), 0.6, (255, 255, 0))
            else:
                put(frame, "Uncertain", (20, 95), 0.6, (0, 165, 255))

        if confirmed is not None:
            l, c, m = confirmed
            put(frame, l.upper(), (20, 160), 1.6, (0, 255, 0), 3)
            put(frame, f"Confidence {c:.1f}%   Inference {m:.1f} ms",
                (20, 195), 0.6, (0, 255, 0))

        if history:
            put(frame, "Recent: " + " > ".join(history[-5:]),
                (20, frame.shape[0] - 50), 0.6)
        put(frame, "M: change algorithm | C: clear history | Q: quit",
            (20, frame.shape[0] - 20), 0.5, (200, 200, 200), 1)

        cv2.imshow(WINDOW, frame)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), ord("Q")):
            return "quit"
        if key in (ord("m"), ord("M")):
            return "menu"
        if key in (ord("c"), ord("C")):
            history.clear()
            confirmed = None
            live = None
            locked_label = None


# ---------------- Main ----------------
def main():
    classes = core.load_classes()
    mean, std = core.load_normalization()

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("ERROR: Could not open webcam.")
        return

    hands = core.create_hands()
    cache = {}

    try:
        while True:
            name = show_menu()
            if name is None:
                break

            if name not in cache:
                show_loading(f"Loading {SHOW_NAME[name]} ...")
                loaded = core.load_models([name])
                core.warm_up(loaded)
                cache[name] = loaded[name]

            action = run_recognition(
                name, cache[name], cap, hands, classes, mean, std
            )
            if action == "quit":
                break
    finally:
        cap.release()
        hands.close()
        cv2.destroyAllWindows()
        print("Recognizer closed.")


if __name__ == "__main__":
    main()