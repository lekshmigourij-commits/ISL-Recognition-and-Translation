
import cv2
import mediapipe as mp
import numpy as np
from pathlib import Path
from collections import deque

# ==================================================
# 1. CONFIGURATION
# ==================================================

DATASET_DIR = Path("gestre_data")

GESTURES = {
    "1": "Question",
    "2": "Answer",
    "3": "Place",
    "4": "Support",
    "5": "Language"
}

SEQUENCE_LENGTH = 30
TARGET_NEW_SAMPLES = 200

# ==================================================
# 2. SELECT GESTURE
# ==================================================

print("\n========== ISL DATA COLLECTION ==========")

for key, gesture_name in GESTURES.items():
    print(f"{key}. {gesture_name}")

choice = input("\nSelect gesture (1-5): ").strip()

if choice not in GESTURES:
    raise ValueError("Invalid gesture selection!")

gesture = GESTURES[choice]
output_dir = DATASET_DIR / gesture

if not output_dir.exists():
    raise FileNotFoundError(f"Folder not found: {output_dir}")

# ==================================================
# 3. FIND NEXT SAMPLE NUMBER
# ==================================================

existing_files = list(output_dir.rglob("sample_*.npy"))

sample_numbers = []

for file in existing_files:
    try:
        sample_numbers.append(int(file.stem.split("_")[-1]))
    except ValueError:
        pass

next_sample_number = max(sample_numbers, default=-1) + 1

print("\nSelected gesture:", gesture)
print("Existing samples:", len(existing_files))
print("New samples required:", TARGET_NEW_SAMPLES)

# ==================================================
# 4. MEDIAPIPE SETUP
# ==================================================

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

# ==================================================
# 5. LANDMARK EXTRACTION
# Same as original collection code
# ==================================================

def extract_two_hand_keypoints(result):

    left = np.zeros((21, 2), dtype=np.float32)
    right = np.zeros((21, 2), dtype=np.float32)

    if result.multi_hand_landmarks and result.multi_handedness:

        for idx, handedness in enumerate(result.multi_handedness):

            label = handedness.classification[0].label
            hand_landmarks = result.multi_hand_landmarks[idx]

            coords = np.array([
                [lm.x, lm.y]
                for lm in hand_landmarks.landmark
            ], dtype=np.float32)

            # Wrist-relative normalization
            coords = coords - coords[0]

            if label == "Left":
                left = coords
            else:
                right = coords

    return np.concatenate([
        left.flatten(),
        right.flatten()
    ]).astype(np.float32)


# ==================================================
# 6. CAMERA INITIALIZATION
# ==================================================

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    hands.close()
    raise RuntimeError("Cannot open webcam!")

cv2.namedWindow(
    "ISL Data Collection",
    cv2.WINDOW_NORMAL
)

sequence = deque(maxlen=SEQUENCE_LENGTH)

# Frozen sample is stored separately from the live buffer.
frozen_sample = None

sample_count = 0

print("\n==========================================")
print("CONTROLS")
print("==========================================")
print("Show your hands to collect 30 frames.")
print("When READY appears, the sequence freezes.")
print("Remove BOTH hands if you want.")
print("Press S to save the frozen sequence.")
print("Press R to discard and record again.")
print("Press Q to quit.")
print("==========================================")

# ==================================================
# 7. MAIN LOOP
# ==================================================

try:

    while cap.isOpened():

        ret, frame = cap.read()

        if not ret:
            print("Camera frame unavailable.")
            break

        frame = cv2.flip(frame, 1)

        rgb = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        result = hands.process(rgb)

        keypoints = extract_two_hand_keypoints(result)

        hand_detected = (
            result.multi_hand_landmarks is not None
            and len(result.multi_hand_landmarks) > 0
        )

        # ==========================================
        # COLLECT ONLY WHEN NO SAMPLE IS FROZEN
        # ==========================================

        if frozen_sample is None:

            if np.sum(keypoints) != 0:
                sequence.append(keypoints)
            else:
                sequence.clear()

            # Freeze once 30 frames are collected.
            if len(sequence) == SEQUENCE_LENGTH:

                frozen_sample = np.array(
                    sequence,
                    dtype=np.float32
                ).copy()

                print("\n30 frames collected!")
                print("Sample frozen. You can remove your hands.")
                print("Press S to save or R to discard.")

        # ==========================================
        # DRAW HAND LANDMARKS
        # ==========================================

        if result.multi_hand_landmarks:

            for hand_landmarks in result.multi_hand_landmarks:

                mp_draw.draw_landmarks(
                    frame,
                    hand_landmarks,
                    mp_hands.HAND_CONNECTIONS
                )

        # ==========================================
        # DISPLAY INFORMATION
        # ==========================================

        cv2.putText(
            frame,
            f"Gesture: {gesture}",
            (15, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2
        )

        cv2.putText(
            frame,
            f"Saved: {sample_count}/{TARGET_NEW_SAMPLES}",
            (15, 75),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2
        )

        if frozen_sample is not None:

            status = "FROZEN - PRESS S TO SAVE"
            color = (0, 255, 0)
            buffer_text = "Buffer: 30/30 - LOCKED"

        else:

            status = "SHOW HANDS - COLLECTING"
            color = (0, 165, 255)
            buffer_text = f"Buffer: {len(sequence)}/30"

        cv2.putText(
            frame,
            buffer_text,
            (15, 115),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2
        )

        cv2.putText(
            frame,
            status,
            (15, 160),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            color,
            2
        )

        if frozen_sample is not None:

            cv2.putText(
                frame,
                "S = SAVE     R = RETAKE",
                (15, 205),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 255, 0),
                2
            )

        cv2.imshow("ISL Data Collection", frame)

        # ==========================================
        # KEYBOARD INPUT
        # ==========================================

        key = cv2.waitKeyEx(10) & 0xFF

        if 0 <= key <= 255:
            key = key & 0xFF

        # ==========================================
        # SAVE FROZEN SAMPLE
        # ==========================================

        if key in (ord("s"), ord("S")):

            if frozen_sample is None:

                print("No frozen sample available yet.")
                continue

            filename = (
                output_dir /
                f"sample_{next_sample_number}.npy"
            )

            if filename.exists():

                print("File already exists. Not overwriting.")
                next_sample_number += 1
                continue

            if frozen_sample.shape != (30, 84):

                print("Invalid sample shape. Not saved.")
                frozen_sample = None
                sequence.clear()
                continue

            np.save(filename, frozen_sample)

            sample_count += 1
            next_sample_number += 1

            print("\nSUCCESS! Sample saved:", filename)
            print(
                f"Progress: {sample_count}/{TARGET_NEW_SAMPLES}"
            )

            # Unlock collection for the next sample.
            frozen_sample = None
            sequence.clear()

            print("Ready for the next gesture recording.")

            if sample_count >= TARGET_NEW_SAMPLES:

                print("\nTARGET REACHED!")
                break

        # ==========================================
        # RETAKE FROZEN SAMPLE
        # ==========================================

        elif key in (ord("r"), ord("R")):

            if frozen_sample is not None:

                frozen_sample = None
                sequence.clear()

                print("\nSample discarded. Record again.")

        # ==========================================
        # QUIT
        # ==========================================

        elif key in (ord("q"), ord("Q")):

            print("\nCollection stopped.")
            break

finally:

    cap.release()
    hands.close()
    cv2.destroyAllWindows()

# ==================================================
# 8. COLLECTION SUMMARY
# ==================================================

print("\n==========================================")
print("COLLECTION SUMMARY")
print("==========================================")

print("Gesture:", gesture)
print("New samples saved:", sample_count)
print("Target:", TARGET_NEW_SAMPLES)
print("Folder:", output_dir)

print("Existing samples were not overwritten.")

print("==========================================")
