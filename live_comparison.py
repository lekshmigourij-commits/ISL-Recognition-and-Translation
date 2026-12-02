
import cv2
import numpy as np
import pandas as pd
import mediapipe as mp
import tensorflow as tf
import time
from pathlib import Path
from collections import deque
from datetime import datetime

# --------------------------------------------------
# 1. PATHS AND SETTINGS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
RESULT_DIR = BASE_DIR / "comparison_results"
MODEL_DIR = RESULT_DIR / "models"

RESULT_DIR.mkdir(exist_ok=True)

SEQUENCE_LENGTH = 30
FEATURES = 84

MODEL_NAMES = ["LSTM", "GRU", "1D_CNN", "CNN_LSTM"]

KEY_GESTURES = {
    ord("1"): "After",
    ord("2"): "Answer",
    ord("3"): "Form",
    ord("4"): "Interpret",
    ord("5"): "Language",
    ord("6"): "Place",
    ord("7"): "Question",
    ord("8"): "Read",
    ord("9"): "Sign",
    ord("0"): "Support"
}

# --------------------------------------------------
# 2. LOAD CLASSES AND NORMALIZATION PARAMETERS
# --------------------------------------------------

classes = np.load(
    RESULT_DIR / "gesture_classes.npy",
    allow_pickle=True
).tolist()

normalization = np.load(RESULT_DIR / "normalization.npz")

mean = normalization["mean"]
std = normalization["std"]

std = np.where(std == 0, 1, std)

print("\nGesture classes:", classes)

# --------------------------------------------------
# 3. LOAD ALL FOUR TRAINED MODELS
# --------------------------------------------------

models = {}

for name in MODEL_NAMES:

    model_path = MODEL_DIR / f"{name}.keras"

    print(f"\nLoading {name} model...")

    models[name] = tf.keras.models.load_model(
        model_path,
        compile=False
    )

    print(f"{name} loaded successfully!")

print("\nAll four models loaded successfully.")

# --------------------------------------------------
# 4. MEDIAPIPE HAND DETECTION
# --------------------------------------------------

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

# --------------------------------------------------
# 5. EXTRACT 84 HAND LANDMARK FEATURES
# --------------------------------------------------

def extract_features(results):

    left_hand = np.zeros((21, 2), dtype=np.float32)
    right_hand = np.zeros((21, 2), dtype=np.float32)

    if results.multi_hand_landmarks:

        for hand_landmarks, handedness in zip(
            results.multi_hand_landmarks,
            results.multi_handedness
        ):

            label = handedness.classification[0].label

            coords = np.array(
                [[lm.x, lm.y] for lm in hand_landmarks.landmark],
                dtype=np.float32
            )

            # Wrist-relative coordinates
            coords = coords - coords[0]

            if label == "Left":
                left_hand = coords

            elif label == "Right":
                right_hand = coords

    features = np.concatenate([
        left_hand.flatten(),
        right_hand.flatten()
    ])

    return features


# --------------------------------------------------
# 6. PREDICT USING ALL FOUR MODELS
# --------------------------------------------------

def compare_models(sample, actual_gesture):

    global trial_results

    # Apply the same normalization used during training
    sample = (sample - mean) / std

    sample = sample.reshape(1, SEQUENCE_LENGTH, FEATURES)

    print("\n" + "=" * 55)
    print("LIVE MODEL COMPARISON")
    print("=" * 55)

    print("Actual gesture:", actual_gesture)

    for name in MODEL_NAMES:

        start_time = time.perf_counter()

        prediction = models[name].predict(
            sample,
            verbose=0
        )

        inference_time = (
            time.perf_counter() - start_time
        ) * 1000

        predicted_index = np.argmax(prediction[0])

        predicted_gesture = classes[predicted_index]

        confidence = float(prediction[0][predicted_index]) * 100

        correct = predicted_gesture == actual_gesture

        status = "CORRECT" if correct else "WRONG"

        print(f"\nModel: {name}")
        print("Predicted gesture:", predicted_gesture)
        print(f"Confidence: {confidence:.2f}%")
        print(f"Inference time: {inference_time:.2f} ms")
        print("Result:", status)

        trial_results.append({
            "Trial": len(trial_results) // len(MODEL_NAMES) + 1,
            "Date_Time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "Actual_Gesture": actual_gesture,
            "Model": name,
            "Predicted_Gesture": predicted_gesture,
            "Confidence_Percent": round(confidence, 2),
            "Inference_Time_ms": round(inference_time, 2),
            "Correct": int(correct)
        })

    print("\n" + "=" * 55)


# --------------------------------------------------
# 7. SAVE RESULTS
# --------------------------------------------------

def save_results():

    if not trial_results:
        print("\nNo comparison results to save.")
        return

    df = pd.DataFrame(trial_results)

    detailed_path = RESULT_DIR / "live_trial_results.csv"

    df.to_csv(detailed_path, index=False)

    summary = df.groupby("Model").agg(
        Total_Trials=("Correct", "count"),
        Correct_Predictions=("Correct", "sum"),
        Accuracy_Percent=("Correct", "mean"),
        Average_Confidence=("Confidence_Percent", "mean"),
        Average_Inference_Time_ms=("Inference_Time_ms", "mean")
    ).reset_index()

    summary["Accuracy_Percent"] *= 100

    summary["Accuracy_Percent"] = summary[
        "Accuracy_Percent"
    ].round(2)

    summary["Average_Confidence"] = summary[
        "Average_Confidence"
    ].round(2)

    summary["Average_Inference_Time_ms"] = summary[
        "Average_Inference_Time_ms"
    ].round(2)

    summary_path = RESULT_DIR / "live_model_comparison.csv"

    summary.to_csv(summary_path, index=False)

    print("\nLIVE COMPARISON SUMMARY")
    print(summary.to_string(index=False))

    print("\nDetailed results saved to:", detailed_path)
    print("Summary saved to:", summary_path)


# --------------------------------------------------
# 8. INITIALIZE CAMERA AND VARIABLES
# --------------------------------------------------

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("ERROR: Could not open webcam.")
    hands.close()
    raise SystemExit

sequence = deque(maxlen=SEQUENCE_LENGTH)

selected_gesture = None

# This stores the automatically frozen 30-frame sample
frozen_sample = None

trial_results = []

print("\n" + "=" * 55)
print("LIVE INDIAN SIGN LANGUAGE MODEL COMPARISON")
print("=" * 55)

print("\nSELECT THE GESTURE:")
print("1 - After")
print("2 - Answer")
print("3 - Form")
print("4 - Interpret")
print("5 - Language")
print("6 - Place")
print("7 - Question")
print("8 - Read")
print("9 - Sign")
print("0 - Support")

print("\nCONTROLS:")
print("S - Compare all four models")
print("R - Retake the gesture")
print("Q - Save results and quit")

print("\nFirst select a gesture using its number key.")

# --------------------------------------------------
# 9. MAIN WEBCAM LOOP
# --------------------------------------------------

while True:

    ret, frame = cap.read()

    if not ret:
        print("Could not read webcam frame.")
        break

    # Mirror the webcam image
    frame = cv2.flip(frame, 1)

    rgb_frame = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )

    results = hands.process(rgb_frame)

    hand_detected = (
        results.multi_hand_landmarks is not None
    )

    # Draw detected hand landmarks
    if hand_detected:

        for hand_landmarks in results.multi_hand_landmarks:

            mp_drawing.draw_landmarks(
                frame,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS
            )

    # --------------------------------------------------
    # 10. AUTOMATIC 30-FRAME COLLECTION AND FREEZING
    # --------------------------------------------------

    if selected_gesture is not None and frozen_sample is None:

        if hand_detected:

            frame_features = extract_features(results)

            sequence.append(frame_features)

            # Automatically freeze after 30 frames
            if len(sequence) == SEQUENCE_LENGTH:

                frozen_sample = np.array(
                    sequence,
                    dtype=np.float32
                ).copy()

                print("\n30 FRAMES CAPTURED!")
                print("Sequence automatically frozen.")
                print("You can now take your hand away.")
                print("Press S to compare the models.")

    # --------------------------------------------------
    # 11. DISPLAY INFORMATION ON WEBCAM
    # --------------------------------------------------

    cv2.putText(
        frame,
        "LIVE MODEL COMPARISON",
        (20, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 255),
        2
    )

    if selected_gesture is None:

        status_text = "Select gesture using number keys"

    elif frozen_sample is not None:

        status_text = "30/30 FRAMES - FROZEN! Press S"

    else:

        status_text = f"Capturing: {len(sequence)}/30"

    cv2.putText(
        frame,
        status_text,
        (20, 75),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (0, 255, 0),
        2
    )

    if selected_gesture is not None:

        cv2.putText(
            frame,
            f"Actual Gesture: {selected_gesture}",
            (20, 115),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 0),
            2
        )

    cv2.putText(
        frame,
        "S: Compare | R: Retake | Q: Quit",
        (20, frame.shape[0] - 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        2
    )

    cv2.imshow("ISL Live Model Comparison", frame)

    # --------------------------------------------------
    # 12. KEYBOARD CONTROLS
    # --------------------------------------------------

    key = cv2.waitKey(1) & 0xFF

    # Select actual gesture
    if key in KEY_GESTURES:

        selected_gesture = KEY_GESTURES[key]

        sequence.clear()
        frozen_sample = None

        print("\nSelected gesture:", selected_gesture)
        print("Show the gesture to the webcam.")
        print("The system will freeze automatically at 30 frames.")

    # Compare all four models
    elif key == ord("s") or key == ord("S"):

        if selected_gesture is None:

            print("\nPlease select a gesture first.")

        elif frozen_sample is None:

            print("\n30 frames are not ready yet.")
            print("Keep showing the gesture.")

        else:

            compare_models(
                frozen_sample.copy(),
                selected_gesture
            )

            # Keep the frozen sample until R is pressed
            print("\nComparison complete.")
            print("Press R to capture another sample.")

    # Retake a sample
    elif key == ord("r") or key == ord("R"):

        sequence.clear()
        frozen_sample = None

        print("\nSample cleared.")
        print("Show your gesture again.")

    # Save and quit
    elif key == ord("q") or key == ord("Q"):

        print("\nSaving live comparison results...")

        save_results()

        break


# --------------------------------------------------
# 13. RELEASE RESOURCES
# --------------------------------------------------

cap.release()
hands.close()
cv2.destroyAllWindows()

print("\nLive comparison application closed.")
