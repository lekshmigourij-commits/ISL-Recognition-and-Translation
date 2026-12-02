import os
import pickle
import sys
import cv2
import numpy as np
import tensorflow as tf
import mediapipe as mp


def get_resource_path(relative_path):
    """Get absolute path to resource, works for dev and for PyInstaller .exe"""
    if hasattr(sys, "_MEIPASS"):
        # PyInstaller temporary extraction path
        return os.path.join(sys._MEIPASS, relative_path)
    return os.path.join(os.path.abspath("."), relative_path)


class GestureDetector:

    def __init__(
        self,
        model_path="model/gesture_model.h5",
        labels_path="model/gesture_labels.pkl",
    ):
        self.model = None
        self.labels = []

        # Resolve paths for both dev and PyInstaller .exe
        abs_model_path = get_resource_path(model_path)
        abs_labels_path = get_resource_path(labels_path)

        if os.path.exists(abs_model_path):
            try:
                self.model = tf.keras.models.load_model(abs_model_path)
                print(f"Model loaded successfully from: {abs_model_path}")
            except Exception as e:
                print(f"Error loading model: {e}")
        else:
            print(f"Warning: Model path not found -> {abs_model_path}")

        if os.path.exists(abs_labels_path):
            try:
                with open(abs_labels_path, "rb") as f:
                    raw_labels = pickle.load(f)

                if hasattr(raw_labels, "classes_"):
                    self.labels = list(raw_labels.classes_)
                elif isinstance(raw_labels, (list, np.ndarray)):
                    self.labels = list(raw_labels)
                else:
                    self.labels = list(raw_labels)

                print(f"Labels loaded successfully: {self.labels}")
            except Exception as e:
                print(f"Error loading labels: {e}")
        else:
            print(f"Warning: Labels path not found -> {abs_labels_path}")

        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=2,
            min_detection_confidence=0.3,
            min_tracking_confidence=0.3,
        )
        self.mp_draw = mp.solutions.drawing_utils

    def extract_landmarks(self, frame):
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.hands.process(rgb_frame)

        left_hand = np.zeros((21, 2))
        right_hand = np.zeros((21, 2))
        hand_detected = False

        if results.multi_hand_landmarks:
            hand_detected = True

            for hand_landmarks in results.multi_hand_landmarks:
                self.mp_draw.draw_landmarks(
                    frame, hand_landmarks, self.mp_hands.HAND_CONNECTIONS
                )

            sorted_hands = sorted(
                results.multi_hand_landmarks,
                key=lambda h: h.landmark[0].x,
            )

            if len(sorted_hands) >= 1:
                left_hand = np.array(
                    [[lm.x, lm.y] for lm in sorted_hands[0].landmark]
                )
            if len(sorted_hands) >= 2:
                right_hand = np.array(
                    [[lm.x, lm.y] for lm in sorted_hands[1].landmark]
                )

        landmarks_84 = np.concatenate(
            [left_hand.flatten(), right_hand.flatten()]
        )
        return landmarks_84, frame, hand_detected

    def predict(self, sequence):
        if self.model is None or len(self.labels) == 0:
            return "Model Not Loaded", 0.0

        input_data = np.expand_dims(sequence, axis=0)
        predictions = self.model.predict(input_data, verbose=0)[0]
        max_idx = np.argmax(predictions)

        confidence = float(predictions[max_idx])
        gesture_name = str(self.labels[max_idx])

        return gesture_name, confidence