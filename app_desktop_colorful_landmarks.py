"""
app_desktop_colorful_landmarks.py
Desktop app (customtkinter) for ISL sign recognition.
- Model selection (LSTM, GRU, 1D-CNN, CNN-LSTM)
- Shows a sign only when several predictions in a row agree and are confident
- Colourful hand landmarks
- Translation and speech (translator.py) run in the background
Run with:  python app_desktop_colorful_landmarks.py
(Keep this file in the project folder, next to isl_core.py and translator.py.)
"""

import queue
import threading
import time
from collections import deque

import cv2
import customtkinter as ctk
import numpy as np
from PIL import Image

import isl_core as core

try:
    from translator import SpeechTranslator
except Exception:
    SpeechTranslator = None

ctk.set_appearance_mode("Dark")
ctk.set_default_color_theme("blue")

SHOW_NAME = {"LSTM": "LSTM", "GRU": "GRU", "1D_CNN": "1D-CNN", "CNN_LSTM": "CNN-LSTM"}
NAME_FROM_SHOW = {v: k for k, v in SHOW_NAME.items()}
LANGUAGES = ["English", "Malayalam", "Hindi", "Tamil", "Telugu", "Kannada"]

GREEN = "#2FA572"
RED = "#D32F2F"
BLUE = "#4FC3F7"


# ---------------------------------------------------------------------
# Colourful MediaPipe landmark renderer
# ---------------------------------------------------------------------
def draw_colourful_landmarks(frame, hand_landmarks, connections):
    """
    Draw each hand with small, neat, multi-colour landmark points and lines.
    """
    height, width = frame.shape[:2]
    points = []

    for landmark in hand_landmarks.landmark:
        x = int(landmark.x * width)
        y = int(landmark.y * height)
        points.append((x, y))

    # Thin skeleton lines, a different colour per segment.
    connections = list(connections)
    for connection_index, (start_idx, end_idx) in enumerate(connections):
        if start_idx >= len(points) or end_idx >= len(points):
            continue

        hue = int((connection_index * 179 / max(len(connections), 1)) % 180)
        hsv = np.uint8([[[hue, 220, 255]]])
        colour = tuple(int(c) for c in cv2.cvtColor(
            hsv, cv2.COLOR_HSV2BGR)[0, 0])

        cv2.line(frame, points[start_idx], points[end_idx],
                 colour, thickness=2, lineType=cv2.LINE_AA)

    # Small dots: a thin white ring around a tiny coloured centre.
    for landmark_index, (x, y) in enumerate(points):
        hue = int((landmark_index * 179 / max(len(points), 1)) % 180)
        hsv = np.uint8([[[hue, 255, 255]]])
        colour = tuple(int(c) for c in cv2.cvtColor(
            hsv, cv2.COLOR_HSV2BGR)[0, 0])

        cv2.circle(frame, (x, y), 4, (255, 255, 255),
                   thickness=-1, lineType=cv2.LINE_AA)
        cv2.circle(frame, (x, y), 3, colour,
                   thickness=-1, lineType=cv2.LINE_AA)

    # Wrist: slightly bigger, so the hand origin is still easy to see.
    if points:
        wrist_x, wrist_y = points[0]
        cv2.circle(frame, (wrist_x, wrist_y), 6, (255, 255, 255),
                   thickness=1, lineType=cv2.LINE_AA)


# ---------------------------------------------------------------------
# Decision logic (no camera, no TensorFlow)
# ---------------------------------------------------------------------
class SignStabilizer:
    """Decides WHEN to predict and WHEN a sign is reliable enough to show."""

    def __init__(self, seq_len=30, predict_every=5, votes_needed=3,
                 threshold=90.0, no_hand_reset=15, cooldown=1.0):
        self.seq_len = seq_len
        self.predict_every = predict_every
        self.votes_needed = votes_needed
        self.threshold = threshold
        self.no_hand_reset = no_hand_reset
        self.cooldown = cooldown
        self.buffer = deque(maxlen=seq_len)
        self.recent = deque(maxlen=10)
        self.no_hand = 0
        self.since_predict = 0
        self.locked = None
        self.last_confirm = -1e9

    def in_cooldown(self, now):
        return (now - self.last_confirm) < self.cooldown

    def add(self, features, now):
        """features = 84 numbers, or None when no hand is visible.
        Returns True when the caller should run a prediction now."""
        if features is None:
            self.no_hand += 1
            if self.no_hand >= self.no_hand_reset:
                self.buffer.clear()
                self.recent.clear()
                self.since_predict = 0
                self.locked = None
            return False
        self.no_hand = 0
        self.buffer.append(features)
        self.since_predict += 1
        return (len(self.buffer) == self.seq_len
                and self.since_predict >= self.predict_every
                and not self.in_cooldown(now))

    def window(self):
        return np.array(self.buffer, dtype=np.float32)

    def update(self, label, confidence, now):
        """Give the latest prediction. Returns True if a NEW sign is confirmed."""
        self.since_predict = 0
        self.recent.append((label, confidence))
        v = self.votes_needed
        if len(self.recent) < v:
            return False
        last = list(self.recent)[-v:]
        stable = (len({x[0] for x in last}) == 1
                  and all(x[1] >= self.threshold for x in last))
        if stable and label != self.locked:
            self.locked = label
            self.last_confirm = now
            self.buffer.clear()
            self.recent.clear()
            self.since_predict = 0
            return True
        return False


# ---------------------------------------------------------------------
# The application
# ---------------------------------------------------------------------
class ISLApp(ctk.CTk):

    def __init__(self):
        super().__init__()

        self.classes = core.load_classes()
        self.mean, self.std = core.load_normalization()
        self.hands = core.create_hands()
        self.drawer = core.mp.solutions.drawing_utils
        self.connections = core.mp.solutions.hands.HAND_CONNECTIONS

        self.models = {}
        self.model_name = "CNN_LSTM"
        self.model = None
        self.cap = None
        self.running = False
        self.live = None
        self.history = []
        self.threshold = 90.0
        self.votes = 3
        self.stab = SignStabilizer(threshold=self.threshold, votes_needed=self.votes)
        self.last_status = None

        self.results = queue.Queue()
        self.speech_lock = threading.Lock()
        self.translator = None
        if SpeechTranslator is not None:
            try:
                self.translator = SpeechTranslator()
            except Exception as error:
                print("Translator could not start:", error)

        self.title("Indian Sign Language Recognition")
        self.geometry("1100x820")
        self.resizable(False, False)
        self.protocol("WM_DELETE_WINDOW", self.on_closing)

        self.grid_columnconfigure(0, weight=2)
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)

        # ---------------- left side: camera ----------------
        left = ctk.CTkFrame(self, corner_radius=15)
        left.grid(row=0, column=0, padx=20, pady=20, sticky="nsew")

        ctk.CTkLabel(left, text="ISL Recognition",
                     font=ctk.CTkFont(size=24, weight="bold")).pack(pady=10)

        self.camera_label = ctk.CTkLabel(
            left, text="", width=640, height=480, fg_color="black", corner_radius=10)
        self.camera_label.pack(padx=10, pady=10)

        self.status_label = ctk.CTkLabel(
            left, text="Status: Press Start to begin",
            font=ctk.CTkFont(size=14, slant="italic"), text_color="gray")
        self.status_label.pack(pady=5)

        self.candidate_label = ctk.CTkLabel(
            left, text="", font=ctk.CTkFont(size=13), text_color="gray")
        self.candidate_label.pack(pady=2)

        # ---------------- right side: controls ----------------
        right = ctk.CTkFrame(self, corner_radius=15)
        right.grid(row=0, column=1, padx=(0, 20), pady=20, sticky="nsew")

        ctk.CTkLabel(right, text="Control Panel",
                     font=ctk.CTkFont(size=18, weight="bold")).pack(pady=(15, 5))

        ctk.CTkLabel(right, text="Model", text_color="gray").pack()
        self.model_dropdown = ctk.CTkOptionMenu(
            right, values=list(NAME_FROM_SHOW.keys()), command=self.on_model_change)
        self.model_dropdown.set(SHOW_NAME[self.model_name])
        self.model_dropdown.pack(pady=(0, 8), padx=20, fill="x")

        ctk.CTkLabel(right, text="Language", text_color="gray").pack()
        self.lang_dropdown = ctk.CTkOptionMenu(right, values=LANGUAGES)
        self.lang_dropdown.set("English")
        self.lang_dropdown.pack(pady=(0, 8), padx=20, fill="x")

        self.threshold_label = ctk.CTkLabel(
            right, text=f"Minimum confidence: {int(self.threshold)}%", text_color="gray")
        self.threshold_label.pack()
        self.threshold_slider = ctk.CTkSlider(
            right, from_=70, to=99, number_of_steps=29, command=self.on_threshold)
        self.threshold_slider.set(self.threshold)
        self.threshold_slider.pack(pady=(0, 8), padx=20, fill="x")

        ctk.CTkLabel(right, text="Matching predictions in a row",
                     text_color="gray").pack()
        self.votes_menu = ctk.CTkOptionMenu(
            right, values=["2", "3", "4", "5"], command=self.on_votes)
        self.votes_menu.set(str(self.votes))
        self.votes_menu.pack(pady=(0, 8), padx=20, fill="x")

        self.speak_var = ctk.IntVar(value=1)
        ctk.CTkSwitch(right, text="Speak translation",
                      variable=self.speak_var).pack(pady=6)

        ctk.CTkButton(right, text="Start Camera", fg_color=GREEN, hover_color="#1E7A52",
                      height=38, command=self.start_camera).pack(pady=5, padx=20, fill="x")
        ctk.CTkButton(right, text="Stop Camera", fg_color=RED, hover_color="#9A0007",
                      height=38, command=self.stop_camera).pack(pady=5, padx=20, fill="x")
        ctk.CTkButton(right, text="Clear", fg_color="gray30", height=30,
                      command=self.clear_output).pack(pady=5, padx=20, fill="x")

        card1 = ctk.CTkFrame(right, corner_radius=10)
        card1.pack(pady=8, padx=20, fill="x")
        ctk.CTkLabel(card1, text="Recognised sign", text_color="gray",
                     font=ctk.CTkFont(size=12, weight="bold")).pack(pady=(8, 0))
        self.gesture_val = ctk.CTkLabel(card1, text="-",
                                        font=ctk.CTkFont(size=24, weight="bold"))
        self.gesture_val.pack()
        self.conf_val = ctk.CTkLabel(card1, text="", text_color="gray",
                                     font=ctk.CTkFont(size=12))
        self.conf_val.pack(pady=(0, 8))

        card2 = ctk.CTkFrame(right, corner_radius=10)
        card2.pack(pady=4, padx=20, fill="x")
        ctk.CTkLabel(card2, text="Translation", text_color="gray",
                     font=ctk.CTkFont(size=12, weight="bold")).pack(pady=(8, 0))
        self.translation_val = ctk.CTkLabel(
            card2, text="-", text_color=BLUE, font=ctk.CTkFont(size=20, weight="bold"))
        self.translation_val.pack(pady=(0, 8))

        self.history_label = ctk.CTkLabel(right, text="", text_color="gray",
                                          wraplength=260, font=ctk.CTkFont(size=12))
        self.history_label.pack(pady=4)

        ctk.CTkButton(right, text="Exit App", fg_color="transparent", border_width=1,
                      text_color="white", command=self.on_closing).pack(
            side="bottom", pady=15, padx=20, fill="x")

    # -----------------------------------------------------------------
    # helpers
    # -----------------------------------------------------------------
    def set_status(self, text, color="gray"):
        if text != self.last_status:
            self.status_label.configure(text=text, text_color=color)
            self.last_status = text

    def new_stabilizer(self):
        self.stab = SignStabilizer(threshold=self.threshold, votes_needed=self.votes)
        self.live = None

    def get_model(self, name):
        if name not in self.models:
            self.set_status(f"Loading {SHOW_NAME[name]} ...", BLUE)
            self.update_idletasks()
            loaded = core.load_models([name])
            core.warm_up(loaded)
            self.models[name] = loaded[name]
        return self.models[name]

    # -----------------------------------------------------------------
    # controls
    # -----------------------------------------------------------------
    def on_model_change(self, choice):
        self.model_name = NAME_FROM_SHOW[choice]
        if self.running:
            try:
                self.model = self.get_model(self.model_name)
            except Exception as error:
                self.set_status(f"Could not load model: {error}", RED)
                return
            self.new_stabilizer()
            self.clear_output()
            self.set_status(f"{choice} ready", GREEN)

    def on_threshold(self, value):
        self.threshold = float(value)
        self.stab.threshold = self.threshold
        self.threshold_label.configure(text=f"Minimum confidence: {int(self.threshold)}%")

    def on_votes(self, value):
        self.votes = int(value)
        self.stab.votes_needed = self.votes

    def clear_output(self):
        self.history = []
        self.gesture_val.configure(text="-")
        self.conf_val.configure(text="")
        self.translation_val.configure(text="-")
        self.history_label.configure(text="")
        self.candidate_label.configure(text="")
        self.live = None

    def start_camera(self):
        if self.running:
            return
        try:
            self.model = self.get_model(self.model_name)
        except Exception as error:
            self.set_status(f"Could not load model: {error}", RED)
            return
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            self.set_status("Could not open the webcam", RED)
            return
        self.cap = cap
        self.running = True
        self.new_stabilizer()
        self.set_status("Show your hands", GREEN)
        self.update_frame()

    def stop_camera(self):
        self.running = False
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        self.set_status("Camera stopped", RED)

    # -----------------------------------------------------------------
    # confirmed sign -> translation + speech (background thread)
    # -----------------------------------------------------------------
    def on_confirmed(self, label, conf, ms):
        self.gesture_val.configure(text=label)
        self.conf_val.configure(text=f"Confidence {conf:.1f}%   |   {ms:.1f} ms")
        self.history.append(label)
        self.history_label.configure(text="Recent: " + " > ".join(self.history[-6:]))
        if self.translator is None:
            self.translation_val.configure(text=label)
            return
        lang = self.lang_dropdown.get()
        speak = bool(self.speak_var.get())
        threading.Thread(target=self.translate_worker,
                         args=(label, lang, speak), daemon=True).start()

    def translate_worker(self, label, lang, speak):
        try:
            text = self.translator.translate_text(label, lang)
            self.results.put(("text", text))
            if speak:
                with self.speech_lock:
                    self.translator.speak(text, lang)
        except Exception as error:
            self.results.put(("error", f"{label}: {error}"))

    def drain_results(self):
        while True:
            try:
                kind, value = self.results.get_nowait()
            except queue.Empty:
                return
            if kind == "text":
                self.translation_val.configure(text=value)
            else:
                self.translation_val.configure(text="(translation failed)")
                print("Translator error:", value)

    # -----------------------------------------------------------------
    # main camera loop
    # -----------------------------------------------------------------
    def update_frame(self):
        if not self.running:
            return

        ok, frame = self.cap.read()
        if ok:
            frame = cv2.flip(frame, 1)      # same mirror as the training data
            results = self.hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            landmarks = results.multi_hand_landmarks or []
            for hl in landmarks:
                draw_colourful_landmarks(frame, hl, self.connections)

            features = core.extract_features(results) if landmarks else None
            now = time.monotonic()
            try:
                if self.stab.add(features, now):
                    label, conf, ms, _ = core.predict(
                        self.model, self.stab.window(), self.mean, self.std, self.classes)
                    self.live = (label, conf)
                    if self.stab.update(label, conf, now):
                        self.on_confirmed(label, conf, ms)
            except Exception as error:
                self.set_status(f"Prediction error: {error}", RED)

            self.refresh_status(len(landmarks), now)
            self.drain_results()
            self.show_frame(frame)

        self.after(10, self.update_frame)

    def refresh_status(self, hand_count, now):
        n = len(self.stab.buffer)
        if self.stab.in_cooldown(now):
            self.set_status("Sign recognised - get ready for the next one", GREEN)
        elif hand_count == 0 and n == 0:
            self.set_status("Show your hands", "gray")
        elif n < self.stab.seq_len:
            self.set_status(f"Collecting frames: {n}/{self.stab.seq_len}", BLUE)
        else:
            self.set_status("Analysing...", GREEN)

        if self.live is not None:
            label, conf = self.live
            if conf >= self.threshold:
                self.candidate_label.configure(text=f"Latest prediction: {label} ({conf:.0f}%)")
            else:
                self.candidate_label.configure(text="Latest prediction: Uncertain")

    def show_frame(self, frame):
        img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        ctk_img = ctk.CTkImage(light_image=img, dark_image=img, size=(640, 480))
        self.camera_label.configure(image=ctk_img)
        self.camera_label.image = ctk_img

    def on_closing(self):
        self.running = False
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        try:
            self.hands.close()
        except Exception:
            pass
        self.destroy()


if __name__ == "__main__":
    app = ISLApp()
    app.mainloop()
