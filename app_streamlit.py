"""
app_streamlit.py
Browser app for ISL sign recognition.
Uses isl_core.py (same models, classes, normalization and features as the
rest of the project) and the same stability rules as recognizer.py.
Run with:  python -m streamlit run app_streamlit.py
"""

import json
import threading
import time
from collections import deque

import av
import cv2
import numpy as np
import streamlit as st
import streamlit.components.v1 as components
from streamlit_webrtc import VideoProcessorBase, WebRtcMode, webrtc_streamer

import isl_core as core

SHOW_NAME = {"LSTM": "LSTM", "GRU": "GRU", "1D_CNN": "1D-CNN", "CNN_LSTM": "CNN-LSTM"}
NAME_FROM_SHOW = {v: k for k, v in SHOW_NAME.items()}


# ---------------------------------------------------------------------
# Decision logic (no camera, no TensorFlow: easy to test)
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
# Video processor (runs in a background thread)
# ---------------------------------------------------------------------
class ISLProcessor(VideoProcessorBase):
    def __init__(self, model, classes, mean, std, threshold, votes):
        self.model = model
        self.classes = classes
        self.mean = mean
        self.std = std
        self.stab = SignStabilizer(threshold=threshold, votes_needed=votes)
        self.hands = core.create_hands()
        self.drawer = core.mp.solutions.drawing_utils
        self.connections = core.mp.solutions.hands.HAND_CONNECTIONS
        self.lock = threading.Lock()
        self.hand_count = 0
        self.live = None          # (label, confidence %, ms) of latest prediction
        self.confirmed = None     # (label, confidence %, ms) of last shown sign
        self.history = []
        self.error = None

    def set_settings(self, threshold, votes):
        self.stab.threshold = threshold
        self.stab.votes_needed = votes

    def recv(self, frame):
        image = frame.to_ndarray(format="bgr24")
        image = cv2.flip(image, 1)     # same mirror as the training data
        results = self.hands.process(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        landmarks = results.multi_hand_landmarks or []
        for hl in landmarks:
            self.drawer.draw_landmarks(image, hl, self.connections)

        features = core.extract_features(results) if landmarks else None
        now = time.monotonic()
        try:
            if self.stab.add(features, now):
                label, conf, ms, _ = core.predict(
                    self.model, self.stab.window(), self.mean, self.std, self.classes)
                with self.lock:
                    self.live = (label, conf, ms)
                if self.stab.update(label, conf, now):
                    with self.lock:
                        self.confirmed = (label, conf, ms)
                        self.history.append(label)
        except Exception as error:     # keep the camera running
            with self.lock:
                self.error = str(error)

        with self.lock:
            self.hand_count = len(landmarks)
            shown = self.confirmed

        cv2.rectangle(image, (8, 8), (420, 78), (25, 25, 25), -1)
        cv2.putText(image, f"Hands: {len(landmarks)}/2", (18, 36),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
        text = shown[0].upper() if shown else "..."
        cv2.putText(image, text, (18, 66),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, (90, 240, 150), 2)
        return av.VideoFrame.from_ndarray(image, format="bgr24")

    def snapshot(self):
        now = time.monotonic()
        with self.lock:
            n = len(self.stab.buffer)
            if self.stab.in_cooldown(now):
                status = "Sign recognised - get ready for the next one"
            elif self.hand_count == 0 and n == 0:
                status = "Show your hands"
            elif n < self.stab.seq_len:
                status = f"Collecting frames: {n}/{self.stab.seq_len}"
            else:
                status = "Analysing..."
            return {
                "live": self.live,
                "confirmed": self.confirmed,
                "history": list(self.history[-8:]),
                "status": status,
                "error": self.error,
            }

    def __del__(self):
        try:
            self.hands.close()
        except Exception:
            pass


# ---------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------
def missing_files():
    needed = [core.RESULT_DIR / "gesture_classes.npy",
              core.RESULT_DIR / "normalization.npz"]
    needed += [core.MODEL_DIR / f"{n}.keras" for n in core.MODEL_NAMES]
    return [p for p in needed if not p.is_file()]


@st.cache_resource(show_spinner="Loading the selected model...")
def load_selected(model_name):
    classes = core.load_classes()
    mean, std = core.load_normalization()
    models = core.load_models([model_name])
    core.warm_up(models)
    return models[model_name], classes, mean, std


def speak_button(text):
    phrase = json.dumps(str(text))
    components.html(f"""
<button id="speak" style="padding:10px 16px;border:0;border-radius:8px;
background:#2457d6;color:white;font-size:15px;cursor:pointer;">
Speak recognised word</button>
<script>
const phrase = {phrase};
document.getElementById("speak").onclick = () => {{
  if (!window.speechSynthesis) {{ alert("Speech is not available in this browser."); return; }}
  window.speechSynthesis.cancel();
  const u = new SpeechSynthesisUtterance(phrase);
  u.lang = "en-IN";
  window.speechSynthesis.speak(u);
}};
</script>""", height=56)


# ---------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------
st.set_page_config(page_title="ISL Sign Recognition", layout="wide")
st.title("Indian Sign Language Recognition")
st.caption("Two-hand sign recognition from the webcam. Prototype for demonstration.")
st.info(
    "The app recognises one trained sign at a time (10 signs). It shows a sign only "
    "when several predictions in a row agree and are confident. Otherwise it waits. "
    "Live accuracy is still being measured, so treat results as a demonstration."
)

missing = missing_files()
if missing:
    st.error("Some model files were not found:")
    for p in missing:
        st.code(str(p))
    st.stop()

with st.sidebar:
    st.header("Settings")
    shown_model = st.selectbox("Recognition model", list(NAME_FROM_SHOW.keys()), index=3)
    threshold = st.slider("Minimum confidence (%)", 70, 99, 90, 1)
    votes = st.slider("Matching predictions in a row", 2, 5, 3, 1)
    st.caption(
        "Confidence is not the same as accuracy: a model can be very sure and still "
        "wrong. Requiring several matching predictions in a row makes mistakes rarer, "
        "but not impossible. No model is marked as best here until live testing is finished."
    )

model_name = NAME_FROM_SHOW[shown_model]
try:
    model, classes, mean, std = load_selected(model_name)
except Exception as error:
    st.error(f"Could not load the model: {error}")
    st.stop()
st.success(f"{shown_model} loaded. Signs: {', '.join(classes)}")

camera_col, output_col = st.columns([1.5, 1])

with camera_col:
    st.subheader("Camera")
    st.caption("Close recognizer.py and evaluator.py first: only one program can use the webcam.")
    ctx = webrtc_streamer(
        key=f"isl-camera-{model_name}",
        mode=WebRtcMode.SENDRECV,
        rtc_configuration={"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]},
        media_stream_constraints={"video": True, "audio": False},
        video_processor_factory=lambda: ISLProcessor(
            model, classes, mean, std, float(threshold), int(votes)),
        async_processing=True,
    )

if ctx.video_processor is not None:
    ctx.video_processor.set_settings(float(threshold), int(votes))

with output_col:
    st.subheader("Recognised sign")

    @st.fragment(run_every=0.5)
    def live_panel():
        processor = ctx.video_processor
        if processor is None:
            st.warning("Click START under the camera.")
            return
        data = processor.snapshot()
        confirmed = data["confirmed"]
        big = confirmed[0] if confirmed else "-"
        st.markdown(
            f"""<div style="background:#edf2ff;color:#172554;border-radius:12px;
            padding:22px 12px;text-align:center;font-size:32px;font-weight:650;">
            {big}</div>""",
            unsafe_allow_html=True,
        )
        if confirmed:
            st.metric("Confidence", f"{confirmed[1]:.1f}%")
            st.metric("Inference time", f"{confirmed[2]:.1f} ms")
        st.caption(data["status"])
        live = data["live"]
        if live is not None:
            if live[1] >= float(threshold):
                st.caption(f"Latest prediction: {live[0]} ({live[1]:.0f}%)")
            else:
                st.caption("Latest prediction: Uncertain")
        if data["history"]:
            st.caption("Recent: " + " > ".join(data["history"]))
        if data["error"]:
            st.warning(f"Problem while predicting: {data['error']}")
        if confirmed:
            speak_button(confirmed[0])

    live_panel()

st.divider()
st.caption(
    "Not validated for use with other signers, cameras or lighting. Do not use it for "
    "important decisions without human confirmation."
)