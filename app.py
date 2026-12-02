from collections import deque
import cv2
import customtkinter as ctk
import numpy as np
from PIL import Image, ImageTk

from camera import Camera
from detector import GestureDetector
from translator import SpeechTranslator

ctk.set_appearance_mode("Dark")
ctk.set_default_color_theme("blue")


class ISLApp(ctk.CTk):

    def __init__(self):
        super().__init__()

        self.camera = Camera()
        self.detector = GestureDetector()
        self.translator = SpeechTranslator()

        self.running = False
        self.sequence = deque(maxlen=30)
        self.last_predicted_gesture = None

        self.title("Indian Sign Language Translator")
        self.geometry("1000x750")
        self.resizable(False, False)
        self.protocol("WM_DELETE_WINDOW", self.on_closing)

        # Layout
        self.grid_columnconfigure(0, weight=2)
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)

        # Left Container
        self.left_frame = ctk.CTkFrame(self, corner_radius=15)
        self.left_frame.grid(
            row=0, column=0, padx=20, pady=20, sticky="nsew"
        )

        self.title_label = ctk.CTkLabel(
            self.left_frame,
            text="ISL Translator",
            font=ctk.CTkFont(size=24, weight="bold"),
        )
        self.title_label.pack(pady=10)

        self.camera_label = ctk.CTkLabel(
            self.left_frame,
            text="",
            width=640,
            height=480,
            fg_color="black",
            corner_radius=10,
        )
        self.camera_label.pack(padx=10, pady=10)

        self.status_label = ctk.CTkLabel(
            self.left_frame,
            text="Status: Press Start to Begin",
            font=ctk.CTkFont(size=14, slant="italic"),
            text_color="gray",
        )
        self.status_label.pack(pady=5)

        # Right Container
        self.right_frame = ctk.CTkFrame(self, corner_radius=15)
        self.right_frame.grid(
            row=0, column=1, padx=(0, 20), pady=20, sticky="nsew"
        )

        self.controls_label = ctk.CTkLabel(
            self.right_frame,
            text="Control Panel",
            font=ctk.CTkFont(size=18, weight="bold"),
        )
        self.controls_label.pack(pady=(15, 5))

        self.lang_dropdown = ctk.CTkOptionMenu(
            self.right_frame,
            values=[
                "English",
                "Malayalam",
                "Hindi",
                "Tamil",
                "Telugu",
                "Kannada",
            ],
        )
        self.lang_dropdown.set("English")
        self.lang_dropdown.pack(pady=10, padx=20, fill="x")

        self.start_button = ctk.CTkButton(
            self.right_frame,
            text="▶ Start Camera",
            fg_color="#2FA572",
            hover_color="#1E7A52",
            height=40,
            command=self.start_camera,
        )
        self.start_button.pack(pady=10, padx=20, fill="x")

        self.stop_button = ctk.CTkButton(
            self.right_frame,
            text="⏹ Stop Camera",
            fg_color="#D32F2F",
            hover_color="#9A0007",
            height=40,
            command=self.stop_camera,
        )
        self.stop_button.pack(pady=10, padx=20, fill="x")

        # Cards
        self.gesture_card = ctk.CTkFrame(self.right_frame, corner_radius=10)
        self.gesture_card.pack(pady=15, padx=20, fill="x")

        ctk.CTkLabel(
            self.gesture_card,
            text="Detected Gesture",
            font=ctk.CTkFont(size=12, weight="bold"),
            text_color="gray",
        ).pack(pady=(10, 0))
        self.gesture_val = ctk.CTkLabel(
            self.gesture_card,
            text="None",
            font=ctk.CTkFont(size=20, weight="bold"),
        )
        self.gesture_val.pack(pady=(0, 10))

        self.translation_card = ctk.CTkFrame(
            self.right_frame, corner_radius=10
        )
        self.translation_card.pack(pady=10, padx=20, fill="x")

        ctk.CTkLabel(
            self.translation_card,
            text="Translation",
            font=ctk.CTkFont(size=12, weight="bold"),
            text_color="gray",
        ).pack(pady=(10, 0))
        self.translation_val = ctk.CTkLabel(
            self.translation_card,
            text="None",
            font=ctk.CTkFont(size=20, weight="bold"),
            text_color="#4FC3F7",
        )
        self.translation_val.pack(pady=(0, 10))

        self.exit_button = ctk.CTkButton(
            self.right_frame,
            text="Exit App",
            fg_color="transparent",
            border_width=1,
            text_color="white",
            command=self.on_closing,
        )
        self.exit_button.pack(side="bottom", pady=20, padx=20, fill="x")

    def start_camera(self):
        if not self.running:
            self.camera.start()
            self.running = True
            self.sequence.clear()
            self.last_predicted_gesture = None
            self.status_label.configure(
                text="Status: Live Tracking Active", text_color="#2FA572"
            )
            self.update_frame()

    def stop_camera(self):
        self.running = False
        self.camera.stop()
        self.status_label.configure(
            text="Status: Camera Stopped", text_color="#D32F2F"
        )

    def update_frame(self):
        if not self.running:
            return

        frame = self.camera.read()

        if frame is not None:
            landmarks, frame, hand_detected = (
                self.detector.extract_landmarks(frame)
            )

            if hand_detected:
                self.sequence.append(landmarks)
                count = len(self.sequence)

                if count < 30:
                    self.status_label.configure(
                        text=f"Buffering frames... ({count}/30)",
                        text_color="#4FC3F7",
                    )
                else:
                    self.status_label.configure(
                        text="Status: Tracking Active",
                        text_color="#2FA572",
                    )

                    # Predict gesture on all 30 frames
                    gesture, confidence = self.detector.predict(
                        np.array(self.sequence)
                    )

                    # Directly update output display
                    self.gesture_val.configure(
                        text=f"{gesture} ({int(confidence*100)}%)"
                    )

                    if gesture != self.last_predicted_gesture:
                        self.last_predicted_gesture = gesture
                        target_lang = self.lang_dropdown.get()
                        translated_text = self.translator.translate_text(
                            gesture, target_lang
                        )
                        self.translation_val.configure(
                            text=translated_text
                        )
                        self.translator.speak(translated_text, target_lang)
            else:
                self.status_label.configure(
                    text="No hands detected", text_color="#D32F2F"
                )

            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(rgb_frame)
            ctk_img = ctk.CTkImage(
                light_image=pil_img, dark_image=pil_img, size=(640, 480)
            )

            self.camera_label.configure(image=ctk_img)
            self.camera_label.image = ctk_img

        self.after(10, self.update_frame)

    def on_closing(self):
        self.stop_camera()
        self.destroy()


if __name__ == "__main__":
    app = ISLApp()
    app.mainloop()