import os
import threading
from googletrans import Translator
from gtts import gTTS
import pygame


class SpeechTranslator:

    def __init__(self):
        self.translator = Translator()
        pygame.mixer.init()
        self.lang_codes = {
            "English": "en",
            "Malayalam": "ml",
            "Hindi": "hi",
            "Tamil": "ta",
            "Telugu": "te",
            "Kannada": "kn",
        }

    def translate_text(self, text, target_lang_name):
        code = self.lang_codes.get(target_lang_name, "en")
        if code == "en":
            return text

        try:
            translated = self.translator.translate(text, src="en", dest=code)
            return translated.text
        except Exception as e:
            print(f"Translation Error: {e}")
            return text

    def speak(self, text, target_lang_name):
        """Runs TTS in a separate thread so GUI doesn't freeze."""
        threading.Thread(
            target=self._speak_thread,
            args=(text, target_lang_name),
            daemon=True,
        ).start()

    def _speak_thread(self, text, target_lang_name):
        code = self.lang_codes.get(target_lang_name, "en")
        try:
            tts = gTTS(text=text, lang=code, slow=False)
            filename = "temp_speech.mp3"
            tts.save(filename)

            pygame.mixer.music.load(filename)
            pygame.mixer.music.play()

            while pygame.mixer.music.get_busy():
                pygame.time.Clock().tick(10)

            pygame.mixer.music.unload()
            if os.path.exists(filename):
                os.remove(filename)
        except Exception as e:
            print(f"TTS Error: {e}")