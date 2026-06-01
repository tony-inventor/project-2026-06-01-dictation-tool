"""
Dictation App using OpenAI Whisper  (Windows 10 compatible)
============================================================
Press F12 to start/stop dictation.
Transcribed text is pasted where your cursor is.

Requirements (install once):
    pip install openai-whisper sounddevice numpy pyperclip pynput keyboard
    # also needs ffmpeg on PATH:  https://ffmpeg.org/download.html
"""

from __future__ import annotations

import multiprocessing
import os
import tempfile
import threading
import time
import wave

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
HOTKEY = "f12"
MODEL_SIZE = "base"  # tiny | base | small | medium | large
LANGUAGE = "en"
SILENCE_THRESHOLD = 0.01  # RMS below this = silence
SILENCE_DURATION = 1.0  # seconds of silence before stopping
MAX_RECORD_SECONDS = 30  # hard upper limit


def _safe_print(msg: str) -> None:
    """Print without crashing on Windows consoles that don't support UTF-8."""
    try:
        print(msg)
    except UnicodeEncodeError:
        print(msg.encode("ascii", errors="replace").decode("ascii"))


# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------
class DictationApp:
    def __init__(self) -> None:
        self._is_listening = False
        self._lock = threading.Lock()
        self._model = None

    # ------------------------------------------------------------------
    # Model loading
    # ------------------------------------------------------------------
    def load_model(self) -> None:
        import whisper  # noqa: PLC0415

        _safe_print(f"[*] Loading Whisper model '{MODEL_SIZE}' ...")
        self._model = whisper.load_model(MODEL_SIZE)
        _safe_print(f"[OK] Model ready. Press {HOTKEY.upper()} to dictate.")

    # ------------------------------------------------------------------
    # Hotkey callback (runs in keyboard-listener thread)
    # ------------------------------------------------------------------
    def toggle_listening(self) -> None:
        with self._lock:
            if self._is_listening:
                return  # already recording — ignore extra presses
            self._is_listening = True

        thread = threading.Thread(target=self._listen_and_type, daemon=True)
        thread.start()

    # ------------------------------------------------------------------
    # Recording + transcription
    # ------------------------------------------------------------------
    def _listen_and_type(self) -> None:
        try:
            self._record_and_paste()
        finally:
            with self._lock:
                self._is_listening = False
            _safe_print(f"[*] Ready  (press {HOTKEY.upper()})")

    def _record_and_paste(self) -> None:
        import numpy as np  # noqa: PLC0415
        import sounddevice as sd  # noqa: PLC0415

        _safe_print("[*] Recording ... (speak now)")

        audio_chunks: list = []
        silence_start: float | None = None
        max_chunks = int(MAX_RECORD_SECONDS / 0.016)

        def callback(indata, frames, time_info, status):  # noqa: ARG001
            if status:
                _safe_print(f"    [stream] {status}")
            audio_chunks.append(indata.copy())

        with sd.InputStream(
            samplerate=16000,
            channels=1,
            dtype="float32",
            callback=callback,
        ):
            for _ in range(max_chunks):
                time.sleep(0.016)
                if not audio_chunks:
                    continue

                recent = np.concatenate(audio_chunks[-30:])
                is_silent = float(np.max(np.abs(recent))) < SILENCE_THRESHOLD

                if is_silent:
                    if silence_start is None:
                        silence_start = time.time()
                    elif time.time() - silence_start >= SILENCE_DURATION:
                        break
                else:
                    silence_start = None

        if not audio_chunks:
            _safe_print("[?] No audio detected.")
            return

        audio_data = np.concatenate(audio_chunks)
        self._transcribe_and_paste(audio_data)

    def _transcribe_and_paste(self, audio_data) -> None:
        import numpy as np  # noqa: PLC0415

        # --- Write WAV to a temp file (Windows-safe: close before re-opening) ---
        tmp_fd, tmp_path = tempfile.mkstemp(suffix=".wav")
        try:
            # Close the OS-level fd first so wave.open can open the same path
            os.close(tmp_fd)

            pcm = (audio_data * 32767).astype(np.int16)
            with wave.open(tmp_path, "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(16000)
                wf.writeframes(pcm.tobytes())

            _safe_print("[*] Processing ...")
            result = self._model.transcribe(tmp_path, language=LANGUAGE)
            text: str = result["text"].strip()

        except Exception as exc:
            _safe_print(f"[!] Error during transcription: {exc}")
            return
        finally:
            # Give Whisper a moment to release any handle, then delete
            time.sleep(0.1)
            try:
                os.unlink(tmp_path)
            except OSError:
                pass  # will be cleaned up by the OS on reboot at worst

        if not text:
            _safe_print("[?] Could not understand speech.")
            return

        _safe_print(f"[+] Recognized: {text}")
        self._paste_text(text)

    # ------------------------------------------------------------------
    # Paste text at current cursor position
    # ------------------------------------------------------------------
    @staticmethod
    def _paste_text(text: str) -> None:
        """
        Copy text to clipboard then send Ctrl+V.
        Uses pynput for the keystroke — more reliable on Windows 10
        than keyboard.send() which can conflict with UAC / elevated windows.
        """
        import pyperclip  # noqa: PLC0415
        from pynput.keyboard import Controller, Key  # noqa: PLC0415

        pyperclip.copy(text)
        time.sleep(0.05)  # small delay so the clipboard is ready

        kb = Controller()
        kb.press(Key.ctrl)
        kb.press("v")
        kb.release("v")
        kb.release(Key.ctrl)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def main() -> None:
    # Required on Windows when Whisper spawns worker processes
    multiprocessing.freeze_support()

    app = DictationApp()
    app.load_model()

    import keyboard as kb  # noqa: PLC0415

    _safe_print("=" * 42)
    _safe_print("  Whisper Dictation App  (Windows 10)")
    _safe_print(f"  Model : {MODEL_SIZE}")
    _safe_print(f"  Hotkey: {HOTKEY.upper()}")
    _safe_print("  Ctrl+C to quit")
    _safe_print("=" * 42)

    kb.add_hotkey(HOTKEY, app.toggle_listening)

    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        _safe_print("\n[*] Bye!")


if __name__ == "__main__":
    main()
