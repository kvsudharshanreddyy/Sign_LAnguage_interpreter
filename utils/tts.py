"""
Text-to-Speech wrapper using pyttsx3.

Speech runs in a background thread so it never blocks the Streamlit event loop.
"""

import logging
import threading
from typing import Optional

import pyttsx3

import config

logger = logging.getLogger(__name__)


class TextToSpeech:
    """Non-blocking text-to-speech engine.

    The engine is created inside the worker thread (pyttsx3 requires
    ``init`` and ``runAndWait`` to happen on the same thread on most
    platforms).

    Parameters
    ----------
    rate : int
        Speech rate in words per minute.
    volume : float
        Output volume (0.0 – 1.0).
    """

    def __init__(
        self,
        rate: int = config.TTS_RATE,
        volume: float = config.TTS_VOLUME,
    ):
        self._rate = rate
        self._volume = volume
        self._thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        logger.info("TextToSpeech initialised (rate=%d, volume=%.1f).", rate, volume)

    @property
    def is_speaking(self) -> bool:
        """Return ``True`` if the TTS thread is still running."""
        return self._thread is not None and self._thread.is_alive()

    def speak(self, text: str) -> None:
        """Speak *text* in a background thread.

        If speech is already in progress, stop it first.
        """
        if not text or not text.strip():
            logger.debug("speak() called with empty text — ignored.")
            return

        self.stop()
        self._stop_event.clear()

        self._thread = threading.Thread(
            target=self._worker,
            args=(text,),
            daemon=True,
        )
        self._thread.start()
        logger.info("Speaking: %s", text[:60])

    def _worker(self, text: str) -> None:
        """Internal worker — creates engine, speaks, then exits."""
        try:
            engine = pyttsx3.init()
            engine.setProperty("rate", self._rate)
            engine.setProperty("volume", self._volume)
            engine.say(text)
            engine.runAndWait()
            engine.stop()
        except Exception as exc:
            logger.error("TTS error: %s", exc)

    def stop(self) -> None:
        """Request the current speech to stop.

        pyttsx3 does not support graceful mid-utterance cancellation on all
        platforms, so we simply let the daemon thread finish naturally if
        it cannot be interrupted.
        """
        self._stop_event.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=0.5)
        logger.debug("TTS stop requested.")
