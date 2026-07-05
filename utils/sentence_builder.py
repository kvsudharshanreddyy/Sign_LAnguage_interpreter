"""
Sentence builder with undo history.

Accumulates predicted letters into a sentence string and exposes
space / delete / undo / clear operations.
"""

import logging
from collections import deque

import config

logger = logging.getLogger(__name__)


class SentenceBuilder:
    """Maintains the current sentence and a bounded undo history.

    Parameters
    ----------
    duplicate_cooldown : int
        Minimum number of ``add_letter`` calls that must pass before the
        same letter can be appended again.  Prevents "AAAA" from becoming
        "AAAA" in the sentence when the user holds a sign.
    max_history : int
        Maximum number of undo snapshots to keep.
    """

    def __init__(
        self,
        duplicate_cooldown: int = config.DUPLICATE_COOLDOWN_FRAMES,
        max_history: int = 50,
    ):
        self._sentence: list[str] = []
        self._history: deque[list[str]] = deque(maxlen=max_history)
        self._duplicate_cooldown = duplicate_cooldown
        self._last_letter: str = ""
        self._cooldown_counter: int = 0

    def _push_snapshot(self) -> None:
        """Save a copy of the current sentence for undo."""
        self._history.append(list(self._sentence))

    def add_letter(self, letter: str) -> bool:
        """Append a letter if the duplicate cooldown has elapsed.

        Special tokens ``"del"``, ``"nothing"``, and ``"space"`` are handled
        separately — ``del`` triggers :meth:`delete_last`, ``space`` triggers
        :meth:`add_space`, and ``nothing`` is silently ignored.

        Returns
        -------
        bool
            ``True`` if the letter was actually appended.
        """
        if letter == "nothing":
            return False

        if letter == "del":
            self.delete_last()
            return True

        if letter == "space":
            self.add_space()
            return True

        self._cooldown_counter += 1

        if letter == self._last_letter and self._cooldown_counter < self._duplicate_cooldown:
            return False

        self._push_snapshot()
        self._sentence.append(letter)
        self._last_letter = letter
        self._cooldown_counter = 0
        logger.debug("Letter appended: %s → %s", letter, self.get_sentence())
        return True

    def add_space(self) -> None:
        """Append a space (prevents consecutive spaces)."""
        if self._sentence and self._sentence[-1] != " ":
            self._push_snapshot()
            self._sentence.append(" ")
            self._last_letter = " "
            self._cooldown_counter = 0

    def delete_last(self) -> None:
        """Remove the last character (letter or space)."""
        if self._sentence:
            self._push_snapshot()
            self._sentence.pop()
            self._last_letter = self._sentence[-1] if self._sentence else ""
            self._cooldown_counter = 0

    def undo(self) -> None:
        """Restore the previous sentence state."""
        if self._history:
            self._sentence = self._history.pop()
            self._last_letter = self._sentence[-1] if self._sentence else ""
            self._cooldown_counter = 0
            logger.debug("Undo → %s", self.get_sentence())

    def clear(self) -> None:
        """Erase the entire sentence (pushes snapshot first)."""
        if self._sentence:
            self._push_snapshot()
        self._sentence.clear()
        self._last_letter = ""
        self._cooldown_counter = 0
        logger.debug("Sentence cleared.")

    def get_sentence(self) -> str:
        """Return the sentence as a single string."""
        return "".join(self._sentence)

    def get_letters(self) -> list[str]:
        """Return the raw list of characters / spaces."""
        return list(self._sentence)

    def reset_cooldown(self) -> None:
        """Externally reset the duplicate-letter cooldown counter."""
        self._cooldown_counter = self._duplicate_cooldown

    @property
    def length(self) -> int:
        return len(self._sentence)

    @property
    def can_undo(self) -> bool:
        return len(self._history) > 0
