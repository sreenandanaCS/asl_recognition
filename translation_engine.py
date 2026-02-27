"""
Translation Engine
Converts a stream of per-frame gesture predictions into stable words,
then builds a growing sentence.

Algorithm:
  1. Smooth predictions over the last N frames (majority vote).
  2. A prediction must be stable for `hold_time` seconds before it is
     committed to the sentence (avoids spurious one-frame flashes).
  3. Duplicate adjacent words are suppressed (e.g. "HELLO HELLO" → "HELLO").
  4. "_" in labels is converted to spaces ("I_LOVE_YOU" → "I LOVE YOU").
"""

import time
from collections import deque, Counter
from typing import Optional, List, Tuple


class TranslationEngine:

    def __init__(
        self,
        hold_time: float = 1.5,
        smooth_n: int = 15,
        max_sentence: int = 30,
    ):
        self._hold_time = hold_time
        self._smooth_n = smooth_n
        self._max_sentence = max_sentence

        self._prediction_history: deque = deque(maxlen=smooth_n)
        self._current_stable: Optional[str] = None
        self._stable_since: float = 0.0
        self._last_committed: Optional[str] = None
        self._sentence: List[str] = []

        # Exposed read-only state
        self.current_word: str = ""

    # ── Public ───────────────────────────────────────────────────────────────

    def update(
        self,
        prediction: Optional[str],
        confidence: float,
        threshold: float,
    ) -> Tuple[str, List[str]]:
        """
        Feed one frame's prediction into the engine.

        Returns
        -------
        committed_word : the word just committed (empty string if nothing new)
        sentence       : the full sentence so far (list of words)
        """
        now = time.monotonic()
        committed = ""

        # Only count confident predictions
        vote = prediction if (prediction and confidence >= threshold) else None
        self._prediction_history.append(vote)

        # Majority vote
        smoothed = self._majority_vote()

        if smoothed != self._current_stable:
            self._current_stable = smoothed
            self._stable_since = now

        # Hold-time check → commit
        if (
            self._current_stable
            and (now - self._stable_since) >= self._hold_time
            and self._current_stable != self._last_committed
        ):
            word = self._format(self._current_stable)
            self._sentence.append(word)
            if len(self._sentence) > self._max_sentence:
                self._sentence.pop(0)
            self._last_committed = self._current_stable
            self._stable_since = now  # reset so it doesn't keep re-committing
            committed = word

        self.current_word = self._format(self._current_stable) if self._current_stable else ""
        return committed, list(self._sentence)

    def clear(self):
        self._sentence.clear()
        self._prediction_history.clear()
        self._current_stable = None
        self._last_committed = None
        self.current_word = ""

    # ── Private ──────────────────────────────────────────────────────────────

    def _majority_vote(self) -> Optional[str]:
        votes = [v for v in self._prediction_history if v is not None]
        if not votes:
            return None
        counter = Counter(votes)
        top, count = counter.most_common(1)[0]
        # Require at least 40% agreement
        if count / len(self._prediction_history) >= 0.4:
            return top
        return None

    @staticmethod
    def _format(label: Optional[str]) -> str:
        if not label:
            return ""
        return label.replace("_", " ")
