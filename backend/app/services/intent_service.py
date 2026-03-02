"""
Simple rule-based intent classifier.
Supports: Greeting, Question, Technical, Casual.
"""

import re
from typing import Tuple

from app.utils.logger import get_logger

logger = get_logger(__name__)

# Intent patterns (keywords and regex)
GREETING_PATTERNS = [
    r"^(hi|hello|hey|howdy|greetings|good morning|good afternoon|good evening)\b",
    r"\b(hi there|hello there)\b",
    r"^(what'?s up|sup|yo)\b",
]

QUESTION_PATTERNS = [
    r"\?$",  # Ends with question mark
    r"\b(what|why|how|when|where|who|which|can|could|would|should|is|are|do|does)\b",
    r"\b(explain|tell me|describe|define)\b",
]

TECHNICAL_PATTERNS = [
    r"\b(api|model|algorithm|machine learning|ml|ai|neural|transformers|embedding)\b",
    r"\b(python|tensorflow|pytorch|hugging face|nlp|vector)\b",
    r"\b(code|function|class|import|pip install)\b",
    r"\b(training|inference|fine.?tuning)\b",
]

CASUAL_PATTERNS = [
    r"\b(thanks|thank you|ok|okay|cool|nice|great|awesome)\b",
    r"\b(bye|goodbye|see you|later)\b",
    r"\b(lol|lmao|haha|funny)\b",
]


class IntentService:
    """Rule-based intent classification with confidence scoring."""

    def __init__(self):
        self.greeting_re = [re.compile(p, re.I) for p in GREETING_PATTERNS]
        self.question_re = [re.compile(p, re.I) for p in QUESTION_PATTERNS]
        self.technical_re = [re.compile(p, re.I) for p in TECHNICAL_PATTERNS]
        self.casual_re = [re.compile(p, re.I) for p in CASUAL_PATTERNS]

    def classify(self, text: str) -> Tuple[str, float]:
        """
        Classify intent of input text.

        Args:
            text: Text to classify

        Returns:
            Tuple of (intent_label, confidence)
        """
        text = text.strip()
        if not text:
            return "casual", 0.5

        scores = {"greeting": 0.0, "question": 0.0, "technical": 0.0, "casual": 0.0}

        # Greeting check (high priority for short messages)
        for pattern in self.greeting_re:
            if pattern.search(text):
                scores["greeting"] += 0.4
                break

        # Question check
        for pattern in self.question_re:
            if pattern.search(text):
                scores["question"] += 0.35
                break

        # Technical check
        for pattern in self.technical_re:
            if pattern.search(text):
                scores["technical"] += 0.4
                break

        # Casual check
        for pattern in self.casual_re:
            if pattern.search(text):
                scores["casual"] += 0.3
                break

        # Default to question if ends with ?
        if text.endswith("?"):
            scores["question"] += 0.2

        # Get best intent
        best_intent = max(scores, key=scores.get)
        best_score = scores[best_intent]

        # Normalize confidence to [0.5, 1.0]
        confidence = min(1.0, 0.5 + best_score) if best_score > 0 else 0.5
        return best_intent, confidence
