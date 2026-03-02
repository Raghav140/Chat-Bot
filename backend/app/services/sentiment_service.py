"""
Sentiment analysis using pre-trained DistilBERT model.
"""

from typing import Tuple

from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch

from app.config import get_settings
from app.utils.logger import get_logger

logger = get_logger(__name__)


class SentimentService:
    """Sentiment analysis using DistilBERT fine-tuned on SST-2."""

    def __init__(self):
        self.model = None
        self.tokenizer = None
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._loaded = False

    def load_model(self) -> None:
        """Load the sentiment model at startup."""
        settings = get_settings()
        try:
            logger.info(
                f"Loading sentiment model: {settings.sentiment_model} "
                f"on device: {self.device.type}"
            )
            self.tokenizer = AutoTokenizer.from_pretrained(settings.sentiment_model)
            self.model = AutoModelForSequenceClassification.from_pretrained(
                settings.sentiment_model
            )
            self.model = self.model.to(self.device)
            self.model.eval()
            self._loaded = True
            logger.info("Sentiment model loaded successfully")
        except Exception as e:
            logger.error(f"Failed to load sentiment model: {e}")
            raise

    def analyze(self, text: str) -> Tuple[str, float]:
        """
        Analyze sentiment of input text.

        Args:
            text: Text to analyze

        Returns:
            Tuple of (sentiment_label, confidence_score)
        """
        if not self._loaded:
            raise RuntimeError("Sentiment model not loaded")

        inputs = self.tokenizer(
            text[:512],  # Truncate for model limit
            return_tensors="pt",
            truncation=True,
            padding=True,
        ).to(self.device)

        with torch.no_grad():
            outputs = self.model(**inputs)
            probs = torch.softmax(outputs.logits, dim=-1)
            pred_idx = torch.argmax(probs, dim=-1).item()
            confidence = probs[0][pred_idx].item()

        labels = ["negative", "positive"]
        label = labels[pred_idx] if pred_idx < len(labels) else "neutral"
        return label, confidence

    @property
    def is_loaded(self) -> bool:
        """Check if model is loaded."""
        return self._loaded
