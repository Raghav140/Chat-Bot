"""
Local LLM service using Hugging Face Flan-T5.
Optimized for CPU inference with configurable token limits.
"""

import time
from typing import Optional

from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import torch

from app.config import get_settings
from app.utils.logger import get_logger

logger = get_logger(__name__)


class LLMService:
    """
    Manages the local Flan-T5 model for text generation.
    Loaded at startup, optimized for CPU.
    """

    def __init__(self):
        self.model = None
        self.tokenizer = None
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._loaded = False

    def load_model(self) -> None:
        """Load the Flan-T5 model and tokenizer at startup. Downloads automatically on first run."""
        settings = get_settings()
        try:
            logger.info(
                f"Loading LLM: {settings.llm_model} "
                f"on device: {self.device.type} (local inference)"
            )
            # from_pretrained downloads from Hugging Face Hub - no API key needed for public models
            self.tokenizer = AutoTokenizer.from_pretrained(settings.llm_model)
            self.model = AutoModelForSeq2SeqLM.from_pretrained(settings.llm_model)
            # Move to GPU if available, otherwise CPU
            self.model = self.model.to(self.device)
            self.model.eval()
            self._loaded = True
            logger.info("LLM loaded successfully")
        except Exception as e:
            logger.error(f"Failed to load LLM: {e}")
            raise

    def generate(
        self,
        prompt: str,
        max_new_tokens: Optional[int] = None,
        min_new_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
    ) -> tuple[str, float]:
        """
        Generate response from the model.

        Args:
            prompt: Input prompt for the model
            max_new_tokens: Maximum tokens to generate
            min_new_tokens: Minimum tokens to generate
            temperature: Sampling temperature (0-1)

        Returns:
            Tuple of (generated_text, response_time_ms)
        """
        if not self._loaded:
            raise RuntimeError("LLM not loaded")

        settings = get_settings()
        max_tokens = max_new_tokens or settings.max_new_tokens
        min_tokens = min_new_tokens or settings.min_new_tokens
        temp = temperature if temperature is not None else settings.temperature

        # System-level behavior prompt (conversation style)
        system_prompt = """
You are an intelligent AI assistant.
You are helpful, polite, logical, and professional.
You do NOT pretend to have personal preferences.
You do NOT say you like or dislike things.
You provide neutral, informative responses.
You answer clearly and concisely.
""".strip()

        # For now, treat the incoming prompt as the latest user message
        # ChatService already injects any conversation history into the prompt.
        chat_context = f"{system_prompt}\n\nUser: {prompt}\nAssistant:"

        start = time.perf_counter()
        try:
            inputs = self.tokenizer(
                chat_context,
                return_tensors="pt",
                truncation=True,
                max_length=512,
            ).to(self.device)

            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=max_tokens,
                    min_new_tokens=min_tokens,
                    temperature=temp,
                    top_p=0.9,
                    do_sample=True,
                    pad_token_id=self.tokenizer.pad_token_id
                    or self.tokenizer.eos_token_id,
                )

            decoded = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
            # Extract only the assistant part if the model echoes the prompt
            if "Assistant:" in decoded:
                response_text = decoded.split("Assistant:", maxsplit=1)[-1]
            else:
                response_text = decoded

            response_text = response_text.strip()
            elapsed_ms = (time.perf_counter() - start) * 1000
            logger.debug(f"Generated in {elapsed_ms:.2f}ms")
            return response_text, elapsed_ms
        except Exception as e:
            elapsed_ms = (time.perf_counter() - start) * 1000
            logger.error(f"Generation failed: {e}")
            raise

    @property
    def is_loaded(self) -> bool:
        """Check if model is loaded."""
        return self._loaded
