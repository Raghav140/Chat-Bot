"""
Chat orchestration service.
Combines LLM, embeddings, sentiment, intent, and conversation memory.
Upgraded with structured ChatGPT-style prompting.
"""

from typing import List, Tuple

from app.config import get_settings
from app.embeddings import EmbeddingStore
from app.services.llm_service import LLMService
from app.services.sentiment_service import SentimentService
from app.services.intent_service import IntentService
from app.utils.metrics import record_request
from app.utils.logger import get_logger

logger = get_logger(__name__)


class ChatService:
    """
    Orchestrates the full chat pipeline:
    - Semantic search for relevant context
    - Conversation memory window
    - Structured system prompt
    - LLM generation
    - Sentiment and intent detection
    """

    def __init__(
        self,
        llm: LLMService,
        embedding_store: EmbeddingStore,
        sentiment: SentimentService,
        intent: IntentService,
    ):
        self.llm = llm
        self.embedding_store = embedding_store
        self.sentiment = sentiment
        self.intent = intent
        self.conversation_history: List[Tuple[str, str]] = []
        self.settings = get_settings()

    def _build_prompt(self, user_message: str) -> str:
        """
        Build structured ChatGPT-style prompt.
        """

        # 🔥 System instruction (controls behavior strongly)
        system_prompt = """
You are an intelligent AI assistant.

Rules:
- You are helpful, polite, logical, and professional.
- You do NOT pretend to have personal preferences.
- You do NOT say you like or dislike things.
- You do NOT roleplay.
- If asked about opinions, respond neutrally and informatively.
- Keep answers clear and concise.
"""

        # 🔍 Semantic search context (FAISS)
        relevant = self.embedding_store.search(
            user_message,
            k=3,
            threshold=self.settings.faiss_similarity_threshold,
        )

        context_parts = []

        # Add semantic memory
        for text, _ in relevant[:2]:
            context_parts.append(f"Relevant context: {text}")

        # 🧠 Add conversation memory window
        window = self.conversation_history[-self.settings.memory_window_size :]
        for user, bot in window:
            context_parts.append(f"User: {user}")
            context_parts.append(f"Assistant: {bot}")

        conversation_context = "\n".join(context_parts)

        if not conversation_context:
            conversation_context = "No previous context."

        # Final structured prompt
        prompt = f"""{system_prompt}

Conversation so far:
{conversation_context}

User: {user_message}
Assistant:"""

        return prompt

    def chat(self, message: str) -> dict:
        """
        Process user message and return full response with metadata.
        """

        # 🎯 Sentiment & Intent
        sentiment_label, sentiment_score = self.sentiment.analyze(message)
        intent_label, intent_confidence = self.intent.classify(message)

        # 🧠 Build structured prompt
        prompt = self._build_prompt(message)

        # 🤖 Generate response
        response_text, response_time_ms = self.llm.generate(prompt)

        # ✂ Clean unwanted prefix if model repeats prompt
        if "Assistant:" in response_text:
            response_text = response_text.split("Assistant:")[-1].strip()

        # 🧠 Update memory
        self.conversation_history.append((message, response_text))

        # Limit memory window size
        if len(self.conversation_history) > self.settings.memory_window_size:
            self.conversation_history = self.conversation_history[
                -self.settings.memory_window_size :
            ]

        # 🔍 Store embeddings
        self.embedding_store.add(f"User: {message}")
        self.embedding_store.add(f"Assistant: {response_text}")

        # 📊 Metrics
        record_request(response_time_ms)

        return {
            "response": response_text,
            "response_time_ms": round(response_time_ms, 2),
            "sentiment": sentiment_label,
            "intent": intent_label,
        }

    def clear_history(self) -> None:
        """Clear conversation history and embedding store."""
        self.conversation_history.clear()
        self.embedding_store.clear()
        logger.info("Chat history cleared")