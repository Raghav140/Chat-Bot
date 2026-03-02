"""
FAISS-based vector store for semantic similarity search.
Stores conversation history embeddings for context retrieval.
"""

import numpy as np
from typing import List, Tuple, Optional
from sentence_transformers import SentenceTransformer
import faiss

from app.utils.logger import get_logger

logger = get_logger(__name__)


class EmbeddingStore:
    """
    Manages embeddings and FAISS index for semantic search over conversation history.
    """

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        """
        Initialize embedding model and FAISS index.

        Args:
            model_name: Sentence-Transformers model for embeddings
        """
        self.model_name = model_name
        self.model: Optional[SentenceTransformer] = None
        self.index: Optional[faiss.IndexFlatL2] = None
        self.texts: List[str] = []
        self.dimension: int = 384  # all-MiniLM-L6-v2 output dimension

    def load_model(self) -> None:
        """Load the sentence transformer model."""
        try:
            self.model = SentenceTransformer(self.model_name)
            self.dimension = self.model.get_sentence_embedding_dimension()
            self.index = faiss.IndexFlatL2(self.dimension)
            logger.info(f"Loaded embedding model: {self.model_name}, dim={self.dimension}")
        except Exception as e:
            logger.error(f"Failed to load embedding model: {e}")
            raise

    def add(self, text: str) -> None:
        """
        Add text to the store and update FAISS index.

        Args:
            text: Text to embed and store
        """
        if self.model is None or self.index is None:
            return
        embedding = self.model.encode([text], convert_to_numpy=True)
        self.index.add(embedding.astype(np.float32))
        self.texts.append(text)

    def search(
        self, query: str, k: int = 5, threshold: float = 0.5
    ) -> List[Tuple[str, float]]:
        """
        Perform semantic similarity search.

        Args:
            query: Query text
            k: Number of results to return
            threshold: Minimum similarity (1 - normalized_distance) to include

        Returns:
            List of (text, similarity_score) tuples
        """
        if self.model is None or self.index is None or len(self.texts) == 0:
            return []

        query_embedding = self.model.encode([query], convert_to_numpy=True).astype(
            np.float32
        )
        k = min(k, len(self.texts))
        distances, indices = self.index.search(query_embedding, k)

        results = []
        for dist, idx in zip(distances[0], indices[0]):
            if idx >= 0 and idx < len(self.texts):
                # Convert L2 distance to similarity (higher = more similar)
                # Using 1 / (1 + dist) for bounded similarity in [0, 1]
                similarity = 1.0 / (1.0 + float(dist))
                if similarity >= threshold:
                    results.append((self.texts[idx], similarity))
        return results

    def clear(self) -> None:
        """Clear all stored embeddings."""
        if self.dimension:
            self.index = faiss.IndexFlatL2(self.dimension)
        self.texts = []
        logger.info("Embedding store cleared")
