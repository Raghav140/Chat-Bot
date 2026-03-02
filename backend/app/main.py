"""
AI/ML Chatbot - FastAPI Application Entry Point
Production-ready local chatbot with semantic search and sentiment analysis.
100% local inference - no external API calls.
"""

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import get_settings
from app.embeddings import EmbeddingStore
from app.services.llm_service import LLMService
from app.services.sentiment_service import SentimentService
from app.services.intent_service import IntentService
from app.services.chat_service import ChatService
from app.routes import chat, sentiment, classify, health
from app.routes.chat import set_chat_service
from app.routes.sentiment import set_sentiment_service
from app.routes.classify import set_intent_service
from app.utils.logger import get_logger

logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Lifespan context: load models at startup, cleanup at shutdown.
    """
    settings = get_settings()
    models_loaded = False

    try:
        logger.info("Loading ML models...")
        llm = LLMService()
        llm.load_model()

        embedding_store = EmbeddingStore(model_name=settings.embedding_model)
        embedding_store.load_model()

        sentiment_svc = SentimentService()
        sentiment_svc.load_model()

        intent_svc = IntentService()

        chat_svc = ChatService(
            llm=llm,
            embedding_store=embedding_store,
            sentiment=sentiment_svc,
            intent=intent_svc,
        )

        set_chat_service(chat_svc)
        set_sentiment_service(sentiment_svc)
        set_intent_service(intent_svc)

        app.state.models_loaded = True
        models_loaded = True
        logger.info("All models loaded successfully")
    except Exception as e:
        logger.error(f"Failed to load models: {e}")
        app.state.models_loaded = False

    yield

    # Shutdown
    logger.info("Shutting down...")


def create_app() -> FastAPI:
    """Create and configure the FastAPI application."""
    settings = get_settings()

    app = FastAPI(
        title=settings.app_name,
        description="Production-ready local AI chatbot. 100% local inference using Hugging Face models (Flan-T5, DistilBERT, Sentence-Transformers). No API keys required.",
        version="1.0.0",
        lifespan=lifespan,
        docs_url="/docs",
        redoc_url="/redoc",
    )

    # CORS
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Routes
    app.include_router(chat.router)
    app.include_router(sentiment.router)
    app.include_router(classify.router)
    app.include_router(health.router)

    @app.get("/")
    async def root():
        return {
            "message": "AI/ML Chatbot API",
            "docs": "/docs",
            "health": "/health",
            "metrics": "/metrics",
        }

    return app


app = create_app()
