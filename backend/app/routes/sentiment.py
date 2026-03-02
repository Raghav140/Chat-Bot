"""
Sentiment analysis API routes.
"""

from fastapi import APIRouter, HTTPException, Depends

from app.models import SentimentRequest, SentimentResponse
from app.services.sentiment_service import SentimentService
from app.utils.logger import get_logger

logger = get_logger(__name__)

router = APIRouter(prefix="/sentiment", tags=["sentiment"])

_sentiment_service: SentimentService | None = None


def get_sentiment_service() -> SentimentService:
    """Dependency to get SentimentService instance."""
    if _sentiment_service is None:
        raise HTTPException(status_code=503, detail="Sentiment service not initialized")
    return _sentiment_service


def set_sentiment_service(service: SentimentService) -> None:
    """Set the SentimentService instance."""
    global _sentiment_service
    _sentiment_service = service


@router.post("", response_model=SentimentResponse)
async def analyze_sentiment(
    request: SentimentRequest,
    service: SentimentService = Depends(get_sentiment_service),
) -> SentimentResponse:
    """
    Analyze sentiment of input text using DistilBERT.
    """
    try:
        sentiment, score = service.analyze(request.text)
        return SentimentResponse(
            text=request.text,
            sentiment=sentiment,
            score=round(score, 4),
        )
    except Exception as e:
        logger.exception(f"Sentiment error: {e}")
        raise HTTPException(status_code=500, detail=str(e))
