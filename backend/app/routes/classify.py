"""
Intent classification API routes.
"""

from fastapi import APIRouter, Depends

from app.models import ClassifyRequest, ClassifyResponse
from app.services.intent_service import IntentService

router = APIRouter(prefix="/classify", tags=["classify"])

_intent_service: IntentService | None = None


def get_intent_service() -> IntentService:
    """Dependency to get IntentService instance."""
    return _intent_service or IntentService()


def set_intent_service(service: IntentService) -> None:
    """Set the IntentService instance."""
    global _intent_service
    _intent_service = service


@router.post("", response_model=ClassifyResponse)
async def classify_intent(
    request: ClassifyRequest,
    service: IntentService = Depends(get_intent_service),
) -> ClassifyResponse:
    """
    Classify intent of input text (greeting, question, technical, casual).
    """
    intent, confidence = service.classify(request.text)
    return ClassifyResponse(
        text=request.text,
        intent=intent,
        confidence=round(confidence, 4),
    )
