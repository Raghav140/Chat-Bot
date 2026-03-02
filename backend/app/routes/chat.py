"""
Chat API routes.
"""

from fastapi import APIRouter, HTTPException, Depends

from app.models import ChatRequest, ChatResponse
from app.services.chat_service import ChatService
from app.utils.logger import get_logger

logger = get_logger(__name__)

router = APIRouter(prefix="/chat", tags=["chat"])

# ChatService instance - injected via dependency
_chat_service: ChatService | None = None


def get_chat_service() -> ChatService:
    """Dependency to get ChatService instance."""
    if _chat_service is None:
        raise HTTPException(status_code=503, detail="Chat service not initialized")
    return _chat_service


def set_chat_service(service: ChatService) -> None:
    """Set the ChatService instance (called at startup)."""
    global _chat_service
    _chat_service = service


@router.post("", response_model=ChatResponse)
async def chat(
    request: ChatRequest,
    service: ChatService = Depends(get_chat_service),
) -> ChatResponse:
    """
    Process user message and return chatbot response with ML metadata.
    """
    try:
        result = service.chat(request.message)
        return ChatResponse(**result)
    except Exception as e:
        logger.exception(f"Chat error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.delete("")
async def clear_chat(service: ChatService = Depends(get_chat_service)) -> dict:
    """Clear conversation history."""
    service.clear_history()
    return {"status": "cleared"}
