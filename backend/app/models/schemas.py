"""
Pydantic schemas for API validation and serialization.
"""

from pydantic import BaseModel, Field
from typing import Optional


class ChatRequest(BaseModel):
    """Request schema for chat endpoint."""

    message: str = Field(..., min_length=1, max_length=2000, description="User message")


class ChatResponse(BaseModel):
    """Response schema for chat endpoint with ML metadata."""

    response: str = Field(..., description="Chatbot response")
    response_time_ms: float = Field(..., description="Time taken to generate response in ms")
    sentiment: str = Field(..., description="Detected sentiment of user message")
    intent: str = Field(..., description="Detected intent category")


class SentimentRequest(BaseModel):
    """Request schema for sentiment analysis endpoint."""

    text: str = Field(..., min_length=1, max_length=2000, description="Text to analyze")


class SentimentResponse(BaseModel):
    """Response schema for sentiment analysis."""

    text: str = Field(..., description="Input text")
    sentiment: str = Field(..., description="Detected sentiment label")
    score: float = Field(..., ge=0, le=1, description="Confidence score")


class ClassifyRequest(BaseModel):
    """Request schema for intent classification endpoint."""

    text: str = Field(..., min_length=1, max_length=2000, description="Text to classify")


class ClassifyResponse(BaseModel):
    """Response schema for intent classification."""

    text: str = Field(..., description="Input text")
    intent: str = Field(..., description="Detected intent category")
    confidence: float = Field(..., ge=0, le=1, description="Classification confidence")


class HealthResponse(BaseModel):
    """Response schema for health check endpoint."""

    status: str = Field(..., description="Service status")
    models_loaded: bool = Field(..., description="Whether ML models are loaded")


class MetricsResponse(BaseModel):
    """Response schema for metrics endpoint."""

    total_requests: int = Field(..., description="Total chat requests served")
    avg_response_time_ms: float = Field(..., description="Average response time in ms")
    uptime_seconds: float = Field(..., description="Application uptime in seconds")
