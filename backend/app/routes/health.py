"""
Health and metrics API routes.
"""

from fastapi import APIRouter, Request

from app.models import HealthResponse, MetricsResponse
from app.utils.metrics import (
    get_total_requests,
    get_avg_response_time,
    get_uptime_seconds,
)

router = APIRouter(tags=["monitoring"])


@router.get("/health", response_model=HealthResponse)
async def health_check(request: Request) -> HealthResponse:
    """
    Health check endpoint for load balancers and monitoring.
    """
    models_loaded = getattr(request.app.state, "models_loaded", True)
    return HealthResponse(
        status="healthy",
        models_loaded=models_loaded,
    )


@router.get("/metrics", response_model=MetricsResponse)
async def get_metrics() -> MetricsResponse:
    """
    Performance metrics for monitoring and observability.
    """
    return MetricsResponse(
        total_requests=get_total_requests(),
        avg_response_time_ms=round(get_avg_response_time(), 2),
        uptime_seconds=round(get_uptime_seconds(), 2),
    )
