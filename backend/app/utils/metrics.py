"""
Performance metrics tracking for monitoring and observability.
"""

import time
from typing import List

# Application start time for uptime calculation
_start_time: float = time.time()

# Request tracking
_total_requests: int = 0
_response_times: List[float] = []
_max_response_times_stored: int = 1000


def record_request(response_time_ms: float) -> None:
    """Record a completed request and its response time."""
    global _total_requests, _response_times
    _total_requests += 1
    _response_times.append(response_time_ms)
    if len(_response_times) > _max_response_times_stored:
        _response_times.pop(0)


def get_total_requests() -> int:
    """Get total number of chat requests served."""
    return _total_requests


def get_avg_response_time() -> float:
    """Get average response time in milliseconds."""
    if not _response_times:
        return 0.0
    return sum(_response_times) / len(_response_times)


def get_uptime_seconds() -> float:
    """Get application uptime in seconds."""
    return time.time() - _start_time
