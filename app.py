"""
Entry point for the AI/ML Chatbot backend.

This file allows users to run the API with:

    python -m venv venv
    venv\\Scripts\\activate  # or source venv/bin/activate
    pip install -r requirements.txt
    python app.py
"""

import uvicorn

from backend.app.main import app


if __name__ == "__main__":
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8000,
    )

