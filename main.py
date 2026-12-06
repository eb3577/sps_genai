"""Compatibility entry point for existing FastAPI and Docker commands."""

from app.main import app

__all__ = ["app"]
