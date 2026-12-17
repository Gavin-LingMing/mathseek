"""FastAPI web server and static frontend for MathSeek."""

from __future__ import annotations

from mathseek.web.app import create_app

__all__ = ["create_app"]
