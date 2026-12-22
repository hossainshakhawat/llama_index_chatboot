"""Headless HTTP API over RagApp (no UI). Run: ``ragbot api``."""

from ragbot.api.server import create_app

__all__ = ["create_app"]
