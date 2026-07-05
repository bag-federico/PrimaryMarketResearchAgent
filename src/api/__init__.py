"""
Web API package for the Primary Market Research Voice Agent (Phase 35a).

Provides FastAPI-based HTTP REST endpoints, WebSocket state broadcasting,
and researcher authentication.
"""

from __future__ import annotations

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware


def create_api_app() -> FastAPI:
    """Create and configure the FastAPI application.

    Sets up CORS (allows localhost:5173 for dev Vite), mounts static
    files for the built React frontend, and registers route handlers.

    Returns:
        Configured FastAPI app instance.
    """
    app = FastAPI(
        title="Primary Market Research Voice Agent",
        description="REST + WebSocket API for conducting live spoken market research interviews.",
        version="0.1.0",
    )

    # Allow frontend dev server and production build
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["http://localhost:5173", "http://localhost:3000"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Mount static files for built React frontend
    try:
        from pathlib import Path
        from starlette.staticfiles import StaticFiles

        static_dir = Path("frontend/dist/static")
        if static_dir.is_dir():
            app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")
    except Exception:
        pass  # Frontend not built yet — non-critical for API-only usage

    # Import and include routers
    from src.api.routes import router as routes_router
    from src.api.websocket import router as websocket_router

    app.include_router(routes_router, prefix="/api")
    app.include_router(websocket_router)

    return app


# Alias for uvicorn --factory compatibility
create_app = create_api_app
