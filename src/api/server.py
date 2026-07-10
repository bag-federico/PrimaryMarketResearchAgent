"""
ASGI application setup for the web backend (Phase 35a).

Creates the FastAPI app with CORS middleware, static file mounting,
and health check endpoint.

Run with:
    uvicorn src.api.server:create_app --factory --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

import asyncio

from dotenv import load_dotenv
load_dotenv()

from src import setup_logging
setup_logging()  # ensure agent/WS logs appear in the uvicorn terminal

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from starlette.staticfiles import StaticFiles
from pathlib import Path

from src import logger


def create_api_app() -> FastAPI:
    """Create and configure the FastAPI application.

    Returns:
        Configured FastAPI app instance.
    """
    app = FastAPI(
        title="Primary Market Research Voice Agent",
        description="REST + WebSocket API for conducting live spoken market research interviews.",
        version="0.1.0",
    )

    # CORS — allow frontend dev server and production build.
    # Include 127.0.0.1 variants so the browser can open a direct WS connection
    # to port 8000 from the Vite dev server origin (bypassing Vite 6.x proxy).
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://localhost:5173",
            "http://localhost:3000",
            "http://127.0.0.1:5173",
            "http://127.0.0.1:3000",
        ],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Mount static files for built React frontend
    static_dir = Path("frontend/dist/static")
    if static_dir.is_dir():
        app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")

    # Include API routers
    from src.api.routes import router as routes_router
    from src.api.websocket import router as websocket_router
    from src.api.interview_ws import router as interview_ws_router
    from src.api.livekit_endpoint import router as livekit_router
    from src.channels.whatsapp.webhook import router as whatsapp_router
    from src.api.whatsapp_routes import router as whatsapp_dashboard_router
    from src.api.analysis_routes import router as analysis_router

    app.include_router(routes_router, prefix="/api")
    app.include_router(websocket_router)
    app.include_router(interview_ws_router)
    app.include_router(livekit_router, prefix="/api")
    app.include_router(whatsapp_router)
    app.include_router(whatsapp_dashboard_router)
    app.include_router(analysis_router)

    @app.on_event("startup")
    async def _startup():
        from src.channels.whatsapp.config import validate_if_enabled
        validate_if_enabled()
        from src.channels.whatsapp.sweeper import get_sweeper
        get_sweeper().start()
        from src.analysis.embedder import get_embedding_worker
        get_embedding_worker().start()
        # Phase 45: preload emotion model in background so first interview turn is fast
        import asyncio as _asyncio
        async def _preload_emotion():
            try:
                await _asyncio.to_thread(
                    __import__("src.analysis.voice_features", fromlist=["_load_emotion_model"])._load_emotion_model
                )
                logger.info("audEERING emotion model preloaded at startup.")
            except Exception as _e:
                logger.warning("Emotion model preload failed (non-fatal): %s", _e)
        _asyncio.create_task(_preload_emotion())
        # Auto-backfill existing sessions + reports into the interviews table
        try:
            from scripts.migrate_41a import run as migrate_run
            import os
            db_path = os.environ.get("CHECKPOINT_DB_PATH", "./data/checkpoints.sqlite")
            await migrate_run(db_path)
        except Exception as e:
            logger.warning("Startup migration failed (non-fatal): %s", e)

    @app.on_event("shutdown")
    async def _shutdown():
        from src.channels.whatsapp.sweeper import get_sweeper, reset_sweeper
        get_sweeper().stop()
        reset_sweeper()
        from src.analysis.embedder import get_embedding_worker, reset_embedding_worker
        get_embedding_worker().stop()
        reset_embedding_worker()

    # Root — serve frontend or API docs
    @app.get("/")
    async def serve_frontend():
        """Serve the React frontend or API docs."""
        index_html = Path("frontend/dist/index.html")
        if index_html.is_file():
            return FileResponse(str(index_html))
        # Fallback to API docs
        return {"status": "ok", "message": "API server running. Visit /docs for OpenAPI schema."}

    return app


# Alias for uvicorn --factory compatibility
create_app = create_api_app
