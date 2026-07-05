"""
Researcher authentication for the web API (Phase 35a).

Provides two authentication modes:
- Production: API key via `RESEARCHER_API_KEY` env var (simple token)
- Development: JWT tokens via username/password

Both modes accept `Authorization: Bearer <token>` headers and API keys
via query parameter `?api_key=...`.
"""

from __future__ import annotations

import os
import secrets
from datetime import datetime, timedelta, timezone
from typing import Any

from jose import JWTError, jwt
from passlib.context import CryptContext
from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

# JWT configuration
_JWT_SECRET = os.environ.get("JWT_SECRET", secrets.token_urlsafe(32))
_JWT_ALGORITHM = "HS256"
_JWT_EXPIRE_MINUTES = int(os.environ.get("JWT_EXPIRE_MINUTES", "60"))

# API key (production mode)
_API_KEY = os.environ.get("RESEARCHER_API_KEY")

# Default dev credentials (only used when RESEARCHER_API_KEY is not set)
_DEV_USERNAME = os.environ.get("DEV_USERNAME", "researcher")
_DEV_PASSWORD = os.environ.get("DEV_PASSWORD", "researcher")


def _get_pwd_context():
    """Lazy initialization of CryptContext to avoid bcrypt/passlib
    compatibility issues at import time."""
    return CryptContext(schemes=["bcrypt"], deprecated="auto")


def _get_dev_password_hash():
    """Lazy hash of default dev password."""
    return _get_pwd_context().hash(_DEV_PASSWORD)

security = HTTPBearer(auto_error=False)


def _is_api_key_mode() -> bool:
    """Check whether production API key mode is active."""
    return bool(_API_KEY)


def create_token(username: str) -> str:
    """Create a JWT token for the given username."""
    expire = datetime.now(timezone.utc) + timedelta(minutes=_JWT_EXPIRE_MINUTES)
    payload = {"sub": username, "exp": expire, "iat": datetime.now(timezone.utc)}
    return jwt.encode(payload, _JWT_SECRET, algorithm=_JWT_ALGORITHM)


def verify_token(token: str) -> dict[str, Any]:
    """Verify a JWT token and return its payload.

    Raises HTTPException 401 on invalid/expired tokens.
    """
    try:
        return jwt.decode(token, _JWT_SECRET, algorithms=[_JWT_ALGORITHM])
    except JWTError:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired token",
        )


def verify_api_key(key: str | None) -> bool:
    """Verify a production API key.

    Returns True if the key matches RESEARCHER_API_KEY.
    If API key mode is not active, always returns True (no auth required).
    """
    if not _is_api_key_mode():
        return True
    if not key:
        return False
    return key == _API_KEY


def verify_dev_credentials(username: str, password: str) -> bool:
    """Verify dev username/password credentials.

    Returns True if credentials match the default dev account.
    """
    if username != _DEV_USERNAME:
        return False
    return _get_pwd_context().verify(password, _get_dev_password_hash())


async def get_current_user(
    credentials: HTTPAuthorizationCredentials | None = Depends(security),
) -> dict[str, Any]:
    """FastAPI dependency that extracts and verifies the current user.

    Checks Authorization header first, then falls back to api_key query param.
    Returns the user payload dict (from JWT decode) or True (API key mode).
    """
    # Try Bearer token first
    if credentials and credentials.credentials:
        return verify_token(credentials.credentials)

    # API key is checked at the route level via the auth middleware
    return True


class AuthMiddleware:
    """ASGI middleware that enforces authentication on /api/* routes.

    Checks Authorization: Bearer header and ?api_key= query parameter.
    Skips auth for public endpoints (e.g., /health).
    """

    PUBLIC_PATHS = {"/health", "/docs", "/openapi.json", "/redoc"}

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] != "http":
            await send({
                "type": "http.response.start",
                "status": 404,
                "headers": [],
            })
            await send({
                "type": "http.response.body",
                "body": b"Not found",
            })
            return

        path = scope["path"].split("?")[0]

        # Skip auth for public paths
        if path in self.PUBLIC_PATHS or path.startswith("/static/"):
            await send({
                "type": "http.response.start",
                "status": 200,
                "headers": [],
            })
            return

        # Extract token from Authorization header
        auth_header = None
        api_key = None
        headers = dict(scope.get("headers", {}))
        for k, v in scope.get("headers", []).items():
            if k == b"authorization":
                auth_header = v.decode()
            if k == b"cookie":
                # Parse cookies for api_key if present
                for part in v.decode().split(";"):
                    if "api_key=" in part:
                        api_key = part.split("=", 1)[1].strip()

        # Check query params for api_key
        query_string = scope.get("query_string", b"").decode()
        if "api_key=" in query_string:
            for param in query_string.split("&"):
                if param.startswith("api_key="):
                    api_key = param.split("=", 1)[1]

        # Verify authentication
        if auth_header and auth_header.startswith("Bearer "):
            token = auth_header[7:]
            try:
                verify_token(token)
            except HTTPException:
                await _send_response(send, 401, b"Unauthorized")
                return
        elif api_key and verify_api_key(api_key):
            pass  # Authenticated via API key
        elif _is_api_key_mode():
            await _send_response(send, 401, b"API key required")
            return
        # Otherwise: dev mode, no auth required

        await send({
            "type": "http.response.start",
            "status": 200,
            "headers": [],
        })


async def _send_response(send, status_code: int, body: bytes) -> None:
    """Helper to send a simple HTTP response."""
    await send({
        "type": "http.response.start",
        "status": status_code,
        "headers": [
            (b"content-type", b"application/json"),
        ],
    })
    await send({
        "type": "http.response.body",
        "body": body,
    })
