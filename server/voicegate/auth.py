from __future__ import annotations

import base64
import hashlib
import hmac
import json
import time
from dataclasses import dataclass

from voicegate.config import Settings


@dataclass(frozen=True)
class AuthClaims:
    mode: str  # "open" | "static" | "signed"
    subject: str = "anonymous"
    allowed_provider: str | None = None
    expires_at: int | None = None


class AuthError(Exception):
    """Raised when API key or WebSocket token validation fails."""


class AuthManager:
    """Dual-mode authentication:
    1. Open dev/LAN mode when neither VOICEGATE_API_KEYS nor VOICEGATE_STATIC_TOKEN is set.
    2. Static token mode (VOICEGATE_STATIC_TOKEN) for quick internal/LAN usage.
    3. Signed short-lived WS token issued via API key (POST /v1/auth/token) for public deployments.
    """

    def __init__(self, settings: Settings) -> None:
        self._settings = settings

    @property
    def auth_required(self) -> bool:
        return self._settings.auth_required

    def verify_api_key(self, api_key: str | None) -> None:
        if not self._settings.api_key_set:
            if not self.auth_required:
                return
            raise AuthError("Server has no API keys configured for token issuance.")
        if not api_key or not any(
            hmac.compare_digest(api_key.strip(), valid) for valid in self._settings.api_key_set
        ):
            raise AuthError("Invalid API key.")

    def issue_ws_token(
        self,
        *,
        subject: str = "client",
        ttl_seconds: int | None = None,
        allowed_provider: str | None = None,
    ) -> tuple[str, int, int]:
        ttl = ttl_seconds or self._settings.token_ttl_seconds
        now = int(time.time())
        exp = now + ttl
        payload = {
            "sub": subject,
            "iat": now,
            "exp": exp,
        }
        if allowed_provider:
            payload["prv"] = allowed_provider

        raw = json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")
        encoded = base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")
        sig = self._sign(encoded)
        return f"vg1.{encoded}.{sig}", exp, ttl

    def verify_ws_token(self, token: str | None) -> AuthClaims:
        if not self.auth_required:
            return AuthClaims(mode="open")

        if not token or not token.strip():
            raise AuthError("Missing authentication token.")
        token = token.strip()

        static = self._settings.static_token.strip()
        if static and hmac.compare_digest(token, static):
            return AuthClaims(mode="static", subject="static-client")

        # Also accept a direct API key if supplied (e.g. server-to-server WS)
        if any(hmac.compare_digest(token, valid) for valid in self._settings.api_key_set):
            return AuthClaims(mode="api_key", subject="api-key-client")

        if not token.startswith("vg1."):
            raise AuthError("Invalid authentication token.")

        parts = token.split(".")
        if len(parts) != 3:
            raise AuthError("Malformed authentication token.")

        _, encoded, provided_sig = parts
        expected_sig = self._sign(encoded)
        if not hmac.compare_digest(provided_sig, expected_sig):
            raise AuthError("Invalid token signature.")

        try:
            padding = "=" * (-len(encoded) % 4)
            payload = json.loads(base64.urlsafe_b64decode(encoded + padding).decode("utf-8"))
        except Exception as exc:
            raise AuthError("Corrupted token payload.") from exc

        exp = int(payload.get("exp", 0))
        if exp <= int(time.time()):
            raise AuthError("Authentication token expired.")

        return AuthClaims(
            mode="signed",
            subject=str(payload.get("sub", "client")),
            allowed_provider=payload.get("prv"),
            expires_at=exp,
        )

    def verify_origin(self, origin: str | None) -> bool:
        allowed = self._settings.cors_origin_list
        if "*" in allowed:
            return True
        if not origin:
            return True
        return origin.rstrip("/") in {o.rstrip("/") for o in allowed}

    def _sign(self, data: str) -> str:
        digest = hmac.new(
            self._settings.token_secret.encode("utf-8"),
            data.encode("utf-8"),
            hashlib.sha256,
        ).digest()
        return base64.urlsafe_b64encode(digest).decode("ascii").rstrip("=")
