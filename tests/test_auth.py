import pytest

from voicegate.auth import AuthError, AuthManager
from voicegate.config import Settings


def test_open_mode_allows_missing_token():
    auth = AuthManager(Settings(api_keys="", static_token=""))
    assert not auth.auth_required
    claims = auth.verify_ws_token(None)
    assert claims.mode == "open"


def test_static_token_mode():
    auth = AuthManager(Settings(api_keys="", static_token="lan-secret"))
    assert auth.auth_required
    claims = auth.verify_ws_token("lan-secret")
    assert claims.mode == "static"
    with pytest.raises(AuthError):
        auth.verify_ws_token("wrong")


def test_signed_ws_token_lifecycle_and_tamper_detection():
    auth = AuthManager(
        Settings(api_keys="master-key-1", static_token="", token_secret="unit-test-secret")
    )
    auth.verify_api_key("master-key-1")
    with pytest.raises(AuthError):
        auth.verify_api_key("bad-key")

    token, exp, ttl = auth.issue_ws_token(
        subject="studyos", ttl_seconds=60, allowed_provider="sherpa"
    )
    assert token.startswith("vg1.")
    assert ttl == 60
    assert exp > 0

    claims = auth.verify_ws_token(token)
    assert claims.mode == "signed"
    assert claims.subject == "studyos"
    assert claims.allowed_provider == "sherpa"

    # Tampered signature fails
    tampered = token[:-4] + "AAAA"
    with pytest.raises(AuthError):
        auth.verify_ws_token(tampered)

    # Expired token fails
    expired_token, _, _ = auth.issue_ws_token(ttl_seconds=-5)
    with pytest.raises(AuthError):
        auth.verify_ws_token(expired_token)


def test_origin_whitelist():
    auth = AuthManager(Settings(cors_origins="https://studyos.example.com,http://localhost:3000"))
    assert auth.verify_origin("https://studyos.example.com")
    assert auth.verify_origin("http://localhost:3000/")
    assert not auth.verify_origin("https://evil.example.com")
