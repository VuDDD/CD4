import time

import jwt
import pytest

from backend.app.core.config import ConfigError, Settings, load_settings
from backend.app.core.security import (
    TokenError,
    create_access_token,
    decode_access_token,
    hash_password,
    verify_password,
)


def test_password_hash_is_not_plaintext_and_verifies():
    hashed = hash_password("Mat-khau-1234")
    assert "Mat-khau-1234" not in hashed
    assert verify_password("Mat-khau-1234", hashed)
    assert not verify_password("sai-mat-khau", hashed)
    assert hash_password("Mat-khau-1234") != hashed  # salt ngẫu nhiên


def test_verify_password_rejects_malformed_hash():
    assert not verify_password("x", "khong-phai-hash")


def test_token_roundtrip(settings):
    token, jti, _ = create_access_token(7, "user", settings)
    payload = decode_access_token(token, settings)
    assert payload["sub"] == "7" and payload["role"] == "user" and payload["jti"] == jti


def test_expired_token_rejected(settings):
    expired = jwt.encode(
        {"sub": "1", "jti": "abc", "exp": int(time.time()) - 10}, settings.secret_key, algorithm="HS256"
    )
    with pytest.raises(TokenError):
        decode_access_token(expired, settings)


def test_tampered_or_foreign_key_token_rejected(settings):
    token, _, _ = create_access_token(1, "admin", settings)
    with pytest.raises(TokenError):
        decode_access_token(token[:-2] + "xx", settings)
    other = Settings(secret_key="another-secret-another-secret-123456789")
    with pytest.raises(TokenError):
        decode_access_token(token, other)


def test_none_algorithm_token_rejected(settings):
    forged = jwt.encode({"sub": "1", "jti": "abc", "exp": int(time.time()) + 60}, key="", algorithm="none")
    with pytest.raises(TokenError):
        decode_access_token(forged, settings)


def test_secret_key_is_required(monkeypatch):
    monkeypatch.delenv("SECRET_KEY", raising=False)
    with pytest.raises(ConfigError):
        load_settings()
    with pytest.raises(ConfigError):
        Settings(secret_key="ngan")
