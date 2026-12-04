"""Application settings with paths anchored to the backend package."""
from __future__ import annotations

import os
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[2]
PROJECT_DIR = BACKEND_DIR.parent
PROJECT_NAME = os.getenv("PROJECT_NAME", "Skin Disease AI Platform")
API_V1_STR = os.getenv("API_V1_STR", "/api")
DATABASE_URL = os.getenv("DATABASE_URL", f"sqlite:///{(BACKEND_DIR / 'skin_medical.db').as_posix()}")
_storage = Path(os.getenv("STORAGE_DIR", "backend_storage"))
STORAGE_DIR = _storage if _storage.is_absolute() else BACKEND_DIR / _storage
SECRET_KEY = os.getenv("SECRET_KEY", "development-only-change-me")
ACCESS_TOKEN_EXPIRE_MINUTES = int(os.getenv("ACCESS_TOKEN_EXPIRE_MINUTES", "1440"))
MAX_UPLOAD_BYTES = 30 * 1024 * 1024
ALLOWED_IMAGE_FORMATS = {"JPEG", "PNG", "WEBP", "BMP", "TIFF"}

