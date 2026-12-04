"""Cấu hình đọc từ biến môi trường. Không hardcode secret key."""
import os
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
MIN_SECRET_LENGTH = 32


class ConfigError(RuntimeError):
    pass


def _split(value: str) -> tuple[str, ...]:
    return tuple(item.strip() for item in value.split(",") if item.strip())


@dataclass(frozen=True)
class Settings:
    secret_key: str
    database_url: str = f"sqlite:///{(PROJECT_ROOT / 'storage' / 'cd4.db').as_posix()}"
    jwt_algorithm: str = "HS256"
    access_token_expire_minutes: int = 60
    storage_dir: Path = PROJECT_ROOT / "storage"
    models_dir: Path = PROJECT_ROOT / "models"
    max_upload_bytes: int = 10 * 1024 * 1024
    max_image_pixels: int = 25_000_000
    min_image_side: int = 64
    allowed_extensions: tuple[str, ...] = (".jpg", ".jpeg", ".png")
    allowed_mime_types: tuple[str, ...] = ("image/jpeg", "image/png")
    cors_origins: tuple[str, ...] = ("http://localhost:5173", "http://localhost:8501")
    pdf_font_path: str | None = None
    pdf_font_bold_path: str | None = None
    bootstrap_admin_username: str | None = None
    bootstrap_admin_password: str | None = None

    def __post_init__(self) -> None:
        if not self.secret_key or len(self.secret_key) < MIN_SECRET_LENGTH:
            raise ConfigError(
                f"SECRET_KEY chưa được cấu hình hoặc quá ngắn (cần >= {MIN_SECRET_LENGTH} ký tự). "
                "Tạo bằng: python -c \"import secrets; print(secrets.token_urlsafe(48))\""
            )


def load_settings() -> Settings:
    try:  # python-dotenv là tùy chọn
        from dotenv import load_dotenv

        load_dotenv(PROJECT_ROOT / ".env")
    except ImportError:
        pass

    env = os.environ
    kwargs: dict = {"secret_key": env.get("SECRET_KEY", "")}
    if env.get("DATABASE_URL"):
        kwargs["database_url"] = env["DATABASE_URL"]
    if env.get("ACCESS_TOKEN_EXPIRE_MINUTES"):
        kwargs["access_token_expire_minutes"] = int(env["ACCESS_TOKEN_EXPIRE_MINUTES"])
    if env.get("STORAGE_DIR"):
        kwargs["storage_dir"] = Path(env["STORAGE_DIR"])
    if env.get("MODELS_DIR"):
        kwargs["models_dir"] = Path(env["MODELS_DIR"])
    if env.get("MAX_UPLOAD_MB"):
        kwargs["max_upload_bytes"] = int(float(env["MAX_UPLOAD_MB"]) * 1024 * 1024)
    if env.get("CORS_ORIGINS"):
        kwargs["cors_origins"] = _split(env["CORS_ORIGINS"])
    kwargs["pdf_font_path"] = env.get("PDF_FONT_PATH") or None
    kwargs["pdf_font_bold_path"] = env.get("PDF_FONT_BOLD_PATH") or None
    kwargs["bootstrap_admin_username"] = env.get("BOOTSTRAP_ADMIN_USERNAME") or None
    kwargs["bootstrap_admin_password"] = env.get("BOOTSTRAP_ADMIN_PASSWORD") or None
    return Settings(**kwargs)
