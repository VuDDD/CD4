"""Tiện ích thời gian: toàn bộ hệ thống lưu giờ UTC dạng naive (tương thích SQLite/PostgreSQL)."""
from datetime import datetime, timezone


def utcnow() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)
