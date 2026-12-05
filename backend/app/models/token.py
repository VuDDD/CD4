from datetime import datetime

from sqlalchemy import DateTime, String
from sqlalchemy.orm import Mapped, mapped_column

from backend.app.database.session import Base


class RevokedToken(Base):
    """Danh sách thu hồi JWT (logout). Bản ghi hết hạn được dọn khi có logout mới."""

    __tablename__ = "revoked_tokens"

    jti: Mapped[str] = mapped_column(String(64), primary_key=True)
    expires_at: Mapped[datetime] = mapped_column(DateTime, index=True)
