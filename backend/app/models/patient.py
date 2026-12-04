from datetime import date, datetime

from sqlalchemy import Date, DateTime, ForeignKey, String, Text
from sqlalchemy.orm import Mapped, mapped_column

from backend.app.core.timeutil import utcnow
from backend.app.database.session import Base


class Patient(Base):
    __tablename__ = "patients"

    id: Mapped[int] = mapped_column(primary_key=True)
    patient_code: Mapped[str] = mapped_column(String(32), unique=True, index=True)
    full_name: Mapped[str] = mapped_column(String(255), index=True)
    date_of_birth: Mapped[date | None] = mapped_column(Date, nullable=True)
    gender: Mapped[str | None] = mapped_column(String(16), nullable=True)
    notes: Mapped[str | None] = mapped_column(Text, nullable=True)
    skin_phototype: Mapped[str | None] = mapped_column(String(3), nullable=True)
    # Bổ sung so với ERD giai đoạn 1: chủ sở hữu hồ sơ, phục vụ kiểm soát truy cập.
    created_by: Mapped[int] = mapped_column(ForeignKey("users.id"), index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow, onupdate=utcnow)
    # Xóa mềm theo chính sách lưu trữ: lịch sử phân tích vẫn được giữ.
    deleted_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
