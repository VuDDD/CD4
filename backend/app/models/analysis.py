from datetime import datetime

from sqlalchemy import DateTime, Float, ForeignKey, String, Text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from backend.app.core.timeutil import utcnow
from backend.app.database.session import Base

STATUS_PENDING = "pending"
STATUS_COMPLETED = "completed"
STATUS_NEEDS_REVIEW = "needs_review"
STATUS_FAILED = "failed"


class Analysis(Base):
    __tablename__ = "analyses"

    id: Mapped[int] = mapped_column(primary_key=True)
    patient_id: Mapped[int] = mapped_column(ForeignKey("patients.id"), index=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id"), index=True)
    image_path: Mapped[str] = mapped_column(String(512))
    predicted_class: Mapped[str | None] = mapped_column(String(64), nullable=True, index=True)
    confidence: Mapped[float | None] = mapped_column(Float, nullable=True)
    model_name: Mapped[str | None] = mapped_column(String(64), nullable=True)
    model_version: Mapped[str | None] = mapped_column(String(64), nullable=True)
    analysis_status: Mapped[str] = mapped_column(String(24), default=STATUS_PENDING, index=True)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow, index=True)

    details: Mapped[list["DiagnosisDetail"]] = relationship(
        back_populates="analysis",
        cascade="all, delete-orphan",
        order_by="DiagnosisDetail.probability.desc()",
    )
    patient: Mapped["Patient"] = relationship()

    @property
    def patient_code(self) -> str | None:
        return self.patient.patient_code if self.patient else None

    @property
    def patient_name(self) -> str | None:
        return self.patient.full_name if self.patient else None


class DiagnosisDetail(Base):
    __tablename__ = "diagnosis_details"

    id: Mapped[int] = mapped_column(primary_key=True)
    analysis_id: Mapped[int] = mapped_column(ForeignKey("analyses.id"), index=True)
    disease_class: Mapped[str] = mapped_column(String(64))
    probability: Mapped[float] = mapped_column(Float)
    explanation_path: Mapped[str | None] = mapped_column(String(512), nullable=True)
    # Chỉ lưu khi AI core trả về; hệ thống không tự đặt ngưỡng nguy cơ lâm sàng.
    risk_level: Mapped[str | None] = mapped_column(String(32), nullable=True)

    analysis: Mapped["Analysis"] = relationship(back_populates="details")

    @property
    def has_explanation(self) -> bool:
        return bool(self.explanation_path)


class Report(Base):
    __tablename__ = "reports"

    id: Mapped[int] = mapped_column(primary_key=True)
    analysis_id: Mapped[int] = mapped_column(ForeignKey("analyses.id"), index=True)
    report_path: Mapped[str] = mapped_column(String(512))
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)
