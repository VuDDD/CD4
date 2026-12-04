"""Database entities for users, patients, analyses and report metadata."""
from datetime import datetime, timezone
from sqlalchemy import Boolean, Date, DateTime, Float, ForeignKey, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column, relationship
from backend.app.database.session import Base


class User(Base):
    __tablename__ = "users"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    username: Mapped[str] = mapped_column(String(80), unique=True, index=True)
    email: Mapped[str] = mapped_column(String(255), unique=True, index=True)
    password_hash: Mapped[str] = mapped_column(String(255))
    full_name: Mapped[str] = mapped_column(String(160), default="")
    role: Mapped[str] = mapped_column(String(20), default="DOCTOR")
    is_active: Mapped[bool] = mapped_column(Boolean, default=True)


class Patient(Base):
    __tablename__ = "patients"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    patient_code: Mapped[str] = mapped_column(String(32), unique=True, index=True)
    full_name: Mapped[str] = mapped_column(String(160), index=True)
    gender: Mapped[str | None] = mapped_column(String(30), nullable=True)
    date_of_birth: Mapped[datetime | None] = mapped_column(Date, nullable=True)
    phone_number: Mapped[str | None] = mapped_column(String(40), nullable=True)
    skin_phototype: Mapped[str | None] = mapped_column(String(2), nullable=True)
    medical_history: Mapped[str | None] = mapped_column(Text, nullable=True)
    notes: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))
    analyses: Mapped[list["Analysis"]] = relationship(back_populates="patient", cascade="all, delete-orphan")


class Analysis(Base):
    __tablename__ = "analyses"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    patient_id: Mapped[int] = mapped_column(ForeignKey("patients.id"), index=True)
    user_id: Mapped[int | None] = mapped_column(ForeignKey("users.id"), nullable=True)
    task_type: Mapped[str] = mapped_column(String(40), default="classification")
    model_name: Mapped[str] = mapped_column(String(100), default="unavailable")
    analysis_status: Mapped[str] = mapped_column(String(30), default="queued", index=True)
    predicted_label: Mapped[str | None] = mapped_column(String(80), nullable=True)
    confidence_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    risk_level: Mapped[str | None] = mapped_column(String(40), nullable=True)
    original_image_url: Mapped[str | None] = mapped_column(String(500), nullable=True)
    mask_overlay_url: Mapped[str | None] = mapped_column(String(500), nullable=True)
    gradcam_overlay_url: Mapped[str | None] = mapped_column(String(500), nullable=True)
    roi_area_pixels: Mapped[int | None] = mapped_column(Integer, nullable=True)
    lesion_area_mm2: Mapped[float | None] = mapped_column(Float, nullable=True)
    asymmetry_index: Mapped[float | None] = mapped_column(Float, nullable=True)
    border_irregularity: Mapped[float | None] = mapped_column(Float, nullable=True)
    color_variance: Mapped[float | None] = mapped_column(Float, nullable=True)
    processing_time_ms: Mapped[int | None] = mapped_column(Integer, nullable=True)
    doctor_notes: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc), index=True)
    patient: Mapped[Patient] = relationship(back_populates="analyses")
    diagnoses: Mapped[list["DiagnosisDetail"]] = relationship(back_populates="analysis", cascade="all, delete-orphan")
    reports: Mapped[list["Report"]] = relationship(back_populates="analysis", cascade="all, delete-orphan")

    @property
    def patient_code(self):
        return self.patient.patient_code if self.patient else None

    @property
    def patient_name(self):
        return self.patient.full_name if self.patient else None


class DiagnosisDetail(Base):
    __tablename__ = "diagnosis_details"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    analysis_id: Mapped[int] = mapped_column(ForeignKey("analyses.id"), index=True)
    class_code: Mapped[str] = mapped_column(String(40))
    class_name: Mapped[str] = mapped_column(String(120))
    probability: Mapped[float] = mapped_column(Float, default=0.0)
    area_pixels: Mapped[int | None] = mapped_column(Integer, nullable=True)
    area_percentage: Mapped[float | None] = mapped_column(Float, nullable=True)
    analysis: Mapped[Analysis] = relationship(back_populates="diagnoses")


class Report(Base):
    __tablename__ = "reports"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    analysis_id: Mapped[int] = mapped_column(ForeignKey("analyses.id"), index=True)
    report_code: Mapped[str] = mapped_column(String(40), unique=True)
    pdf_path: Mapped[str | None] = mapped_column(String(500), nullable=True)
    doctor_notes: Mapped[str | None] = mapped_column(Text, nullable=True)
    generated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))
    analysis: Mapped[Analysis] = relationship(back_populates="reports")

