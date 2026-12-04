"""Pydantic request and response schemas."""
from datetime import date, datetime
from pydantic import BaseModel, ConfigDict, field_validator


def decode_legacy_bytes(value):
    return value.decode("utf-8", errors="replace") if isinstance(value, bytes) else value


class ORMModel(BaseModel):
    model_config = ConfigDict(from_attributes=True)


class UserOut(ORMModel):
    id: int
    username: str
    email: str
    full_name: str
    role: str
    is_active: bool


class TokenOut(BaseModel):
    access_token: str
    token_type: str = "bearer"
    user: UserOut


class PatientCreate(BaseModel):
    full_name: str
    gender: str | None = None
    date_of_birth: date | None = None
    phone_number: str | None = None
    skin_phototype: str | None = None
    medical_history: str | None = None
    notes: str | None = None

    @field_validator("skin_phototype")
    @classmethod
    def validate_phototype(cls, value):
        if value is not None and value.upper() not in {"I", "II", "III", "IV", "V", "VI"}:
            raise ValueError("skin_phototype must be Fitzpatrick I-VI")
        return value.upper() if value else value


class PatientUpdate(PatientCreate):
    pass


class PatientOut(ORMModel):
    id: int
    patient_code: str
    full_name: str
    gender: str | None = None
    date_of_birth: date | None = None
    phone_number: str | None = None
    skin_phototype: str | None = None
    medical_history: str | None = None
    notes: str | None = None
    created_at: datetime

    @field_validator("patient_code", "full_name", "gender", "phone_number", "skin_phototype", "medical_history", "notes", mode="before")
    @classmethod
    def decode_bytes(cls, value):
        return decode_legacy_bytes(value)


class AnalysisOut(ORMModel):
    id: int
    patient_id: int
    patient_code: str | None = None
    patient_name: str | None = None
    task_type: str
    model_name: str
    analysis_status: str
    predicted_label: str | None = None
    confidence_score: float | None = None
    risk_level: str | None = None
    original_image_url: str | None = None
    mask_overlay_url: str | None = None
    gradcam_overlay_url: str | None = None
    lesion_area_mm2: float | None = None
    asymmetry_index: float | None = None
    border_irregularity: float | None = None
    color_variance: float | None = None
    processing_time_ms: int | None = None
    doctor_notes: str | None = None
    created_at: datetime


class AnalysisCreate(BaseModel):
    patient_id: int
    image_path: str
    task_type: str = "classification"
    doctor_notes: str | None = None


class DiagnosisOut(ORMModel):
    id: int
    class_code: str
    class_name: str
    probability: float
    area_pixels: int | None = None
    area_percentage: float | None = None


class AnalysisDetailOut(AnalysisOut):
    diagnoses: list[DiagnosisOut] = []

