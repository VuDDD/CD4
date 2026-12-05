from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, computed_field


class PredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    analysis_id: int
    model_name: Literal["resnet18", "efficientnet_b0"] | None = None
    explain: bool = True
    target_class: str | None = Field(default=None, max_length=64)


class DiagnosisOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    disease_class: str
    probability: float
    risk_level: str | None
    has_explanation: bool


class AnalysisOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    patient_id: int
    patient_code: str | None = None
    patient_name: str | None = None
    user_id: int
    predicted_class: str | None
    confidence: float | None = Field(
        description="Độ tin cậy softmax của mô hình, CHƯA phải xác suất chẩn đoán đã hiệu chuẩn."
    )
    model_name: str | None
    model_version: str | None
    analysis_status: str
    error_message: str | None
    created_at: datetime
    details: list[DiagnosisOut] = []

    @computed_field
    @property
    def image_url(self) -> str:
        return f"/api/analysis/{self.id}/image"

    @computed_field
    @property
    def heatmap_url(self) -> str | None:
        if any(d.has_explanation for d in self.details):
            return f"/api/analysis/{self.id}/heatmap"
        return None


class AnalysisPage(BaseModel):
    items: list[AnalysisOut]
    total: int
    page: int
    page_size: int


class ReportCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    analysis_id: int
    doctor_notes: str | None = Field(default=None, max_length=5000)


class ReportOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    analysis_id: int
    created_at: datetime

    @computed_field
    @property
    def download_url(self) -> str:
        return f"/api/reports/{self.id}/download"


class DashboardStats(BaseModel):
    total_analyses: int
    total_patients: int
    analyses_by_class: dict[str, int]
    analyses_by_model: dict[str, int]
    analyses_by_status: dict[str, int]
    recent_analyses: list[AnalysisOut]
