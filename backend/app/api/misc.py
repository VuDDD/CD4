from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from backend.app.api.deps import get_current_user, get_db, get_inference
from backend.app.models import User
from backend.app.schemas.analysis import AnalysisOut, DashboardStats
from backend.app.services import analysis_service
from backend.app.services.ai_adapter import InferenceService

router = APIRouter(tags=["system"])


@router.get("/api/health")
def health() -> dict:
    return {"status": "ok"}


@router.get("/api/models")
def list_models(_user: User = Depends(get_current_user), inference: InferenceService = Depends(get_inference)) -> dict:
    return inference.list_models()


@router.get("/api/dashboard/statistics", response_model=DashboardStats)
def dashboard_statistics(user: User = Depends(get_current_user), db: Session = Depends(get_db)) -> DashboardStats:
    stats = analysis_service.dashboard_statistics(db, user)
    stats["recent_analyses"] = [AnalysisOut.model_validate(a) for a in stats["recent_analyses"]]
    return DashboardStats(**stats)
