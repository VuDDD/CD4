from datetime import date

from fastapi import APIRouter, Depends, File, Form, Query, UploadFile, status
from fastapi.responses import FileResponse
from sqlalchemy.orm import Session

from backend.app.api.deps import get_current_user, get_db, get_inference, get_settings, get_storage
from backend.app.core.config import Settings
from backend.app.core.errors import NotFoundError
from backend.app.models import User
from backend.app.schemas.analysis import AnalysisOut, AnalysisPage, PredictRequest
from backend.app.services import analysis_service, patient_service
from backend.app.services.ai_adapter import InferenceService
from backend.app.services.storage import LocalStorage, read_limited, validate_image_upload

router = APIRouter(prefix="/api/analysis", tags=["analysis"])

_MEDIA_TYPES = {".jpg": "image/jpeg", ".png": "image/png"}
_PRIVATE_HEADERS = {"Cache-Control": "private, no-store", "X-Content-Type-Options": "nosniff"}


@router.post("/upload", response_model=AnalysisOut, status_code=status.HTTP_201_CREATED)
def upload_image(
    patient_id: int = Form(...),
    file: UploadFile = File(...),
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
    storage: LocalStorage = Depends(get_storage),
) -> AnalysisOut:
    patient = patient_service.get_patient(db, user, patient_id)
    data = read_limited(file.file, settings.max_upload_bytes)
    validated = validate_image_upload(file.filename, file.content_type, data, settings)
    analysis = analysis_service.create_pending_analysis(db, user, patient, storage, data, validated)
    return AnalysisOut.model_validate(analysis_service.get_analysis_by_id(db, analysis.id))


@router.post("/predict", response_model=AnalysisOut)
def predict(
    body: PredictRequest,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
    storage: LocalStorage = Depends(get_storage),
    inference: InferenceService = Depends(get_inference),
) -> AnalysisOut:
    analysis = analysis_service.get_analysis(db, user, body.analysis_id)
    updated = analysis_service.run_prediction(
        db, analysis, storage, inference, body.model_name, body.explain, body.target_class
    )
    return AnalysisOut.model_validate(updated)


@router.get("/history", response_model=AnalysisPage)
def history(
    patient_id: int | None = None,
    predicted_class: str | None = Query(None, max_length=64),
    date_from: date | None = None,
    date_to: date | None = None,
    page: int = Query(1, ge=1),
    page_size: int = Query(20, ge=1, le=100),
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> AnalysisPage:
    items, total = analysis_service.list_history(
        db, user, page, page_size, patient_id, predicted_class, date_from, date_to
    )
    return AnalysisPage(items=[AnalysisOut.model_validate(a) for a in items], total=total, page=page, page_size=page_size)


@router.get("/{analysis_id}", response_model=AnalysisOut)
def get_analysis(analysis_id: int, user: User = Depends(get_current_user), db: Session = Depends(get_db)) -> AnalysisOut:
    return AnalysisOut.model_validate(analysis_service.get_analysis(db, user, analysis_id))


@router.get("/{analysis_id}/image")
def get_image(
    analysis_id: int,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
    storage: LocalStorage = Depends(get_storage),
) -> FileResponse:
    analysis = analysis_service.get_analysis(db, user, analysis_id)
    path = storage.resolve(analysis.image_path)
    if not path.is_file():
        raise NotFoundError("Không tìm thấy file ảnh")
    return FileResponse(path, media_type=_MEDIA_TYPES.get(path.suffix.lower(), "application/octet-stream"), headers=_PRIVATE_HEADERS)


@router.get("/{analysis_id}/heatmap")
def get_heatmap(
    analysis_id: int,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
    storage: LocalStorage = Depends(get_storage),
) -> FileResponse:
    analysis = analysis_service.get_analysis(db, user, analysis_id)
    rel = next((d.explanation_path for d in analysis.details if d.explanation_path), None)
    if rel is None:
        raise NotFoundError("Lượt phân tích này không có bản đồ giải thích")
    path = storage.resolve(rel)
    if not path.is_file():
        raise NotFoundError("Không tìm thấy file bản đồ giải thích")
    return FileResponse(path, media_type="image/png", headers=_PRIVATE_HEADERS)
