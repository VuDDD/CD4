import io
import logging
import math
from datetime import date, datetime, time, timedelta

from PIL import Image
from sqlalchemy import func, or_, select
from sqlalchemy.orm import Session, selectinload

from backend.app.core.errors import DomainError, InferenceError, NotFoundError
from backend.app.models import ROLE_ADMIN, Analysis, DiagnosisDetail, Patient, User
from backend.app.models.analysis import (
    STATUS_COMPLETED,
    STATUS_FAILED,
    STATUS_NEEDS_REVIEW,
    STATUS_PENDING,
)
from backend.app.services.ai_adapter import InferenceService, PredictionResult
from backend.app.services.storage import LocalStorage, ValidatedImage

logger = logging.getLogger(__name__)


def visible_ids(user: User):
    """Subquery id các phân tích mà user được xem (admin: tất cả)."""
    stmt = select(Analysis.id)
    if user.role != ROLE_ADMIN:
        stmt = stmt.join(Patient, Patient.id == Analysis.patient_id).where(
            or_(Analysis.user_id == user.id, Patient.created_by == user.id)
        )
    return stmt


def get_analysis(db: Session, user: User, analysis_id: int) -> Analysis:
    analysis = db.scalar(
        select(Analysis)
        .options(selectinload(Analysis.details), selectinload(Analysis.patient))
        .where(Analysis.id == analysis_id, Analysis.id.in_(visible_ids(user)))
    )
    if analysis is None:
        raise NotFoundError("Không tìm thấy lượt phân tích")
    return analysis


def create_pending_analysis(
    db: Session, user: User, patient: Patient, storage: LocalStorage, data: bytes, image: ValidatedImage
) -> Analysis:
    image_path = storage.save_bytes("images", data, image.extension)  # lưu bản gốc
    analysis = Analysis(patient_id=patient.id, user_id=user.id, image_path=image_path, analysis_status=STATUS_PENDING)
    db.add(analysis)
    try:
        db.commit()
    except Exception:
        db.rollback()
        storage.delete(image_path)
        raise
    return analysis


def _validate_result(result: PredictionResult) -> None:
    probs = result.probabilities
    ok = (
        bool(probs)
        and result.predicted_class in probs
        and all(isinstance(v, float) and math.isfinite(v) and 0.0 <= v <= 1.0 for v in probs.values())
        and math.isfinite(result.confidence)
        and 0.0 <= result.confidence <= 1.0
    )
    if not ok:
        raise InferenceError("Mô hình trả về kết quả không hợp lệ")


def run_prediction(
    db: Session,
    analysis: Analysis,
    storage: LocalStorage,
    inference: InferenceService,
    model_name: str | None,
    explain: bool,
    target_class: str | None,
) -> Analysis:
    with Image.open(storage.resolve(analysis.image_path)) as opened:
        image = opened.convert("RGB")

    try:
        result = inference.analyze(image, model_name, explain, target_class)
        _validate_result(result)
    except InferenceError:
        _mark_failed(db, analysis, "Kết quả mô hình không hợp lệ")
        raise
    except Exception as exc:
        if isinstance(exc, DomainError):  # ví dụ AIUnavailableError: giữ nguyên trạng thái pending
            raise
        logger.exception("Lỗi khi chạy suy luận cho analysis %s", analysis.id)
        _mark_failed(db, analysis, "Lỗi khi chạy mô hình")
        raise InferenceError("Lỗi khi chạy mô hình") from exc

    # Xóa kết quả cũ (nếu chạy lại với mô hình khác).
    for old in list(analysis.details):
        storage.delete(old.explanation_path)
    analysis.details.clear()
    db.flush()

    heatmap_path = None
    if result.heatmap is not None:
        buffer = io.BytesIO()
        result.heatmap.save(buffer, format="PNG")
        heatmap_path = storage.save_bytes("heatmaps", buffer.getvalue(), ".png")

    for disease_class, probability in result.probabilities.items():
        is_predicted = disease_class == result.predicted_class
        analysis.details.append(
            DiagnosisDetail(
                disease_class=disease_class,
                probability=probability,
                explanation_path=heatmap_path if is_predicted else None,
                risk_level=result.risk_level if is_predicted else None,
            )
        )

    analysis.predicted_class = result.predicted_class
    analysis.confidence = result.confidence
    analysis.model_name = result.model_name
    analysis.model_version = result.model_version
    analysis.analysis_status = STATUS_NEEDS_REVIEW if result.needs_review else STATUS_COMPLETED
    analysis.error_message = None
    db.commit()
    return get_analysis_by_id(db, analysis.id)


def get_analysis_by_id(db: Session, analysis_id: int) -> Analysis:
    return db.scalar(
        select(Analysis)
        .options(selectinload(Analysis.details), selectinload(Analysis.patient))
        .where(Analysis.id == analysis_id)
        .execution_options(populate_existing=True)
    )


def _mark_failed(db: Session, analysis: Analysis, message: str) -> None:
    analysis.analysis_status = STATUS_FAILED
    analysis.error_message = message
    db.commit()


def list_history(
    db: Session,
    user: User,
    page: int,
    page_size: int,
    patient_id: int | None = None,
    predicted_class: str | None = None,
    date_from: date | None = None,
    date_to: date | None = None,
) -> tuple[list[Analysis], int]:
    stmt = select(Analysis).where(Analysis.id.in_(visible_ids(user)))
    if patient_id is not None:
        stmt = stmt.where(Analysis.patient_id == patient_id)
    if predicted_class:
        stmt = stmt.where(Analysis.predicted_class == predicted_class)
    if date_from:
        stmt = stmt.where(Analysis.created_at >= datetime.combine(date_from, time.min))
    if date_to:
        stmt = stmt.where(Analysis.created_at < datetime.combine(date_to + timedelta(days=1), time.min))
    total = db.scalar(select(func.count()).select_from(stmt.subquery())) or 0
    items = db.scalars(
        stmt.options(selectinload(Analysis.details), selectinload(Analysis.patient))
        .order_by(Analysis.created_at.desc(), Analysis.id.desc())
        .offset((page - 1) * page_size)
        .limit(page_size)
    ).all()
    return list(items), total


def dashboard_statistics(db: Session, user: User) -> dict:
    ids = visible_ids(user)
    total_analyses = db.scalar(select(func.count()).select_from(Analysis).where(Analysis.id.in_(ids))) or 0

    patients = select(func.count()).select_from(Patient).where(Patient.deleted_at.is_(None))
    if user.role != ROLE_ADMIN:
        patients = patients.where(Patient.created_by == user.id)
    total_patients = db.scalar(patients) or 0

    def grouped(column) -> dict[str, int]:
        rows = db.execute(
            select(column, func.count()).where(Analysis.id.in_(ids), column.is_not(None)).group_by(column)
        ).all()
        return {key: count for key, count in rows}

    recent = db.scalars(
        select(Analysis)
        .options(selectinload(Analysis.details), selectinload(Analysis.patient))
        .where(Analysis.id.in_(ids))
        .order_by(Analysis.created_at.desc(), Analysis.id.desc())
        .limit(5)
    ).all()
    return {
        "total_analyses": total_analyses,
        "total_patients": total_patients,
        "analyses_by_class": grouped(Analysis.predicted_class),
        "analyses_by_model": grouped(Analysis.model_name),
        "analyses_by_status": grouped(Analysis.analysis_status),
        "recent_analyses": list(recent),
    }
