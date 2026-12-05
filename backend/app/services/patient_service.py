import uuid

from sqlalchemy import func, or_, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from backend.app.core.errors import ConflictError, NotFoundError
from backend.app.core.timeutil import utcnow
from backend.app.models import ROLE_ADMIN, Patient, User
from backend.app.schemas.patient import PatientCreate, PatientUpdate


def _escape_like(value: str) -> str:
    return value.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def get_patient(db: Session, user: User, patient_id: int) -> Patient:
    """Trả 404 (không phải 403) khi không có quyền, để không lộ sự tồn tại của hồ sơ."""
    patient = db.get(Patient, patient_id)
    if patient is None or patient.deleted_at is not None:
        raise NotFoundError("Không tìm thấy hồ sơ bệnh nhân")
    if user.role != ROLE_ADMIN and patient.created_by != user.id:
        raise NotFoundError("Không tìm thấy hồ sơ bệnh nhân")
    return patient


def create_patient(db: Session, user: User, data: PatientCreate) -> Patient:
    code = data.patient_code or f"BN-{uuid.uuid4().hex[:8].upper()}"
    if db.scalar(select(Patient.id).where(Patient.patient_code == code)):
        raise ConflictError("Mã bệnh nhân đã tồn tại")
    patient = Patient(
        patient_code=code,
        full_name=data.full_name.strip(),
        date_of_birth=data.date_of_birth,
        gender=data.gender,
        notes=data.notes,
        skin_phototype=data.skin_phototype,
        created_by=user.id,
    )
    db.add(patient)
    try:
        db.commit()
    except IntegrityError:
        db.rollback()
        raise ConflictError("Mã bệnh nhân đã tồn tại") from None
    return patient


def list_patients(
    db: Session, user: User, q: str | None, page: int, page_size: int
) -> tuple[list[Patient], int]:
    stmt = select(Patient).where(Patient.deleted_at.is_(None))
    if user.role != ROLE_ADMIN:
        stmt = stmt.where(Patient.created_by == user.id)
    if q:
        pattern = f"%{_escape_like(q.strip())}%"
        stmt = stmt.where(
            or_(Patient.full_name.ilike(pattern, escape="\\"), Patient.patient_code.ilike(pattern, escape="\\"))
        )
    total = db.scalar(select(func.count()).select_from(stmt.subquery())) or 0
    items = db.scalars(
        stmt.order_by(Patient.created_at.desc(), Patient.id.desc())
        .offset((page - 1) * page_size)
        .limit(page_size)
    ).all()
    return list(items), total


def update_patient(db: Session, user: User, patient_id: int, data: PatientUpdate) -> Patient:
    patient = get_patient(db, user, patient_id)
    values = data.model_dump(exclude_unset=True)
    code = values.get("patient_code")
    if code and code != patient.patient_code:
        duplicate = db.scalar(select(Patient.id).where(Patient.patient_code == code, Patient.id != patient.id))
        if duplicate is not None:
            raise ConflictError("Mã bệnh nhân đã tồn tại")
    for field, value in values.items():
        if field == "full_name" and value is not None:
            value = value.strip()
        setattr(patient, field, value)
    try:
        db.commit()
    except IntegrityError:
        db.rollback()
        raise ConflictError("Mã bệnh nhân đã tồn tại") from None
    return patient


def soft_delete_patient(db: Session, user: User, patient_id: int) -> None:
    patient = get_patient(db, user, patient_id)
    patient.deleted_at = utcnow()
    db.commit()
