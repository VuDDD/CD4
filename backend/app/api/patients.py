from fastapi import APIRouter, Depends, Query, Response, status
from sqlalchemy.orm import Session

from backend.app.api.deps import get_current_user, get_db
from backend.app.models import User
from backend.app.schemas.patient import PatientCreate, PatientOut, PatientPage, PatientUpdate
from backend.app.services import patient_service

router = APIRouter(prefix="/api/patients", tags=["patients"])


@router.post("", response_model=PatientOut, status_code=status.HTTP_201_CREATED)
def create_patient(body: PatientCreate, user: User = Depends(get_current_user), db: Session = Depends(get_db)) -> PatientOut:
    return PatientOut.model_validate(patient_service.create_patient(db, user, body))


@router.get("", response_model=PatientPage)
def list_patients(
    q: str | None = Query(None, max_length=100, description="Tìm theo tên hoặc mã bệnh nhân"),
    page: int = Query(1, ge=1),
    page_size: int = Query(20, ge=1, le=100),
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> PatientPage:
    items, total = patient_service.list_patients(db, user, q, page, page_size)
    return PatientPage(items=[PatientOut.model_validate(p) for p in items], total=total, page=page, page_size=page_size)


@router.get("/{patient_id}", response_model=PatientOut)
def get_patient(patient_id: int, user: User = Depends(get_current_user), db: Session = Depends(get_db)) -> PatientOut:
    return PatientOut.model_validate(patient_service.get_patient(db, user, patient_id))


@router.put("/{patient_id}", response_model=PatientOut)
def update_patient(
    patient_id: int, body: PatientUpdate, user: User = Depends(get_current_user), db: Session = Depends(get_db)
) -> PatientOut:
    return PatientOut.model_validate(patient_service.update_patient(db, user, patient_id, body))


@router.delete("/{patient_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_patient(patient_id: int, user: User = Depends(get_current_user), db: Session = Depends(get_db)) -> Response:
    patient_service.soft_delete_patient(db, user, patient_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)
