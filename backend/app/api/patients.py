from datetime import datetime
from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy.orm import Session
from backend.app.core.deps import get_current_user
from backend.app.database.session import get_db
from backend.app.models import Patient, User
from backend.app.schemas.common import PatientCreate, PatientOut, PatientUpdate

router = APIRouter(prefix="/patients", tags=["patients"], dependencies=[Depends(get_current_user)])


def _new_code(db):
    year = datetime.now().year
    prefix = f"PAT-{year}-"
    last = db.query(Patient.patient_code).filter(Patient.patient_code.like(prefix + "%")).order_by(Patient.id.desc()).first()
    number = int(last[0].rsplit("-", 1)[1]) + 1 if last else 1
    return f"{prefix}{number:04d}"


@router.get("", response_model=list[PatientOut])
def list_patients(q: str | None = Query(None), skip: int = 0, limit: int = Query(100, le=500), db: Session = Depends(get_db)):
    query = db.query(Patient)
    if q:
        query = query.filter((Patient.full_name.ilike(f"%{q}%")) | (Patient.patient_code.ilike(f"%{q}%")) | (Patient.phone_number.ilike(f"%{q}%")))
    return query.order_by(Patient.id.desc()).offset(skip).limit(limit).all()


@router.post("", response_model=PatientOut, status_code=201)
def create_patient(payload: PatientCreate, db: Session = Depends(get_db), user: User = Depends(get_current_user)):
    data = payload.model_dump()
    if not data["full_name"].strip():
        raise HTTPException(status_code=422, detail="full_name is required")
    patient = Patient(**data, patient_code=_new_code(db))
    db.add(patient); db.commit(); db.refresh(patient)
    return patient


@router.get("/{patient_id}", response_model=PatientOut)
def get_patient(patient_id: int, db: Session = Depends(get_db)):
    patient = db.get(Patient, patient_id)
    if not patient: raise HTTPException(status_code=404, detail="Patient not found")
    return patient


@router.put("/{patient_id}", response_model=PatientOut)
def update_patient(patient_id: int, payload: PatientUpdate, db: Session = Depends(get_db)):
    patient = db.get(Patient, patient_id)
    if not patient: raise HTTPException(status_code=404, detail="Patient not found")
    for key, value in payload.model_dump().items(): setattr(patient, key, value)
    db.commit(); db.refresh(patient)
    return patient


@router.delete("/{patient_id}", status_code=204)
def delete_patient(patient_id: int, db: Session = Depends(get_db)):
    patient = db.get(Patient, patient_id)
    if not patient: raise HTTPException(status_code=404, detail="Patient not found")
    db.delete(patient); db.commit()

