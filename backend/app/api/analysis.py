from pathlib import Path
from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException
from sqlalchemy.orm import Session, joinedload
from backend.app.core.deps import get_current_user
from backend.app.core import config
from backend.app.database.session import get_db
from backend.app.models import Analysis, Patient, User
from backend.app.schemas.common import AnalysisCreate, AnalysisDetailOut, AnalysisOut, DiagnosisOut
from backend.app.services.inference_pipeline import run_analysis

router = APIRouter(prefix="/analysis", tags=["analysis"], dependencies=[Depends(get_current_user)])


@router.post("/predict", response_model=AnalysisOut, status_code=202)
def predict(payload: AnalysisCreate, background_tasks: BackgroundTasks, db: Session = Depends(get_db), user: User = Depends(get_current_user)):
    patient = db.get(Patient, int(payload.patient_id))
    if not patient: raise HTTPException(status_code=404, detail="Patient not found")
    path = Path(payload.image_path).resolve()
    upload_root = (config.STORAGE_DIR / "uploads").resolve()
    if not path.is_file() or (path != upload_root and upload_root not in path.parents):
        raise HTTPException(status_code=422, detail="image_path must refer to an uploaded image")
    row = Analysis(patient_id=int(patient.id), user_id=int(user.id), task_type=payload.task_type, model_name="pending", analysis_status="queued", original_image_url=str(path), doctor_notes=payload.doctor_notes)
    db.add(row); db.commit(); db.refresh(row)
    background_tasks.add_task(run_analysis, int(row.id), str(path))
    return row


@router.get("", response_model=list[AnalysisOut])
def list_analysis(skip: int = 0, limit: int = 100, db: Session = Depends(get_db)):
    return db.query(Analysis).options(joinedload(Analysis.patient)).order_by(Analysis.id.desc()).offset(skip).limit(min(limit, 500)).all()


@router.get("/{analysis_id}", response_model=AnalysisDetailOut)
def get_analysis(analysis_id: int, db: Session = Depends(get_db)):
    row = db.query(Analysis).options(joinedload(Analysis.patient), joinedload(Analysis.diagnoses)).filter(Analysis.id == analysis_id).first()
    if not row: raise HTTPException(status_code=404, detail="Analysis not found")
    return row


@router.get("/{analysis_id}/status")
def analysis_status(analysis_id: int, db: Session = Depends(get_db)):
    row = db.get(Analysis, analysis_id)
    if not row: raise HTTPException(status_code=404, detail="Analysis not found")
    return {"id": int(row.id), "status": row.analysis_status, "predicted_label": row.predicted_label}


@router.get("/{analysis_id}/result", response_model=AnalysisDetailOut)
def analysis_result(analysis_id: int, db: Session = Depends(get_db)):
    return get_analysis(analysis_id, db)

