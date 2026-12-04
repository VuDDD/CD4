import csv
from pathlib import Path
from fastapi import APIRouter, Depends
from sqlalchemy import func
from sqlalchemy.orm import Session
from backend.app.core.config import PROJECT_DIR
from backend.app.core.deps import get_current_user
from backend.app.database.session import get_db
from backend.app.models import Analysis, Patient
from backend.app.services.inference_pipeline import CLASS_NAMES

router = APIRouter(prefix="/dashboard", tags=["dashboard"], dependencies=[Depends(get_current_user)])


@router.get("/statistics")
def statistics(db: Session = Depends(get_db)):
    return {"patients": int(db.query(func.count(Patient.id)).scalar() or 0), "analyses": int(db.query(func.count(Analysis.id)).scalar() or 0), "completed": int(db.query(func.count(Analysis.id)).filter(Analysis.analysis_status == "completed").scalar() or 0), "pending": int(db.query(func.count(Analysis.id)).filter(Analysis.analysis_status.in_(["queued", "processing"])).scalar() or 0)}


@router.get("/recent-analyses")
def recent_analyses(db: Session = Depends(get_db)):
    return [{"id": int(a.id), "patient_code": a.patient_code, "patient_name": a.patient_name, "status": a.analysis_status, "predicted_label": a.predicted_label, "created_at": a.created_at.isoformat()} for a in db.query(Analysis).order_by(Analysis.id.desc()).limit(10).all()]


@router.get("/disease-distribution")
def disease_distribution(db: Session = Depends(get_db)):
    counts = dict(db.query(Analysis.predicted_label, func.count(Analysis.id)).filter(Analysis.predicted_label.is_not(None)).group_by(Analysis.predicted_label).all())
    return [{"class_code": name, "count": int(counts.get(name, 0))} for name in CLASS_NAMES]


@router.get("/model-performance")
def model_performance():
    root = PROJECT_DIR / "ai" / "checkpoints"
    results = []
    if root.is_dir():
        for path in sorted(root.glob("*_training_history.csv")):
            try:
                with path.open(newline="", encoding="utf-8-sig") as stream:
                    rows = list(csv.DictReader(stream))
                last = rows[-1] if rows else {}
                results.append({"model_name": path.name.removesuffix("_training_history.csv"), "epochs": len(rows), "last_epoch": last})
            except (OSError, csv.Error):
                continue
    return results

