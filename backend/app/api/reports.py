import uuid
from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import Response
from sqlalchemy.orm import Session, joinedload
from backend.app.core.deps import get_current_user
from backend.app.database.session import get_db
from backend.app.models import Analysis, Patient, Report, User
from backend.app.services.excel_generator import export_all_excel, export_case_excel
from backend.app.services.pdf_generator import generate_case_pdf

router = APIRouter(prefix="/reports", tags=["reports"], dependencies=[Depends(get_current_user)])


def _analysis(db, analysis_id):
    row = db.query(Analysis).options(joinedload(Analysis.patient), joinedload(Analysis.diagnoses)).filter(Analysis.id == int(analysis_id)).first()
    if not row: raise HTTPException(status_code=404, detail="Analysis not found")
    return row


@router.post("/generate/{analysis_id}")
def generate_pdf(analysis_id: int, db: Session = Depends(get_db), user: User = Depends(get_current_user)):
    row = _analysis(db, analysis_id)
    content = generate_case_pdf(row, row.patient, row.diagnoses)
    record = Report(analysis_id=int(row.id), report_code="RPT-" + uuid.uuid4().hex[:12].upper(), doctor_notes=row.doctor_notes)
    db.add(record); db.commit()
    return Response(content, media_type="application/pdf", headers={"Content-Disposition": f"attachment; filename=analysis-{row.id}.pdf"})


@router.get("/{report_id}/download")
def download_pdf(report_id: int, db: Session = Depends(get_db)):
    record = db.get(Report, report_id)
    if not record: raise HTTPException(status_code=404, detail="Report not found")
    row = _analysis(db, record.analysis_id)
    content = generate_case_pdf(row, row.patient, row.diagnoses)
    return Response(content, media_type="application/pdf", headers={"Content-Disposition": f"attachment; filename={record.report_code}.pdf"})


@router.post("/export-excel/{analysis_id}")
def export_one(analysis_id: int, db: Session = Depends(get_db), user: User = Depends(get_current_user)):
    row = _analysis(db, analysis_id)
    content = export_case_excel(row, row.patient, row.diagnoses)
    return Response(content, media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", headers={"Content-Disposition": f"attachment; filename=analysis-{row.id}.xlsx"})


@router.get("/export-all-excel")
def export_all(db: Session = Depends(get_db), user: User = Depends(get_current_user)):
    patients = db.query(Patient).order_by(Patient.id).all()
    analyses = db.query(Analysis).options(joinedload(Analysis.patient), joinedload(Analysis.diagnoses)).order_by(Analysis.id).all()
    content = export_all_excel(patients, analyses)
    return Response(content, media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", headers={"Content-Disposition": "attachment; filename=skin-analysis-register.xlsx"})

