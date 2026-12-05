from fastapi import APIRouter, Depends, status
from fastapi.responses import FileResponse
from fastapi.responses import StreamingResponse
import io
from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload

from backend.app.api.deps import get_current_user, get_db, get_settings, get_storage
from backend.app.core.config import Settings
from backend.app.core.errors import NotFoundError
from backend.app.models import Analysis, Patient, Report, User
from backend.app.schemas.analysis import ReportCreate, ReportOut
from backend.app.services import analysis_service, report_service
from backend.app.services.storage import LocalStorage

router = APIRouter(prefix="/api/reports", tags=["reports"])


def _excel_response(rows, filename: str) -> StreamingResponse:
    """Build an authenticated workbook without persisting a second copy of report data."""
    from openpyxl import Workbook
    from openpyxl.styles import Font, PatternFill

    wb = Workbook()
    ws = wb.active
    ws.title = "Analysis"
    ws.append(["Analysis ID", "Patient ID", "Patient code", "Patient name", "Status", "Predicted class", "Confidence", "Model", "Created at"])
    for item in rows:
        analysis = item
        patient = getattr(analysis, "patient", None)
        ws.append([analysis.id, analysis.patient_id, getattr(patient, "patient_code", ""), getattr(patient, "full_name", ""), analysis.analysis_status, analysis.predicted_class or "", analysis.confidence, analysis.model_name or "", analysis.created_at.isoformat() if analysis.created_at else ""])
    for cell in ws[1]:
        cell.font = Font(bold=True, color="FFFFFF")
        cell.fill = PatternFill("solid", fgColor="355E4B")
    ws.freeze_panes = "A2"
    ws.auto_filter.ref = ws.dimensions
    for column in ws.columns:
        ws.column_dimensions[column[0].column_letter].width = min(32, max(14, max(len(str(cell.value or "")) for cell in column) + 2))
    output = io.BytesIO()
    wb.save(output)
    output.seek(0)
    return StreamingResponse(output, media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", headers={"Content-Disposition": f'attachment; filename="{filename}"', "Cache-Control": "private, no-store"})


@router.post("", response_model=ReportOut, status_code=status.HTTP_201_CREATED)
def create_report(
    body: ReportCreate,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
    storage: LocalStorage = Depends(get_storage),
) -> ReportOut:
    analysis = analysis_service.get_analysis(db, user, body.analysis_id)
    patient = db.get(Patient, analysis.patient_id)
    report = report_service.create_report(
        db, analysis, patient, storage, settings, doctor_notes=body.doctor_notes
    )
    return ReportOut.model_validate(report)


@router.get("", response_model=list[ReportOut])
def list_reports(user: User = Depends(get_current_user), db: Session = Depends(get_db)) -> list[ReportOut]:
    rows = db.scalars(
        select(Report)
        .where(Report.analysis_id.in_(analysis_service.visible_ids(user)))
        .order_by(Report.created_at.desc(), Report.id.desc())
        .limit(100)
    ).all()
    return [ReportOut.model_validate(r) for r in rows]


@router.get("/export-excel/{analysis_id}")
def export_analysis_excel(analysis_id: int, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    analysis = analysis_service.get_analysis(db, user, analysis_id)
    return _excel_response([analysis], f"analysis-{analysis_id}.xlsx")


@router.get("/export-all-excel")
def export_all_excel(user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    rows = db.scalars(select(Analysis).options(selectinload(Analysis.patient)).where(Analysis.id.in_(analysis_service.visible_ids(user))).order_by(Analysis.created_at.desc())).all()
    return _excel_response(rows, "analyses.xlsx")


@router.get("/{report_id}/download")
def download_report(
    report_id: int,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
    storage: LocalStorage = Depends(get_storage),
) -> FileResponse:
    report = db.get(Report, report_id)
    if report is None:
        raise NotFoundError("Không tìm thấy báo cáo")
    analysis_service.get_analysis(db, user, report.analysis_id)  # kiểm tra quyền; không có quyền -> 404
    path = storage.resolve(report.report_path)
    if not path.is_file():
        raise NotFoundError("File báo cáo không còn tồn tại")
    return FileResponse(
        path,
        media_type="application/pdf",
        filename=f"bao-cao-phan-tich-{report.analysis_id}.pdf",
        headers={"Cache-Control": "private, no-store", "X-Content-Type-Options": "nosniff"},
    )
