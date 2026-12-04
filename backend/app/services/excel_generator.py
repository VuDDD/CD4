"""Excel exports for an individual case and the clinic's case register."""
from io import BytesIO
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill
from openpyxl.utils import get_column_letter


def _finish_sheet(ws):
    ws.freeze_panes = "A2"
    ws.auto_filter.ref = ws.dimensions
    for cell in ws[1]: cell.font = Font(bold=True, color="FFFFFF"); cell.fill = PatternFill("solid", fgColor="17324D")
    for column in ws.columns:
        width = min(48, max(12, max((len(str(c.value or "")) for c in column), default=10) + 2))
        ws.column_dimensions[get_column_letter(column[0].column)].width = width


def export_case_excel(analysis, patient, diagnoses):
    wb = Workbook(); summary = wb.active; summary.title = "Analysis"
    summary.append(["Field", "Value"])
    for name, value in [("Analysis ID", int(analysis.id)), ("Patient code", patient.patient_code), ("Patient name", patient.full_name), ("Created", analysis.created_at.isoformat()), ("Status", analysis.analysis_status), ("Model", analysis.model_name), ("Prediction", analysis.predicted_label), ("Confidence", float(analysis.confidence_score) if analysis.confidence_score is not None else None), ("Risk", analysis.risk_level), ("Lesion area mm2", float(analysis.lesion_area_mm2) if analysis.lesion_area_mm2 is not None else None), ("Asymmetry", float(analysis.asymmetry_index) if analysis.asymmetry_index is not None else None), ("Border irregularity", float(analysis.border_irregularity) if analysis.border_irregularity is not None else None), ("Color variance", float(analysis.color_variance) if analysis.color_variance is not None else None), ("Doctor notes", analysis.doctor_notes)]: summary.append([name, value])
    detail = wb.create_sheet("Diagnosis details"); detail.append(["Class code", "Class name", "Probability", "Area pixels", "Area percent"])
    for row in diagnoses: detail.append([str(row.class_code), str(row.class_name), float(row.probability), int(row.area_pixels) if row.area_pixels is not None else None, float(row.area_percentage) if row.area_percentage is not None else None])
    _finish_sheet(summary); _finish_sheet(detail)
    output = BytesIO(); wb.save(output); return output.getvalue()


def export_all_excel(patients, analyses):
    wb = Workbook(); ps = wb.active; ps.title = "Patients"; ps.append(["ID", "Patient code", "Full name", "Gender", "Date of birth", "Phone", "Skin phototype", "Created"])
    for p in patients: ps.append([int(p.id), p.patient_code, p.full_name, p.gender, p.date_of_birth.isoformat() if p.date_of_birth else None, p.phone_number, p.skin_phototype, p.created_at.isoformat()])
    ac = wb.create_sheet("Analyses"); ac.append(["ID", "Patient code", "Patient name", "Status", "Model", "Prediction", "Confidence", "Risk", "Created"])
    dx = wb.create_sheet("Diagnosis details"); dx.append(["Analysis ID", "Patient code", "Class code", "Class name", "Probability", "Area pixels", "Area percent"])
    for a in analyses:
        ac.append([int(a.id), a.patient_code, a.patient_name, a.analysis_status, a.model_name, a.predicted_label, float(a.confidence_score) if a.confidence_score is not None else None, a.risk_level, a.created_at.isoformat()])
        for d in a.diagnoses: dx.append([int(a.id), a.patient_code, d.class_code, d.class_name, float(d.probability), int(d.area_pixels) if d.area_pixels is not None else None, float(d.area_percentage) if d.area_percentage is not None else None])
    for ws in wb.worksheets: _finish_sheet(ws)
    output = BytesIO(); wb.save(output); return output.getvalue()

