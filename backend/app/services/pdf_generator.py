"""A4 PDF case report with Unicode font fallback and optional image panels."""
from io import BytesIO
from pathlib import Path
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Image, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


def _register_font():
    candidates = [Path("C:/Windows/Fonts/arial.ttf"), Path("C:/Windows/Fonts/arialbd.ttf"), Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")]
    regular = next((path for path in candidates if path.name.lower() in {"arial.ttf", "dejavusans.ttf"} and path.is_file()), None)
    if regular:
        try:
            if "SkinUnicode" not in pdfmetrics.getRegisteredFontNames(): pdfmetrics.registerFont(TTFont("SkinUnicode", str(regular)))
            return "SkinUnicode"
        except (OSError, ValueError):
            pass
    return "Helvetica"


def generate_case_pdf(analysis, patient, diagnoses, output=None):
    buffer = BytesIO() if output is None else output
    doc = SimpleDocTemplate(buffer, pagesize=A4, rightMargin=16*mm, leftMargin=16*mm, topMargin=14*mm, bottomMargin=14*mm, title="Skin analysis report")
    font = _register_font(); styles = getSampleStyleSheet()
    title = ParagraphStyle("SkinTitle", parent=styles["Title"], fontName=font, alignment=TA_CENTER, textColor=colors.HexColor("#17324d"))
    body = ParagraphStyle("SkinBody", parent=styles["BodyText"], fontName=font, leading=14)
    story = [Paragraph("DERMATOLOGY SKIN ANALYSIS REPORT", title), Spacer(1, 5*mm)]
    info = [["Patient code", patient.patient_code], ["Patient name", patient.full_name], ["Date", analysis.created_at.strftime("%Y-%m-%d %H:%M")], ["Model", analysis.model_name], ["Prediction", analysis.predicted_label or "Pending"], ["Confidence", f"{analysis.confidence_score:.1%}" if analysis.confidence_score is not None else "—"]]
    table = Table(info, colWidths=[42*mm, 125*mm]); table.setStyle(TableStyle([("BACKGROUND",(0,0),(0,-1),colors.HexColor("#eaf0f5")),("GRID",(0,0),(-1,-1),.35,colors.lightgrey),("FONTNAME",(0,0),(-1,-1),font),("PADDING",(0,0),(-1,-1),6)])); story.append(table)
    story += [Spacer(1, 4*mm), Paragraph("Clinical measurements", styles["Heading2"])]
    measurements = [["Metric", "Value"], ["Risk review", analysis.risk_level or "Not assessed"], ["Lesion area (mm²)", str(analysis.lesion_area_mm2 if analysis.lesion_area_mm2 is not None else "—")], ["Asymmetry index", str(analysis.asymmetry_index if analysis.asymmetry_index is not None else "—")], ["Border irregularity", str(analysis.border_irregularity if analysis.border_irregularity is not None else "—")], ["Color variance", str(analysis.color_variance if analysis.color_variance is not None else "—")]]
    mt = Table(measurements, colWidths=[84*mm,83*mm]); mt.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),colors.HexColor("#d7e6f2")),("GRID",(0,0),(-1,-1),.35,colors.lightgrey),("FONTNAME",(0,0),(-1,-1),font),("PADDING",(0,0),(-1,-1),5)])); story.append(mt)
    story += [Spacer(1, 4*mm), Paragraph("Class probabilities", styles["Heading2"])]
    probs = [["Class", "Probability", "Area (px)", "Area (%)"]] + [[d.class_code, f"{float(d.probability):.2%}", str(d.area_pixels if d.area_pixels is not None else "—"), str(d.area_percentage if d.area_percentage is not None else "—")] for d in diagnoses]
    for name in ("MEL", "NV", "BCC", "AKIEC", "BKL", "DF", "VASC"):
        if not any(row[0] == name for row in probs[1:]): probs.append([name, "—", "—", "—"])
    pt = Table(probs, colWidths=[42*mm,42*mm,42*mm,41*mm]); pt.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),colors.HexColor("#d7e6f2")),("GRID",(0,0),(-1,-1),.35,colors.lightgrey),("FONTNAME",(0,0),(-1,-1),font),("PADDING",(0,0),(-1,-1),4)])); story.append(pt)
    for label, path in (("Original image", analysis.original_image_url), ("Lesion overlay", analysis.mask_overlay_url), ("Grad-CAM", analysis.gradcam_overlay_url)):
        if path and Path(path).is_file():
            story += [Spacer(1,3*mm), Paragraph(label, styles["Heading3"]), Image(path, width=55*mm, height=45*mm, kind="proportional")]
    notes = (analysis.doctor_notes or "").replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace("\n", "<br/>")
    story += [Spacer(1,5*mm), Paragraph("Doctor notes", styles["Heading2"]), Paragraph(notes or "—", body), Spacer(1,10*mm), Paragraph("Doctor signature: ______________________________", body)]
    doc.build(story)
    return buffer.getvalue() if isinstance(buffer, BytesIO) else None

