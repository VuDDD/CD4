"""Sinh báo cáo PDF (ReportLab) hỗ trợ tiếng Việt Unicode, rồi kiểm tra file sau khi tạo."""
import io
import logging
import uuid
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING
from xml.sax.saxutils import escape

from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Image, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
from backend.app.core.config import Settings
from backend.app.core.errors import BadRequestError, InferenceError
from backend.app.core.timeutil import utcnow
from backend.app.services.storage import LocalStorage

if TYPE_CHECKING:  # tránh import ORM khi chỉ cần dựng PDF (dễ test độc lập)
    from sqlalchemy.orm import Session

    from backend.app.models import Analysis, Patient, Report

logger = logging.getLogger(__name__)

FONT_REGULAR = "CD4-Regular"
FONT_BOLD = "CD4-Bold"

CLASS_LABELS_VI = {
    "acne": "Mụn trứng cá",
    "eczema": "Viêm da cơ địa",
    "normal": "Da bình thường",
    "psoriasis": "Bệnh vảy nến",
}
GENDER_LABELS_VI = {"male": "Nam", "female": "Nữ", "other": "Khác"}

DISCLAIMER = (
    "Báo cáo này do hệ thống AI hỗ trợ tạo ra, chỉ mang tính tham khảo. Kết quả không thay thế "
    "chẩn đoán, kê đơn hay tư vấn của bác sĩ. Vui lòng đến gặp bác sĩ da liễu để được thăm khám."
)
HEATMAP_NOTE = (
    "Bản đồ nhiệt (Grad-CAM/HiResCAM) chỉ cho biết vùng ảnh ảnh hưởng đến quyết định của mô hình; "
    "đây KHÔNG phải mặt nạ phân vùng tổn thương."
)


def _font_candidates(settings: Settings) -> list[tuple[Path, Path | None]]:
    pairs: list[tuple[str | Path, str | Path | None]] = []
    if settings.pdf_font_path:
        pairs.append((settings.pdf_font_path, settings.pdf_font_bold_path))
    assets = Path(__file__).resolve().parents[1] / "assets" / "fonts"
    pairs.append((assets / "DejaVuSans.ttf", assets / "DejaVuSans-Bold.ttf"))
    try:  # matplotlib (đã có trong requirements của CD4) kèm sẵn DejaVu Sans
        import matplotlib

        mpl = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
        pairs.append((mpl / "DejaVuSans.ttf", mpl / "DejaVuSans-Bold.ttf"))
    except ImportError:
        pass
    pairs += [
        ("C:/Windows/Fonts/arial.ttf", "C:/Windows/Fonts/arialbd.ttf"),
        ("C:/Windows/Fonts/segoeui.ttf", "C:/Windows/Fonts/segoeuib.ttf"),
        ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
        ("/Library/Fonts/Arial Unicode.ttf", None),
    ]
    return [(Path(r), Path(b) if b else None) for r, b in pairs]


def register_fonts(settings: Settings) -> None:
    """Đăng ký font hỗ trợ tiếng Việt. Không tìm được font thì báo lỗi, không xuất PDF lỗi dấu."""
    if FONT_REGULAR in pdfmetrics.getRegisteredFontNames():
        return
    for regular, bold in _font_candidates(settings):
        if regular.is_file():
            pdfmetrics.registerFont(TTFont(FONT_REGULAR, str(regular)))
            bold_file = bold if bold is not None and bold.is_file() else regular
            pdfmetrics.registerFont(TTFont(FONT_BOLD, str(bold_file)))
            pdfmetrics.registerFontFamily(FONT_REGULAR, normal=FONT_REGULAR, bold=FONT_BOLD)
            return
    raise InferenceError(
        "Không tìm thấy font Unicode để tạo PDF tiếng Việt. Đặt PDF_FONT_PATH trỏ tới file .ttf (ví dụ Arial)."
    )


def _styles() -> dict[str, ParagraphStyle]:
    return {
        "title": ParagraphStyle("title", fontName=FONT_BOLD, fontSize=18, leading=24, alignment=TA_CENTER, spaceAfter=6),
        "h2": ParagraphStyle("h2", fontName=FONT_BOLD, fontSize=12, leading=16, spaceBefore=10, spaceAfter=4),
        "body": ParagraphStyle("body", fontName=FONT_REGULAR, fontSize=10, leading=14),
        "small": ParagraphStyle("small", fontName=FONT_REGULAR, fontSize=8.5, leading=12, textColor=colors.HexColor("#555555")),
        "warn": ParagraphStyle("warn", fontName=FONT_REGULAR, fontSize=9, leading=13, textColor=colors.HexColor("#8a1c1c")),
    }


def _p(text: str, style: ParagraphStyle) -> Paragraph:
    return Paragraph(escape(text), style)


def _image_flowable(path: Path, max_width: float, max_height: float) -> Image:
    with PILImage.open(path) as img:
        img = img.convert("RGB")
        img.thumbnail((1200, 1200))
        buffer = io.BytesIO()
        img.save(buffer, format="JPEG", quality=88)
        width, height = img.size
    scale = min(max_width / width, max_height / height)
    buffer.seek(0)
    return Image(buffer, width=width * scale, height=height * scale)


def build_report_pdf(
    output_path: Path,
    *,
    patient: "Patient",
    analysis: "Analysis",
    image_file: Path,
    heatmap_file: Path | None,
    settings: Settings,
    generated_at: datetime,
    doctor_notes: str | None = None,
) -> None:
    register_fonts(settings)
    st = _styles()
    doc = SimpleDocTemplate(
        str(output_path), pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=1.8 * cm, bottomMargin=1.8 * cm,
        title=f"Báo cáo phân tích #{analysis.id}", author="CD4 Skin Disease AI",
    )
    grid = TableStyle([
        ("FONTNAME", (0, 0), (-1, -1), FONT_REGULAR),
        ("FONTSIZE", (0, 0), (-1, -1), 10),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#bbbbbb")),
        ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#f1f4f8")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ])

    story: list = [_p("BÁO CÁO PHÂN TÍCH ẢNH DA BẰNG AI", st["title"]), Spacer(1, 6)]

    story.append(_p("1. Thông tin hồ sơ", st["h2"]))
    dob = patient.date_of_birth.strftime("%d/%m/%Y") if patient.date_of_birth else "—"
    rows = [
        ["Mã bệnh nhân", patient.patient_code],
        ["Họ và tên", patient.full_name],
        ["Ngày sinh", dob],
        ["Giới tính", GENDER_LABELS_VI.get(patient.gender or "", "—")],
    ]
    story.append(Table([[_p(a, st["body"]), _p(b, st["body"])] for a, b in rows], colWidths=[4.5 * cm, 12.5 * cm], style=grid))

    story.append(_p("2. Thông tin phân tích", st["h2"]))
    rows = [
        ["Mã phân tích", str(analysis.id)],
        ["Thời gian phân tích", analysis.created_at.strftime("%d/%m/%Y %H:%M:%S") + " (UTC)"],
        ["Mô hình", analysis.model_name or "—"],
        ["Phiên bản mô hình", analysis.model_version or "—"],
        ["Thời gian xuất báo cáo", generated_at.strftime("%d/%m/%Y %H:%M:%S") + " (UTC)"],
    ]
    story.append(Table([[_p(a, st["body"]), _p(b, st["body"])] for a, b in rows], colWidths=[4.5 * cm, 12.5 * cm], style=grid))

    story.append(_p("3. Kết quả phân loại", st["h2"]))
    label = CLASS_LABELS_VI.get(analysis.predicted_class or "", analysis.predicted_class or "—")
    confidence = f"{analysis.confidence * 100:.2f}%" if analysis.confidence is not None else "—"
    story.append(_p(f"Nhóm dự đoán: {label} ({analysis.predicted_class}) — độ tin cậy mô hình: {confidence}", st["body"]))
    story.append(_p("Độ tin cậy là đầu ra softmax của mô hình, chưa phải xác suất chẩn đoán đã được hiệu chuẩn.", st["small"]))
    if analysis.analysis_status == "needs_review":
        story.append(_p("Mô hình đánh dấu kết quả này cần được xem xét lại (độ tin cậy thấp).", st["warn"]))
    story.append(Spacer(1, 4))

    prob_rows = [[_p("Nhóm", st["body"]), _p("Xác suất", st["body"])]]
    for d in analysis.details:
        prob_rows.append([
            _p(f"{CLASS_LABELS_VI.get(d.disease_class, d.disease_class)} ({d.disease_class})", st["body"]),
            _p(f"{d.probability * 100:.2f}%", st["body"]),
        ])
    prob_style = TableStyle(list(grid.getCommands()) + [("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e3eaf3"))])
    story.append(Table(prob_rows, colWidths=[12 * cm, 5 * cm], style=prob_style))

    story.append(_p("4. Hình ảnh", st["h2"]))
    left = [_image_flowable(image_file, 8 * cm, 8 * cm), _p("Ảnh gốc", st["small"])]
    if heatmap_file is not None:
        right = [_image_flowable(heatmap_file, 8 * cm, 8 * cm), _p("Bản đồ nhiệt giải thích mô hình", st["small"])]
    else:
        right = [_p("Không có bản đồ giải thích cho lượt phân tích này.", st["small"])]
    story.append(Table([[left, right]], colWidths=[8.5 * cm, 8.5 * cm], style=TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP")])))
    if heatmap_file is not None:
        story.append(_p(HEATMAP_NOTE, st["small"]))

    story.append(_p("5. Ghi chú của bác sĩ", st["h2"]))
    story.append(_p((doctor_notes or "").strip() or "—", st["body"]))

    story.append(Spacer(1, 12))
    story.append(_p("Cảnh báo y khoa", st["h2"]))
    story.append(_p(DISCLAIMER, st["warn"]))

    doc.build(story)


def verify_pdf(path: Path) -> None:
    """Kiểm tra file PDF sau khi tạo; ném lỗi nếu hỏng."""
    data = path.read_bytes() if path.is_file() else b""
    if len(data) < 1000 or not data.startswith(b"%PDF") or b"%%EOF" not in data[-1024:]:
        raise InferenceError("File PDF được tạo ra không hợp lệ")
    try:
        from pypdf import PdfReader  # tùy chọn
    except ImportError:
        return
    if len(PdfReader(str(path)).pages) < 1:
        raise InferenceError("File PDF không có trang nào")


def create_report(
    db: "Session",
    analysis: "Analysis",
    patient: "Patient",
    storage: LocalStorage,
    settings: Settings,
    doctor_notes: str | None = None,
) -> "Report":
    from backend.app.models import Report
    from backend.app.models.analysis import STATUS_COMPLETED, STATUS_NEEDS_REVIEW

    if analysis.analysis_status not in (STATUS_COMPLETED, STATUS_NEEDS_REVIEW) or not analysis.details:
        raise BadRequestError("Lượt phân tích chưa hoàn thành, chưa thể xuất báo cáo")

    heatmap_rel = next((d.explanation_path for d in analysis.details if d.explanation_path), None)
    heatmap_file = storage.resolve(heatmap_rel) if heatmap_rel else None
    if heatmap_file is not None and not heatmap_file.is_file():
        heatmap_file = None

    reports_dir = storage.resolve("reports")
    reports_dir.mkdir(parents=True, exist_ok=True)
    relative = f"reports/analysis_{analysis.id}_{uuid.uuid4().hex[:12]}.pdf"
    target = storage.resolve(relative)
    try:
        build_report_pdf(
            target,
            patient=patient,
            analysis=analysis,
            image_file=storage.resolve(analysis.image_path),
            heatmap_file=heatmap_file,
            settings=settings,
            generated_at=utcnow(),
            doctor_notes=doctor_notes,
        )
        verify_pdf(target)
    except Exception:
        target.unlink(missing_ok=True)
        raise

    report = Report(analysis_id=analysis.id, report_path=relative)
    db.add(report)
    db.commit()
    return report
