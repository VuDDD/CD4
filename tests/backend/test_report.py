from datetime import date, datetime
from types import SimpleNamespace

import pytest
from PIL import Image

from backend.app.services.report_service import build_report_pdf, verify_pdf


def _fixtures(tmp_path):
    img = tmp_path / "goc.png"
    heat = tmp_path / "heat.png"
    Image.new("RGB", (200, 150), (180, 120, 100)).save(img)
    Image.new("RGB", (200, 150), (255, 0, 0)).save(heat)
    patient = SimpleNamespace(
        patient_code="BN-0001", full_name="Nguyễn Thị Hương", date_of_birth=date(1990, 5, 17), gender="female"
    )
    details = [
        SimpleNamespace(disease_class="eczema", probability=0.7),
        SimpleNamespace(disease_class="acne", probability=0.1),
        SimpleNamespace(disease_class="normal", probability=0.1),
        SimpleNamespace(disease_class="psoriasis", probability=0.1),
    ]
    analysis = SimpleNamespace(
        id=5, created_at=datetime(2026, 12, 4, 8, 0, 0), model_name="TEST-MODEL", model_version="test-0",
        predicted_class="eczema", confidence=0.7, analysis_status="completed", details=details,
    )
    return img, heat, patient, analysis


def test_pdf_with_vietnamese_is_valid(tmp_path, settings):
    img, heat, patient, analysis = _fixtures(tmp_path)
    out = tmp_path / "bao-cao.pdf"
    build_report_pdf(out, patient=patient, analysis=analysis, image_file=img, heatmap_file=heat,
                     settings=settings, generated_at=datetime(2026, 12, 4, 9, 0, 0))
    verify_pdf(out)
    pypdf = pytest.importorskip("pypdf")
    text = "".join(page.extract_text() for page in pypdf.PdfReader(str(out)).pages)
    assert "Nguyễn Thị Hương" in text
    assert "Viêm da cơ địa" in text
    assert "KHÔNG phải mặt nạ phân vùng" in text


def test_pdf_without_heatmap_states_it_honestly(tmp_path, settings):
    img, _heat, patient, analysis = _fixtures(tmp_path)
    out = tmp_path / "khong-heatmap.pdf"
    build_report_pdf(out, patient=patient, analysis=analysis, image_file=img, heatmap_file=None,
                     settings=settings, generated_at=datetime(2026, 12, 4, 9, 0, 0))
    verify_pdf(out)
    pypdf = pytest.importorskip("pypdf")
    text = "".join(page.extract_text() for page in pypdf.PdfReader(str(out)).pages)
    assert "Không có bản đồ giải thích" in text


def test_verify_pdf_rejects_garbage(tmp_path):
    from backend.app.core.errors import InferenceError

    bad = tmp_path / "bad.pdf"
    bad.write_bytes(b"not a pdf")
    with pytest.raises(InferenceError):
        verify_pdf(bad)
