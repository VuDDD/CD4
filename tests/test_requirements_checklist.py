"""Structural checks for the phase 4 frontend and authenticated export routes."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_frontend_application_and_build_script_exist():
    package = (ROOT / "frontend" / "package.json").read_text(encoding="utf-8")
    assert '"build": "tsc -b && vite build"' in package
    for path in (
        "frontend/src/pages/Login.tsx",
        "frontend/src/pages/Dashboard.tsx",
        "frontend/src/pages/Patients.tsx",
        "frontend/src/pages/AnalysisStudio.tsx",
        "frontend/src/pages/Reports.tsx",
        "frontend/src/components/CanvasViewer.tsx",
        "frontend/src/services/api.ts",
        "frontend/src/context/AuthContext.tsx",
    ):
        assert (ROOT / path).is_file(), path


def test_demo_seed_does_not_invent_diagnoses():
    seed = (ROOT / "scripts" / "seed_demo.py").read_text(encoding="utf-8")
    assert "Hồ sơ minh họa tổng hợp" in seed
    assert "không tạo ca hoặc báo cáo chẩn đoán giả" in seed


def test_reports_expose_authenticated_excel_endpoints():
    reports = (ROOT / "backend" / "app" / "api" / "reports.py").read_text(encoding="utf-8")
    assert '"/export-excel/{analysis_id}"' in reports
    assert '"/export-all-excel"' in reports
    assert "get_current_user" in reports
