"""Integration coverage for the Task 3 REST API on an isolated SQLite database."""
import io
import os
import uuid
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker


@pytest.fixture()
def api(tmp_path, monkeypatch):
    db_path = tmp_path / "test.db"
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{db_path.as_posix()}")
    monkeypatch.setenv("STORAGE_DIR", str(tmp_path / "storage"))
    monkeypatch.setenv("SECRET_KEY", "test-secret-key")
    from backend.app.core import config
    config.DATABASE_URL = f"sqlite:///{db_path.as_posix()}"
    config.STORAGE_DIR = tmp_path / "storage"
    from backend.app.database.session import Base, get_db
    from backend.app.models import entities  # noqa
    engine = create_engine(config.DATABASE_URL, connect_args={"check_same_thread": False})
    TestingSession = sessionmaker(bind=engine, autoflush=False, autocommit=False)
    Base.metadata.create_all(engine)
    from backend.app.main import app
    def override_db():
        db = TestingSession()
        try: yield db
        finally: db.close()
    app.dependency_overrides[get_db] = override_db
    from backend.app.models import User
    from backend.app.core.security import hash_password
    with TestingSession() as db:
        db.add(User(username="admin", email="admin@test.local", full_name="Admin", role="ADMIN", password_hash=hash_password("admin123")))
        db.commit()
    with TestClient(app) as client:
        yield client, config.STORAGE_DIR
    app.dependency_overrides.clear()
    engine.dispose()


def _token(client):
    response = client.post("/api/auth/login-json", json={"username": "admin", "password": "admin123"})
    assert response.status_code == 200, response.text
    return response.json()["access_token"]


def test_auth_register_login_me_and_reject_invalid(api):
    client, _ = api
    token = _token(client)
    assert client.get("/api/auth/me", headers={"Authorization": f"Bearer {token}"}).json()["username"] == "admin"
    assert client.get("/api/auth/me").status_code == 401
    assert client.post("/api/auth/login-json", json={"username": "admin", "password": "wrong-password"}).status_code == 401
    created = client.post("/api/auth/register", json={"username": "doctor1", "email": "doctor@test.local", "password": "safe-password", "full_name": "Bác sĩ"})
    assert created.status_code == 201
    assert created.json()["role"] == "DOCTOR"


def test_patient_crud_search_and_phototype_validation(api):
    client, _ = api; headers = {"Authorization": f"Bearer {_token(client)}"}
    response = client.post("/api/patients", headers=headers, json={"full_name": "Nguyễn An", "skin_phototype": "iv", "phone_number": "0123"})
    assert response.status_code == 201, response.text
    patient = response.json(); assert patient["skin_phototype"] == "IV"; assert patient["patient_code"].startswith("PAT-")
    assert client.get("/api/patients?q=Nguyễn", headers=headers).json()[0]["id"] == patient["id"]
    assert client.put(f"/api/patients/{patient['id']}", headers=headers, json={"full_name": "Nguyễn An Updated", "skin_phototype": "VI"}).json()["skin_phototype"] == "VI"
    assert client.post("/api/patients", headers=headers, json={"full_name": "Bad", "skin_phototype": "VII"}).status_code == 422
    assert client.delete(f"/api/patients/{patient['id']}", headers=headers).status_code == 204
    assert client.get(f"/api/patients/{patient['id']}", headers=headers).status_code == 404


def _png_bytes():
    image = Image.new("RGB", (80, 80), (180, 100, 90)); out = io.BytesIO(); image.save(out, format="PNG"); return out.getvalue()


def test_image_upload_invalid_and_serve(api):
    client, storage = api; headers = {"Authorization": f"Bearer {_token(client)}"}
    invalid = client.post("/api/images/upload", headers=headers, files={"file": ("bad.png", b"not an image", "image/png")})
    assert invalid.status_code == 415
    uploaded = client.post("/api/images/upload", headers=headers, files={"file": ("sample.png", _png_bytes(), "image/png")})
    assert uploaded.status_code == 201, uploaded.text
    info = uploaded.json(); assert (storage / "uploads" / info["filename"]).is_file()
    fetched = client.get(info["url"], headers=headers)
    assert fetched.status_code == 200 and fetched.content == _png_bytes()
    assert client.get("/api/images/serve/uploads/../secret", headers=headers).status_code in (404, 422)
    assert client.get(f"/api/images/serve/{info['filename']}").status_code == 200
    tiff = io.BytesIO(); Image.new("RGB", (80, 80), (10, 20, 30)).save(tiff, format="TIFF")
    converted = client.post("/api/images/upload", headers=headers, files={"file": ("sample.tif", tiff.getvalue(), "image/tiff")})
    assert converted.status_code == 201 and converted.json()["filename"].endswith(".png")


def test_analysis_dashboard_and_report_exports(api):
    client, storage = api; headers = {"Authorization": f"Bearer {_token(client)}"}
    patient = client.post("/api/patients", headers=headers, json={"full_name": "Case Patient"}).json()
    uploaded = client.post("/api/images/upload", headers=headers, files={"file": ("case.png", _png_bytes(), "image/png")}).json()
    path = storage / "uploads" / uploaded["filename"]
    # Run the analysis job inline in the test client after submission so results are deterministic without a checkpoint.
    response = client.post("/api/analysis/predict", headers=headers, json={"patient_id": patient["id"], "image_path": str(path), "doctor_notes": "Follow up"})
    assert response.status_code == 202, response.text
    analysis_id = response.json()["id"]
    assert client.get("/api/analysis", headers=headers).status_code == 200
    assert client.get(f"/api/analysis/{analysis_id}", headers=headers).json()["patient_code"] == patient["patient_code"]
    assert client.get(f"/api/analysis/{analysis_id}/status", headers=headers).status_code == 200
    assert client.get(f"/api/analysis/{analysis_id}/result", headers=headers).status_code == 200
    assert client.get("/api/dashboard/statistics", headers=headers).json()["analyses"] == 1
    assert len(client.get("/api/dashboard/disease-distribution", headers=headers).json()) == 7
    assert client.get("/api/dashboard/model-performance", headers=headers).status_code == 200
    pdf = client.post(f"/api/reports/generate/{analysis_id}", headers=headers)
    assert pdf.status_code == 200 and pdf.content.startswith(b"%PDF")
    assert client.get("/api/reports/1/download", headers=headers).content.startswith(b"%PDF")
    excel = client.post(f"/api/reports/export-excel/{analysis_id}", headers=headers)
    assert excel.status_code == 200 and excel.content[:2] == b"PK"
    all_excel = client.get("/api/reports/export-all-excel", headers=headers)
    assert all_excel.status_code == 200 and all_excel.content[:2] == b"PK"
    from openpyxl import load_workbook
    workbook = load_workbook(io.BytesIO(all_excel.content), read_only=True)
    assert workbook.sheetnames == ["Patients", "Analyses", "Diagnosis details"]

