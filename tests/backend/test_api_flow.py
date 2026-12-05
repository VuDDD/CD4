"""Kiểm thử tích hợp toàn luồng API. Cần: fastapi, sqlalchemy, httpx, python-multipart."""
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("sqlalchemy")

from tests.backend.conftest import make_image_bytes  # noqa: E402

PASSWORD = "Mat-khau-1234"


def register_and_login(client, username):
    r = client.post("/api/auth/register", json={"username": username, "email": f"{username}@example.com", "password": PASSWORD})
    assert r.status_code == 201, r.text
    r = client.post("/api/auth/login", json={"username": username, "password": PASSWORD})
    assert r.status_code == 200, r.text
    return {"Authorization": f"Bearer {r.json()['access_token']}"}


def upload(client, headers, patient_id, data=None, name="anh.png", mime="image/png"):
    return client.post(
        "/api/analysis/upload", headers=headers, data={"patient_id": str(patient_id)},
        files={"file": (name, data if data is not None else make_image_bytes("PNG"), mime)},
    )


def test_full_flow_login_patient_upload_predict_history_pdf(client):
    h = register_and_login(client, "bacsi1")
    assert client.get("/api/auth/me", headers=h).json()["role"] == "user"

    r = client.post("/api/patients", headers=h, json={"full_name": "Nguyễn Văn A", "gender": "male"})
    assert r.status_code == 201
    pid = r.json()["id"]

    r = upload(client, h, pid)
    assert r.status_code == 201
    aid = r.json()["id"]
    assert r.json()["analysis_status"] == "pending" and r.json()["predicted_class"] is None

    r = client.post("/api/analysis/predict", headers=h, json={"analysis_id": aid})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["analysis_status"] == "completed" and body["predicted_class"] == "eczema"
    assert len(body["details"]) == 4 and body["heatmap_url"]

    assert client.get(f"/api/analysis/{aid}/image", headers=h).status_code == 200
    assert client.get(f"/api/analysis/{aid}/heatmap", headers=h).headers["content-type"] == "image/png"

    hist = client.get("/api/analysis/history", headers=h, params={"predicted_class": "eczema"}).json()
    assert hist["total"] == 1

    r = client.post("/api/reports", headers=h, json={"analysis_id": aid})
    assert r.status_code == 201, r.text
    dl = client.get(r.json()["download_url"], headers=h)
    assert dl.status_code == 200 and dl.content.startswith(b"%PDF")

    stats = client.get("/api/dashboard/statistics", headers=h).json()
    assert stats["total_analyses"] == 1 and stats["analyses_by_class"] == {"eczema": 1}


def test_users_cannot_see_each_others_data(client):
    h1, h2 = register_and_login(client, "bacsi1"), register_and_login(client, "bacsi2")
    pid = client.post("/api/patients", headers=h1, json={"full_name": "BN của bác sĩ 1"}).json()["id"]
    aid = upload(client, h1, pid).json()["id"]
    client.post("/api/analysis/predict", headers=h1, json={"analysis_id": aid})
    rid = client.post("/api/reports", headers=h1, json={"analysis_id": aid}).json()["id"]

    assert client.get(f"/api/patients/{pid}", headers=h2).status_code == 404
    assert client.put(f"/api/patients/{pid}", headers=h2, json={"full_name": "x"}).status_code == 404
    assert client.delete(f"/api/patients/{pid}", headers=h2).status_code == 404
    assert upload(client, h2, pid).status_code == 404
    assert client.get(f"/api/analysis/{aid}", headers=h2).status_code == 404
    assert client.get(f"/api/analysis/{aid}/image", headers=h2).status_code == 404
    assert client.get(f"/api/reports/{rid}/download", headers=h2).status_code == 404
    assert client.get("/api/patients", headers=h2).json()["total"] == 0
    assert client.get("/api/analysis/history", headers=h2).json()["total"] == 0


def test_authentication_rules(client):
    assert client.get("/api/patients").status_code == 401
    assert client.get("/api/auth/me", headers={"Authorization": "Bearer rac"}).status_code == 401
    assert client.post("/api/auth/login", json={"username": "khong-co", "password": PASSWORD}).status_code == 401

    r = client.post("/api/auth/register", json={"username": "hacker", "email": "h@example.com", "password": PASSWORD, "role": "admin"})
    assert r.status_code == 422  # không thể tự cấp quyền admin
    assert client.post("/api/auth/register", json={"username": "ab", "email": "x", "password": "123"}).status_code == 422

    h = register_and_login(client, "bacsi1")
    assert client.get("/api/users", headers=h).status_code == 403
    dup = client.post("/api/auth/register", json={"username": "BACSI1", "email": "khac@example.com", "password": PASSWORD})
    assert dup.status_code == 409


def test_logout_revokes_token(client):
    h = register_and_login(client, "bacsi1")
    assert client.get("/api/auth/me", headers=h).status_code == 200
    assert client.post("/api/auth/logout", headers=h).status_code == 204
    assert client.get("/api/auth/me", headers=h).status_code == 401


def test_invalid_uploads_rejected(client):
    h = register_and_login(client, "bacsi1")
    pid = client.post("/api/patients", headers=h, json={"full_name": "A"}).json()["id"]
    assert upload(client, h, pid, data=b"text", name="a.txt", mime="text/plain").status_code == 415
    assert upload(client, h, pid, data=b"khong phai anh" * 50).status_code == 400
    assert upload(client, h, pid, data=b"0" * 300_000).status_code == 413  # giới hạn test = 200_000


def test_patient_crud_search_pagination_soft_delete(client):
    h = register_and_login(client, "bacsi1")
    for i in range(3):
        assert client.post("/api/patients", headers=h, json={"full_name": f"Bệnh nhân {i}", "patient_code": f"BN{i}"}).status_code == 201
    assert client.post("/api/patients", headers=h, json={"full_name": "Trùng", "patient_code": "BN0"}).status_code == 409

    page = client.get("/api/patients", headers=h, params={"page": 1, "page_size": 2}).json()
    assert page["total"] == 3 and len(page["items"]) == 2
    assert client.get("/api/patients", headers=h, params={"q": "BN1"}).json()["total"] == 1
    assert client.get("/api/patients", headers=h, params={"q": "%"}).json()["total"] == 0  # % không phải wildcard

    pid = page["items"][0]["id"]
    assert client.put(f"/api/patients/{pid}", headers=h, json={"notes": "ghi chú"}).json()["notes"] == "ghi chú"
    assert client.delete(f"/api/patients/{pid}", headers=h).status_code == 204
    assert client.get(f"/api/patients/{pid}", headers=h).status_code == 404


def test_ai_unavailable_returns_503_not_fake_data(client, settings):
    from backend.app.core.errors import AIUnavailableError

    class Down:
        def list_models(self):
            return {}

        def analyze(self, *a, **k):
            raise AIUnavailableError("Dịch vụ AI chưa sẵn sàng")

    client.app.state.inference = Down()
    h = register_and_login(client, "bacsi1")
    pid = client.post("/api/patients", headers=h, json={"full_name": "A"}).json()["id"]
    aid = upload(client, h, pid).json()["id"]
    r = client.post("/api/analysis/predict", headers=h, json={"analysis_id": aid})
    assert r.status_code == 503
    assert client.get(f"/api/analysis/{aid}", headers=h).json()["predicted_class"] is None
    assert client.post("/api/reports", headers=h, json={"analysis_id": aid}).status_code == 400
