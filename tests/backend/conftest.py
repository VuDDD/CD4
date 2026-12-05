import io

import pytest
from PIL import Image

SECRET = "test-secret-key-test-secret-key-0123456789"


@pytest.fixture
def settings(tmp_path):
    from backend.app.core.config import Settings

    return Settings(
        secret_key=SECRET,
        database_url=f"sqlite:///{(tmp_path / 'test.db').as_posix()}",
        storage_dir=tmp_path / "storage",
        models_dir=tmp_path / "models",
        max_upload_bytes=200_000,
        access_token_expire_minutes=5,
    )


def make_image_bytes(fmt: str = "PNG", size=(128, 128), color=(200, 120, 90)) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", size, color).save(buffer, format=fmt)
    return buffer.getvalue()


@pytest.fixture
def png_bytes() -> bytes:
    return make_image_bytes("PNG")


class FakeInference:
    """MOCK chỉ dùng trong test. Không bao giờ được nối vào ứng dụng thật."""

    def list_models(self) -> dict:
        return {"checkpoints": [], "metadata": None}

    def analyze(self, image, model_name, explain, target_class):
        from backend.app.services.ai_adapter import PredictionResult

        heatmap = Image.new("RGB", image.size, (255, 0, 0)) if explain else None
        return PredictionResult(
            predicted_class="eczema",
            confidence=0.7,
            probabilities={"acne": 0.1, "eczema": 0.7, "normal": 0.1, "psoriasis": 0.1},
            model_name=model_name or "TEST-MODEL",
            model_version="test-0",
            heatmap=heatmap,
        )


@pytest.fixture
def client(settings):
    pytest.importorskip("fastapi")
    pytest.importorskip("sqlalchemy")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    from backend.app.main import create_app

    app = create_app(settings, inference=FakeInference())
    with TestClient(app) as test_client:
        yield test_client
