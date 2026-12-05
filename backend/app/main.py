"""FastAPI app factory.

Chạy:  uvicorn backend.app.main:create_app --factory --reload
"""
import logging

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from sqlalchemy import select

from backend.app.api import analysis, auth, misc, patients, reports, users
from backend.app.core.config import Settings, load_settings
from backend.app.core.errors import DomainError
from backend.app.database.session import Base, create_engine_and_factory
from backend.app.models import ROLE_ADMIN, User  # noqa: F401  (import models để đăng ký metadata)
from backend.app.services import auth_service
from backend.app.services.ai_adapter import CoreInferenceService, InferenceService
from backend.app.services.storage import LocalStorage

logger = logging.getLogger(__name__)


def create_app(settings: Settings | None = None, inference: InferenceService | None = None) -> FastAPI:
    settings = settings or load_settings()
    settings.storage_dir.mkdir(parents=True, exist_ok=True)

    app = FastAPI(title="CD4 Skin Disease AI Platform", version="0.4.0")
    engine, session_factory = create_engine_and_factory(settings.database_url)
    Base.metadata.create_all(engine)

    app.state.settings = settings
    app.state.engine = engine
    app.state.session_factory = session_factory
    app.state.storage = LocalStorage(settings.storage_dir)
    app.state.inference = inference or CoreInferenceService(settings)  # lazy: chưa import torch

    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(settings.cors_origins),
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["Authorization", "Content-Type"],
    )

    @app.exception_handler(DomainError)
    async def _domain_error_handler(_request: Request, exc: DomainError) -> JSONResponse:
        return JSONResponse(status_code=exc.status_code, content={"detail": exc.message})

    for module in (auth, users, patients, analysis, reports, misc):
        app.include_router(module.router)

    _bootstrap_admin(app, settings)
    return app


def _bootstrap_admin(app: FastAPI, settings: Settings) -> None:
    if not (settings.bootstrap_admin_username and settings.bootstrap_admin_password):
        return
    with app.state.session_factory() as db:
        username = settings.bootstrap_admin_username.strip().lower()
        if db.scalar(select(User.id).where(User.username == username)) is None:
            auth_service.register_user(
                db, username, f"{username}@local.invalid", settings.bootstrap_admin_password, role=ROLE_ADMIN
            )
            logger.info("Đã tạo tài khoản admin khởi tạo: %s", username)
