"""FastAPI application entry point."""
from contextlib import asynccontextmanager
from pathlib import Path
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from backend.app.api.router import api_router
from backend.app.core.config import API_V1_STR, PROJECT_NAME, STORAGE_DIR
from backend.app.core import config
from backend.app.core.security import hash_password
from backend.app.database.session import Base, SessionLocal, engine
from backend.app.models import Analysis, DiagnosisDetail, Patient, Report, User  # register models


def initialize_database():
    Base.metadata.create_all(bind=engine)
    STORAGE_DIR.mkdir(parents=True, exist_ok=True)
    (STORAGE_DIR / "uploads").mkdir(parents=True, exist_ok=True)
    db = SessionLocal()
    try:
        if db.query(User).filter(User.username == "admin").first() is None:
            db.add(User(username="admin", email="admin@localhost", full_name="Administrator", role="ADMIN", password_hash=hash_password("admin123")))
            db.commit()
    finally:
        db.close()


@asynccontextmanager
async def lifespan(app: FastAPI):
    initialize_database()
    yield


app = FastAPI(title=PROJECT_NAME, version="1.0.0", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_credentials=False, allow_methods=["*"], allow_headers=["*"])
app.include_router(api_router, prefix=API_V1_STR)


@app.get("/api/images/serve/{filename}", include_in_schema=False)
def serve_generated_image_compat(filename: str):
    """Compatibility route for older clients using /api/images/serve/{filename}."""
    from fastapi import HTTPException
    from fastapi.responses import FileResponse
    if Path(filename).name != filename or "/" in filename or "\\" in filename:
        raise HTTPException(status_code=404, detail="Image not found")
    candidate = config.STORAGE_DIR / "uploads" / filename
    if not candidate.is_file(): raise HTTPException(status_code=404, detail="Image not found")
    return FileResponse(candidate)


@app.get("/health")
def health(): return {"status": "ok"}

