"""Authenticated image upload and local image serving."""
import io
import uuid
from pathlib import Path
from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from PIL import Image, UnidentifiedImageError
from backend.app.core import config
from backend.app.core.config import ALLOWED_IMAGE_FORMATS, MAX_UPLOAD_BYTES
from backend.app.core.deps import get_current_user
from backend.app.models import User

router = APIRouter(prefix="/images", tags=["images"], dependencies=[Depends(get_current_user)])
def _upload_dir():
    path = config.STORAGE_DIR / "uploads"
    path.mkdir(parents=True, exist_ok=True)
    return path
SAMPLE_ROOTS = [Path(__file__).resolve().parents[3] / "my_dataset", Path(__file__).resolve().parents[3] / "data"]


@router.post("/upload", status_code=201)
async def upload_image(file: UploadFile = File(...), user: User = Depends(get_current_user)):
    raw = await file.read(MAX_UPLOAD_BYTES + 1)
    if not raw or len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Image must be between 1 byte and 30 MB")
    try:
        image = Image.open(io.BytesIO(raw))
        image.verify()
        image = Image.open(io.BytesIO(raw))
        image_format = (image.format or "").upper()
        if image_format not in ALLOWED_IMAGE_FORMATS:
            raise HTTPException(status_code=415, detail="Unsupported image format")
        image.load()
    except (UnidentifiedImageError, OSError, ValueError):
        raise HTTPException(status_code=415, detail="Uploaded file is not a valid image")
    suffix = ".png" if image_format == "TIFF" else "." + (image_format.lower() if image_format != "JPEG" else "jpg")
    stored_name = f"{uuid.uuid4().hex}{suffix}"
    target = _upload_dir() / stored_name
    if image_format == "TIFF":
        image.convert("RGB").save(target, format="PNG")
    else:
        target.write_bytes(raw)
    return {"filename": stored_name, "url": f"/api/images/serve/uploads/{stored_name}", "format": image_format, "width": int(image.width), "height": int(image.height), "size_bytes": int(target.stat().st_size)}


@router.get("/serve/{subfolder}/{filename}")
def serve_image(subfolder: str, filename: str, user: User = Depends(get_current_user)):
    if subfolder not in {"uploads", "samples"} or Path(filename).name != filename or "/" in filename or "\\" in filename:
        raise HTTPException(status_code=404, detail="Image not found")
    root = _upload_dir() if subfolder == "uploads" else None
    path = (root / filename) if root else next((r / filename for r in SAMPLE_ROOTS if (r / filename).is_file()), None)
    if path is None or not path.is_file(): raise HTTPException(status_code=404, detail="Image not found")
    return FileResponse(path)


@router.get("/samples")
def list_samples(user: User = Depends(get_current_user)):
    result = []
    for root in SAMPLE_ROOTS:
        if root.is_dir():
            for path in root.rglob("*"):
                if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}:
                    result.append({"filename": path.name, "label": path.parent.name, "dataset": root.name, "path": str(path.resolve())})
    return result[:500]


@router.post("/load-sample")
def load_sample(payload: dict, user: User = Depends(get_current_user)):
    requested = Path(str(payload.get("path", ""))).resolve()
    if not any(requested == root.resolve() or root.resolve() in requested.parents for root in SAMPLE_ROOTS if root.exists()) or not requested.is_file():
        raise HTTPException(status_code=404, detail="Sample image not found")
    return {"path": str(requested), "filename": requested.name}

