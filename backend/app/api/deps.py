from collections.abc import Iterator

from fastapi import Depends, HTTPException, Request, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy.orm import Session

from backend.app.core.config import Settings
from backend.app.core.security import TokenError, decode_access_token
from backend.app.models import ROLE_ADMIN, User
from backend.app.services import auth_service
from backend.app.services.ai_adapter import InferenceService
from backend.app.services.storage import LocalStorage

_bearer = HTTPBearer(auto_error=False)


def get_db(request: Request) -> Iterator[Session]:
    db = request.app.state.session_factory()
    try:
        yield db
    finally:
        db.close()


def get_settings(request: Request) -> Settings:
    return request.app.state.settings


def get_storage(request: Request) -> LocalStorage:
    return request.app.state.storage


def get_inference(request: Request) -> InferenceService:
    return request.app.state.inference


def _unauthorized() -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Chưa xác thực hoặc phiên đã hết hạn",
        headers={"WWW-Authenticate": "Bearer"},
    )


def get_token_payload(
    credentials: HTTPAuthorizationCredentials | None = Depends(_bearer),
    settings: Settings = Depends(get_settings),
    db: Session = Depends(get_db),
) -> dict:
    if credentials is None:
        raise _unauthorized()
    try:
        payload = decode_access_token(credentials.credentials, settings)
    except TokenError:
        raise _unauthorized() from None
    if auth_service.is_revoked(db, payload["jti"]):
        raise _unauthorized()
    return payload


def get_current_user(payload: dict = Depends(get_token_payload), db: Session = Depends(get_db)) -> User:
    try:
        user = db.get(User, int(payload["sub"]))
    except (ValueError, TypeError):
        raise _unauthorized() from None
    if user is None or not user.is_active:
        raise _unauthorized()
    return user


def require_admin(user: User = Depends(get_current_user)) -> User:
    if user.role != ROLE_ADMIN:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Cần quyền quản trị")
    return user
