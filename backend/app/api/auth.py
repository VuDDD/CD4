from datetime import datetime, timezone

from fastapi import APIRouter, Depends, HTTPException, Response, status
from sqlalchemy.orm import Session

from backend.app.api.deps import get_current_user, get_db, get_settings, get_token_payload
from backend.app.core.config import Settings
from backend.app.core.security import create_access_token
from backend.app.models import User
from backend.app.schemas.auth import LoginRequest, RegisterRequest, TokenResponse, UserOut
from backend.app.services import auth_service

router = APIRouter(prefix="/api/auth", tags=["auth"])


@router.post("/register", response_model=UserOut, status_code=status.HTTP_201_CREATED)
def register(body: RegisterRequest, db: Session = Depends(get_db)) -> UserOut:
    # Đăng ký công khai luôn tạo role "user"; chỉ admin mới nâng quyền (PATCH /api/users/{id}).
    user = auth_service.register_user(db, body.username, body.email, body.password)
    return UserOut.model_validate(user)


@router.post("/login", response_model=TokenResponse)
def login(body: LoginRequest, db: Session = Depends(get_db), settings: Settings = Depends(get_settings)) -> TokenResponse:
    user = auth_service.authenticate(db, body.username, body.password)
    if user is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Sai tên đăng nhập hoặc mật khẩu",
            headers={"WWW-Authenticate": "Bearer"},
        )
    token, _jti, expires_at = create_access_token(user.id, user.role, settings)
    return TokenResponse(access_token=token, expires_at=expires_at)


@router.get("/me", response_model=UserOut)
def me(user: User = Depends(get_current_user)) -> UserOut:
    return UserOut.model_validate(user)


@router.post("/logout", status_code=status.HTTP_204_NO_CONTENT)
def logout(
    payload: dict = Depends(get_token_payload),
    _user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> Response:
    expires_at = datetime.fromtimestamp(payload["exp"], tz=timezone.utc).replace(tzinfo=None)
    auth_service.revoke_token(db, payload["jti"], expires_at)
    return Response(status_code=status.HTTP_204_NO_CONTENT)
