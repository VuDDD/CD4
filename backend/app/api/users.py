from fastapi import APIRouter, Depends, HTTPException, Query, Response, status
from sqlalchemy import func, or_, select
from sqlalchemy.orm import Session

from backend.app.api.deps import get_db, require_admin
from backend.app.core.errors import NotFoundError
from backend.app.models import User
from backend.app.schemas.auth import UserOut, UserPage, UserUpdate
from backend.app.schemas.auth import RegisterRequest
from backend.app.services.auth_service import register_user

router = APIRouter(prefix="/api/users", tags=["users"])


@router.get("", response_model=UserPage)
def list_users(
    q: str | None = Query(None, max_length=100),
    page: int = Query(1, ge=1),
    page_size: int = Query(20, ge=1, le=100),
    _admin: User = Depends(require_admin),
    db: Session = Depends(get_db),
) -> UserPage:
    stmt = select(User)
    if q and q.strip():
        pattern = f"%{q.strip()}%"
        stmt = stmt.where(or_(User.username.ilike(pattern), User.email.ilike(pattern)))
    total = db.scalar(select(func.count()).select_from(stmt.subquery())) or 0
    rows = db.scalars(stmt.order_by(User.id).offset((page - 1) * page_size).limit(page_size)).all()
    return UserPage(items=[UserOut.model_validate(u) for u in rows], total=total, page=page, page_size=page_size)


@router.post("", response_model=UserOut, status_code=status.HTTP_201_CREATED)
def create_doctor(
    body: RegisterRequest, _admin: User = Depends(require_admin), db: Session = Depends(get_db)
) -> UserOut:
    return UserOut.model_validate(register_user(db, body.username, body.email, body.password))


@router.patch("/{user_id}", response_model=UserOut)
def update_user(
    user_id: int, body: UserUpdate, admin: User = Depends(require_admin), db: Session = Depends(get_db)
) -> UserOut:
    target = db.get(User, user_id)
    if target is None:
        raise NotFoundError("Không tìm thấy người dùng")
    if target.id == admin.id and (body.is_active is False or (body.role and body.role != admin.role)):
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "Không thể tự hạ quyền hoặc khóa chính mình")
    for field, value in body.model_dump(exclude_unset=True).items():
        if value is not None:
            setattr(target, field, value)
    db.commit()
    return UserOut.model_validate(target)


@router.delete("/{user_id}", status_code=status.HTTP_204_NO_CONTENT)
def deactivate_user(
    user_id: int, admin: User = Depends(require_admin), db: Session = Depends(get_db)
) -> Response:
    target = db.get(User, user_id)
    if target is None:
        raise NotFoundError("Không tìm thấy người dùng")
    if target.id == admin.id:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "Không thể vô hiệu hóa tài khoản đang đăng nhập")
    target.is_active = False
    db.commit()
    return Response(status_code=status.HTTP_204_NO_CONTENT)
