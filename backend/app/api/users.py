from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from backend.app.api.deps import get_db, require_admin
from backend.app.core.errors import NotFoundError
from backend.app.models import User
from backend.app.schemas.auth import UserOut, UserPage, UserUpdate

router = APIRouter(prefix="/api/users", tags=["users"])


@router.get("", response_model=UserPage)
def list_users(
    page: int = Query(1, ge=1),
    page_size: int = Query(20, ge=1, le=100),
    _admin: User = Depends(require_admin),
    db: Session = Depends(get_db),
) -> UserPage:
    total = db.scalar(select(func.count()).select_from(User)) or 0
    rows = db.scalars(select(User).order_by(User.id).offset((page - 1) * page_size).limit(page_size)).all()
    return UserPage(items=[UserOut.model_validate(u) for u in rows], total=total, page=page, page_size=page_size)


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
