from datetime import datetime

from sqlalchemy import delete, or_, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from backend.app.core.errors import ConflictError
from backend.app.core.security import DUMMY_HASH, hash_password, verify_password
from backend.app.core.timeutil import utcnow
from backend.app.models import ROLE_USER, RevokedToken, User


def register_user(db: Session, username: str, email: str, password: str, role: str = ROLE_USER) -> User:
    username, email = username.strip().lower(), email.strip().lower()
    exists = db.scalar(select(User.id).where(or_(User.username == username, User.email == email)))
    if exists:
        raise ConflictError("Username hoặc email đã được sử dụng")
    user = User(username=username, email=email, password_hash=hash_password(password), role=role)
    db.add(user)
    try:
        db.commit()
    except IntegrityError:
        db.rollback()
        raise ConflictError("Username hoặc email đã được sử dụng") from None
    return user


def authenticate(db: Session, identifier: str, password: str) -> User | None:
    identifier = identifier.strip().lower()
    user = db.scalar(select(User).where(or_(User.username == identifier, User.email == identifier)))
    if user is None:
        verify_password(password, DUMMY_HASH)  # cân bằng thời gian phản hồi
        return None
    if not verify_password(password, user.password_hash) or not user.is_active:
        return None
    return user


def revoke_token(db: Session, jti: str, expires_at: datetime) -> None:
    db.execute(delete(RevokedToken).where(RevokedToken.expires_at < utcnow()))
    if db.get(RevokedToken, jti) is None:
        db.add(RevokedToken(jti=jti, expires_at=expires_at))
    db.commit()


def is_revoked(db: Session, jti: str) -> bool:
    return db.get(RevokedToken, jti) is not None
