from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.security import OAuth2PasswordRequestForm
from pydantic import BaseModel, field_validator
from sqlalchemy.orm import Session
from backend.app.core.deps import get_current_user
from backend.app.core.security import create_access_token, hash_password, verify_password
from backend.app.database.session import get_db
from backend.app.models import User
from backend.app.schemas.common import TokenOut, UserOut

router = APIRouter(prefix="/auth", tags=["auth"])


class RegisterInput(BaseModel):
    username: str
    email: str
    password: str
    full_name: str = ""

    @field_validator("email")
    @classmethod
    def validate_email(cls, value):
        value = value.strip().lower()
        if "@" not in value or "." not in value.rsplit("@", 1)[-1]:
            raise ValueError("A valid email address is required")
        return value


class JsonLoginInput(BaseModel):
    username: str
    password: str


def _authenticate(db, username, password):
    user = db.query(User).filter(User.username == username).first()
    if not user or not user.is_active or not verify_password(password, user.password_hash):
        raise HTTPException(status_code=401, detail="Incorrect username or password")
    return TokenOut(access_token=create_access_token(user.username), user=user)


@router.post("/register", response_model=UserOut, status_code=201)
def register(payload: RegisterInput, db: Session = Depends(get_db)):
    if len(payload.password) < 8:
        raise HTTPException(status_code=422, detail="Password must contain at least 8 characters")
    if db.query(User).filter((User.username == payload.username) | (User.email == payload.email)).first():
        raise HTTPException(status_code=409, detail="Username or email already exists")
    user = User(username=payload.username.strip(), email=payload.email, full_name=payload.full_name.strip(), password_hash=hash_password(payload.password), role="DOCTOR")
    db.add(user); db.commit(); db.refresh(user)
    return user


@router.post("/login", response_model=TokenOut)
def login(form: OAuth2PasswordRequestForm = Depends(), db: Session = Depends(get_db)):
    return _authenticate(db, form.username, form.password)


@router.post("/login-json", response_model=TokenOut)
def login_json(payload: JsonLoginInput, db: Session = Depends(get_db)):
    return _authenticate(db, payload.username, payload.password)


@router.get("/me", response_model=UserOut)
def me(user: User = Depends(get_current_user)):
    return user

