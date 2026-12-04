from datetime import date, datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

Gender = Literal["male", "female", "other"]


class PatientCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    patient_code: str | None = Field(default=None, min_length=1, max_length=32, pattern=r"^[A-Za-z0-9_.-]+$")
    full_name: str = Field(min_length=1, max_length=255)
    date_of_birth: date | None = None
    gender: Gender | None = None
    notes: str | None = Field(default=None, max_length=2000)
    skin_phototype: str | None = Field(default=None, pattern=r"^[I-V]{1,3}$")


class PatientUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    full_name: str | None = Field(default=None, min_length=1, max_length=255)
    date_of_birth: date | None = None
    gender: Gender | None = None
    notes: str | None = Field(default=None, max_length=2000)
    skin_phototype: str | None = Field(default=None, pattern=r"^[I-V]{1,3}$")


class PatientOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    patient_code: str
    full_name: str
    date_of_birth: date | None
    gender: str | None
    notes: str | None
    skin_phototype: str | None = None
    created_at: datetime
    updated_at: datetime


class PatientPage(BaseModel):
    items: list[PatientOut]
    total: int
    page: int
    page_size: int
