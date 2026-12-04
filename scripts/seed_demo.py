"""Create synthetic Vietnamese demo patients (no fabricated medical diagnoses).

Run from repository root after configuring SECRET_KEY and bootstrap admin:
  python scripts/seed_demo.py --count 15
Patients are deliberately not attached to analyses because reports and diagnoses
must only contain measurements returned by the real inference pipeline.
"""
from __future__ import annotations

import argparse
import os
import secrets
from datetime import date, timedelta

from sqlalchemy import select

from backend.app.core.config import load_settings
from backend.app.database.session import Base, create_engine_and_factory
from backend.app.models import Patient, User

NAMES = ["Nguyễn Minh Anh", "Trần Hoàng Nam", "Lê Ngọc Hà", "Phạm Gia Bảo", "Võ Thanh Trúc", "Đặng Quốc Huy", "Bùi Thảo Vy", "Đỗ Nhật Linh", "Hồ Minh Khang", "Phan Khánh Chi", "Vũ Đức Anh", "Dương Mai Phương", "Lý Tuấn Kiệt", "Cao Bảo Ngọc", "Mai Thành Đạt", "Tạ Quỳnh Như", "Ngô Hải Đăng", "Trịnh Kim Oanh", "Chu Anh Khoa", "Đinh Yến Nhi"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, default=15, choices=range(1, 21))
    parser.add_argument("--username", default=os.getenv("BOOTSTRAP_ADMIN_USERNAME", "admin"))
    args = parser.parse_args()
    if not os.getenv("SECRET_KEY"):
        os.environ["SECRET_KEY"] = secrets.token_urlsafe(48)
    settings = load_settings()
    engine, factory = create_engine_and_factory(settings.database_url)
    Base.metadata.create_all(engine)
    with factory() as db:
        user = db.scalar(select(User).where(User.username == args.username.lower()))
        if user is None:
            parser.error(f"Không tìm thấy tài khoản {args.username!r}. Hãy tạo tài khoản qua ứng dụng trước.")
        made = 0
        for index, name in enumerate(NAMES[:args.count], 1):
            code = f"DEMO-{index:04d}"
            if db.scalar(select(Patient.id).where(Patient.patient_code == code)):
                continue
            db.add(Patient(patient_code=code, full_name=name, date_of_birth=date(1960 + index, index % 12 + 1, index % 27 + 1), gender=("female", "male", "female", "other")[index % 4], notes="Hồ sơ minh họa tổng hợp; không chứa chẩn đoán hay dữ liệu bệnh nhân thật.", created_by=user.id))
            made += 1
        db.commit()
        print(f"Đã tạo {made} hồ sơ tổng hợp; không tạo ca hoặc báo cáo chẩn đoán giả.")
    engine.dispose()


if __name__ == "__main__":
    main()
