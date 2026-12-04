"""Thông tin chăm sóc/hướng dẫn theo lớp bệnh, tách khỏi mô hình AI (dữ liệu ở care_guidance.json)."""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

DEFAULT_PATH = Path(__file__).with_name("care_guidance.json")
REQUIRED_KEYS = ("display_name_vi", "summary", "care_tips", "see_doctor_when")


class GuidanceError(RuntimeError):
    pass


def load_guidance(path: Optional[str | Path] = None,
                  class_names: Sequence[str] = ("acne", "eczema", "normal", "psoriasis")) -> Dict[str, Any]:
    p = Path(path) if path else DEFAULT_PATH
    if not p.is_file():
        raise GuidanceError(f"Không thấy file hướng dẫn: {p}")
    data = json.loads(p.read_text(encoding="utf-8"))
    classes = data.get("classes", {})
    for name in class_names:
        if name not in classes:
            raise GuidanceError(f"Thiếu hướng dẫn cho lớp '{name}' trong {p}")
        missing = [k for k in REQUIRED_KEYS if k not in classes[name]]
        if missing:
            raise GuidanceError(f"Lớp '{name}' thiếu trường {missing} trong {p}")
    if not data.get("disclaimer"):
        raise GuidanceError(f"Thiếu 'disclaimer' trong {p}")
    return data


@lru_cache(maxsize=1)
def _default() -> Dict[str, Any]:
    return load_guidance()


def get_guidance(class_name: str, uncertain: bool = False) -> Dict[str, Any]:
    """Hướng dẫn cho một lớp (kèm disclaimer). uncertain=True thêm thông điệp khi mô hình không chắc."""
    data = _default()
    if class_name not in data["classes"]:
        raise GuidanceError(f"Lớp không có hướng dẫn: {class_name}")
    out = {"class_name": class_name, **data["classes"][class_name], "disclaimer": data["disclaimer"]}
    if uncertain:
        out["uncertain_message"] = data["uncertain_message"]
    return out
