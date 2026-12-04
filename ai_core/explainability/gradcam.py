"""Explainable AI: Grad-CAM và HiResCAM cài đặt trực tiếp bằng PyTorch (không phụ thuộc pytorch-grad-cam).

Grad-CAM/HiResCAM chỉ cho biết vùng ảnh ảnh hưởng đến quyết định của mô hình. Đây KHÔNG phải mặt nạ phân vùng
tổn thương và không được dùng để suy ra chỉ số lâm sàng. Nếu không tạo được heatmap hợp lệ, hàm ném
ExplanationError thay vì trả ảnh giả.
"""
from __future__ import annotations

import logging
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

import numpy as np

from ai_core.inference.predictor import Predictor, normalize_model_name

logger = logging.getLogger(__name__)

SUPPORTED_METHODS = ("gradcam", "hirescam")
DISCLAIMER = ("Heatmap chỉ giải thích vùng ảnh mô hình dựa vào để dự đoán; không phải phân vùng tổn thương "
              "và không thay thế đánh giá của bác sĩ.")


class ExplanationError(RuntimeError):
    """Không tạo được heatmap hợp lệ."""


def default_target_layer(model, model_key: str):
    """Khối conv cuối của backbone. Lưu ý: app.py gốc dùng ResNet18 layer3[-1]; ở đây dùng layer4[-1]
    (conv cuối, chuẩn của Grad-CAM). Có thể truyền target_layer riêng vào Explainer để dùng lại layer cũ."""
    key = normalize_model_name(model_key)
    return model.layer4[-1] if key == "resnet18" else model.features[-1]


class CAMGenerator:
    def __init__(self, model, target_layer, method: str = "gradcam") -> None:
        if method not in SUPPORTED_METHODS:
            raise ValueError(f"Phương pháp không hỗ trợ: {method!r}. Hỗ trợ: {SUPPORTED_METHODS}")
        self.model, self.target_layer, self.method = model, target_layer, method

    def __call__(self, input_tensor, class_index: Optional[int] = None) -> Tuple[np.ndarray, int]:
        """input_tensor [1,3,H,W] -> (cam HxW float32 trong [0,1], class_index đã dùng)."""
        import torch
        import torch.nn.functional as F

        if input_tensor.ndim != 4 or input_tensor.shape[0] != 1:
            raise ValueError("input_tensor phải có shape [1,3,H,W]")
        store: Dict[str, Any] = {}
        handle = self.target_layer.register_forward_hook(lambda _m, _i, out: store.__setitem__("acts", out))
        was_training = self.model.training
        self.model.eval()
        try:
            with torch.enable_grad():
                x = input_tensor.detach().clone().requires_grad_(True)
                logits = self.model(x)
                if class_index is None:
                    class_index = int(logits.argmax(dim=1)[0])
                if not 0 <= class_index < logits.shape[1]:
                    raise ValueError(f"class_index {class_index} ngoài phạm vi [0, {logits.shape[1]})")
                acts = store.get("acts")
                if acts is None or not acts.requires_grad:
                    raise ExplanationError("Không lấy được activation có gradient từ target layer.")
                grads = torch.autograd.grad(logits[0, class_index], acts)[0]
        finally:
            handle.remove()
            self.model.train(was_training)

        with torch.no_grad():
            a, g = acts.detach(), grads.detach()
            if self.method == "gradcam":
                cam = (g.mean(dim=(2, 3), keepdim=True) * a).sum(dim=1, keepdim=True)
            else:  # hirescam: nhân từng phần tử gradient x activation
                cam = (g * a).sum(dim=1, keepdim=True)
            cam = F.relu(cam)
            cam = F.interpolate(cam, size=tuple(input_tensor.shape[-2:]), mode="bilinear", align_corners=False)
            cam = cam[0, 0].cpu().numpy().astype(np.float32)

        if not np.isfinite(cam).all():
            raise ExplanationError("Heatmap chứa NaN/Inf.")
        lo, hi = float(cam.min()), float(cam.max())
        if hi - lo < 1e-12:
            raise ExplanationError("Heatmap rỗng (không có vùng đóng góp dương cho lớp được chọn).")
        return (cam - lo) / (hi - lo), class_index


def overlay_heatmap(image, cam: np.ndarray, alpha: float = 0.4, max_side: int = 1024
                    ) -> Tuple[np.ndarray, np.ndarray]:
    """Chồng heatmap lên ảnh gốc (giữ tỷ lệ, cạnh dài tối đa max_side). -> (overlay RGB uint8, heatmap RGB uint8)."""
    import cv2
    from PIL import Image

    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha phải trong (0, 1)")
    img = image.convert("RGB")
    scale = min(1.0, max_side / max(img.size))
    if scale < 1.0:
        img = img.resize((max(1, round(img.width * scale)), max(1, round(img.height * scale))), Image.BILINEAR)
    base = np.asarray(img, dtype=np.uint8)
    h, w = base.shape[:2]
    cam_full = cv2.resize(cam, (w, h), interpolation=cv2.INTER_LINEAR)
    heat = cv2.cvtColor(cv2.applyColorMap(np.uint8(255 * np.clip(cam_full, 0, 1)), cv2.COLORMAP_JET),
                        cv2.COLOR_BGR2RGB)
    overlay = cv2.addWeighted(base, 1.0 - alpha, heat, alpha, 0)
    if overlay.shape != base.shape:
        raise ExplanationError(f"Kích thước overlay {overlay.shape} khác ảnh gốc {base.shape}.")
    return overlay, heat


@dataclass
class ExplanationResult:
    method: str
    target_class: str
    target_index: int
    is_predicted_class: bool
    target_layer: str
    heatmap: np.ndarray = field(repr=False)     # cam [0,1] kích thước input mô hình
    overlay: np.ndarray = field(repr=False)     # RGB uint8
    colormap: np.ndarray = field(repr=False)    # RGB uint8
    paths: Dict[str, str] = field(default_factory=dict)
    elapsed_ms: float = 0.0
    disclaimer: str = DISCLAIMER

    def to_dict(self) -> Dict[str, Any]:
        return {"method": self.method, "target_class": self.target_class, "target_index": self.target_index,
                "is_predicted_class": self.is_predicted_class, "target_layer": self.target_layer,
                "overlay_shape": list(self.overlay.shape), "paths": self.paths,
                "elapsed_ms": round(self.elapsed_ms, 3), "disclaimer": self.disclaimer}


class Explainer:
    def __init__(self, predictor: Predictor, method: str = "gradcam", target_layer=None) -> None:
        if method not in SUPPORTED_METHODS:
            raise ValueError(f"Phương pháp không hỗ trợ: {method!r}. Hỗ trợ: {SUPPORTED_METHODS}")
        self.predictor, self.method = predictor, method
        self.target_layer = target_layer if target_layer is not None else default_target_layer(
            predictor.model, predictor.model_key)

    def _layer_name(self) -> str:
        for name, module in self.predictor.model.named_modules():
            if module is self.target_layer:
                return name
        return type(self.target_layer).__name__

    def explain(self, source: Any, target_class: Union[str, int, None] = None, method: Optional[str] = None,
                save_dir: Optional[str | Path] = None, stem: Optional[str] = None, alpha: float = 0.4
                ) -> ExplanationResult:
        """Giải thích dự đoán cho một ảnh. target_class=None -> lớp mô hình dự đoán."""
        method = method or self.method
        names = self.predictor.class_names
        idx: Optional[int] = None
        if isinstance(target_class, str):
            if target_class not in names:
                raise ValueError(f"Lớp không tồn tại: {target_class!r}. Có: {names}")
            idx = names.index(target_class)
        elif target_class is not None:
            idx = int(target_class)

        t0 = time.perf_counter()
        pil, tensor = self.predictor.preprocess(source)
        cam, used = CAMGenerator(self.predictor.model, self.target_layer, method)(tensor, idx)
        overlay, colormap = overlay_heatmap(pil, cam, alpha)
        if idx is None:  # used đã là argmax của logits thô
            with_pred = True
        else:
            import torch
            with torch.inference_mode():
                with_pred = int(self.predictor.model(tensor).argmax(dim=1)[0]) == used

        result = ExplanationResult(method=method, target_class=names[used], target_index=used,
                                   is_predicted_class=bool(with_pred), target_layer=self._layer_name(),
                                   heatmap=cam, overlay=overlay, colormap=colormap,
                                   elapsed_ms=(time.perf_counter() - t0) * 1000.0)
        if save_dir is not None:
            from PIL import Image

            out = Path(save_dir)
            out.mkdir(parents=True, exist_ok=True)
            base = stem or f"cam_{uuid.uuid4().hex[:12]}"
            for kind, arr in (("overlay", overlay), ("heatmap", colormap)):
                p = out / f"{base}_{method}_{names[used]}_{kind}.png"
                Image.fromarray(arr).save(p)
                if not p.is_file() or p.stat().st_size == 0:
                    raise ExplanationError(f"Không lưu được {p}")
                result.paths[kind] = str(p)
        return result
