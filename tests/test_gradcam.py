"""Cần PyTorch/torchvision. Trọng số ngẫu nhiên: kiểm tra cơ chế tạo heatmap (kích thước, miền giá trị,
tính tất định, xử lý lỗi), không đánh giá chất lượng giải thích."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")
from PIL import Image  # noqa: E402

from ai_core.explainability.gradcam import (  # noqa: E402
    CAMGenerator, ExplanationError, Explainer, default_target_layer,
)
from ai_core.inference.predictor import Predictor  # noqa: E402
from ai_core.models.model_factory import build_model, save_checkpoint  # noqa: E402

NAMES = ("acne", "eczema", "normal", "psoriasis")


def _img(size=(300, 220)):
    return Image.effect_noise(size, 70).convert("RGB")


@pytest.fixture(scope="module", params=["resnet18", "efficientnet_b0"])
def predictor(request, tmp_path_factory):
    d = tmp_path_factory.mktemp("m")
    torch.manual_seed(0)
    key = request.param
    save_checkpoint(d / f"best_{key}.pth", build_model(key, 4, pretrained=False), key, NAMES, 224)
    return Predictor.from_checkpoint(key, d, device="cpu")


@pytest.mark.parametrize("method", ["gradcam", "hirescam"])
def test_cam_shape_range_and_determinism(predictor, method):
    _, x = predictor.preprocess(_img())
    gen = CAMGenerator(predictor.model, default_target_layer(predictor.model, predictor.model_key), method)
    ok = []
    for c in range(4):  # trọng số ngẫu nhiên: một lớp có thể không có đóng góp dương -> ExplanationError hợp lệ
        try:
            cam, used = gen(x, c)
        except ExplanationError:
            continue
        ok.append((c, cam))
        assert used == c and cam.shape == (224, 224) and cam.dtype == np.float32
        assert cam.min() == pytest.approx(0.0) and cam.max() == pytest.approx(1.0) and np.isfinite(cam).all()
    assert ok, "không lớp nào tạo được heatmap"
    c, cam = ok[0]
    assert np.allclose(cam, gen(x, c)[0], atol=1e-5)


def test_model_state_untouched(predictor):
    _, x = predictor.preprocess(_img())
    before = {k: v.clone() for k, v in predictor.model.state_dict().items()}
    try:
        CAMGenerator(predictor.model, default_target_layer(predictor.model, predictor.model_key))(x)
    except ExplanationError:
        pass
    assert not predictor.model.training
    assert all(p.grad is None for p in predictor.model.parameters())
    assert all(torch.equal(v, predictor.model.state_dict()[k]) for k, v in before.items())


def test_explain_saves_overlay_matching_image(predictor, tmp_path):
    ex = Explainer(predictor, "gradcam")
    img = _img()
    for name in NAMES:
        try:
            res = ex.explain(img, target_class=name, save_dir=tmp_path, stem="t")
            break
        except ExplanationError:
            continue
    else:
        pytest.fail("không lớp nào tạo được heatmap")
    assert res.overlay.shape == (img.height, img.width, 3) and res.overlay.dtype == np.uint8
    assert res.target_class == name and res.target_layer
    for kind in ("overlay", "heatmap"):
        saved = Image.open(res.paths[kind])
        assert saved.size == (img.width, img.height)
    assert "không phải phân vùng" in res.to_dict()["disclaimer"]


def test_default_target_is_predicted_class(predictor):
    try:
        res = Explainer(predictor).explain(_img())
    except ExplanationError:
        pytest.skip("heatmap rỗng với trọng số ngẫu nhiên")
    assert res.target_class == predictor.predict(_img()).predicted_class and res.is_predicted_class


def test_invalid_inputs(predictor):
    ex = Explainer(predictor)
    with pytest.raises(ValueError):
        ex.explain(_img(), target_class="melanoma")
    with pytest.raises(ValueError):
        ex.explain(_img(), method="scorecam")
    with pytest.raises(ValueError):
        Explainer(predictor, method="nope")
    with pytest.raises(ValueError):
        CAMGenerator(predictor.model, predictor.model.fc if hasattr(predictor.model, "fc") else None, "x")


def test_zero_weights_raise_instead_of_fake_heatmap():
    model = build_model("resnet18", 4, pretrained=False).eval()
    for p in model.parameters():
        torch.nn.init.zeros_(p)
    with pytest.raises(ExplanationError):
        CAMGenerator(model, model.layer4[-1])(torch.randn(1, 3, 224, 224), 0)
