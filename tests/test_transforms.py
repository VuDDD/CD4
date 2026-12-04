import pytest
from PIL import Image

pytest.importorskip("torchvision")
from ai_core.preprocessing.transforms import build_eval_transform, build_train_transform  # noqa: E402


def test_output_shapes_and_determinism():
    img = Image.new("RGB", (300, 200), (200, 120, 100))
    tr, ev = build_train_transform(224), build_eval_transform(224)
    assert tr(img).shape == (3, 224, 224) and ev(img).shape == (3, 224, 224)
    assert (ev(img) == ev(img)).all()  # eval không có yếu tố ngẫu nhiên
