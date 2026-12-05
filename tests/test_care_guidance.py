import json

import pytest

from ai_core.inference.care_guidance import GuidanceError, get_guidance, load_guidance

NAMES = ("acne", "eczema", "normal", "psoriasis")


@pytest.mark.parametrize("name", NAMES)
def test_every_class_has_guidance_and_disclaimer(name):
    g = get_guidance(name)
    assert g["display_name_vi"] and g["care_tips"] and g["see_doctor_when"] and g["disclaimer"]


def test_uncertain_adds_message():
    assert "uncertain_message" in get_guidance("eczema", uncertain=True)
    assert "uncertain_message" not in get_guidance("eczema")


def test_unknown_class_raises():
    with pytest.raises(GuidanceError):
        get_guidance("melanoma")


def test_missing_class_detected(tmp_path):
    p = tmp_path / "g.json"
    p.write_text(json.dumps({"disclaimer": "x", "classes": {"acne": {}}}), encoding="utf-8")
    with pytest.raises(GuidanceError):
        load_guidance(p)


def test_guidance_does_not_name_drugs():
    text = json.dumps(load_guidance(), ensure_ascii=False).lower()
    for drug in ("benzoyl", "salicylic", "corticosteroid", "isotretinoin"):
        assert drug not in text
