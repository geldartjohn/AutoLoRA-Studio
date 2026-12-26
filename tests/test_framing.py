import math

import pytest

from autolora import framing


@pytest.mark.parametrize("aspect", list(framing.ASPECTS))
@pytest.mark.parametrize("resolution", framing.RESOLUTIONS)
def test_bucket_dims_are_multiples_of_64_near_target_area(aspect, resolution):
    w, h = framing.target_dims(resolution, aspect)
    assert w % 64 == 0 and h % 64 == 0
    assert resolution * resolution * 0.72 <= w * h <= resolution * resolution * 1.08
    assert abs(math.log((w / h) / framing.aspect_value(aspect))) < 0.06


@pytest.mark.parametrize(("width", "height", "aspect"), [(4000, 3000, "4:3"),
                                                           (3600, 1080, "16:9"),
                                                           (1080, 3000, "9:16")])
def test_largest_crop_is_centered_at_nearest_aspect(width, height, aspect):
    crop = framing.center_crop(width, height, 1024)
    assert crop["aspect"] == aspect
    assert max(crop["w"], crop["h"]) == 1
    assert crop["x"] * 2 + crop["w"] == pytest.approx(1)
    assert crop["y"] * 2 + crop["h"] == pytest.approx(1)
    assert crop["w"] * width / (crop["h"] * height) == pytest.approx(crop["tw"] / crop["th"])


def test_normalize_crop_enforces_aspect_and_bounds():
    crop = framing.normalize_crop({"x": -0.2, "y": 0.5, "w": 0.9, "h": 0.9, "aspect": "3:4"}, 3000, 2000, 1024)
    assert (crop["tw"], crop["th"]) == framing.target_dims(1024, "3:4")
    assert crop["w"] * 3000 / (crop["h"] * 2000) == pytest.approx(crop["tw"] / crop["th"])
    assert crop["x"] >= 0 and crop["y"] + crop["h"] <= 1 + 1e-9
    with pytest.raises(ValueError):
        framing.normalize_crop({"x": 0, "y": 0, "w": 1, "h": 1, "aspect": "7:3"}, 100, 100, 1024)


def test_largest_crop_limits_upscaling_and_warns_for_small_sources():
    image = {"quality": {"flags": ["blurry"]}}
    auto = framing.center_crop(400, 300, 1024)
    tight = framing.normalize_crop({"x": 0, "y": 0, "w": 0.5, "h": 0.5, "aspect": "4:3"}, 400, 300, 1024)
    assert tight["upscale"] == pytest.approx(2 * auto["upscale"], abs=0.002)
    warnings = {warning["code"]: warning["level"] for warning in framing.crop_warnings(image, auto)}
    assert warnings == {"upscale": "bad", "blurry": "info"}
