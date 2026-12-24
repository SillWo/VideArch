import os

import pytest

from video_transcribe.frame_selector import PythonSelector, make_selector


def backends():
    result = ["python"]
    if os.environ.get("VIDEARCH_FRAME_SELECTOR_LIB"):
        native = make_selector(1.0, 3.0)
        assert native.backend == "rust", "explicit native library failed ABI verification"
        result.append("rust")
    return result


def fresh_selector(backend):
    if backend == "python":
        return PythonSelector(1.0, 3.0)
    selector = make_selector(1.0, 3.0)
    assert selector.backend == "rust"
    return selector


@pytest.mark.parametrize("backend", backends())
def test_sampling_boundaries_and_absolute_checkpoints(backend):
    selector = fresh_selector(backend)
    assert selector.sample(0.0)
    assert not selector.sample(0.999998)
    assert selector.sample(1.0)
    blank = bytes(160 * 90)
    assert selector.select(0.0, blank) == "first+checkpoint"
    assert selector.select(2.0, blank) == ""
    assert selector.select(3.0, blank) == "checkpoint"


@pytest.mark.parametrize("backend", backends())
@pytest.mark.parametrize(
    "changed_pixels, expected",
    [(863, ""), (864, "change")],
)
def test_changed_pixel_fraction_threshold(backend, changed_pixels, expected):
    selector = fresh_selector(backend)
    blank = bytes(160 * 90)
    changed = bytes([24] * changed_pixels + [0] * (160 * 90 - changed_pixels))
    selector.select(0.0, blank)
    assert selector.select(1.0, changed) == expected


@pytest.mark.parametrize("backend", backends())
@pytest.mark.parametrize("pixels, expected", [(503, ""), (504, "change")])
def test_mean_delta_threshold(backend, pixels, expected):
    selector = fresh_selector(backend)
    blank = bytes(160 * 90)
    changed = bytes([255] * pixels + [0] * (160 * 90 - pixels))
    selector.select(0.0, blank)
    assert selector.select(1.0, changed) == expected


@pytest.mark.parametrize("backend", backends())
def test_change_compares_with_previous_candidate(backend):
    selector = fresh_selector(backend)
    blank = bytes(160 * 90)
    one_step = bytes([6] * (160 * 90))
    two_step = bytes([12] * (160 * 90))
    selector.select(0.0, blank)
    assert selector.select(1.0, one_step) == ""
    assert selector.select(2.0, two_step) == ""


@pytest.mark.parametrize("backend", backends())
def test_finish_new_final_append_and_idempotence(backend):
    selector = fresh_selector(backend)
    blank = bytes(160 * 90)
    selector.select(0.0, blank)
    assert selector.finish(2.0) == "last"
    assert selector.finish(2.0) == ""
    selector = fresh_selector(backend)
    selector.select(0.0, blank)
    assert selector.finish(0.0005) == "append"


def test_invalid_explicit_library_falls_back_with_diagnostic(monkeypatch, tmp_path):
    missing = tmp_path / "missing-selector.dll"
    monkeypatch.setenv("VIDEARCH_FRAME_SELECTOR_LIB", str(missing))
    with pytest.warns(RuntimeWarning, match="Could not load compatible Rust"):
        selector = make_selector(1.0, 2.0)
    assert selector.backend == "python"


def test_rejects_bad_inputs():
    with pytest.raises(ValueError):
        make_selector(0, 1)
    selector = PythonSelector(1, 1)
    with pytest.raises(ValueError):
        selector.select(0, b"short")
