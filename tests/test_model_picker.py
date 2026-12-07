"""Interactive model picker helpers (arrow-key selection)."""

import cli.model_picker as picker


def test_visible_range_shows_everything_when_short():
    assert picker.visible_range(0, 5) == (0, 5)


def test_visible_range_centers_and_clamps():
    assert picker.visible_range(0, 100) == (0, 12)
    assert picker.visible_range(50, 100) == (44, 56)
    assert picker.visible_range(99, 100) == (88, 100)


def test_select_model_returns_none_without_models():
    assert picker.select_model([], "x") is None
