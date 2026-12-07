"""Runtime provider/model selection helpers."""

import pytest

import runtime


def test_resolve_model_choice_by_number():
    assert runtime.resolve_model_choice("2", ["a-model", "b-model"]) == "b-model"


def test_resolve_model_choice_passes_ids_through():
    assert runtime.resolve_model_choice("nvidia/x:free", []) == "nvidia/x:free"


def test_resolve_model_choice_rejects_bad_input():
    with pytest.raises(ValueError):
        runtime.resolve_model_choice("3", ["a-model"])
    with pytest.raises(ValueError):
        runtime.resolve_model_choice("1", [])
    with pytest.raises(ValueError):
        runtime.resolve_model_choice("   ", ["a-model"])
