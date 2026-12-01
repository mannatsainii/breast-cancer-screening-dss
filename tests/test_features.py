"""Tests for the feature descriptions."""
import pytest

from src.data import load_data
from src.features import describe_feature


def test_every_feature_has_a_description():
    features = load_data()[4]
    assert len(features) == 30
    for name in features:
        assert len(describe_feature(name)) > 15, name


def test_description_prefixes():
    assert describe_feature("mean radius").startswith("Average")
    assert describe_feature("radius error").startswith("Variation")
    assert describe_feature("worst area").startswith("Largest")


def test_unknown_feature_rejected():
    with pytest.raises(ValueError):
        describe_feature("shoe size")
