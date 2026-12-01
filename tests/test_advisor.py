"""Unit tests for the rule-based advisor (one test per rule, plus boundaries and bad input)."""
import pytest

from src.advisor import recommend


def test_rule_r1_low_confidence_is_inconclusive():
    assert recommend("Benign", 0.56)[:2] == ("R1", "INCONCLUSIVE")
    assert recommend("Malignant", 0.60)[:2] == ("R1", "INCONCLUSIVE")


def test_rule_r2_sure_malignant_is_urgent():
    assert recommend("Malignant", 0.95)[:2] == ("R2", "URGENT")


def test_rule_r3_probably_malignant_is_high():
    assert recommend("Malignant", 0.80)[:2] == ("R3", "HIGH")


def test_rule_r4_sure_benign_is_low():
    assert recommend("Benign", 0.97)[:2] == ("R4", "LOW")


def test_rule_r5_probably_benign_is_moderate():
    assert recommend("Benign", 0.75)[:2] == ("R5", "MODERATE")


def test_boundaries():
    assert recommend("Malignant", 0.90)[0] == "R2"   # exactly 90% counts as sure
    assert recommend("Benign", 0.70)[0] == "R5"      # exactly 70% is not "unsure"
    assert recommend("Benign", 0.699)[0] == "R1"


def test_invalid_inputs_raise_error():
    with pytest.raises(ValueError):
        recommend("Benign", 1.5)
    with pytest.raises(ValueError):
        recommend("Unknown", 0.9)
