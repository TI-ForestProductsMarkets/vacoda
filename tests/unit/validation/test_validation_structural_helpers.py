from __future__ import annotations

import pytest

from vacoda.steps.validation.structural import _safe_identifier


def test_safe_identifier_accepts_sql_safe_names() -> None:
    assert _safe_identifier("target_cmd") == '"target_cmd"'
    assert _safe_identifier("quantity_value_weighted_kg") == '"quantity_value_weighted_kg"'


def test_safe_identifier_accepts_valid_underscore_and_digits() -> None:
    assert _safe_identifier("_target") == '"_target"'
    assert _safe_identifier("target_name_2024") == '"target_name_2024"'


def test_safe_identifier_accepts_uppercase_and_double_underscores() -> None:
    assert _safe_identifier("UPPERCASE") == '"UPPERCASE"'
    assert _safe_identifier("target__name") == '"target__name"'


@pytest.mark.parametrize(
    "unsafe",
    [
        "target-cmd",
        "1target",
        "target cmd",
        "target.cmd",
        "target;drop",
    ],
)
def test_safe_identifier_rejects_unsafe_names(unsafe: str) -> None:
    with pytest.raises(ValueError, match="Unsafe Validation column identifier"):
        _safe_identifier(unsafe)


@pytest.mark.parametrize("unsafe", ["", "2024target", "target-name", "target.name", "target name"])
def test_safe_identifier_rejects_explicit_edge_names(unsafe: str) -> None:
    with pytest.raises(ValueError, match="Unsafe Validation column identifier"):
        _safe_identifier(unsafe)