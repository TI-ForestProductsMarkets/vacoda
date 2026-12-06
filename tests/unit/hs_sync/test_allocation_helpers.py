from __future__ import annotations

import pandas as pd
import pytest

from vacoda.steps.hs_sync import allocation


def test_equal_split_allocation_builds_uniform_weights() -> None:
    mapping = pd.DataFrame(
        [
            {
                "source_hs": "H4",
                "target_hs": "H5",
                "code.source": "1010",
                "code.target": "101001",
                "Relationship": "1:n",
            },
            {
                "source_hs": "H4",
                "target_hs": "H5",
                "code.source": "1010",
                "code.target": "101002",
                "Relationship": "1:n",
            },
        ]
    )

    result = allocation.build_allocation_weights(mapping=mapping)

    assert len(result.weights) == 2
    assert set(result.weights["allocation_weight"]) == {0.5}
    assert set(result.audit["status"]) == {"pass"}


def test_build_allocation_weights_rejects_missing_required_columns() -> None:
    mapping = pd.DataFrame([{"source_hs": "H4"}])

    with pytest.raises(KeyError, match="missing required allocation columns"):
        allocation.build_allocation_weights(mapping=mapping)


def test_build_deterministic_weight_rows_requires_single_target_code() -> None:
    source_code_coverage = pd.DataFrame(
        [
            {
                "source_hs": "H4",
                "source_cmd": "1010",
                "target_hs": "H5",
                "target_codes": "101001;101002",
                "conversion_need": "easy_without_weights",
                "n_target_codes": 2,
                "relationship_original": "1:n",
            }
        ]
    )

    with pytest.raises(ValueError, match="exactly one target code"):
        allocation.build_deterministic_weight_rows(
            source_code_coverage=source_code_coverage,
        )


def test_normalize_allocation_weight_rows_attaches_coverage_metadata() -> None:
    allocation_weights = pd.DataFrame(
        [
            {
                "source_hs": "H4",
                "source_cmd": "1010",
                "target_hs": "H5",
                "target_cmd": "101001",
                "Relationship": "1:n",
                "n_target_codes": 2,
                "allocation_weight": 0.5,
                "allocation_strategy": "equal_split",
                "allocation_is_assumption": True,
            },
            {
                "source_hs": "H4",
                "source_cmd": "1010",
                "target_hs": "H5",
                "target_cmd": "101002",
                "Relationship": "1:n",
                "n_target_codes": 2,
                "allocation_weight": 0.5,
                "allocation_strategy": "equal_split",
                "allocation_is_assumption": True,
            },
        ]
    )

    source_code_coverage = pd.DataFrame(
        [
            {
                "source_hs": "H4",
                "source_cmd": "001010",
                "conversion_need": "needs_weights",
                "relationship_original": "1:n",
                "actual_mapping_category": "one_to_many",
            }
        ]
    )

    out = allocation.normalize_allocation_weight_rows(
        allocation_weights=allocation_weights,
        source_code_coverage=source_code_coverage,
    )

    assert len(out) == 2
    assert set(out["conversion_need"]) == {"needs_weights"}
    assert set(out["hs_sync_method"]) == {"equal_split_1_to_n"}
    assert out["allocation_weight"].sum() == 1.0


def test_build_complete_mapping_weight_audit_flags_missing_source_pairs() -> None:
    complete_weights = pd.DataFrame(
        [
            {
                "source_hs": "H4",
                "source_cmd": "001010",
                "target_hs": "H5",
                "target_cmd": "101001",
                "allocation_weight": 1.0,
                "allocation_strategy": "deterministic",
            }
        ]
    )

    source_code_coverage = pd.DataFrame(
        [
            {
                "source_hs": "H4",
                "source_cmd": "001010",
                "conversion_need": "easy_without_weights",
            },
            {
                "source_hs": "H4",
                "source_cmd": "001011",
                "conversion_need": "needs_weights",
            },
        ]
    )

    audit = allocation.build_complete_mapping_weight_audit(
        complete_weights=complete_weights,
        source_code_coverage=source_code_coverage,
    )

    failed = audit[audit["source_cmd"] == "001011"]
    assert len(failed) == 1
    assert failed.iloc[0]["status"] == "fail"