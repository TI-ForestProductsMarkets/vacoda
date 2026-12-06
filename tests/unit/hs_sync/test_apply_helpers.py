from __future__ import annotations

from pathlib import Path

import pandas as pd

from vacoda.steps.hs_sync import apply


def test_sql_literal_escapes_single_quotes() -> None:
    value = "a'b"
    literal = apply._sql_literal(value)

    assert literal == "'a''b'"


def test_sql_literal_accepts_path() -> None:
    literal = apply._sql_literal(Path("/tmp/a.csv"))
    assert literal == "'/tmp/a.csv'"


def test_combine_apply_audit_adds_value_preservation_pass_row() -> None:
    before = pd.DataFrame(
        [
            {
                "check": "input_value_total",
                "expected": "recorded",
                "actual": 100.0,
                "status": "info",
                "detail": "",
            }
        ]
    )
    after = pd.DataFrame(
        [
            {
                "check": "synced_value_total",
                "expected": "recorded",
                "actual": 100.0,
                "status": "info",
                "detail": "",
            }
        ]
    )

    out = apply._combine_apply_audit(audit_before=before, audit_after=after)

    preservation = out[out["check"] == "value_preserved_after_hs_sync"]
    assert len(preservation) == 1
    assert preservation.iloc[0]["status"] == "pass"


def test_combine_apply_audit_adds_value_preservation_fail_row() -> None:
    before = pd.DataFrame(
        [
            {
                "check": "input_value_total",
                "expected": "recorded",
                "actual": 100.0,
                "status": "info",
                "detail": "",
            }
        ]
    )
    after = pd.DataFrame(
        [
            {
                "check": "synced_value_total",
                "expected": "recorded",
                "actual": 90.0,
                "status": "info",
                "detail": "",
            }
        ]
    )

    out = apply._combine_apply_audit(audit_before=before, audit_after=after)

    preservation = out[out["check"] == "value_preserved_after_hs_sync"]
    assert len(preservation) == 1
    assert preservation.iloc[0]["status"] == "fail"
    assert "rel_diff=" in str(preservation.iloc[0]["detail"])