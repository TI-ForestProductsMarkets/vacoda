from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import duckdb
import pandas as pd
import pytest

from vacoda.steps.value import audit


def test_audit_row_builds_expected_shape() -> None:
    row = audit._audit_row(
        check="row_count_preserved",
        passed=True,
        value=10,
        expected=10,
        details="ok",
    )

    assert row == {
        "check": "row_count_preserved",
        "passed": True,
        "value": 10,
        "expected": 10,
        "details": "ok",
    }


def test_require_columns_raises_on_missing_columns(tmp_path: Path) -> None:
    parquet_path = tmp_path / "sample.parquet"
    pd.DataFrame([{"year": 2024}]).to_parquet(parquet_path, index=False)

    con = duckdb.connect()
    try:
        with pytest.raises(RuntimeError, match="missing required columns"):
            audit._require_columns(
                con=con,
                parquet_path=parquet_path,
                required_columns={"year", "trade_value_reconciled"},
                label="Value input",
            )
    finally:
        con.close()


def test_run_value_output_audit_raises_when_input_missing(tmp_path: Path) -> None:
    cfg = SimpleNamespace(
        product_path=lambda name: tmp_path / "audit.csv",
        input=SimpleNamespace(columns=SimpleNamespace(year="year", nominal_value="trade_value_reconciled")),
        engine=SimpleNamespace(threads=2),
    )

    with pytest.raises(FileNotFoundError, match="audit input not found"):
        audit.run_value_output_audit(
            cfg=cfg,
            input_path=tmp_path / "missing_input.parquet",
            deflated_trade_path=tmp_path / "missing_output.parquet",
            deflator_path=tmp_path / "missing_deflator.parquet",
            run_id="run-value-audit-1",
            logger=SimpleNamespace(info=lambda *args, **kwargs: None),
        )