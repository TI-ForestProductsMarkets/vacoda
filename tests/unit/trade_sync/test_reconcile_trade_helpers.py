from __future__ import annotations

from pathlib import Path

import duckdb
import pandas as pd
import pytest

from vacoda.steps.trade_sync.reconcile_trade import _require_columns, _valid_output


def test_valid_output_recognizes_nonempty_file(tmp_path: Path) -> None:
    missing = tmp_path / "missing.parquet"
    assert _valid_output(missing) is False

    empty = tmp_path / "empty.parquet"
    empty.touch()
    assert _valid_output(empty) is False

    non_empty = tmp_path / "non_empty.parquet"
    non_empty.write_text("x", encoding="utf-8")
    assert _valid_output(non_empty) is True


def test_require_columns_passes_when_columns_present(tmp_path: Path) -> None:
    parquet_path = tmp_path / "input.parquet"
    pd.DataFrame([
        {
            "year": 2024,
            "exporter_iso": "USA",
            "importer_iso": "DEU",
        }
    ]).to_parquet(parquet_path, index=False)

    con = duckdb.connect()
    try:
        _require_columns(
            con=con,
            parquet_path=parquet_path,
            required_columns={"year", "exporter_iso", "importer_iso"},
            label="Prepared Trade Sync input",
        )
    finally:
        con.close()


def test_require_columns_raises_on_missing_columns(tmp_path: Path) -> None:
    parquet_path = tmp_path / "input.parquet"
    pd.DataFrame([
        {
            "year": 2024,
            "exporter_iso": "USA",
        }
    ]).to_parquet(parquet_path, index=False)

    con = duckdb.connect()
    try:
        with pytest.raises(RuntimeError, match="missing required columns"):
            _require_columns(
                con=con,
                parquet_path=parquet_path,
                required_columns={"year", "exporter_iso", "importer_iso"},
                label="Prepared Trade Sync input",
            )
    finally:
        con.close()
