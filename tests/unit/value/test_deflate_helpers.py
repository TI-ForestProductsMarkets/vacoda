from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import duckdb
import pandas as pd
import pytest

from vacoda.steps.value import deflate


def _cfg(reference_year: int = 2024) -> SimpleNamespace:
    return SimpleNamespace(
        method=SimpleNamespace(reference_year=reference_year),
        reference_data=SimpleNamespace(
            us_gdp_deflator=SimpleNamespace(
                country_code="USA",
                indicator_code="NY.GDP.DEFL.ZS",
            )
        ),
    )


def test_require_columns_raises_on_missing_columns(tmp_path: Path) -> None:
    parquet_path = tmp_path / "sample.parquet"
    pd.DataFrame([{"year": 2024, "value": 10.0}]).to_parquet(parquet_path, index=False)

    con = duckdb.connect()
    try:
        with pytest.raises(RuntimeError, match="missing required columns"):
            deflate._require_columns(
                con=con,
                parquet_path=parquet_path,
                required_columns={"year", "value", "missing_col"},
                label="Test parquet",
            )
    finally:
        con.close()


def test_validate_deflator_reference_returns_reference_value(tmp_path: Path) -> None:
    deflator_path = tmp_path / "deflator.parquet"
    pd.DataFrame(
        [
            {
                "country_code": "USA",
                "indicator_code": "NY.GDP.DEFL.ZS",
                "year": 2023,
                "gdp_deflator": 110.0,
            },
            {
                "country_code": "USA",
                "indicator_code": "NY.GDP.DEFL.ZS",
                "year": 2024,
                "gdp_deflator": 120.0,
            },
        ]
    ).to_parquet(deflator_path, index=False)

    con = duckdb.connect()
    try:
        value = deflate._validate_deflator_reference(
            con=con,
            deflator_path=deflator_path,
            cfg=_cfg(reference_year=2024),
        )
    finally:
        con.close()

    assert value == 120.0


def test_validate_deflator_reference_rejects_duplicate_years(tmp_path: Path) -> None:
    deflator_path = tmp_path / "deflator_duplicate.parquet"
    pd.DataFrame(
        [
            {
                "country_code": "USA",
                "indicator_code": "NY.GDP.DEFL.ZS",
                "year": 2024,
                "gdp_deflator": 120.0,
            },
            {
                "country_code": "USA",
                "indicator_code": "NY.GDP.DEFL.ZS",
                "year": 2024,
                "gdp_deflator": 121.0,
            },
        ]
    ).to_parquet(deflator_path, index=False)

    con = duckdb.connect()
    try:
        with pytest.raises(RuntimeError, match="duplicate years"):
            deflate._validate_deflator_reference(
                con=con,
                deflator_path=deflator_path,
                cfg=_cfg(reference_year=2024),
            )
    finally:
        con.close()


def test_require_no_existing_value_columns_rejects_already_deflated_input(
    tmp_path: Path,
) -> None:
    input_path = tmp_path / "already_deflated.parquet"
    pd.DataFrame(
        [
            {
                "year": 2024,
                "trade_value_reconciled": 100.0,
                "usd_gdp_deflator": 120.0,
            }
        ]
    ).to_parquet(input_path, index=False)

    con = duckdb.connect()
    try:
        with pytest.raises(RuntimeError, match="already contains generated deflation columns"):
            deflate._require_no_existing_value_columns(
                con=con,
                input_path=input_path,
            )
    finally:
        con.close()