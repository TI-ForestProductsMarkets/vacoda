from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from vacoda.steps.value import prepare_deflator


def test_find_world_bank_header_row_detects_real_header(tmp_path: Path) -> None:
    source = tmp_path / "wb.csv"
    source.write_text(
        "metadata line\n"
        "another metadata line\n"
        "Country Name,Country Code,Indicator Name,Indicator Code,2023\n"
        "United States,USA,GDP deflator,NY.GDP.DEFL.ZS,120.0\n",
        encoding="utf-8",
    )

    row_index = prepare_deflator._find_world_bank_header_row(source)
    assert row_index == 2


def test_year_columns_raises_when_no_year_columns() -> None:
    frame = pd.DataFrame(
        [{"Country Name": "United States", "Indicator Code": "NY.GDP.DEFL.ZS"}]
    )

    with pytest.raises(RuntimeError, match="no annual columns"):
        prepare_deflator._year_columns(frame)


def test_prepare_annual_deflator_builds_sorted_long_table() -> None:
    source = pd.DataFrame(
        [
            {
                "Country Name": "United States",
                "Country Code": "USA",
                "Indicator Name": "GDP deflator",
                "Indicator Code": "NY.GDP.DEFL.ZS",
                "2023": 110.0,
                "2024": 120.0,
            }
        ]
    )

    prepared = prepare_deflator._prepare_annual_deflator(
        source=source,
        country_code="USA",
        indicator_code="NY.GDP.DEFL.ZS",
    )

    assert list(prepared.columns) == ["country_code", "indicator_code", "year", "gdp_deflator"]
    assert prepared["year"].tolist() == [2023, 2024]
    assert prepared["gdp_deflator"].tolist() == [110.0, 120.0]


def test_audit_prepared_deflator_requires_reference_year() -> None:
    prepared = pd.DataFrame(
        [
            {
                "country_code": "USA",
                "indicator_code": "NY.GDP.DEFL.ZS",
                "year": 2023,
                "gdp_deflator": 110.0,
            }
        ]
    )

    with pytest.raises(RuntimeError, match="reference year is unavailable"):
        prepare_deflator._audit_prepared_deflator(
            prepared=prepared,
            country_code="USA",
            indicator_code="NY.GDP.DEFL.ZS",
            reference_year=2024,
        )