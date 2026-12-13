from __future__ import annotations

from types import SimpleNamespace

import duckdb
import pytest

from vacoda.steps.validation import training_sample


def test_format_training_parameter_handles_integer_float_and_negative() -> None:
    assert training_sample._format_training_parameter(5) == "5"
    assert training_sample._format_training_parameter(1.25) == "1p25"
    assert training_sample._format_training_parameter(-2.5) == "m2p5"


def test_training_definition_name_formats_config_contract() -> None:
    cfg = SimpleNamespace(
        model=SimpleNamespace(
            training_sample=SimpleNamespace(
                reference_year_window=SimpleNamespace(before=3, after=1),
                min_hs_year_reference_observations=4,
                max_normalized_uv_distance_mad=-2.5,
            )
        )
    )

    name = training_sample.training_definition_name(cfg=cfg)

    assert name == "refwin_3_1__n4__uvm2p5"


def test_require_columns_accepts_all_required_columns(tmp_path) -> None:
    input_path = tmp_path / "valid.parquet"

    import pandas as pd

    pd.DataFrame({"year": [2024], "quantity_reconciled_kg": [10.0]}).to_parquet(input_path, index=False)

    with duckdb.connect() as con:
        training_sample._require_columns(
            con=con,
            input_path=input_path,
            required_columns={"year", "quantity_reconciled_kg"},
        )


def test_require_columns_reports_sorted_missing_columns(tmp_path) -> None:
    input_path = tmp_path / "missing_columns.parquet"

    import pandas as pd

    pd.DataFrame({"year": [2024]}).to_parquet(input_path, index=False)

    with duckdb.connect() as con:
        with pytest.raises(RuntimeError) as exc:
            training_sample._require_columns(
                con=con,
                input_path=input_path,
                required_columns={"target_cmd", "quantity_reconcled_kg", "year"},
            )

    message = str(exc.value)
    assert "quantity_reconcled_kg" in message
    assert "target_cmd" in message
