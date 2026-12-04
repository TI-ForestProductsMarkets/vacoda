import pandas as pd
import duckdb
import pytest

from vacoda.steps.validation.diagnostics import _append_metric, _require_columns, _share


def test_share_returns_none_for_non_positive_denominator() -> None:
    assert _share(1, 0) is None
    assert _share(1, -3) is None


def test_share_returns_ratio_for_positive_denominator() -> None:
    assert _share(3, 4) == 0.75


def test_share_handles_none_and_nan_denominators() -> None:
    assert _share(1, None) is None
    assert _share(1, float("nan")) is None


def test_append_metric_builds_normalized_row() -> None:
    rows: list[dict] = []

    _append_metric(
        rows,
        scope="training",
        criterion="eligible",
        variable="quantity",
        value=0.25,
        n_rows=10,
        total_rows=20,
        share_of_all=0.5,
        share_of_parent=0.5,
        year=2023,
        target_cmd="4401",
        quantile=0.9,
        candidate="value_weighted",
        model_name="ridge",
        weight=1.5,
        uv_support_threshold=5.0,
        uv_distance_threshold=2.0,
        disagreement_band="5-10%",
    )

    assert len(rows) == 1
    row = rows[0]
    assert row["scope"] == "training"
    assert row["criterion"] == "eligible"
    assert row["variable"] == "quantity"
    assert row["year"] == 2023
    assert row["target_cmd"] == "4401"
    assert row["n_rows"] == 10
    assert row["total_rows"] == 20
    assert row["share_of_all"] == 0.5


def test_append_metric_preserves_weight_and_threshold_fields() -> None:
    rows: list[dict] = []

    _append_metric(
        rows,
        scope="diagnostic",
        criterion="covered",
        variable="value",
        value=0.8,
        n_rows=8,
        total_rows=10,
        share_of_all=0.8,
        share_of_parent=0.8,
        year=2025,
        target_cmd="440112",
        quantile=0.95,
        candidate="model-a",
        model_name="ridge",
        weight=2.5,
        uv_support_threshold=3,
        uv_distance_threshold=1.5,
        disagreement_band="10-20%",
    )

    assert rows[0]["weight"] == 2.5
    assert rows[0]["uv_support_threshold"] == 3
    assert rows[0]["uv_distance_threshold"] == 1.5
    assert rows[0]["disagreement_band"] == "10-20%"


def test_require_columns_raises_on_missing_columns(tmp_path) -> None:
    input_path = tmp_path / "diagnostics_input.parquet"
    pd.DataFrame([{"year": 2024, "target_cmd": "4401"}]).to_parquet(input_path, index=False)

    con = duckdb.connect()
    try:
        with pytest.raises(RuntimeError, match="missing required column"):
            _require_columns(
                con=con,
                input_path=input_path,
                required_columns={"year", "target_cmd", "exporter_iso"},
            )
    finally:
        con.close()
