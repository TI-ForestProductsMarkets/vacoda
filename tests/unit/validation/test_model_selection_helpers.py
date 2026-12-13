from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import duckdb
import pandas as pd
import pytest

from vacoda.steps.validation import model_selection


def test_selected_model_semantic_payload_contains_scope_target_and_hash() -> None:
    cfg = SimpleNamespace(
        scope=SimpleNamespace(target_hs="4401"),
        model=SimpleNamespace(target=SimpleNamespace(column="quantity_reconciled_kg", transform="log")),
    )

    payload = model_selection._selected_model_semantic_payload(
        cfg=cfg,
        predictions_sha256="abc123",
    )

    assert payload["artifact"] == "validation_selected_model"
    assert payload["scope"]["target_hs"] == "4401"
    assert payload["source"]["model_predictions_sha256"] == "abc123"
    assert payload["target"]["column"] == "quantity_reconciled_kg"


def test_file_sha256_changes_with_content(tmp_path: Path) -> None:
    path = tmp_path / "sample.bin"
    path.write_bytes(b"first")
    first = model_selection._file_sha256(path)

    path.write_bytes(b"second")
    second = model_selection._file_sha256(path)

    assert first != second


def test_require_prediction_columns_raises_on_missing_columns(tmp_path: Path) -> None:
    input_path = tmp_path / "predictions.parquet"
    pd.DataFrame(
        [
            {
                "year": 2024,
                "exporter_iso": "DEU",
                "importer_iso": "NLD",
                "target_cmd": "440112",
                "model_name": "ridge",
            }
        ]
    ).to_parquet(input_path, index=False)

    con = duckdb.connect()
    try:
        with pytest.raises(RuntimeError, match="missing required column"):
            model_selection._require_prediction_columns(
                con=con,
                input_path=input_path,
            )
    finally:
        con.close()


def test_write_selection_artifact_writes_single_row_output(tmp_path: Path) -> None:
    con = duckdb.connect()
    output_path = tmp_path / "selected_model.parquet"
    candidate = {
        "model_name": "ridge",
        "model_type": "ridge",
        "mae_log": 0.123,
        "n_predictions": 50,
        "n_validation_years": 4,
        "min_validation_year": 2020,
        "max_validation_year": 2023,
    }

    try:
        model_selection._write_selection_artifact(
            con=con,
            output_path=output_path,
            candidate=candidate,
            run_id="run-val-1",
        )
    finally:
        con.close()

    frame = pd.read_parquet(output_path)
    assert len(frame) == 1
    assert frame.iloc[0]["model_name"] == "ridge"
    assert frame.iloc[0]["selection_metric"] == "mae_log"
    assert frame.iloc[0]["selection_direction"] == "minimize"