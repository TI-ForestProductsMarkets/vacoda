from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import duckdb
import pandas as pd
import pytest

from vacoda.steps.trade_sync import reconcile_quantity


def test_valid_output_checks_file_and_size(tmp_path: Path) -> None:
    missing = tmp_path / "missing.parquet"
    assert reconcile_quantity._valid_output(missing) is False

    empty = tmp_path / "empty.parquet"
    empty.write_bytes(b"")
    assert reconcile_quantity._valid_output(empty) is False

    non_empty = tmp_path / "non_empty.parquet"
    non_empty.write_bytes(b"abc")
    assert reconcile_quantity._valid_output(non_empty) is True


def test_require_columns_raises_on_missing_columns(tmp_path: Path) -> None:
    parquet_path = tmp_path / "input.parquet"
    pd.DataFrame([{"year": 2024, "exporter_iso": "DEU"}]).to_parquet(parquet_path, index=False)

    con = duckdb.connect()
    try:
        with pytest.raises(RuntimeError, match="missing required columns"):
            reconcile_quantity._require_columns(
                con=con,
                parquet_path=parquet_path,
                required_columns={"year", "exporter_iso", "importer_iso"},
            )
    finally:
        con.close()


def test_reconcile_bilateral_quantity_raises_when_input_missing(tmp_path: Path) -> None:
    cfg = SimpleNamespace(
        product_path=lambda name: tmp_path / "reconciled_quantity.parquet",
        engine=SimpleNamespace(threads=2),
    )

    with pytest.raises(FileNotFoundError, match="input not found"):
        reconcile_quantity.reconcile_bilateral_quantity(
            cfg=cfg,
            reconciled_trade_path=tmp_path / "does_not_exist.parquet",
            run_id="run-ts-rq-1",
            logger=SimpleNamespace(info=lambda *args, **kwargs: None),
        )


def test_reconcile_bilateral_quantity_raises_when_required_columns_missing(tmp_path: Path) -> None:
    input_path = tmp_path / "reconciled_trade.parquet"
    pd.DataFrame(
        [
            {
                "year": 2024,
                "exporter_iso": "DEU",
                "importer_iso": "NLD",
                "target_cmd": "440112",
            }
        ]
    ).to_parquet(input_path, index=False)

    cfg = SimpleNamespace(
        product_path=lambda name: tmp_path / "reconciled_quantity.parquet",
        engine=SimpleNamespace(threads=2),
    )

    with pytest.raises(RuntimeError, match="missing required columns"):
        reconcile_quantity.reconcile_bilateral_quantity(
            cfg=cfg,
            reconciled_trade_path=input_path,
            run_id="run-ts-rq-2",
            logger=SimpleNamespace(info=lambda *args, **kwargs: None),
        )