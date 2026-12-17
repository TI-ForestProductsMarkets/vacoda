from __future__ import annotations

from dataclasses import dataclass
import logging
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from vacoda.steps.ingestion import staging


@dataclass
class _FakeResult:
    df: pd.DataFrame | None = None
    one: tuple | None = None

    def fetchdf(self) -> pd.DataFrame:
        if self.df is None:
            raise AssertionError("fetchdf() called without configured dataframe")
        return self.df

    def fetchone(self) -> tuple:
        if self.one is None:
            raise AssertionError("fetchone() called without configured tuple")
        return self.one


class _FakeDuckConn:
    def __init__(self, schema_columns: list[str], unit_audit: tuple[int, int], row_df: pd.DataFrame):
        self._schema_columns = schema_columns
        self._unit_audit = unit_audit
        self._row_df = row_df
        self.closed = False

    def execute(self, sql: str) -> _FakeResult:
        normalized = " ".join(sql.split()).upper()

        if normalized.startswith("DESCRIBE SELECT * FROM RAW_INPUT"):
            return _FakeResult(
                df=pd.DataFrame({"column_name": self._schema_columns})
            )

        if "BAD_QUANTITY_UNITS" in normalized and "BAD_ALT_QUANTITY_UNITS" in normalized:
            return _FakeResult(one=self._unit_audit)

        if "COUNT(*) AS N_ROWS" in normalized and "PRIMARY_VALUE_TOTAL" in normalized:
            return _FakeResult(df=self._row_df)

        return _FakeResult(df=pd.DataFrame())

    def close(self) -> None:
        self.closed = True


def _make_cfg(tmp_path: Path) -> SimpleNamespace:
    standardized_mapping = {
        "ReporterISO": "source_hs",
        "CommodityCode": "source_cmd",
        "QtyUnitCode": "quantity_unit_code",
        "QtyUnitAbbr": "quantity_unit",
        "AltQtyUnitCode": "alt_quantity_unit_code",
        "AltQtyUnitAbbr": "alt_quantity_unit",
        "PrimaryValue": "primary_value",
        "Year": "year",
    }

    standardized_dtypes = {
        "source_hs": "string",
        "source_cmd": "string",
        "quantity_unit_code": "int32",
        "quantity_unit": "string",
        "alt_quantity_unit_code": "int32",
        "alt_quantity_unit": "string",
        "primary_value": "float64",
        "year": "int32",
    }

    input_glob = tmp_path / "raw" / "comtrade_*.csv"
    output_path = tmp_path / "staged" / "comtrade_staged.parquet"
    audit_path = tmp_path / "audit" / "comtrade_staging_audit.csv"

    return SimpleNamespace(
        ingestion=SimpleNamespace(name="comtrade", mode="multi_file"),
        input=SimpleNamespace(format="csv"),
        output=SimpleNamespace(format="parquet"),
        write=SimpleNamespace(overwrite=False, allow_empty=False),
        engine=SimpleNamespace(name="duckdb", threads=2),
        schema=SimpleNamespace(
            name="standardized",
            version="1.0",
            raw=SimpleNamespace(required_fields=["ReporterISO", "CommodityCode"]),
            standardized=SimpleNamespace(
                field_mapping=standardized_mapping,
                dtypes=standardized_dtypes,
            ),
        ),
        input_glob=lambda: input_glob,
        output_path=lambda: output_path,
        audit_path=lambda: audit_path,
    )


def test_duckdb_type_maps_and_rejects_unknown() -> None:
    assert staging._duckdb_type(" int32 ") == "INTEGER"
    assert staging._duckdb_type("bool") == "BOOLEAN"

    with pytest.raises(ValueError, match="Unsupported staging dtype"):
        staging._duckdb_type("decimal")


def test_cast_expression_source_cmd_uses_padding_logic() -> None:
    expr = staging._cast_expression(
        raw_col="CommodityCode",
        out_col="source_cmd",
        dtype="string",
    )

    assert "lpad" in expr.lower()
    assert "regexp_matches" in expr
    assert "AS source_cmd" in expr


def test_cast_expression_non_string_uses_try_cast() -> None:
    expr = staging._cast_expression(
        raw_col="PrimaryValue",
        out_col="primary_value",
        dtype="float64",
    )

    assert 'TRY_CAST("PrimaryValue" AS DOUBLE)' in expr
    assert "AS primary_value" in expr


def test_quantity_unit_expression_prefers_code_label_then_abbreviation() -> None:
    expr = staging._quantity_unit_expression(
        raw_code_col="QtyUnitCode",
        raw_abbr_col="QtyUnitAbbr",
        out_col="quantity_unit",
    )

    assert "CASE" in expr
    assert "TRY_CAST(\"QtyUnitCode\" AS INTEGER) = 8" in expr
    assert "THEN 'kg'" in expr
    assert 'ELSE CAST("QtyUnitAbbr" AS VARCHAR)' in expr
    assert "AS quantity_unit" in expr


def test_unit_consistency_condition_contains_expected_pairs() -> None:
    condition = staging._unit_consistency_condition(
        code_col="quantity_unit_code",
        unit_col="quantity_unit",
    )

    assert "quantity_unit_code = 8" in condition
    assert "quantity_unit <> 'kg'" in condition
    assert " OR " in condition


def test_log_staging_summary_logs_key_lines(caplog: pytest.LogCaptureFixture, tmp_path: Path) -> None:
    row = pd.Series(
        {
            "n_rows": 12,
            "min_year": 2021,
            "max_year": 2023,
            "source_pairs": 7,
            "primary_value_total": 1234.5,
        }
    )

    logger = logging.getLogger("tests.ingestion.summary")

    with caplog.at_level("INFO", logger="tests.ingestion.summary"):
        staging._log_staging_summary(
            logger=logger,
            status="PASSED",
            ready_for_hs_sync=True,
            output_path=tmp_path / "out.parquet",
            audit_path=tmp_path / "audit.csv",
            row=row,
            failed_count=0,
            n_input_files=3,
        )

    text = "\n".join(caplog.messages)
    assert "COMTRADE STAGING COMPLETED" in text
    assert "Status: PASSED" in text
    assert "Ready for HS-sync: YES" in text
    assert "Rows: 12" in text


def test_build_comtrade_ingestion_layer_rejects_invalid_mode(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path)
    cfg.ingestion.mode = "single_file"

    with pytest.raises(ValueError, match="ingestion.mode='multi_file'"):
        staging.build_comtrade_ingestion_layer(
            cfg=cfg,
            run_id="run-1",
            logger=staging.Logger("ingestion-test"),
        )


def test_build_comtrade_ingestion_layer_returns_skipped_existing(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    cfg = _make_cfg(tmp_path)
    out = cfg.output_path()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("already-there", encoding="utf-8")

    logger = logging.getLogger("tests.ingestion.skipped")

    with caplog.at_level("WARNING", logger="tests.ingestion.skipped"):
        result = staging.build_comtrade_ingestion_layer(
            cfg=cfg,
            run_id="run-2",
            force=False,
            logger=logger,
        )

    assert result["status"] == "skipped_existing"
    assert result["ready_for_hs_sync"] is True
    assert result["staged_parquet"] == out
    assert "COMTRADE STAGING SKIPPED" in "\n".join(caplog.messages)


def test_build_comtrade_ingestion_layer_force_rebuilds_existing_output(
    tmp_path: Path,
) -> None:
    cfg = _make_cfg(tmp_path)
    raw_dir = cfg.input_glob().parent
    raw_dir.mkdir(parents=True, exist_ok=True)
    (raw_dir / "comtrade_2024.csv").write_text(
        "ReporterISO,CommodityCode,QtyUnitCode,QtyUnitAbbr,"
        "AltQtyUnitCode,AltQtyUnitAbbr,PrimaryValue,Year\n"
        "DEU,440112,8,kg,8,kg,100,2024\n",
        encoding="utf-8",
    )

    output_path = cfg.output_path()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"stale_column": ["old output"]}).to_parquet(
        output_path,
        index=False,
    )

    logger = staging.Logger("ingestion-force-test")
    skipped = staging.build_comtrade_ingestion_layer(
        cfg=cfg,
        run_id="run-before-force",
        force=False,
        logger=logger,
    )
    assert skipped["status"] == "skipped_existing"
    assert list(pd.read_parquet(output_path).columns) == ["stale_column"]

    rebuilt = staging.build_comtrade_ingestion_layer(
        cfg=cfg,
        run_id="run-forced-rebuild",
        force=True,
        logger=logger,
    )

    assert rebuilt["status"] == "completed"
    assert rebuilt["ready_for_hs_sync"] is True
    staged = pd.read_parquet(output_path)
    assert "stale_column" not in staged.columns
    assert staged.loc[0, "source_hs"] == "DEU"
    assert staged.loc[0, "source_cmd"] == "440112"
    assert staged.loc[0, "primary_value"] == 100.0
    audit = pd.read_csv(cfg.audit_path())
    assert set(audit["run_id"]) == {"run-forced-rebuild"}


def test_build_comtrade_ingestion_layer_happy_path_with_mocked_duckdb(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = _make_cfg(tmp_path)

    raw_dir = cfg.input_glob().parent
    raw_dir.mkdir(parents=True, exist_ok=True)
    (raw_dir / "comtrade_2024.csv").write_text("dummy", encoding="utf-8")

    row_df = pd.DataFrame(
        [
            {
                "n_rows": 10,
                "min_year": 2022,
                "max_year": 2024,
                "source_pairs": 6,
                "primary_value_total": 500.0,
                "null_primary_value_rows": 0,
                "null_source_hs_rows": 0,
                "null_source_cmd_rows": 0,
            }
        ]
    )

    fake_conn = _FakeDuckConn(
        schema_columns=["ReporterISO", "CommodityCode", "QtyUnitCode", "QtyUnitAbbr", "AltQtyUnitCode", "AltQtyUnitAbbr", "PrimaryValue", "Year"],
        unit_audit=(0, 0),
        row_df=row_df,
    )

    monkeypatch.setattr(staging.duckdb, "connect", lambda: fake_conn)

    result = staging.build_comtrade_ingestion_layer(
        cfg=cfg,
        run_id="run-3",
        logger=staging.Logger("ingestion-test"),
    )

    assert result["status"] == "completed"
    assert result["ready_for_hs_sync"] is True
    assert result["n_rows"] == 10
    assert result["n_input_files"] == 1
    assert cfg.audit_path().exists()
    assert fake_conn.closed is True


def test_build_comtrade_ingestion_layer_raises_when_required_raw_columns_missing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = _make_cfg(tmp_path)

    raw_dir = cfg.input_glob().parent
    raw_dir.mkdir(parents=True, exist_ok=True)
    (raw_dir / "comtrade_2024.csv").write_text("dummy", encoding="utf-8")

    row_df = pd.DataFrame(
        [
            {
                "n_rows": 1,
                "min_year": 2024,
                "max_year": 2024,
                "source_pairs": 1,
                "primary_value_total": 1.0,
                "null_primary_value_rows": 0,
                "null_source_hs_rows": 0,
                "null_source_cmd_rows": 0,
            }
        ]
    )

    fake_conn = _FakeDuckConn(
        schema_columns=["ReporterISO"],
        unit_audit=(0, 0),
        row_df=row_df,
    )

    monkeypatch.setattr(staging.duckdb, "connect", lambda: fake_conn)

    with pytest.raises(ValueError, match="missing required columns"):
        staging.build_comtrade_ingestion_layer(
            cfg=cfg,
            run_id="run-4",
            logger=staging.Logger("ingestion-test"),
        )

    assert fake_conn.closed is True