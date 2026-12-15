"""

vacoda.steps.release.build_release

VACODA Release candidate construction.

Combine canonical Validation Prepared and Inference on bilateral keys, write
standard and enriched Parquet candidates to the workflow staging directory.
"""
from __future__ import annotations

from pathlib import Path
from time import perf_counter
from typing import Any

import duckdb

from vacoda.steps.release.data_dictionary import write_data_dictionary
from vacoda.config.steps.release import ReleaseConfig
from vacoda.config.steps.value import ValueConfig
from vacoda.utils.sql import sql_literal
from vacoda.pipeline.checkpoint import (
    file_fingerprint,
    semantic_config_fingerprint,
    validate_local_checkpoint,
    write_local_checkpoint,
)

KEY = ("year", "exporter_iso", "importer_iso", "target_cmd")
PREPARED_EXTRA = {
    ## Trade value
    "trade_value_reconciled_constant_usd",

    ## Trade value evidence and CIF/FOB adjustment
    "export_value_fob",
    "import_value_cif",
    "import_value_fob_corrected",
    "cif_fob_factor_applied",
    "cif_fob_factor_applied_source",
    "imputation_method",

    ## Value reconciliation
    "exporter_adjusted_weight",
    "importer_adjusted_weight",
    "reconciliation_status",
    "reconciliation_method_applied",

    ## Reporting-side quantity evidence
    "export_synchronized_quantity_kg",
    "import_synchronized_quantity_kg",
    "export_synchronized_quantity_source",
    "import_synchronized_quantity_source",
    "pair_uses_estimated_weight",

    ## Quantity reconciliation
    "export_quantity_reliability_weight",
    "import_quantity_reliability_weight",
    "quantity_availability_case",
    "quantity_reconciliation_method",

    ## Unit-value references
    "product_year_median_unit_value",
    "product_year_log_unit_value_mad",
    "unit_value_reference_observations",
}

INFERENCE_EXTRA = {
    "training_selected", 
    "model_input_valid", 
    "quantity_log_residual",
    "quantity_abs_log_residual", 
    "exporter_seen", 
    "importer_seen",
    "hs6_seen", 
    "hs4_seen", 
    "validation_model_name", 
    "validation_model_type",
}
DERIVED = {
    "trade_sync_uv_usd_per_kg", 
    "model_uv_usd_per_kg",
    "trade_sync_uv_mad_distance", 
    "model_uv_mad_distance",
}

## =============================================================
# PUBLIC COLUMN NAMES
## =============================================================

PUBLIC_COLUMN_NAMES = {

    ## Standard Release Columns
    "importer_iso": "reporter",
    "exporter_iso": "exporter",

    "model_prediction_quantity_kg": "quantity_pred_kg",
    "quantity_reconciled_kg": "quantity_obs_kg",

    "model_prediction_value": "value_pred_usd",
    "trade_value_reconciled_constant_usd": "value_obs_usd",

    "validation_model_name": "model_quantity",
    "value_validation_model_name": "model_value",


    ## Enriched Release Columns
    "import_value_fob_corrected": "import_value_fob",
    "export_synchronized_quantity_kg": "export_quantity_kg",
    "import_synchronized_quantity_kg": "import_quantity_kg",
    "export_synchronized_quantity_source": "export_quantity_source",
    "import_synchronized_quantity_source": "import_quantity_source",
    "pair_uses_estimated_weight": "uses_estimated_weight",
    "cif_fob_factor_applied": "cif_fob_factor",
    "cif_fob_factor_applied_source": "cif_fob_factor_source",
    "reconciliation_method_applied": "reconciliation_method",

    "product_year_median_unit_value": "reference_uv",
    "product_year_log_unit_value_mad": "reference_log_uv_mad",
    "unit_value_reference_observations": "reference_observations",

    "trade_sync_uv_usd_per_kg": "trade_uv_usd_per_kg",
    "trade_sync_uv_mad_distance": "trade_uv_mad_distance",

    "exporter_adjusted_weight": "exporter_trade_weight",
    "importer_adjusted_weight": "importer_trade_weight",
    "imputation_method": "cif_fob_imputation_method",

    ## Quantity reconciliation
    "quantity_reconciliation_method": "quantity_sync_method",
    "quantity_availability_case": "quantity_availability",
    "export_quantity_reliability_weight": "exporter_quantity_weight",
    "import_quantity_reliability_weight": "importer_quantity_weight",
}

PREPARED_FIELDS = {
    "trade_value_reconciled", *PREPARED_EXTRA,
}
INFERENCE_FIELDS = {
    "model_prediction_quantity_kg",
    "model_prediction_available",
    *INFERENCE_EXTRA,
}

PLAUSIBILITY_FIELDS = {
    "model_prediction_value",
    "quantity_deviation_score",
    "value_deviation_score",
    "value_validation_model_name",
}

def _columns(con: duckdb.DuckDBPyConnection, path: Path) -> set[str]:
    return {
        str(row[0]) for row in con.execute(
            "DESCRIBE SELECT * FROM read_parquet(?)", [str(path)]
        ).fetchall()
    }


def _check_keys(con: duckdb.DuckDBPyConnection, table: str) -> int:
    keys = ", ".join(KEY)
    total, missing, duplicates = con.execute(f"""
        SELECT COUNT(*),
               COUNT(*) FILTER (WHERE {" OR ".join(k + ' IS NULL' for k in KEY)}),
               COUNT(*) - COUNT(DISTINCT ({keys}))
        FROM {table}
    """).fetchone()
    if not total or missing or duplicates:
        raise RuntimeError(
            f"Release {table} key check failed: rows={total}, "
            f"missing_keys={missing}, duplicate_keys={duplicates}"
        )
    return int(total)


def build_release_candidates(
    *,
    cfg: ReleaseConfig,
    quantity_col: str,
    prepared_input_path: Path,
    inference_input_path: Path,
    plausibility_input_path: Path,
    staging_dir: Path,
    run_id: str,
    checkpoint_dir: Path,
    force: bool = False,
    logger,
) -> dict[str, Any]:
    """Build both unpublished candidate datasets; return paths for the audit.

    Both source datasets must represent the same canonical population. This
    function never writes to cfg.output_dir()/release_id and never approves a
    release. Existing candidate paths require force=True to replace.
    """
    start = perf_counter()
    prepared_fields = PREPARED_FIELDS | {quantity_col}
    quantity_sql = '"' + quantity_col.replace('"', '""') + '"'

    prepared_path = Path(prepared_input_path)
    inference_path = Path(inference_input_path)
    plausibility_path = Path(plausibility_input_path)

    staging_dir = Path(staging_dir)
    dictionary_standard_path = staging_dir / "data_dictionary_standard.md"
    dictionary_enriched_path = staging_dir / "data_dictionary_enriched.md"

    for label, path in (
            ("prepared", prepared_path),
            ("inference", inference_path),
            ("plausibility", plausibility_path),
        ):
        if not path.is_file():
            raise FileNotFoundError(f"Validation {label} input not found: {path}")

    standard_cols = tuple(cfg.schema.standard)
    enriched_cols = tuple(cfg.schema.enriched)

    if not standard_cols or not enriched_cols:
        raise ValueError("Release schemas cannot be empty.")

    if len(set(standard_cols)) != len(standard_cols):
        raise ValueError("Standard Release schema contains duplicate columns.")

    if len(set(enriched_cols)) != len(enriched_cols):
        raise ValueError("Enriched Release schema contains duplicate columns.")

    if not set(standard_cols).issubset(enriched_cols):
        raise ValueError(
            "Enriched Release schema must contain all Standard columns."
        )

    ## Check that all schema columns are mapped to known sources.
    available = (
        set(KEY)
        | prepared_fields
        | INFERENCE_FIELDS
        | PLAUSIBILITY_FIELDS
        | DERIVED
    )

    unknown = set(enriched_cols) - available
    if unknown:
        raise ValueError(f"Release schema has unmapped columns: {sorted(unknown)}")

    filename = cfg.products.release.filename
    standard_path = staging_dir / filename
    enriched_path = standard_path.with_name(
        f"{standard_path.stem}_enriched{standard_path.suffix}"
    )

    # ==============================================================
    # LOCAL CHECKPOINT — RELEASE CANDIDATES
    # ==============================================================

    checkpoint_path = checkpoint_dir / "candidates.json"

    code_fp = {
        "release_data": file_fingerprint(
            Path(__file__),
            hash_file=True,
        ),
        "data_dictionary": file_fingerprint(
            Path(__file__).with_name("data_dictionary.py"),
            hash_file=True,
        ),
    }

    config_fp = semantic_config_fingerprint(
        config={
            "quantity_column": quantity_col,
            "schema_standard": standard_cols,
            "schema_enriched": enriched_cols,
            "candidate_filename": filename,
            "public_column_names": PUBLIC_COLUMN_NAMES,
            "code_fingerprint": code_fp,
        }
    )

    input_fp = {
        "prepared": file_fingerprint(
            prepared_path,
            hash_file=True,
        ),
        "inference": file_fingerprint(
            inference_path,
            hash_file=True,
        ),
        "plausibility": file_fingerprint(
            plausibility_path,
            hash_file=True,
        ),
    }

    output_paths = {
        "standard": standard_path,
        "enriched": enriched_path,
        "dictionary_standard": dictionary_standard_path,
        "dictionary_enriched": dictionary_enriched_path,
    }

    reusable, reason = validate_local_checkpoint(
        checkpoint_path=checkpoint_path,
        current_config=config_fp,
        current_input=input_fp,
        output_paths=output_paths,
    )

    if reusable and not force:
        logger.info("REUSE — Release candidate checkpoint matches.")

        return {
            "status": "reused",
            "run_id": run_id,
            "candidate_standard_path": standard_path,
            "candidate_enriched_path": enriched_path,
            "duration_seconds": perf_counter() - start,
        }

    logger.info(
        "REBUILD — Release candidates: %s",
        "forced" if force else reason,
    )

    staging_dir.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    try:
        con.execute(f"PRAGMA threads={int(cfg.engine.threads)}")
        prepared_cols = _columns(con, prepared_path)
        inference_cols = _columns(con, inference_path)

        plausibility_cols = _columns(con, plausibility_path)

        required_prepared = set(KEY) | prepared_fields
        required_inference = set(KEY) | INFERENCE_FIELDS | {quantity_col}
        required_plausibility = set(KEY) | PLAUSIBILITY_FIELDS

        for label, missing in (
            ("prepared", required_prepared - prepared_cols),
            ("inference", required_inference - inference_cols),
            ("plausibility", required_plausibility - plausibility_cols),
        ):
            if missing:
                raise ValueError(f"Validation {label} missing columns: {sorted(missing)}")

        con.execute(f"CREATE TEMP VIEW p AS SELECT * FROM read_parquet({sql_literal(prepared_path)})")
        con.execute(f"CREATE TEMP VIEW i AS SELECT * FROM read_parquet({sql_literal(inference_path)})")
        con.execute(f"CREATE TEMP VIEW s AS SELECT * FROM read_parquet({sql_literal(plausibility_path)})")

        prepared_rows = _check_keys(con, "p")
        inference_rows = _check_keys(con, "i")
        plausibility_rows = _check_keys(con, "s")

        if prepared_rows != inference_rows:
            raise RuntimeError(
                f"Validation populations differ: Prepared={prepared_rows}, "
                f"Inference={inference_rows}"
            )

        if plausibility_rows != prepared_rows:
            raise RuntimeError(
                "Validation Prepared/Plausibility populations differ."
            )
        
        join_clause = " AND ".join(f"p.{key} = i.{key}" for key in KEY)
        plausibility_join = " AND ".join(f"p.{key} = s.{key}" for key in KEY)
        
        unmatched = con.execute(f"""
            SELECT COUNT(*) FROM p
            ANTI JOIN i ON {join_clause}
        """).fetchone()[0]

        if unmatched:
            raise RuntimeError(f"Inference is missing {unmatched} Prepared keys")
        quantity_conflicts = con.execute(f"""
            SELECT COUNT(*) FROM p JOIN i ON {join_clause}
            WHERE p.{quantity_sql}
                  IS DISTINCT FROM i.{quantity_sql}
        """).fetchone()[0]
        
        if quantity_conflicts:
            raise RuntimeError(
                f"Prepared/Inference quantity disagreement: {quantity_conflicts} rows"
            )
        
        missing = con.execute(f"""
            SELECT COUNT(*)
            FROM p ANTI JOIN s ON {plausibility_join}
        """).fetchone()[0]

        if missing:
            raise RuntimeError(
                f"Plausibility is missing {missing} Prepared keys."
            )


        # Unit-value diagnostics and product-year references use
        # reconciled nominal trade values and quantities in kilograms.
        value = "p.trade_value_reconciled"
        qsync = f"p.{quantity_sql}"
        qmodel = "i.model_prediction_quantity_kg"
        median = "p.product_year_median_unit_value"
        mad = "p.product_year_log_unit_value_mad"

        def uv_expression(quantity: str) -> str:
            return (f"CASE WHEN {value} > 0 AND {quantity} > 0 "
                    f"AND isfinite({value}) AND isfinite({quantity}) "
                    f"THEN {value} / {quantity} ELSE NULL END")

        def mad_expression(quantity: str) -> str:
            return (f"CASE WHEN {value} > 0 AND {quantity} > 0 "
                    f"AND {median} > 0 AND {mad} > 0 "
                    f"AND isfinite({value}) AND isfinite({quantity}) "
                    f"AND isfinite({median}) AND isfinite({mad}) "
                    f"THEN ABS(LN({value}/{quantity}) - LN({median}))/{mad} "
                    f"ELSE NULL END")

        expression = {
            **{key: f'p."{key}"' for key in KEY},
            **{key: f'p."{key}"' for key in prepared_fields},
            **{key: f'i."{key}"' for key in INFERENCE_FIELDS},
            **{key: f's."{key}"' for key in PLAUSIBILITY_FIELDS},
            "trade_sync_uv_usd_per_kg": uv_expression(qsync),
            "model_uv_usd_per_kg": uv_expression(qmodel),
            "trade_sync_uv_mad_distance": mad_expression(qsync),
            "model_uv_mad_distance": mad_expression(qmodel),
        }
        fields = ",\n".join(f'{expression[key]} AS "{key}"' for key in enriched_cols)
        con.execute(f"""
            CREATE TEMP VIEW release_evidence AS
            SELECT {fields}
                FROM p
                JOIN i ON {join_clause}
                JOIN s ON {plausibility_join}
        """)
        preview_count = con.execute(
            "SELECT COUNT(*) FROM release_evidence"
        ).fetchone()[0]
        if preview_count != prepared_rows:
            raise RuntimeError("Candidate population does not match Prepared input")

        def published_column(column: str, expression: str | None = None) -> str:
            source = expression if expression is not None else f'"{column}"'
            public_name = PUBLIC_COLUMN_NAMES.get(column, column)
            return f'{source} AS "{public_name}"'

        select_standard = ", ".join(
            published_column(col)
            for col in standard_cols
        )

        select_enriched = ", ".join(
            published_column(col)
            for col in enriched_cols
        )

        temporary = []
        try:
            for path, sql in (
                (standard_path, select_standard),
                (enriched_path, select_enriched),
            ):
                path.parent.mkdir(parents=True, exist_ok=True)
                tmp = path.with_name(path.name + ".tmp")
                temporary.append(tmp)
                tmp.unlink(missing_ok=True)
                con.execute(
                    f"COPY (SELECT {sql} FROM release_evidence) "
                    f"TO {sql_literal(tmp)} (FORMAT PARQUET, COMPRESSION ZSTD)"
                )
                rows = con.execute(
                    "SELECT COUNT(*) FROM read_parquet(?)", [str(tmp)]
                ).fetchone()[0]
                if rows != prepared_rows:
                    raise RuntimeError(f"Candidate row count mismatch: {path}")
            for tmp, path in zip(temporary, (standard_path, enriched_path)):
                tmp.replace(path)
        finally:
            for tmp in temporary:
                tmp.unlink(missing_ok=True)

        # Identify models used for available predictions.
        model_usage = con.execute("""
            SELECT
                validation_model_name,
                validation_model_type,
                COUNT(*) AS prediction_rows
            FROM i
            WHERE model_prediction_available IS TRUE
            GROUP BY 1, 2
            ORDER BY prediction_rows DESC
        """).fetchall()

        if not model_usage or len(model_usage) > 2:
            raise RuntimeError(
                "Expected one primary model and at most one fallback model."
            )

        primary_model_name, primary_model_type, _ = model_usage[0]

        fallback_model_name = None
        fallback_model_type = None

        if len(model_usage) == 2:
            fallback_model_name, fallback_model_type, _ = model_usage[1]

        fallback_rows, fallback_codes = (0, 0)

        if fallback_model_name is not None:
            fallback_rows, fallback_codes = con.execute("""
                SELECT
                    COUNT(*),
                    COUNT(DISTINCT target_cmd)
                FROM i
                WHERE validation_model_name = ?
                AND validation_model_type = ?
                AND model_prediction_available IS TRUE
            """, [fallback_model_name, fallback_model_type]).fetchone()


        ## Reference year for inflation-adjusted trade value
        value_cfg = ValueConfig.from_yaml(
            scope=cfg.scope,
            engine=cfg.engine,
        )

        reference_year = value_cfg.method.reference_year
        target_hs = cfg.scope.target_hs

        ## ============================================================
        # WRITE DATA DICTIONARY
        ## ============================================================

        write_data_dictionary(
            columns=standard_cols,
            public_names=PUBLIC_COLUMN_NAMES,
            output_path=dictionary_standard_path,
            title="VACODA — Standard Data Dictionary",
            reference_year=reference_year,
            target_hs=target_hs,
        )

        write_data_dictionary(
            columns=enriched_cols,
            public_names=PUBLIC_COLUMN_NAMES,
            output_path=dictionary_enriched_path,
            title="VACODA — Enriched Data Dictionary",
            reference_year=reference_year,
            target_hs=target_hs,
        )

        logger.info("  Standard data dictionary: %s", dictionary_standard_path)
        logger.info("  Enriched data dictionary: %s", dictionary_enriched_path)

        # ==============================================================
        # WRITE LOCAL CHECKPOINT
        # ==============================================================

        write_local_checkpoint(
            checkpoint_path=checkpoint_path,
            step_name="release_candidates",
            run_id=run_id,
            config=config_fp,
            input_fingerprint=input_fp,
            output_paths=output_paths,
        )

        logger.info(
            "Release candidates built: rows=%s, fallback predictions=%s (%s HS6 codes)",
            f"{prepared_rows:,}",
            f"{fallback_rows:,}",
            f"{fallback_codes:,}",
        )
        logger.info("  Candidate standard: %s", standard_path)
        logger.info("  Candidate enriched: %s", enriched_path)
        return {
            "status": "completed",
            "run_id": run_id,
            "candidate_standard_path": standard_path,
            "candidate_enriched_path": enriched_path,
            "primary_model_name": primary_model_name,
            "primary_model_type": primary_model_type,
            "fallback_model_name": fallback_model_name,
            "fallback_model_type": fallback_model_type,
            "n_rows": prepared_rows,
            "n_fallback_prediction_rows": int(fallback_rows),
            "n_fallback_hs6_codes": int(fallback_codes),
            "duration_seconds": perf_counter() - start,
        }
    finally:
        con.close()
