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

from vacoda.steps.release.data_dictionary import (
    VARIABLES,
    PUBLIC_COLUMN_NAMES,
    write_data_dictionary,
)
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

    ## Resolve published variables from the data dictionary registry
    unknown = set(enriched_cols) - VARIABLES.keys()

    if unknown:
        raise ValueError(
            f"Release schema has undefined variables: {sorted(unknown)}"
        )

    fields_by_source = {
        source: set()
        for source in (
            "key",
            "prepared",
            "inference",
            "plausibility",
            "derived",
        )
    }

    for column in enriched_cols:
        source = VARIABLES[column].source

        if source not in fields_by_source:
            raise ValueError(f"Invalid source '{source}' for Release variable '{column}'" )

        fields_by_source[source].add(column)

    if fields_by_source["key"] != set(KEY):
        raise ValueError("Release schema must contain all bilateral key variables.")
    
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

        ## Required source fields and internal calculation dependencies

        required_prepared = (
            set(KEY)
            | fields_by_source["prepared"]
            | {
                quantity_col,
                "trade_value_reconciled",
                "product_year_median_unit_value",
                "product_year_log_unit_value_mad",
            }
        )

        required_inference = (
            set(KEY)
            | fields_by_source["inference"]
            | {
                quantity_col,
                "model_prediction_quantity_kg",
                "model_prediction_available",
                "validation_model_name",
                "validation_model_type",
            }
        )

        required_plausibility = (
            set(KEY)
            | fields_by_source["plausibility"]
        )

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
            raise RuntimeError(f"Prepared/Inference quantity disagreement: {quantity_conflicts} rows")
        
        missing = con.execute(f"""
            SELECT COUNT(*)
            FROM p ANTI JOIN s ON {plausibility_join}
        """).fetchone()[0]

        if missing:
            raise RuntimeError(f"Plausibility is missing {missing} Prepared keys.")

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

        ## Derived Release calculations

        derived_expressions = {
            "trade_sync_uv_usd_per_kg": uv_expression(qsync),
            "model_uv_usd_per_kg": uv_expression(qmodel),
            "trade_sync_uv_mad_distance": mad_expression(qsync),
            "model_uv_mad_distance": mad_expression(qmodel),
        }

        missing_derived = (fields_by_source["derived"] - derived_expressions.keys() )

        if missing_derived:
            raise ValueError( f"Missing derived Release calculations: {sorted(missing_derived)}" )

        ## Construct SQL expressions from the variable registry

        source_aliases = {
            "key": "p",
            "prepared": "p",
            "inference": "i",
            "plausibility": "s",
        }

        expression = {}

        for column in enriched_cols:
            source = VARIABLES[column].source

            if source == "derived":
                expression[column] = derived_expressions[column]
            else:
                alias = source_aliases[source]
                expression[column] = f'{alias}."{column}"'
        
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
