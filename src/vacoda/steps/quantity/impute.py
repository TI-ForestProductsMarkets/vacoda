"""Estimate missing reporting-side kg from an HS6 unit-value reference."""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import duckdb

from vacoda.config.steps.quantity import QuantityConfig
from vacoda.utils.sql import sql_literal


def impute_missing_quantities(
    *,
    cfg: QuantityConfig,
    synchronized_quantity_path: Path,
    run_id: str,
    logger,
) -> dict[str, Any]:
    """Write and check the final Quantity artifact."""
    input_path = Path(synchronized_quantity_path)
    output_path = cfg.product_path("imputed_quantity")
    min_reference_rows = cfg.method.imputation.min_reference_rows

    if not input_path.is_file():
        raise FileNotFoundError(f"Synchronized Quantity input missing: {input_path}")

    if input_path.resolve() == output_path.resolve():
        raise ValueError("Quantity synchronization and imputation need distinct paths.")

    if min_reference_rows < 1:
        raise ValueError("min_reference_rows must be positive.")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    input_sql = sql_literal(input_path)

    ## Define the imputation methods for logging and auditing
    method = "hs6_year_flow_median_unit_value"
    temporal_method = "hs6_flow_temporal_median_unit_value"
    opposite_method = "hs6_adjusted_opposite_flow_median_unit_value"
    logger.info(
        "Imputing missing synchronized_quantity_kg using %s "
        "(min_reference_rows=%s)",
        method,
        min_reference_rows,
    )
    logger.info("Input path: %s", input_path)
    logger.info("Output path: %s", output_path)
    logger.info("Threads: %s", int(cfg.engine.threads))


    with TemporaryDirectory(dir=output_path.parent) as temp_dir:
        staged_path = Path(temp_dir) / output_path.name
        staged_sql = sql_literal(staged_path)

        with duckdb.connect() as con:
            con.execute(f"SET threads = {int(cfg.engine.threads)}")

            input_rows, missing_before_rows, eligible_before_rows = con.execute(f"""
                SELECT
                    COUNT(*) AS input_rows,
                    COUNT(*) FILTER (
                        WHERE NOT COALESCE(
                            isfinite(synchronized_quantity_kg)
                            AND synchronized_quantity_kg > 0,
                            FALSE
                        )
                    ) AS missing_before_rows,
                    COUNT(*) FILTER (
                        WHERE NOT COALESCE(
                            isfinite(synchronized_quantity_kg)
                            AND synchronized_quantity_kg > 0,
                            FALSE
                        )
                        AND isfinite(primary_value_hs_synced)
                        AND primary_value_hs_synced > 0
                    ) AS eligible_before_rows
                FROM read_parquet({input_sql})
            """).fetchone()

            con.execute(f"""
                COPY (
                    WITH reference_rows AS (
                        SELECT
                            year,
                            target_cmd,
                            flow_code,
                            LN(primary_value_hs_synced)
                                - LN(synchronized_quantity_kg)
                                AS log_unit_value
                        FROM read_parquet({input_sql})
                        WHERE isfinite(synchronized_quantity_kg)
                        AND synchronized_quantity_kg > 0
                        AND is_synchronized_quantity_estimated IS FALSE
                        AND CAST(is_reported AS BOOLEAN) IS TRUE
                        AND CAST(is_aggregate AS BOOLEAN) IS NOT TRUE
                        AND isfinite(primary_value_hs_synced)
                        AND primary_value_hs_synced > 0
                    ),

                    reference_groups AS (
                        SELECT
                            year,
                            target_cmd,
                            flow_code,
                            COUNT(*) AS n_reference,
                            MEDIAN(log_unit_value) AS median_log_unit_value
                        FROM reference_rows
                        GROUP BY year, target_cmd, flow_code
                    ),

                    -- Existing method: same year, HS6 and flow.
                    unit_values AS (
                        SELECT *
                        FROM reference_groups
                        WHERE n_reference >= {min_reference_rows}
                    ),

                    -- Only groups with quantities still requiring imputation.
                    missing_groups AS (
                        SELECT DISTINCT
                            year,
                            target_cmd,
                            flow_code
                        FROM read_parquet({input_sql})
                        WHERE flow_code IN ('M', 'X')
                        AND NOT COALESCE(
                            isfinite(synchronized_quantity_kg)
                            AND synchronized_quantity_kg > 0,
                            FALSE
                        )
                        AND isfinite(primary_value_hs_synced)
                        AND primary_value_hs_synced > 0
                    ),

                    -- Fallback 1: same HS6 and flow, neighboring +/-2 years.
                    temporal_values AS (
                        SELECT
                            g.year,
                            g.target_cmd,
                            g.flow_code,
                            COUNT(*) AS n_temporal,
                            MEDIAN(r.log_unit_value) AS temporal_log_unit_value
                        FROM missing_groups g
                        JOIN reference_rows r
                        ON g.target_cmd = r.target_cmd
                        AND g.flow_code = r.flow_code
                        AND ABS(g.year - r.year) BETWEEN 1 AND 2
                        GROUP BY g.year, g.target_cmd, g.flow_code
                        HAVING COUNT(*) >= {min_reference_rows}
                    ),

                    -- Fallback 2: opposite flow, same year and HS6.
                    opposite_values AS (
                        SELECT
                            g.year,
                            g.target_cmd,
                            g.flow_code,
                            COUNT(*) AS n_opposite,
                            MEDIAN(r.log_unit_value) AS opposite_log_unit_value
                        FROM missing_groups g
                        JOIN reference_rows r
                        ON g.year = r.year
                        AND g.target_cmd = r.target_cmd
                        AND r.flow_code = CASE
                            WHEN g.flow_code = 'X' THEN 'M'
                            ELSE 'X'
                        END
                        GROUP BY g.year, g.target_cmd, g.flow_code
                        HAVING COUNT(*) >= {min_reference_rows}
                    ),

                    -- Calibrate the difference between import and export
                    -- log unit values using independent OTHER years.
                    flow_adjustments AS (
                        SELECT
                            g.year,
                            g.target_cmd,
                            g.flow_code,
                            COUNT(*) AS paired_years,
                            MEDIAN(
                                a.median_log_unit_value
                                - b.median_log_unit_value
                            ) AS adjustment_log_unit_value
                        FROM missing_groups g

                        JOIN reference_groups a
                        ON g.target_cmd = a.target_cmd
                        AND g.flow_code = a.flow_code
                        AND g.year <> a.year
                        AND a.n_reference >= {min_reference_rows}

                        JOIN reference_groups b
                        ON a.year = b.year
                        AND a.target_cmd = b.target_cmd
                        AND b.flow_code = CASE
                            WHEN g.flow_code = 'X' THEN 'M'
                            ELSE 'X'
                        END
                        AND b.n_reference >= {min_reference_rows}

                        GROUP BY g.year, g.target_cmd, g.flow_code
                        HAVING COUNT(*) >= 2
                    ),

                    candidates AS (
                        SELECT
                            q.*,

                            CASE
                                WHEN isfinite(q.primary_value_hs_synced)
                                AND q.primary_value_hs_synced > 0
                                AND NOT COALESCE(
                                    isfinite(q.synchronized_quantity_kg)
                                    AND q.synchronized_quantity_kg > 0,
                                    FALSE
                                )
                                THEN COALESCE(
                                    r.median_log_unit_value,
                                    t.temporal_log_unit_value,
                                    CASE
                                        WHEN a.paired_years >= 2
                                        THEN o.opposite_log_unit_value
                                        + a.adjustment_log_unit_value
                                    END
                                )
                            END AS selected_log_uv,

                            CASE
                                WHEN r.n_reference IS NOT NULL
                                    THEN '{method}'
                                WHEN t.n_temporal IS NOT NULL
                                    THEN '{temporal_method}'
                                WHEN o.n_opposite IS NOT NULL
                                AND a.paired_years >= 2
                                    THEN '{opposite_method}'
                            END AS selected_method,

                            CASE
                                WHEN r.n_reference IS NOT NULL
                                    THEN r.n_reference
                                WHEN t.n_temporal IS NOT NULL
                                    THEN t.n_temporal
                                WHEN o.n_opposite IS NOT NULL
                                AND a.paired_years >= 2
                                    THEN o.n_opposite
                            END AS selected_reference_count

                        FROM read_parquet({input_sql}) q

                        LEFT JOIN unit_values r
                        ON q.year = r.year
                        AND q.target_cmd = r.target_cmd
                        AND q.flow_code = r.flow_code
                        AND NOT COALESCE(
                            isfinite(q.synchronized_quantity_kg)
                            AND q.synchronized_quantity_kg > 0,
                            FALSE
                        )

                        LEFT JOIN temporal_values t
                        ON q.year = t.year
                        AND q.target_cmd = t.target_cmd
                        AND q.flow_code = t.flow_code
                        AND r.n_reference IS NULL

                        LEFT JOIN opposite_values o
                        ON q.year = o.year
                        AND q.target_cmd = o.target_cmd
                        AND q.flow_code = o.flow_code
                        AND r.n_reference IS NULL
                        AND t.n_temporal IS NULL

                        LEFT JOIN flow_adjustments a
                        ON q.year = a.year
                        AND q.target_cmd = a.target_cmd
                        AND q.flow_code = a.flow_code
                        AND r.n_reference IS NULL
                        AND t.n_temporal IS NULL
                    ),

                    accepted AS (
                        SELECT
                            * EXCLUDE (selected_log_uv),

                            CASE
                                WHEN isfinite(primary_value_hs_synced)
                                AND primary_value_hs_synced > 0
                                AND isfinite(selected_log_uv)
                                AND NOT COALESCE(
                                    isfinite(synchronized_quantity_kg)
                                    AND synchronized_quantity_kg > 0,
                                    FALSE
                                )
                                THEN CASE
                                    WHEN isfinite(
                                        EXP(
                                            LN(primary_value_hs_synced)
                                            - selected_log_uv
                                        )
                                    )
                                    AND EXP(
                                        LN(primary_value_hs_synced)
                                        - selected_log_uv
                                    ) > 0
                                    THEN EXP(
                                        LN(primary_value_hs_synced)
                                        - selected_log_uv
                                    )
                                END
                            END AS quantity_imputed_kg

                        FROM candidates
                    )

                    SELECT
                        * EXCLUDE (
                            selected_method,
                            selected_reference_count
                        )
                        REPLACE (
                            COALESCE(
                                quantity_imputed_kg,
                                synchronized_quantity_kg
                            ) AS synchronized_quantity_kg,

                            CASE
                                WHEN quantity_imputed_kg IS NOT NULL
                                    THEN TRUE
                                ELSE is_synchronized_quantity_estimated
                            END AS is_synchronized_quantity_estimated,

                            CASE
                                WHEN quantity_imputed_kg IS NOT NULL
                                    THEN selected_method
                                ELSE synchronized_quantity_source
                            END AS synchronized_quantity_source
                        ),

                        synchronized_quantity_kg
                            AS synchronized_quantity_kg_before_imputation,

                        CASE
                            WHEN quantity_imputed_kg IS NOT NULL
                                THEN selected_method
                        END AS quantity_imputation_method,

                        CASE
                            WHEN quantity_imputed_kg IS NOT NULL
                                THEN selected_reference_count
                        END AS quantity_imputation_reference_count

                    FROM accepted

                ) TO {staged_sql} (FORMAT PARQUET, COMPRESSION ZSTD)
            """)

            output_rows, imputed_rows, missing_rows, invalid_rows = con.execute(f"""
                SELECT
                    COUNT(*),
                    COUNT(quantity_imputed_kg),
                    COUNT(*) FILTER (
                        WHERE NOT COALESCE(
                            isfinite(synchronized_quantity_kg)
                            AND synchronized_quantity_kg > 0,
                            FALSE
                        )
                    ),
                    COUNT(*) FILTER (
                        WHERE CASE
                            WHEN quantity_imputed_kg IS NULL THEN
                                synchronized_quantity_kg IS DISTINCT FROM
                                    synchronized_quantity_kg_before_imputation
                            ELSE
                                COALESCE(
                                    isfinite(synchronized_quantity_kg_before_imputation)
                                    AND synchronized_quantity_kg_before_imputation > 0,
                                    FALSE
                                )
                                OR synchronized_quantity_kg IS DISTINCT FROM
                                    quantity_imputed_kg
                                OR is_synchronized_quantity_estimated IS NOT TRUE
                                OR quantity_imputation_method IS NULL
                                OR quantity_imputation_reference_count IS NULL
                                OR quantity_imputation_method NOT IN (
                                    '{method}',
                                    '{temporal_method}',
                                    '{opposite_method}'
                                )
                                OR synchronized_quantity_source
                                    IS DISTINCT FROM quantity_imputation_method
                                OR COALESCE(quantity_imputation_reference_count, 0)
                                    < {min_reference_rows}
                        END
                    )
                FROM read_parquet({staged_sql})
            """).fetchone()

            unresolved_eligible_rows = con.execute(f"""
                SELECT COUNT(*)
                FROM read_parquet({staged_sql})
                WHERE isfinite(primary_value_hs_synced)
                AND primary_value_hs_synced > 0
                AND NOT COALESCE(
                    isfinite(synchronized_quantity_kg_before_imputation)
                    AND synchronized_quantity_kg_before_imputation > 0,
                    FALSE
                )
                AND quantity_imputed_kg IS NULL
            """).fetchone()[0]

            method_counts = con.execute(f"""
                SELECT
                    quantity_imputation_method,
                    COUNT(*) AS rows
                FROM read_parquet({staged_sql})
                WHERE quantity_imputed_kg IS NOT NULL
                GROUP BY quantity_imputation_method
                ORDER BY rows DESC
            """).fetchall()

        if input_rows == 0 or output_rows != input_rows or invalid_rows:
            raise RuntimeError(
                "Quantity imputation output failed checks "
                f"(input rows={input_rows:,}, output rows={output_rows:,}, "
                f"invalid rows={invalid_rows:,})."
            )

        staged_path.replace(output_path)

    logger.info(
        "Quantity imputation input profile: total_rows=%s, missing_before=%s, eligible_before=%s",
        f"{input_rows:,}",
        f"{missing_before_rows:,}",
        f"{eligible_before_rows:,}",
    )
    logger.info("Quantity rows imputed: %s", f"{imputed_rows:,}")
    logger.info(
        "Quantity rows with valid trade value but unresolved kg: %s",
        f"{unresolved_eligible_rows:,}",
    )
    logger.info("Quantity rows still without usable kg: %s", f"{missing_rows:,}")
    for imputation_method, count in method_counts:
        share = (count / imputed_rows * 100.0) if imputed_rows else 0.0
        logger.info(
            "Quantity imputation method %s: %s rows (%.3f%%)",
            imputation_method,
            f"{count:,}",
            share,
        )
    logger.info("output path: %s", output_path)

    return {
        "status": "completed",
        "run_id": run_id,
        "output_path": output_path,
        "imputed_quantity_path": output_path,
        "audit_passed": True,
        "imputed_rows": imputed_rows,
        "remaining_missing_kg_rows": missing_rows,
    }