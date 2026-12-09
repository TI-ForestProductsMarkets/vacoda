"""
vacoda.steps.validation.release_gate

Publication-readiness gate for the current VACODA Validation inference product. 
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd

from vacoda.config.steps.validation import ValidationConfig
from vacoda.utils.sql import sql_literal
from vacoda.utils.display import get_symbols


KEY = ("year", "exporter_iso", "importer_iso", "target_cmd")
PRESERVED = (
    "trade_value_reconciled",
    "trade_value_reconciled_constant_usd",
)


def _columns(con: duckdb.DuckDBPyConnection, path: Path) -> set[str]:
    rows = con.execute(
        "DESCRIBE SELECT * FROM read_parquet(?)", [str(path)]
    ).fetchall()
    return {str(row[0]) for row in rows}


def _one_row(con: duckdb.DuckDBPyConnection, path: Path, fields: tuple[str, ...]) -> dict:
    available = _columns(con, path)
    missing = sorted(set(fields) - available)
    if missing:
        raise ValueError(f"{path.name}: missing columns: {', '.join(missing)}")
    sql = ", ".join(f'"{field}"' for field in fields)
    rows = con.execute(
        f"SELECT {sql} FROM read_parquet(?) LIMIT 2", [str(path)]
    ).fetchall()
    if len(rows) != 1:
        raise ValueError(f"{path.name}: expected one audit row, found {len(rows)}")
    return dict(zip(fields, rows[0]))


def evaluate_release_readiness(
    *,
    cfg: ValidationConfig,
    prepared_input_path: Path,
    inference_path: Path,
    structural_audit_path: Path,
    inference_audit_path: Path,
    selected_model_path: Path,
    value_selected_model_path: Path,
    value_fitted_model_path: Path,
    value_calibration_path: Path,
    deviation_score_path: Path,
    run_id: str,
    logger,
    force: bool = False,
) -> dict[str, Any]:
    """Evaluate release readiness; write evidence even when readiness is false.

    `force` is accepted for consistency with workflow steps. This inexpensive
    evidence gate is recomputed on every invocation to avoid stale decisions.
    """
    del force

    output_path = Path(cfg.product_path("release_readiness"))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    paths = {
        "prepared_input": Path(prepared_input_path),
        "inference": Path(inference_path),
        "structural_audit": Path(structural_audit_path),
        "inference_audit": Path(inference_audit_path),
        "selected_model": Path(selected_model_path),
        "value_selected_model": Path(value_selected_model_path),
        "value_fitted_model": Path(value_fitted_model_path),
        "deviation_score": Path(deviation_score_path),
        "value_calibration": Path(value_calibration_path),
    }

    checks: dict[str, bool] = {}
    reasons: list[str] = []
    metrics: dict[str, Any] = {
        "n_prepared_rows": None,
        "n_inference_rows": None,
        "n_missing_in_inference": None,
        "n_unexpected_in_inference": None,
        "n_value_mismatches": None,
        "n_quantity_candidate_mismatches": None,
        "n_provenance_mismatches": None,
        "n_model_input_valid_rows": None,
        "n_prediction_rows": None,
        "eligible_prediction_coverage": None,
        "population_prediction_coverage": None,
        "n_imputed_value_rows": None,
        "model_name": None,
        "model_type": None,
        "selection_value": None,
        "n_oof_predictions": None,
        "n_validation_years": None,
        "value_model_name": None,
        "value_model_type": None,
        "value_selection_value": None,
        "value_fit_training_rows": None,
        "value_fit_min_training_year": None,
        "value_fit_max_training_year": None,
        "value_fit_bundle_path": None,
        "value_calibration_year": None,
        "value_calibration_rows": None,
        "value_calibration_size_groups": None,
        "value_residual_invalid_rows": None,
        "n_value_model_input_valid_rows": None,
        "n_value_prediction_rows": None,
        "value_eligible_prediction_coverage": None,
        "value_population_prediction_coverage": None,
        "n_deviation_score_rows": None,
        "n_deviation_score_missing_keys": None,
        "n_deviation_score_unexpected_keys": None,
        "n_deviation_score_duplicate_keys": None,
        "quantity_scored_rows": None,
        "quantity_unscored_rows": None,
        "quantity_invalid_scores": None,
        "quantity_score_availability_mismatches": None,
        "value_scored_rows": None,
        "value_unscored_rows": None,
        "value_invalid_scores": None,
        "value_score_availability_mismatches": None,
        "quantity_score_source_mismatches": None,
        "value_score_source_mismatches": None,
    }

    def record(name: str, passed: bool, reason: str) -> None:
        checks[name] = bool(passed)
        if not passed:
            reasons.append(reason)

    con = duckdb.connect()
    try:
        con.execute(f"SET threads = {int(cfg.engine.threads)}")

        for label, path in paths.items():
            record(
                f"{label}_exists",
                path.is_file() and path.stat().st_size > 0,
                f"Missing or empty required artifact: {label} ({path})",
            )

        # Reuse completed audits; don't reproduce their internal checks.
        for label in ("structural_audit", "inference_audit"):
            if not checks[f"{label}_exists"]:
                record(f"{label}_passed", False, f"{label} is unavailable")
                continue
            try:
                audit = _one_row(con, paths[label], ("run_id", "audit_passed", "n_rows"))
                ok = audit["audit_passed"] is True
                record(
                    f"{label}_passed", ok,
                    f"{label} did not pass",
                )
                if label == "structural_audit":
                    metrics["n_prepared_rows"] = int(audit["n_rows"])
                else:
                    metrics["n_inference_rows"] = int(audit["n_rows"])
            except (duckdb.Error, ValueError, TypeError) as exc:
                record(f"{label}_passed", False, f"Unreadable {label}: {exc}")

        # Require the value-specific invariants already computed by the
        # cross-variable inference audit; do not silently rely on the aggregate
        # audit_passed flag alone.
        value_audit_fields = (
            "n_value_prediction_availability_mismatches",
            "n_invalid_value_prediction_routing",
            "n_value_inverse_transform_mismatches",
            "n_value_residual_availability_mismatches",
            "n_value_residual_formula_mismatches",
            "n_value_absolute_residual_mismatches",
            "n_value_model_identity_mismatches",
            "n_training_rows_invalid_value_input",
            "n_joint_unit_value_identity_mismatches",
        )
        if checks["inference_audit_exists"]:
            try:
                audit_values = _one_row(con, paths["inference_audit"], value_audit_fields)
                for field, value in audit_values.items():
                    metrics[field] = int(value)
                errors = {field: n for field, n in metrics.items()
                          if field in value_audit_fields and n != 0}
                record("value_inference_audit_valid", not errors,
                       f"Value inference audit has nonzero mismatch counters: {errors}")
            except (duckdb.Error, ValueError, TypeError, OverflowError) as exc:
                record("value_inference_audit_valid", False,
                       f"Cannot verify value-specific inference audit: {exc}")
        else:
            record("value_inference_audit_valid", False, "Inference audit unavailable")

        # Validate one selected-model record and its cross-validation evidence.
        if checks["selected_model_exists"]:
            try:
                selection = _one_row(con, paths["selected_model"], (
                    "run_id", "model_name", "model_type", "selection_metric",
                    "selection_value", "n_predictions", "n_validation_years",
                ))
                metrics.update({
                    "model_name": selection["model_name"],
                    "model_type": selection["model_type"],
                    "selection_value": selection["selection_value"],
                    "n_oof_predictions": selection["n_predictions"],
                    "n_validation_years": selection["n_validation_years"],
                })
                valid = (
                    bool(selection["model_name"])
                    and bool(selection["model_type"])
                    and selection["selection_metric"] == "mae_log"
                    and selection["selection_value"] is not None
                    and math.isfinite(float(selection["selection_value"]))
                    and float(selection["selection_value"]) >= 0
                    and int(selection["n_predictions"]) > 0
                    and int(selection["n_validation_years"]) > 0
                )
                record("model_evidence_valid", valid,
                       "Selected model lacks valid out-of-fold evaluation evidence")
            except (duckdb.Error, ValueError, TypeError, OverflowError) as exc:
                record("model_evidence_valid", False, f"Invalid model evidence: {exc}")
        else:
            record("model_evidence_valid", False, "Selected-model artifact unavailable")

        # Verify data identity by canonical keys, not by row counts alone.
        if checks["prepared_input_exists"] and checks["inference_exists"]:
            try:
                prep_cols = _columns(con, paths["prepared_input"])
                infer_cols = _columns(con, paths["inference"])
                target = str(cfg.model.target.column)
                required = set(KEY) | set(PRESERVED) | {target}
                missing_p = sorted(required - prep_cols)
                missing_i = sorted(required - infer_cols)
                if missing_p or missing_i:
                    raise ValueError(
                        f"Missing preservation columns: prepared={missing_p}, "
                        f"inference={missing_i}"
                    )
                compare_provenance = "imputation_method" in prep_cols
                if compare_provenance and "imputation_method" not in infer_cols:
                    raise ValueError("Inference lost imputation_method provenance column")

                key_using = ", ".join(f'"{field}"' for field in KEY)
                value_fields = list(PRESERVED)
                value_mismatch = " OR ".join(
                    f'p."{col}" IS DISTINCT FROM i."{col}"' for col in value_fields
                )
                target_sql = '"' + target.replace('"', '""') + '"'
                provenance_sql = (
                    'p."imputation_method" IS DISTINCT FROM i."imputation_method"'
                    if compare_provenance else "FALSE"
                )
                prepared_sql = sql_literal(paths["prepared_input"])
                inference_sql = sql_literal(paths["inference"])
                row = con.execute(f"""
                    WITH p AS (
                        SELECT TRUE AS _present, * FROM read_parquet({prepared_sql})
                    ), i AS (
                        SELECT TRUE AS _present, * FROM read_parquet({inference_sql})
                    )
                    SELECT
                        COUNT(*) FILTER (WHERE p._present IS TRUE) AS n_prepared,
                        COUNT(*) FILTER (WHERE i._present IS TRUE) AS n_inference,
                        COUNT(*) FILTER (WHERE i._present IS NULL) AS n_missing,
                        COUNT(*) FILTER (WHERE p._present IS NULL) AS n_extra,
                        COUNT(*) FILTER (
                            WHERE p._present IS TRUE AND i._present IS TRUE
                              AND ({value_mismatch})
                        ) AS n_values_changed,
                        COUNT(*) FILTER (
                            WHERE p._present IS TRUE AND i._present IS TRUE
                              AND p.{target_sql} IS DISTINCT FROM i.{target_sql}
                        ) AS n_candidate_changed,
                        COUNT(*) FILTER (
                            WHERE p._present IS TRUE AND i._present IS TRUE
                              AND ({provenance_sql})
                        ) AS n_provenance_changed
                    FROM p FULL OUTER JOIN i USING ({key_using})
                """).fetchone()
                (n_p, n_i, n_missing, n_extra, n_values,
                 n_candidate, n_provenance) = map(int, row)
                metrics.update({
                    "n_prepared_rows": n_p,
                    "n_inference_rows": n_i,
                    "n_missing_in_inference": n_missing,
                    "n_unexpected_in_inference": n_extra,
                    "n_value_mismatches": n_values,
                    "n_quantity_candidate_mismatches": n_candidate,
                    "n_provenance_mismatches": n_provenance,
                })
                record("population_preserved", n_p > 0 and n_missing == 0 and n_extra == 0,
                       f"Population differs: {n_missing:,} missing and {n_extra:,} unexpected keys")
                record("monetary_values_preserved", n_values == 0,
                       f"Monetary values differ for {n_values:,} observations")
                record("quantity_candidate_preserved", n_candidate == 0,
                       f"Quantity candidate differs for {n_candidate:,} observations")
                record("imputation_provenance_preserved", n_provenance == 0,
                       f"Imputation provenance differs for {n_provenance:,} observations")
            except (duckdb.Error, ValueError, TypeError) as exc:
                for name in ("population_preserved", "monetary_values_preserved",
                             "quantity_candidate_preserved", "imputation_provenance_preserved"):
                    record(name, False, f"Cannot verify {name}: {exc}")
        else:
            for name in ("population_preserved", "monetary_values_preserved",
                         "quantity_candidate_preserved", "imputation_provenance_preserved"):
                record(name, False, f"Cannot verify {name}: input or inference artifact unavailable")

        # Coverage and descriptive findings. Missing input is not eligible.
        if checks["inference_exists"]:
            try:
                required = {"model_input_valid", "model_prediction_available"}
                missing = required - _columns(con, paths["inference"])
                if missing:
                    raise ValueError(f"Missing inference fields: {sorted(missing)}")
                has_imputation = "imputation_method" in _columns(con, paths["inference"])


                # Historical metric name retained for compatibility.
                # "n_imputed_value_rows" counts observations with an imputed
                # CIF/FOB conversion factor, identified by a non-NULL
                # imputation_method. It does not count Quantity imputations
                # or independently imputed trade values.
                # Public-facing reporting may use the clearer name
                # "n_imputed_cif_fob_factor_rows".
                imputed_sql = (
                    "COUNT(*) FILTER (WHERE imputation_method IS NOT NULL)"
                    if has_imputation else "NULL::BIGINT"
                )
                row = con.execute(f"""
                    SELECT
                        COUNT(*) AS total,
                        COUNT(*) FILTER (WHERE model_input_valid IS TRUE) AS eligible,
                        COUNT(*) FILTER (WHERE model_prediction_available IS TRUE) AS predicted,
                        COUNT(*) FILTER (
                            WHERE model_input_valid IS TRUE
                              AND model_prediction_available IS TRUE
                        ) AS eligible_predicted,
                        {imputed_sql} AS imputed
                    FROM read_parquet({sql_literal(paths['inference'])})
                """).fetchone()
                total, eligible, predicted, eligible_predicted, imputed = row
                metrics.update({
                    "n_model_input_valid_rows": int(eligible),
                    "n_prediction_rows": int(predicted),
                    "n_imputed_value_rows": None if imputed is None else int(imputed),
                    "eligible_prediction_coverage": (
                        float(eligible_predicted) / eligible if eligible else None
                    ),
                    "population_prediction_coverage": (
                        float(predicted) / total if total else None
                    ),
                })
                coverage_ok = eligible > 0 and eligible_predicted == eligible
                record("eligible_prediction_coverage_complete", coverage_ok,
                       f"Predictions cover {eligible_predicted:,} of {eligible:,} eligible observations")
            except (duckdb.Error, ValueError, TypeError) as exc:
                record("eligible_prediction_coverage_complete", False,
                       f"Cannot evaluate model coverage: {exc}")
        else:
            record("eligible_prediction_coverage_complete", False,
                   "Cannot evaluate model coverage: inference artifact unavailable")

        # ---------------------------------------------------------------
        # Value-model selection evidence. Same distinction as quantity:
        # model-selection statistics are evidence, not a quality threshold.
        # ---------------------------------------------------------------
        if checks["value_selected_model_exists"]:
            try:
                selection_columns = _columns(con, paths["value_selected_model"])
                fields = ["model_name", "model_type", "selection_value"]
                missing = set(fields) - selection_columns
                if missing:
                    raise ValueError(f"Missing value-selection fields: {sorted(missing)}")
                selection = _one_row(con, paths["value_selected_model"], tuple(fields))
                metrics["value_model_name"] = selection["model_name"]
                metrics["value_model_type"] = selection["model_type"]
                metrics["value_selection_value"] = selection["selection_value"]
                valid = (
                    bool(selection["model_name"])
                    and bool(selection["model_type"])
                    and selection["selection_value"] is not None
                    and math.isfinite(float(selection["selection_value"]))
                    and float(selection["selection_value"]) >= 0
                )
                if "selection_metric" in selection_columns:
                    metric_name = _one_row(
                        con, paths["value_selected_model"], ("selection_metric",)
                    )["selection_metric"]
                    valid = valid and metric_name in {"mae_log", "log_mae"}
                record("value_model_evidence_valid", valid,
                       "Selected value model lacks valid hold-out comparison evidence")
            except (duckdb.Error, ValueError, TypeError, OverflowError) as exc:
                record("value_model_evidence_valid", False,
                       f"Invalid value-model selection evidence: {exc}")
        else:
            record("value_model_evidence_valid", False,
                   "Selected value-model artifact unavailable")

        # ---------------------------------------------------------------
        # Value production fit: selected identity, nonempty training evidence,
        # real persisted weights. Selection statistics are NOT fit identity.
        # ---------------------------------------------------------------
        if checks["value_fitted_model_exists"] and checks["value_selected_model_exists"]:
            try:
                fit = _one_row(con, paths["value_fitted_model"], (
                    "model_name", "model_type", "training_rows",
                    "min_training_year", "max_training_year",
                    "training_data_sha256", "model_bundle_path",
                ))
                n_fit = int(fit["training_rows"])
                first_year = int(fit["min_training_year"])
                last_year = int(fit["max_training_year"])
                bundle_string = str(fit["model_bundle_path"] or "").strip()
                bundle = Path(bundle_string) if bundle_string else None
                fingerprint = str(fit["training_data_sha256"] or "")
                matches = (
                    fit["model_name"] == metrics["value_model_name"]
                    and fit["model_type"] == metrics["value_model_type"]
                )
                fit_ok = (
                    matches and n_fit > 0 and first_year <= last_year
                    and len(fingerprint) == 64
                )
                bundle_ok = bool(bundle and bundle.is_file() and bundle.stat().st_size > 0)
                metrics.update({
                    "value_fit_training_rows": n_fit,
                    "value_fit_min_training_year": first_year,
                    "value_fit_max_training_year": last_year,
                    "value_fit_bundle_path": bundle_string,
                })
                record("value_production_fit_valid", fit_ok,
                       "Value production-fit metadata is invalid or differs from selection")
                record("value_production_bundle_available", bundle_ok,
                       f"Value production weights are missing or empty: {bundle_string}")
            except (duckdb.Error, ValueError, TypeError, OSError, OverflowError) as exc:
                record("value_production_fit_valid", False, f"Cannot verify value fit: {exc}")
                record("value_production_bundle_available", False,
                       f"Cannot verify value production weights: {exc}")
        else:
            record("value_production_fit_valid", False, "Value fitted or selected model is missing")
            record("value_production_bundle_available", False,
                   "Value fitted or selected model is missing")


        # Value calibration: validate the empirical CDF reference,
        # predicted-size groups, and selected-model identity.
        if checks["value_calibration_exists"] and checks["value_selected_model_exists"]:
            try:
                required = {
                    "size_group", "lower_size", "upper_size",
                    "residual", "cdf_before", "cdf_at", "cdf_mid",
                    "calibration_rows", "calibration_year", "model_name",
                }

                missing = sorted(required - _columns(con, paths["value_calibration"]))
                if missing:
                    raise ValueError(f"Missing value calibration fields: {missing}")

                reference = sql_literal(paths["value_calibration"])

                groups = con.execute(f"""
                    SELECT size_group, MIN(lower_size), MAX(upper_size),
                        MIN(calibration_rows), MAX(calibration_rows),
                        COUNT(*), MIN(calibration_year),
                        MAX(calibration_year),
                        MIN(model_name), MAX(model_name)
                    FROM read_parquet({reference})
                    GROUP BY size_group
                    ORDER BY size_group
                """).fetchall()

                bad = not bool(groups)
                total_rows = 0

                for index, row in enumerate(groups):
                    group, lo, hi, n_min, n_max, knots, y_min, y_max, m_min, m_max = row

                    total_rows += int(n_min)

                    bad |= (
                        group != index
                        or lo is None or hi is None
                        or not math.isfinite(float(lo))
                        or float(lo) < 0
                        or float(hi) <= float(lo)
                        or n_min <= 0
                        or n_min != n_max
                        or knots > n_min
                        or y_min != y_max
                        or m_min != m_max
                        or m_min != metrics["value_model_name"]
                    )

                    if index == 0:
                        bad |= float(lo) != 0.0
                    else:
                        bad |= float(lo) != float(groups[index - 1][2])

                if groups:
                    bad |= not math.isinf(float(groups[-1][2]))

                cdf_invalid = con.execute(f"""
                    WITH ordered AS (
                        SELECT *,
                            LAG(residual) OVER (
                                PARTITION BY size_group ORDER BY residual
                            ) AS previous_residual,
                            LAG(cdf_at) OVER (
                                PARTITION BY size_group ORDER BY residual
                            ) AS previous_cdf
                        FROM read_parquet({reference})
                    )
                    SELECT COUNT(*)
                    FROM ordered
                    WHERE residual IS NULL OR NOT isfinite(residual)
                    OR cdf_before IS NULL OR cdf_at IS NULL
                    OR cdf_mid IS NULL
                    OR NOT isfinite(cdf_before)
                    OR NOT isfinite(cdf_at)
                    OR NOT isfinite(cdf_mid)
                    OR cdf_before < 0
                    OR cdf_at > 1
                    OR cdf_before >= cdf_at
                    OR cdf_mid < cdf_before
                    OR cdf_mid > cdf_at
                    OR previous_residual >= residual
                    OR previous_cdf > cdf_before
                    OR cdf_before > 1
                    OR cdf_at < 0
                    OR ABS(cdf_mid - (cdf_before + cdf_at) / 2) > 1e-10
                """).fetchone()[0]

                bad |= cdf_invalid > 0

                metrics["value_calibration_year"] = (
                    int(groups[0][6]) if groups else None
                )
                metrics["value_calibration_rows"] = total_rows
                metrics["value_calibration_size_groups"] = len(groups)

                record(
                    "value_calibration_evidence_valid",
                    not bad and total_rows > 0,
                    "Value empirical-CDF calibration evidence is invalid",
                )

            except (duckdb.Error, ValueError, TypeError, OverflowError) as exc:
                record(
                    "value_calibration_evidence_valid",
                    False,
                    f"Cannot verify value calibration: {exc}",
                )
        else:
            record(
                "value_calibration_evidence_valid",
                False,
                "Value calibration or selected model unavailable",
            )

        # ---------------------------------------------------------------
        # Value inference: independent eligibility mask and coverage.
        # Do not penalize rows with an unavailable predictor.
        # ---------------------------------------------------------------
        if checks["inference_exists"]:
            try:
                necessary = {
                    "value_model_input_valid", "value_model_prediction_available",
                    "model_prediction_log_value", "model_prediction_value",
                    "observed_value_available", "observed_value_valid_for_log",
                    "value_log_residual", "value_abs_log_residual",
                    "value_validation_model_name", "value_validation_model_type",
                }
                missing = sorted(necessary - _columns(con, paths["inference"]))
                if missing:
                    raise ValueError(f"Missing value inference fields: {missing}")
                row = con.execute(f"""
                    SELECT COUNT(*),
                           COUNT(*) FILTER (WHERE value_model_input_valid IS TRUE),
                           COUNT(*) FILTER (WHERE value_model_prediction_available IS TRUE),
                           COUNT(*) FILTER (
                               WHERE value_model_input_valid IS TRUE
                                 AND value_model_prediction_available IS TRUE),
                           COUNT(*) FILTER (
                               WHERE value_model_input_valid IS NULL
                                  OR value_model_prediction_available IS NULL),
                           COUNT(*) FILTER (
                               WHERE value_model_prediction_available IS TRUE
                                 AND (value_validation_model_name IS DISTINCT FROM ?
                                   OR value_validation_model_type IS DISTINCT FROM ?))
                    FROM read_parquet({sql_literal(paths['inference'])})
                """, [metrics["value_model_name"], metrics["value_model_type"]]).fetchone()
                total, eligible, predicted, covered, null_flags, identity_mismatches = map(int, row)
                metrics["n_value_model_input_valid_rows"] = eligible
                metrics["n_value_prediction_rows"] = predicted
                metrics["value_eligible_prediction_coverage"] = covered / eligible if eligible else None
                metrics["value_population_prediction_coverage"] = predicted / total if total else None
                record("value_eligible_prediction_coverage_complete",
                       eligible > 0 and covered == eligible and predicted == eligible
                       and null_flags == 0,
                       f"Value predictions cover {covered:,} of {eligible:,} eligible rows"
                       f" (predicted={predicted:,}, null flags={null_flags:,})")
                record("value_model_identity_valid", identity_mismatches == 0,
                       f"Value model identity differs for {identity_mismatches:,} predictions")
                
                # Prediction and residual fields must agree with observed value.
                # Tolerance concerns only floating-point representation.
                residual_check = con.execute(f"""
                    SELECT COUNT(*) FILTER (
                        WHERE value_model_prediction_available IS TRUE AND (
                            model_prediction_value IS NULL
                            OR NOT isfinite(model_prediction_value)
                            OR model_prediction_value <= 0
                            OR model_prediction_log_value IS NULL
                            OR NOT isfinite(model_prediction_log_value)
                            OR ABS(LN(model_prediction_value) - model_prediction_log_value) > 1e-5
                        )
                    ) + COUNT(*) FILTER (
                        WHERE observed_value_valid_for_log IS TRUE
                          AND value_model_prediction_available IS TRUE AND (
                            value_log_residual IS NULL
                            OR value_abs_log_residual IS NULL
                            OR NOT isfinite(value_log_residual)
                            OR NOT isfinite(value_abs_log_residual)
                            OR ABS(value_log_residual -
                                (LN(trade_value_reconciled_constant_usd) -
                                 model_prediction_log_value)) > 1e-5
                            OR ABS(value_abs_log_residual - ABS(value_log_residual)) > 1e-5
                        )
                    )
                    FROM read_parquet({sql_literal(paths['inference'])})
                """).fetchone()[0]
                metrics["value_residual_invalid_rows"] = int(residual_check)
                record("value_prediction_residuals_valid", int(residual_check) == 0,
                       f"Value prediction/residual identities invalid for {int(residual_check):,} checks")
            except (duckdb.Error, ValueError, TypeError) as exc:
                record("value_eligible_prediction_coverage_complete", False,
                       f"Cannot verify value prediction coverage: {exc}")
                record("value_model_identity_valid", False,
                       f"Cannot verify value model identity: {exc}")
                record("value_prediction_residuals_valid", False,
                       f"Cannot verify value residuals: {exc}")
        else:
            record("value_eligible_prediction_coverage_complete", False,
                   "Value inference unavailable")
            record("value_model_identity_valid", False,
                   "Value inference unavailable")
            record("value_prediction_residuals_valid", False,
                   "Value inference unavailable")


        # Joint deviation-score artifact:
        # Preserve inference population and validate both continuous scores.
        # No deviation_score classifications or fixed thresholds.

        score_checks = (
            "deviation_score_population_preserved",
            "quantity_deviation_score_valid",
            "value_deviation_score_valid",
        )

        if checks["deviation_score_exists"] and checks["inference_exists"]:
            try:
                source = sql_literal(paths["inference"])
                scored = sql_literal(paths["deviation_score"])

                required = set(KEY) | {
                    "quantity_deviation_score",
                    "value_deviation_score",
                }

                missing = sorted(required - _columns(con, paths["deviation_score"]))
                if missing:
                    raise ValueError(f"Missing deviation-score fields: {missing}")

                key_list = ", ".join(f'"{k}"' for k in KEY)

                pop = con.execute(f"""
                    WITH i AS (
                        SELECT {key_list} FROM read_parquet({source})
                    ), p AS (
                        SELECT {key_list} FROM read_parquet({scored})
                    )
                    SELECT
                        (SELECT COUNT(*) FROM i),
                        (SELECT COUNT(*) FROM p),
                        (SELECT COUNT(*) - COUNT(DISTINCT ({key_list})) FROM p),
                        (SELECT COUNT(*) FROM (
                            SELECT * FROM i EXCEPT SELECT * FROM p
                        )),
                        (SELECT COUNT(*) FROM (
                            SELECT * FROM p EXCEPT SELECT * FROM i
                        ))
                """).fetchone()

                n_inference, n_rows, duplicate, missing_keys, extra_keys = map(int, pop)

                metrics.update({
                    "n_deviation_score_rows": n_rows,
                    "n_deviation_score_duplicate_keys": duplicate,
                    "n_deviation_score_missing_keys": missing_keys,
                    "n_deviation_score_unexpected_keys": extra_keys,
                })

                record(
                    "deviation_score_population_preserved",
                    n_rows == n_inference
                    and duplicate == 0
                    and missing_keys == 0
                    and extra_keys == 0,
                    "Deviation-score population differs from inference",
                )

                for label in ("quantity", "value"):
                    score = f"{label}_deviation_score"

                    if label == "quantity":
                        input_flag = "model_input_valid"
                        available = "model_prediction_available"
                        valid_log = "observed_quantity_valid_for_log"
                        model_field = "validation_model_name"
                        observed = "quantity_reconciled_kg"
                        predicted = "model_prediction_quantity_kg"
                    else:
                        input_flag = "value_model_input_valid"
                        available = "value_model_prediction_available"
                        valid_log = "observed_value_valid_for_log"
                        model_field = "value_validation_model_name"
                        observed = "trade_value_reconciled_constant_usd"
                        predicted = "model_prediction_value"

                    # Require the model and prediction used for scoring
                    # to match the corresponding Inference observation.
                    row = con.execute(f"""
                        SELECT
                            COUNT(p.{score}) AS scored,

                            COUNT(*) FILTER (
                                WHERE p.{score} IS NULL
                            ) AS unscored,

                            COUNT(*) FILTER (
                                WHERE p.{score} IS NOT NULL
                                  AND (
                                      NOT isfinite(p.{score})
                                      OR p.{score} < 0
                                      OR p.{score} > 1
                                  )
                            ) AS invalid,

                            COUNT(*) FILTER (
                                WHERE (p.{score} IS NOT NULL)
                                    IS DISTINCT FROM COALESCE(
                                        (
                                            i.{model_field} IS NOT NULL
                                            AND i.{input_flag} IS TRUE
                                            AND i.{available} IS TRUE
                                            AND i.{valid_log} IS TRUE
                                            AND isfinite(i.{observed})
                                            AND i.{observed} > 0
                                            AND isfinite(i.{predicted})
                                            AND i.{predicted} > 0
                                        ),
                                        FALSE
                                    )
                            ) AS availability_mismatches,

                            COUNT(*) FILTER (
                                WHERE p.{model_field}
                                      IS DISTINCT FROM i.{model_field}
                                   OR p.{predicted}
                                      IS DISTINCT FROM i.{predicted}
                            ) AS source_mismatches

                        FROM read_parquet({scored}) AS p
                        JOIN read_parquet({source}) AS i
                        USING (year, exporter_iso, importer_iso, target_cmd)
                    """).fetchone()

                    (
                        n_scored,
                        n_unscored,
                        n_invalid,
                        n_mismatch,
                        n_source_mismatch,
                    ) = map(int, row)

                    metrics.update({
                        f"{label}_scored_rows": n_scored,
                        f"{label}_unscored_rows": n_unscored,
                        f"{label}_invalid_scores": n_invalid,
                        f"{label}_score_availability_mismatches": n_mismatch,
                        f"{label}_score_source_mismatches": n_source_mismatch,
                    })

                    record(
                        f"{label}_deviation_score_valid",
                        n_invalid == 0
                        and n_mismatch == 0
                        and n_source_mismatch == 0
                        and n_scored + n_unscored == n_rows,
                        (
                            f"Invalid {label} deviation scores: "
                            f"{n_invalid:,} invalid, "
                            f"{n_mismatch:,} availability mismatches, "
                            f"{n_source_mismatch:,} source mismatches"
                        ),
                    )

            except (duckdb.Error, ValueError, TypeError, OverflowError) as exc:
                for name in score_checks:
                    record(name, False, f"Cannot verify {name}: {exc}")
        else:
            for name in score_checks:
                record(name, False, "Deviation-score or inference artifact unavailable")

    finally:
        con.close()

    ready = bool(checks) and all(checks.values())
    audit_record = {
        "run_id": run_id,
        "ready_for_release": ready,
        **checks,
        **metrics,
        "failure_reasons": json.dumps(reasons, ensure_ascii=False),
        "release_scope": "validation_inference_and_deviation_scores",
    }

    # Write the decision before returning, including for failed readiness
    temporary_path = output_path.with_suffix(output_path.suffix + ".tmp")
    writer = duckdb.connect()
    try:
        writer.register("release_decision", pd.DataFrame([audit_record]))
        writer.execute(
            f"COPY release_decision TO {sql_literal(temporary_path)} "
            "(FORMAT PARQUET, COMPRESSION ZSTD)"
        )
        temporary_path.replace(output_path)
    finally:
        writer.close()
        if temporary_path.exists():
            temporary_path.unlink()

    ready_symbol = get_symbols("hooray" if ready else "warning_light")
    if ready:
        logger.info("VALIDATION RELEASE READINESS: %s PASSED", ready_symbol)
    else:
        logger.warning("VALIDATION RELEASE READINESS: %s FAILED", ready_symbol)
        for reason in reasons:
            logger.warning("  - %s", reason)
    logger.info("ready_for_release = %s", ready)
    logger.info("Release-readiness artifact: %s", output_path)

    return {
        "status": "completed",
        "run_id": run_id,
        "output_path": output_path,
        "release_readiness_path": output_path,
        "ready_for_release": ready,
        "checks": checks,
        "failure_reasons": reasons,
        **metrics,
    }
