"""
vacoda.steps.validation.plausibility

Independently calibrate quantity and value deviation scores.

Scores are empirical two-sided residual extremeness within predicted-size groups.
No thresholds, bounds, or plausibility classifications are produced.
"""
from __future__ import annotations

from dataclasses import asdict, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import duckdb
import numpy as np
import pandas as pd

from vacoda.config.steps.validation import ValidationConfig
from vacoda.pipeline.artifact_manifest import (
    file_stat_fingerprint,
    manifest_path_for,
    validate_manifest,
    write_manifest,
)
from vacoda.steps.validation.training_sample import training_definition_name
from vacoda.utils.sql import sql_identifier, sql_literal


KEYS = ("year", "exporter_iso", "importer_iso", "target_cmd")


def _calibration_edges(
    prediction: np.ndarray,
    *,
    max_size_groups: int,
    min_calibration_rows: int,
) -> np.ndarray:
    """Predicted-size quantiles with enough reference observations per group."""
    minimum_rows = max(1, int(min_calibration_rows))
    max_groups = min(max_size_groups, max(1, len(prediction) // minimum_rows))
    for count in range(max_groups, 1, -1):
        interior = np.unique(np.quantile(prediction, np.arange(1, count) / count))
        edges = np.r_[0.0, interior, np.inf]
        groups = np.searchsorted(edges[1:-1], prediction, side="right")
        if np.bincount(groups, minlength=len(edges) - 1).min() >= minimum_rows:
            return edges
    return np.array([0.0, np.inf])


def _predict_calibration_fold(*, model_cfg, training, holdout, model, logger):
    """Train the selected architecture strictly on data before the held-out year."""
    from vacoda.steps.validation.model_training import (
        _build_estimator,
        _build_feature_frame,
        _build_target,
        _encode_embedding_features,
        _encode_features,
        _fit_predict_embedding_mlp,
        _inverse_target,
    )

    x_train = _build_feature_frame(frame=training, cfg=model_cfg)
    x_test = _build_feature_frame(frame=holdout, cfg=model_cfg)
    y_train = _build_target(frame=training, cfg=model_cfg)

    if model.type == "embedding_mlp":
        train_num, test_num, train_cat, test_cat, sizes = _encode_embedding_features(
            x_train=x_train, x_validation=x_test, cfg=model_cfg,
        )
        transformed = _fit_predict_embedding_mlp(
            x_train_numeric=train_num,
            x_train_categorical=train_cat,
            y_train=y_train,
            x_validation_numeric=test_num,
            x_validation_categorical=test_cat,
            category_sizes=sizes,
            parameters=model.parameters,
            cfg=model_cfg,
            logger=logger,
        )
    else:
        x_fit, x_score = _encode_features(
            x_train=x_train, x_validation=x_test, y_train=y_train, cfg=model_cfg,
        )
        estimator = _build_estimator(
            model_type=model.type, parameters=model.parameters, cfg=model_cfg,
        )
        estimator.fit(x_fit, y_train)
        transformed = estimator.predict(x_score)
    return _inverse_target(values=transformed, cfg=model_cfg)


def _load_calibration_fold(
    *,
    cfg,
    model_cfg,
    con,
    training_sample_path,
    label,
    selection_predictions_path: Path | None = None,
) -> tuple[int, pd.DataFrame, pd.DataFrame]:
    """Use the latest non-provisional year with enough prior training years.

    For value, exclude keys marked holdout_use='selection' in the
    value-model comparison artifact, retaining the calibration partition.
    """
    
    settings    = cfg.quantity_plausibility
    model       = model_cfg.model
    target      = model.target.column
    numeric     = model.features.numeric
    year_col    = model.validation.year_column
    columns     = list(dict.fromkeys([*KEYS, year_col, target, *numeric, *model.features.categorical,]))
    projection  = ", ".join(map(sql_identifier, columns))
    year        = sql_identifier(year_col)
    source      = sql_literal(training_sample_path)

    eligible = [
        "training_eligible IS TRUE",
        f"isfinite({sql_identifier(target)})",
        f"{sql_identifier(target)} > 0",
    ]

    ## Ensure that all numeric features are finite and, if log-transformed, positive.
    for name, feature in numeric.items():
        column = sql_identifier(name)
        eligible.append(f"isfinite({column})")
        if feature.transform == "log":
            eligible.append(f"{column} > 0")
    usable = " AND ".join(eligible)

    years = con.execute(f"""
        SELECT {year},
               COUNT(*) FILTER (WHERE training_selected IS TRUE),
               COUNT(*) FILTER (WHERE {usable})
        FROM read_parquet({source})
        WHERE {year} IS NOT NULL
        GROUP BY {year}
        ORDER BY {year}
    """).fetchall()
    candidates = (
        years[:len(years) - settings.exclude_latest_years]
        if settings.exclude_latest_years < len(years) else []
    )
    eligible_years = []
    earlier_training_years = 0
    for candidate_year, training_count, holdout_count in candidates:
        if holdout_count and earlier_training_years >= model.validation.minimum_training_years:
            eligible_years.append(candidate_year)
        earlier_training_years += int(training_count > 0)
    if not eligible_years:
        raise ValueError(f"No usable {label} calibration year with enough earlier training years")

    calibration_year = eligible_years[-1]
    training = con.execute(
        f"SELECT {projection} FROM read_parquet({source}) "
        f"WHERE {year} < ? AND training_selected IS TRUE",
        [calibration_year],
    ).df()

    if selection_predictions_path is None:
        holdout = con.execute(
            f"SELECT {projection} FROM read_parquet({source}) "
            f"WHERE {year} = ? AND {usable}",
            [calibration_year],
        ).df()
    else:
        if not Path(selection_predictions_path).is_file():
            raise FileNotFoundError(
                f"Value-model selection predictions not found: {selection_predictions_path}"
            )
        
        # The selection output may contain several candidate predictions per
        # record. Distinct keys make the exclusion independent of candidate count.
        # IMPORTANT: this artifact must contain SELECTION rows only.
        selection_source = sql_literal(selection_predictions_path)
        join_terms = " AND ".join(
            f"s.{sql_identifier(key)} = t.{sql_identifier(key)}" for key in KEYS
        )
        holdout = con.execute(f"""
            WITH used_for_selection AS (
                SELECT DISTINCT {', '.join(map(sql_identifier, KEYS))}
                FROM read_parquet({selection_source})
                WHERE {year} = ?
                    AND holdout_use = 'selection'
            )
            SELECT {', '.join(f't.{sql_identifier(c)}' for c in columns)}
            FROM read_parquet({source}) AS t
            WHERE t.{year} = ? AND {usable}
              AND NOT EXISTS (
                  SELECT 1 FROM used_for_selection AS s WHERE {join_terms}
              )
        """, [calibration_year, calibration_year]).df()
        excluded_count = con.execute(f"""
            SELECT COUNT(DISTINCT (year, exporter_iso, importer_iso, target_cmd))
            FROM read_parquet({selection_source})
            WHERE {year} = ?
            AND holdout_use = 'selection'
        """, [calibration_year]).fetchone()[0]
        if not excluded_count:
            raise ValueError(
                "Value selection artifact contains no keys for the calibration year; "
                "cannot verify selection/calibration separation."
            )
        logger_count = len(holdout)
        if logger_count == 0:
            raise ValueError("No reserved value calibration rows remain after selection exclusion")
    if training.empty or holdout.empty:
        raise ValueError(f"Empty {label} calibration fit or holdout population")
    
    return calibration_year, training, holdout


def _calibration_path(
    *,
    cfg: ValidationConfig,
    directory: Path,
    label: str,
    model_name: str | None = None,
) -> Path:
    suffix = f"_{model_name}" if model_name is not None else ""

    return (
        directory
        / f"target_{cfg.scope.target_hs.lower()}_{label}{suffix}_plausibility.parquet"
    )


def _build_or_reuse_calibration(
    *, 
    cfg, 
    model_cfg, 
    con, 
    training_sample_path, 
    calibration_path,
    selected_model_name, 
    label, 
    force, 
    logger,
    selection_predictions_path: Path | None = None,
):
    """
    Build or reuse a plausibility calibration artifact for a given target (quantity or value).
    The function checks if a valid calibration artifact already exists and can be reused.
    If not, it performs the calibration process using the provided training sample and model configuration.
    """
    settings = cfg.quantity_plausibility
    model = model_cfg.model.models.enabled()[selected_model_name]
    payload = {
        "training_sample": file_stat_fingerprint(training_sample_path),
        "settings": asdict(settings),
        "target": asdict(model_cfg.model.target),
        "features": asdict(model_cfg.model.features),
        "validation": asdict(model_cfg.model.validation),
        "model_name": selected_model_name,
        "model": asdict(model),
        "random_seed": model_cfg.model.random_seed,
        "training_cutoff": model_cfg.model.training_sample.max_normalized_uv_distance_mad,
    }

    if selection_predictions_path is not None:
        payload["selection_predictions"] = file_stat_fingerprint(selection_predictions_path)
        payload["calibration_partition"] = "exclude_selection_keys_v1"

    manifest = manifest_path_for(calibration_path)
    reusable, reason = validate_manifest(
        artifact_path=calibration_path,
        manifest_path=manifest,
        expected_payload=payload,
    )
    if reusable and not force:
        logger.info("REUSE — %s plausibility calibration: %s", label, calibration_path)
        return

    calibration_year, training, holdout = _load_calibration_fold(
        cfg=cfg,
        model_cfg=model_cfg,
        con=con,
        training_sample_path=training_sample_path,
        label=label,
        selection_predictions_path=selection_predictions_path,
    )
    logger.info("Calibrating %s residual distribution on %s (%s)", label, calibration_year, reason)
    logger.info("  %s calibration: %s training rows, %s held-out rows",
                label.capitalize(), f"{len(training):,}", f"{len(holdout):,}")

    logger.info("  %s calibration model:", label.capitalize())
    logger.info("    Name : %s", selected_model_name)
    logger.info("    Type : %s", model.type)
    logger.info("    Loss : %s", model.parameters.get("loss", "not specified"))

    prediction = _predict_calibration_fold(
        model_cfg=model_cfg,
        training=training,
        holdout=holdout,
        model=model,
        logger=logger,
    )

    if len(prediction) != len(holdout) or not (np.isfinite(prediction) & (prediction > 0)).all():
        raise ValueError(f"Invalid predictions in the {label} calibration fold")

    observed = holdout[model_cfg.model.target.column].to_numpy(dtype=float)
    if not (np.isfinite(observed) & (observed > 0)).all():
        raise ValueError(f"Invalid observed {label} calibration targets")

    # The value and quantity models use the same scoring convention.
    residuals = np.log(observed) - np.log(prediction)

    # Existing configuration name is retained for compatibility; it now governs
    # the minimum reference sample, not the number of observations in a tail.
    edges = _calibration_edges(
        prediction,
        max_size_groups=settings.max_size_groups,
        min_calibration_rows=max(1000, settings.min_expected_rows_per_tail),
    )
    size_group = np.searchsorted(edges[1:-1], prediction, side="right")

    reference_parts = []
    for group in range(len(edges) - 1):
        values = np.sort(residuals[size_group == group])
        if not len(values):
            raise ValueError(f"Empty {label} calibration size group {group}")
        unique, counts = np.unique(values, return_counts=True)
        before = np.cumsum(counts) - counts
        n = len(values)
        reference_parts.append(pd.DataFrame({
            "size_group": group,
            "lower_size": edges[group],
            "upper_size": edges[group + 1],
            "residual": unique,
            "cdf_before": before / n,
            "cdf_at": (before + counts) / n,
            "cdf_mid": (before + 0.5 * counts) / n,
            "calibration_rows": n,
            "calibration_year": calibration_year,
            "model_name": selected_model_name,
        }))
    reference = pd.concat(reference_parts, ignore_index=True)
    calibration_path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=calibration_path.parent) as directory:
        temp = Path(directory) / calibration_path.name
        reference.to_parquet(temp, index=False)
        temp.replace(calibration_path)

    write_manifest(
        manifest_path=manifest,
        artifact_name=f"{label}_deviation_reference",
        semantic_payload=payload,
        artifact_path=calibration_path,
    )


def _target_assessment_sql(
    *,
    label: str,
    inference_source: str,
    calibration_table: str,
) -> str:
    """
    Score observed-versus-predicted log residuals against the empirical
    calibration CDF of the model that generated each prediction.

    Calibration is model-specific and conditioned on predicted-size groups.
    Both quantity and value use the same unsigned, two-sided score [0, 1].
    """

    if label == "quantity":
        observed = "quantity_reconciled_kg"
        predicted = "model_prediction_quantity_kg"
        input_flag = "model_input_valid"
        available = "model_prediction_available"
        valid_log = "observed_quantity_valid_for_log"
        name_field = "validation_model_name"
        size_field = "size_group"
        inherited = (
            "validation_model_name",
            "quantity_reconciled_kg",
            "model_prediction_quantity_kg",
        )

    elif label == "value":
        observed = "trade_value_reconciled_constant_usd"
        predicted = "model_prediction_value"
        input_flag = "value_model_input_valid"
        available = "value_model_prediction_available"
        valid_log = "observed_value_valid_for_log"
        name_field = "value_validation_model_name"
        size_field = "value_size_group"
        inherited = (
            "value_validation_model_name",
            "model_prediction_value",
        )

    else:
        raise ValueError(f"Unexpected target {label!r}")

    key_projection = ", ".join(
        f"i.{sql_identifier(key)}" for key in KEYS
    )

    output_projection = ", ".join(
        map(sql_identifier, KEYS)
    )

    inherited_projection = ", ".join(
        f"i.{sql_identifier(column)}" for column in inherited
    )

    inherited_output = ", ".join(
        map(sql_identifier, inherited)
    )

    model_column = sql_identifier(name_field)
    observed_column = sql_identifier(observed)
    predicted_column = sql_identifier(predicted)
    input_column = sql_identifier(input_flag)
    available_column = sql_identifier(available)
    valid_log_column = sql_identifier(valid_log)

    # Model-specific predicted-size group assignment.
    #
    # ASOF lookup:
    # - Exact residual tie: midpoint empirical CDF.
    # - Between reference residuals: CDF at the preceding knot.
    # - Below the minimum reference residual: F = 0.
    #
    # Score = 1 - 2 * min(F, 1 - F).

    return f"""
        WITH eligible AS (
            SELECT
                {key_projection},
                {inherited_projection},

                i.{model_column} AS calibration_model_name,
                g.size_group AS {size_field},

                CASE
                    WHEN
                        i.{input_column} IS TRUE
                        AND i.{available_column} IS TRUE
                        AND i.{valid_log_column} IS TRUE
                        AND isfinite(i.{observed_column})
                        AND i.{observed_column} > 0
                        AND isfinite(i.{predicted_column})
                        AND i.{predicted_column} > 0
                        AND g.size_group IS NOT NULL

                    THEN
                        LN(i.{observed_column})
                        - LN(i.{predicted_column})
                END AS score_residual

            FROM read_parquet({inference_source}) AS i

            LEFT JOIN (
                SELECT DISTINCT
                    model_name,
                    size_group,
                    lower_size,
                    upper_size
                FROM {calibration_table}
            ) AS g

                ON i.{model_column} = g.model_name
                AND i.{predicted_column} >= g.lower_size
                AND i.{predicted_column} < g.upper_size
        ),

        ranked AS (
            SELECT
                e.*,
                c.residual AS matched_residual,
                c.cdf_at,
                c.cdf_mid

            FROM eligible AS e

            ASOF LEFT JOIN {calibration_table} AS c
                ON e.calibration_model_name = c.model_name
                AND e.{size_field} = c.size_group
                AND e.score_residual >= c.residual
        ),

        percentiles AS (
            SELECT
                *,
                CASE
                    WHEN score_residual IS NULL THEN NULL
                    WHEN matched_residual IS NULL THEN 0.0
                    WHEN score_residual = matched_residual THEN cdf_mid
                    ELSE cdf_at
                END AS percentile

            FROM ranked
        )

        SELECT
            {output_projection},
            {inherited_output},
            {size_field},

            CASE
                WHEN percentile IS NULL THEN NULL
                ELSE GREATEST(
                    0.0,
                    LEAST(
                        1.0,
                        1.0 - 2.0 * LEAST(
                            percentile,
                            1.0 - percentile
                        )
                    )
                )
            END AS {label}_deviation_score

        FROM percentiles
    """


def build_plausibility(
    *,
    cfg: ValidationConfig,
    training_sample_path: Path,
    inference_path: Path,
    primary_model_name: str,
    value_model_name: str,
    value_selection_predictions_path: Path,
    force: bool = False,
    logger,
) -> dict[str, Any] | None:
    """
    Build independent quantity/value deviation scores; no flags or bounds.

    `value_selection_predictions_path` must be the value-model selection-only
    prediction artifact (all candidate models on the selection partition).
    It is used to reserve the remaining year-matched rows for calibration.
    """
    if not cfg.products.quantity_plausibility.enable:
        return None

    ## Validate input paths and ensure they are distinct.
    training_sample_path = Path(training_sample_path)
    inference_path = Path(inference_path)
    value_selection_predictions_path = Path(value_selection_predictions_path)

    for path in (training_sample_path, inference_path, value_selection_predictions_path):
        if not path.is_file():
            raise FileNotFoundError(f"Build Plausibility missing input: {path}")
        
    ## Build or reuse the plausibility calibration artifacts for quantity and value.
    # Row-level plausibility scores
    base_output = cfg.product_path("quantity_plausibility")
    output_path = base_output.parent / training_definition_name(cfg=cfg) / base_output.name

    # Calibration reference distributions
    calibration_dir = cfg.output_dir() / "calibration" / training_definition_name(cfg=cfg)

    # Identify the quantity models that actually generated predictions.

    with duckdb.connect(
        config={"threads": cfg.engine.threads}
    ) as con:

        quantity_model_names = [
            row[0]
            for row in con.execute(
                """
                SELECT DISTINCT validation_model_name
                FROM read_parquet(?)
                WHERE model_prediction_available IS TRUE
                AND validation_model_name IS NOT NULL
                ORDER BY validation_model_name
                """,
                [str(inference_path)],
            ).fetchall()
        ]

    if not quantity_model_names:
        raise ValueError("No quantity models found in inference predictions")

    enabled_models = cfg.model.models.enabled()

    unknown_models = sorted(
        set(quantity_model_names) - set(enabled_models)
    )

    if unknown_models:
        raise ValueError(
            f"Inference uses unconfigured quantity models: {unknown_models}"
        )

    if primary_model_name not in enabled_models:
        raise ValueError(
            f"Primary model is not enabled: {primary_model_name}"
        )

    quantity_calibration_paths = {
        name: _calibration_path(
            cfg=cfg,
            directory=calibration_dir,
            label="quantity",
            model_name=name,
        )
        for name in quantity_model_names
    }

    quantity_calibration_path = quantity_calibration_paths.get(
        primary_model_name
    )

    value_calibration_path = _calibration_path(
        cfg=cfg,
        directory=calibration_dir,
        label="value",
    )

    paths = [
        training_sample_path,
        inference_path,
        value_selection_predictions_path,
        *quantity_calibration_paths.values(),
        value_calibration_path,
        output_path,
    ]
    
    if len({path.resolve() for path in paths}) != len(paths):
        raise ValueError("Build Plausibility artifact paths must be distinct")

    value_cfg = replace(cfg, model=cfg.value_model)
    with duckdb.connect(config={"threads": cfg.engine.threads}) as con:

        for name, calibration_path in quantity_calibration_paths.items():

            _build_or_reuse_calibration(
                cfg=cfg,
                model_cfg=cfg,
                con=con,
                training_sample_path=training_sample_path,
                calibration_path=calibration_path,
                selected_model_name=name,
                label="quantity",
                force=force,
                logger=logger,
            )

        _build_or_reuse_calibration(
            cfg=cfg, model_cfg=value_cfg, con=con,
            training_sample_path=training_sample_path,
            calibration_path=value_calibration_path,
            selected_model_name=value_model_name,
            label="value", force=force, logger=logger,
            selection_predictions_path=value_selection_predictions_path,
        )

        quantity_sources = ", ".join(
            sql_literal(path)
            for path in quantity_calibration_paths.values()
        )

        con.execute(
            f"""
            CREATE TEMP TABLE quantity_calibration AS
            SELECT *
            FROM read_parquet([{quantity_sources}])
            """
        )
        con.execute("CREATE TEMP TABLE value_calibration AS SELECT * FROM read_parquet(?)",
                    [str(value_calibration_path)])

        # Rebuild automatically when any calibration, input, or this code changes.
        semantic_payload = {
            "implementation": file_stat_fingerprint(Path(__file__)),
            "inference": file_stat_fingerprint(inference_path),
            "quantity_calibrations": {
                name: file_stat_fingerprint(path)
                for name, path in quantity_calibration_paths.items()
            },           
            "value_calibration": file_stat_fingerprint(value_calibration_path),
            "primary_model_name": primary_model_name,
            "value_model_name": value_model_name,
        }
        reusable, reuse_reason = validate_manifest(
            artifact_path=output_path,
            manifest_path=manifest_path_for(output_path),
            expected_payload=semantic_payload,
        )
        reusable = reusable and not force
        source = sql_literal(inference_path)
        if reusable:
            logger.info("REUSE — Combined plausibility (%s)", reuse_reason)
        else:
            logger.info("REBUILD — Combined plausibility (%s)", reuse_reason)
        if not reusable:
            qty_sql = _target_assessment_sql(
                label="quantity",
                inference_source=source,
                calibration_table="quantity_calibration",
            )

            val_sql = _target_assessment_sql(
                label="value",
                inference_source=source,
                calibration_table="value_calibration",
            )
            con.execute(f"CREATE TEMP VIEW quantity_assessment AS {qty_sql}")
            con.execute(f"CREATE TEMP VIEW value_assessment AS {val_sql}")
            key_join = " AND ".join(f"q.{sql_identifier(k)} = v.{sql_identifier(k)}" for k in KEYS)
            con.execute(f"""
                CREATE TEMP VIEW scored_plausibility AS
                SELECT q.*, v.value_validation_model_name, v.model_prediction_value,
                       v.value_size_group, v.value_deviation_score
                FROM quantity_assessment AS q
                INNER JOIN value_assessment AS v ON {key_join}
            """)

            expected = con.execute(f"SELECT COUNT(*) FROM read_parquet({source})").fetchone()[0]
            actual, distinct_keys = con.execute("""
                SELECT COUNT(*), COUNT(DISTINCT (year, exporter_iso, importer_iso, target_cmd))
                FROM scored_plausibility
            """).fetchone()
            if expected != actual or actual != distinct_keys:
                raise RuntimeError(
                    "Plausibility row keys do not match inference: "
                    f"inference={expected}, output={actual}, distinct={distinct_keys}"
                )

            output_path.parent.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(dir=output_path.parent) as directory:
                temp = Path(directory) / output_path.name
                con.execute(f"COPY scored_plausibility TO {sql_literal(temp)} (FORMAT PARQUET)")
                summaries = {}
                for label in ("quantity", "value"):
                    summaries[label] = con.execute(f"""
                        SELECT year,
                               COUNT(*) FILTER (WHERE {label}_deviation_score IS NOT NULL) AS scored,
                               COUNT(*) FILTER (WHERE {label}_deviation_score IS NULL) AS unscored,
                               AVG({label}_deviation_score) AS mean_score
                        FROM read_parquet(?) GROUP BY year ORDER BY year
                    """, [str(temp)]).df()
                temp.replace(output_path)

        else:
            summaries = {}
            for label in ("quantity", "value"):
                summaries[label] = con.execute(f"""
                    SELECT year,
                           COUNT(*) FILTER (WHERE {label}_deviation_score IS NOT NULL) AS scored,
                           COUNT(*) FILTER (WHERE {label}_deviation_score IS NULL) AS unscored,
                           AVG({label}_deviation_score) AS mean_score
                    FROM read_parquet(?) GROUP BY year ORDER BY year
                """, [str(output_path)]).df()

        quantity_year = con.execute(
            "SELECT MIN(calibration_year) FROM quantity_calibration"
        ).fetchone()[0]
        value_year = con.execute(
            "SELECT MIN(calibration_year) FROM value_calibration"
        ).fetchone()[0]

    if not reusable:
        write_manifest(
            manifest_path=manifest_path_for(output_path),
            artifact_name="validation_plausibility",
            semantic_payload=semantic_payload,
            artifact_path=output_path,
        )
    logger.info("Build Plausibility output: %s", output_path)


    return {
        "plausibility_path": output_path,
        "quantity_plausibility_path": output_path,  
        "quantity_calibration_path": quantity_calibration_path,
        "quantity_calibration_paths": quantity_calibration_paths,
        "value_calibration_path": value_calibration_path,
        "calibration_path": quantity_calibration_path,  
        "quantity_summary": summaries["quantity"],
        "value_summary": summaries["value"],
        "summary": summaries["quantity"],  
        "quantity_calibration_year": quantity_year,
        "value_calibration_year": value_year,
        "calibration_year": quantity_year,
        "reused": reusable,
    }
