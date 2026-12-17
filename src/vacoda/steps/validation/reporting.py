"""
vacoda.steps.validation.reporting

Create the VACODA Validation model-development report.

The report follows the Validation methodology:

1. structural integrity of the Validation input;
2. selected trade bilateral quantity methodology;
3. source-reporter diagnostics, shown descriptively only;
4. HS × year unit-value reference evidence;
5. configured model-training population;
6. expanding-window model evaluation;

Scientific calculations belong in the producing Validation steps.  This module
consumes structural-audit and diagnostics artifacts and turns them into concise
human-readable tables, figures, and methodological interpretation.
"""

from __future__ import annotations
import json
import re
from pathlib import Path
import math
import shutil
from typing import Any
import numpy as np

import duckdb
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

from vacoda.config.paths import get_figure_dir
from vacoda.config.steps.validation import ValidationConfig
from vacoda.utils.display import get_symbols, get_table_figure_layout, get_table_pair
from vacoda.utils.markdown import insert_markdown_toc, markdown_image
from vacoda.utils.sql import sql_literal
from vacoda.visualization.relationships import plot_figure_pair


# ======================================================================
# Helpers
# ======================================================================



def _organize_validation_report_sections(lines: list[str]) -> list[str]:
    """Group existing quantity, value, and overall evidence without recalculating it.

    Preserve all source tables/figures; move quantity inference alongside its
    model evaluation, put value modelling and plausibility under one part,
    and keep structural integrity and release readiness independent.
    """
    def locate(title: str) -> int:
        try:
            return lines.index(title)
        except ValueError as exc:
            raise RuntimeError(f"Validation report is missing section {title!r}") from exc

    release_start = locate("## Release readiness")
    toc = locate("__TOC__")
    quantity_start = locate("## 1. Structural integrity")
    value_start = locate("## 8. Value-model development, inference and plausibility")
    method_start = locate("## 8. Current methodological status")
    inference_start = locate("## 9. Production inference")
    science_start = locate("## 10. Scientific interpretation")
    if not (release_start < toc < quantity_start < value_start < method_start
            < inference_start < science_start):
        raise RuntimeError("Unexpected Validation report section ordering")

    structural_end = locate("## 2. Trade bilateral quantity methodology")
    front = lines[:release_start] + lines[toc:quantity_start]
    structural = lines[quantity_start:structural_end]
    quantity = lines[structural_end:value_start] + lines[inference_start:science_start]
    value = lines[value_start:method_start]
    overall = lines[method_start:inference_start] + lines[science_start:]
    release = lines[release_start:toc]

    def relabel_section(parts: list[str], old: int, new: int) -> list[str]:
        pattern = re.compile(rf"^(#{{2,3}}) {old}(\.\d+)?\. (.*)$")
        result = []
        for line in parts:
            match = pattern.match(line)
            if match:
                sub = match.group(2) or ""
                line = f"{match.group(1)} {new}{sub}. {match.group(3)}"
            result.append(line)
        return result

    quantity = relabel_section(quantity, 9, 7)
    overall = relabel_section(overall, 8, 9)
    release = ["## 11. Release readiness" if x == "## Release readiness" else x
               for x in release]

    def nest_section(parts: list[str]) -> list[str]:
        nested = []
        for line in parts:
            if line.startswith("### "):
                line = "#" + line
            elif line.startswith("## "):
                line = "#" + line
            nested.append(line)
        return nested

    return (front
            + structural
            + ["## Part I — Trade-Quantity Validation", ""]
            + nest_section(quantity)
            + ["## Part II — Trade-Value Validation", ""]
            + nest_section(value)
            + overall
            + release)


def _release_readiness_summary(decision: pd.Series) -> list[str]:
    """Summarize the actual gate checks without inventing success statuses.

    Every required Boolean check must exist in the release artifact. The gate
    owns the decisions; reporting only groups and renders their results.
    """
    groups = (
        ("Structural integrity", "Input and structural audit", (
            "prepared_input_exists",
            "structural_audit_exists",
            "structural_audit_passed",
        )),
        ("Quantity model", "Model evidence and prediction coverage", (
            "selected_model_exists",
            "inference_exists",
            "model_evidence_valid",
            "eligible_prediction_coverage_complete",
        )),
        ("Value model", "Selection, fitting and inference", (
            "value_selected_model_exists",
            "value_fitted_model_exists",
            "value_model_evidence_valid",
            "value_production_fit_valid",
            "value_production_bundle_available",
            "value_eligible_prediction_coverage_complete",
            "value_model_identity_valid",
            "value_prediction_residuals_valid",
        )),
        ("Plausibility calibration", "Value calibration evidence", (
            "value_calibration_exists",
            "value_calibration_evidence_valid",
        )),
        ("Deviation scores", "Population and continuous-score integrity", (
            "deviation_score_exists",
            "deviation_score_population_preserved",
            "quantity_deviation_score_valid",
            "value_deviation_score_valid",
        )),
        ("Data preservation", "Original bilateral data and provenance", (
            "population_preserved",
            "monetary_values_preserved",
            "quantity_candidate_preserved",
            "imputation_provenance_preserved",
        )),
        ("Cross-variable consistency", "Inference audit verification", (
            "inference_audit_exists",
            "inference_audit_passed",
            "value_inference_audit_valid",
        )),
    )
    required = [key for _, _, keys in groups for key in keys]
    missing = [key for key in required if key not in decision.index]
    if missing:
        raise RuntimeError(
            "Release-readiness artifact does not contain the current mandatory "
            "checks (rerun the updated release gate): " + ", ".join(missing)
        )

    def strict_bool(key: str) -> bool:
        value = decision[key]
        if pd.isna(value) or not isinstance(value, (bool, np.bool_)):
            raise RuntimeError(f"Release-readiness check {key!r} is not Boolean: {value!r}")
        return bool(value)

    table = pd.DataFrame([
        {
            "Validation area": area,
            "Verification performed": description,
            "Checks": f"{sum(strict_bool(k) for k in keys)}/{len(keys)}",
            "Status": "PASS" if all(strict_bool(k) for k in keys) else "FAIL",
        }
        for area, description, keys in groups
    ])
    gate_ready = strict_bool("ready_for_release")
    all_checks_pass = all(strict_bool(k) for k in required)
    if gate_ready != all_checks_pass:
        # The gate can include new checks that reporting has not yet grouped.
        # Never misstate the gate decision on the basis of our presentation subset.
        if gate_ready:
            raise RuntimeError("Release gate passed but the displayed checks do not all pass")
    result = [
        "The release gate verifies the following mandatory evidence before "
        "declaring the Validation artifacts ready for release:",
        "",
        _markdown_table(table),
        "",
        f"**Final decision: {'READY FOR RELEASE' if gate_ready else 'NOT READY FOR RELEASE'}**",
        "",
        "This decision verifies technical integrity, model evidence, coverage, "
        "and plausibility processing; it does not certify that every observed "
        "quantity or value is economically correct or authorize automatic correction.",
    ]
    return result


def valid_output(path: Path) -> bool:
    """Return True when an existing output appears usable."""

    return path.is_file() and path.stat().st_size > 0


def _format_integer(value: float | int | None) -> str:
    """Format an integer-like value for the report."""

    if value is None or pd.isna(value):
        return "NA"

    return f"{int(round(float(value))):,}"


def _format_percent(
    value: float | None,
    *,
    digits: int = 2,
) -> str:
    """Format a fractional share as a percentage."""

    if value is None or pd.isna(value):
        return "NA"

    return f"{100.0 * float(value):.{digits}f}%"



def _prediction_fit_metrics(
    con: duckdb.DuckDBPyConnection,
    view_name: str,
) -> dict[str, float]:
    """Full-population metrics; plotting samples never enter metric estimates."""
    row = con.execute(f"""
        SELECT COUNT(*) AS n,
               AVG(ABS(LN(observed / predicted))) AS mae_log,
               AVG(POWER(LN(observed / predicted), 2)) AS mse_log,
               VAR_POP(LN(observed)) AS variance_log,
               AVG(POWER(observed - predicted, 2)) AS mse_native,
               VAR_POP(observed) AS variance_native,
               AVG(CASE WHEN ABS(LN(observed / predicted)) <= LN(2.0)
                   THEN 1.0 ELSE 0.0 END) AS within_2x
        FROM {view_name}
    """).fetchone()
    n, mae, mse_log, var_log, mse_native, var_native, within = row
    if not n:
        raise RuntimeError(f"No assessable observations in {view_name}")
    return {
        "n": int(n), "mae_log": float(mae),
        "r2_log": float(1 - mse_log / var_log) if var_log and var_log > 0 else float("nan"),
        "r2_native": float(1 - mse_native / var_native) if var_native and var_native > 0 else float("nan"),
        "within_2x": float(within),
    }


def _draw_prediction_hexbin(
    ax, points: pd.DataFrame, *, title: str, stats: dict[str, float],
    unit: str, include_multiplicative_guides: bool = True,
):
    """Observed vs predicted, using log axes and only valid positive pairs."""
    x = points["predicted"].to_numpy(dtype=float)
    y = points["observed"].to_numpy(dtype=float)
    if not len(x):
        raise RuntimeError(f"No plotting observations for {title}")
    lower = max(min(float(x.min()), float(y.min())) / 1.25, 1e-12)
    upper = max(float(x.max()), float(y.max())) * 1.25
    hb = ax.hexbin(x, y, xscale="log", yscale="log", gridsize=58,
                   mincnt=1, cmap="viridis", norm=matplotlib.colors.LogNorm())
    ax.plot([lower, upper], [lower, upper], "--", color="crimson", linewidth=1.2)
    if include_multiplicative_guides:
        for factor in (2.0,):
            ax.plot([lower, upper], [lower * factor, upper * factor],
                    ":", color="grey", linewidth=0.8)
            ax.plot([lower, upper], [lower / factor, upper / factor],
                    ":", color="grey", linewidth=0.8)
    ax.set_xlim(lower, upper)
    ax.set_ylim(lower, upper)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel(f"Predicted ({unit})")
    ax.set_ylabel(f"Observed ({unit})")
    ax.set_title(title)
    ax.text(0.035, 0.97,
            f"n = {stats['n']:,}\nMAE(log) = {stats['mae_log']:.3f}\n"
            f"R²(log) = {stats['r2_log']:.3f}\n"
            f"R²({unit}) = {stats['r2_native']:.3f}\n"
            f"Within 2× = {stats['within_2x']:.1%}",
            transform=ax.transAxes, ha="left", va="top", fontsize=8,
            bbox={"facecolor": "white", "alpha": 0.9, "edgecolor": "none"})
    return hb


def _plot_heldout_quantity_by_year(
    *, predictions_path: Path, selected_model_name: str,
    output_path: Path, threads: int,
) -> None:
    """Held-out quantity performance for the selected model by available year."""
    with duckdb.connect() as con:
        con.execute(f"SET threads = {int(threads)}")
        columns = {row[0] for row in con.execute(
            "DESCRIBE SELECT * FROM read_parquet(?)", [str(predictions_path)]
        ).fetchall()}
        required = {"held_out_year", "model_name", "target_quantity_kg", "prediction_quantity_kg"}
        if required - columns:
            raise RuntimeError("Quantity held-out predictions missing: " + ", ".join(sorted(required-columns)))
        con.execute(f"""
            CREATE TEMP VIEW quantity_heldout_fit AS
            SELECT CAST(held_out_year AS INTEGER) AS year,
                   CAST(target_quantity_kg AS DOUBLE) AS observed,
                   CAST(prediction_quantity_kg AS DOUBLE) AS predicted
            FROM read_parquet({sql_literal(predictions_path)})
            WHERE model_name = {sql_literal(selected_model_name)}
              AND isfinite(target_quantity_kg) AND target_quantity_kg > 0
              AND isfinite(prediction_quantity_kg) AND prediction_quantity_kg > 0
        """)
        years = [r[0] for r in con.execute(
            "SELECT DISTINCT year FROM quantity_heldout_fit WHERE year IS NOT NULL ORDER BY year"
        ).fetchall()]
        if not years:
            raise RuntimeError("No valid selected-model held-out quantity predictions")
        ncols = 2
        nrows = math.ceil(len(years)/ncols)
        fig, axes = plt.subplots(nrows, ncols, figsize=(13, 5.6*nrows), squeeze=False)
        for ax, year in zip(axes.flat, years):
            con.execute(f"CREATE OR REPLACE TEMP VIEW current_heldout_year AS "
                        f"SELECT observed, predicted FROM quantity_heldout_fit WHERE year = {int(year)}")
            stats = _prediction_fit_metrics(con, "current_heldout_year")
            points = con.execute(
                "SELECT * FROM current_heldout_year USING SAMPLE 18000 ROWS (reservoir)"
            ).fetchdf()
            hb = _draw_prediction_hexbin(ax, points, title=str(year), stats=stats, unit="kg")
            fig.colorbar(hb, ax=ax, label="Sample bin count", fraction=0.046, pad=0.03)
        for ax in list(axes.flat)[len(years):]:
            ax.set_visible(False)
        fig.suptitle("Selected quantity model — held-out observed vs predicted", fontsize=14)
        fig.tight_layout()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=180, bbox_inches="tight")
        plt.close(fig)


def _plot_heldout_value_selection(
    *, predictions_path: Path, selected_model_name: str,
    output_path: Path, threads: int,
) -> None:
    """Independent value-selection holdout, never the calibration partition."""
    with duckdb.connect() as con:
        con.execute(f"SET threads = {int(threads)}")
        columns = {row[0] for row in con.execute(
            "DESCRIBE SELECT * FROM read_parquet(?)", [str(predictions_path)]
        ).fetchall()}
        required = {"model_name", "year", "holdout_use", "observed_value_constant_usd", "predicted_value_constant_usd"}
        if required - columns:
            raise RuntimeError("Value held-out predictions missing: " + ", ".join(sorted(required-columns)))
        con.execute(f"""
            CREATE TEMP VIEW value_selection_fit AS
            SELECT CAST(observed_value_constant_usd AS DOUBLE) AS observed,
                   CAST(predicted_value_constant_usd AS DOUBLE) AS predicted
            FROM read_parquet({sql_literal(predictions_path)})
            WHERE model_name = {sql_literal(selected_model_name)}
              AND holdout_use = 'selection'
              AND isfinite(observed_value_constant_usd) AND observed_value_constant_usd > 0
              AND isfinite(predicted_value_constant_usd) AND predicted_value_constant_usd > 0
        """)
        stats = _prediction_fit_metrics(con, "value_selection_fit")
        points = con.execute(
            "SELECT * FROM value_selection_fit USING SAMPLE 35000 ROWS (reservoir)"
        ).fetchdf()
        fig, ax = plt.subplots(figsize=(8, 7))
        hb = _draw_prediction_hexbin(ax, points, title="Value-model selection holdout",
                                     stats=stats, unit="constant USD")
        fig.colorbar(hb, ax=ax, label="Sample bin count")
        fig.tight_layout()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=180, bbox_inches="tight")
        plt.close(fig)


def _plot_quantity_band_sensitivity(
    *,
    inference_path: Path,
    output_path: Path,
    threads: int,
    display_factor: float = 3.0,
) -> pd.DataFrame:
    """Production quantity fit and multiplicative-band sensitivity."""

    factors = (2.0, 3.0, 5.0, 10.0)

    if display_factor not in factors:
        raise ValueError(
            f"display_factor must be one of {factors}"
        )

    con = duckdb.connect()

    try:
        con.execute(f"SET threads = {int(threads)}")

        path_sql = sql_literal(inference_path)

        con.execute(f"""
            CREATE TEMP VIEW quantity_inference_fit AS
            SELECT
                model_prediction_log_quantity
                    + quantity_log_residual AS observed_log,
                model_prediction_log_quantity AS predicted_log
            FROM read_parquet({path_sql})
            WHERE observed_quantity_valid_for_log IS TRUE
              AND model_prediction_available IS TRUE
              AND model_prediction_quantity_kg > 0
              AND isfinite(model_prediction_log_quantity)
              AND isfinite(quantity_log_residual)
        """)


        # Robust residual scale from the complete inference population.
        median_residual = con.execute("""
            SELECT MEDIAN(observed_log - predicted_log)
            FROM quantity_inference_fit
        """).fetchone()[0]

        residual_mad = con.execute(f"""
            SELECT MEDIAN(
                ABS(
                    observed_log - predicted_log
                    - {float(median_residual)}
                )
            )
            FROM quantity_inference_fit
        """).fetchone()[0]

        residual_mad = float(residual_mad)

        if not math.isfinite(residual_mad) or residual_mad <= 0:
            raise RuntimeError("Cannot calculate a positive residual MAD.")

        # if not math.isfinite(robust_sigma) or robust_sigma <= 0:
        #     raise RuntimeError(
        #         "Cannot calculate a positive robust residual scale."
        #     )

        # ----------------------------------------------------------
        # Full-population statistics and threshold sensitivity
        # ----------------------------------------------------------

        results = []

        for factor in (float("inf"), *factors):

            condition = (
                "TRUE"
                if math.isinf(factor)
                else (
                    "ABS(observed_log - predicted_log) "
                    f"<= LN({factor})"
                )
            )

            row = con.execute(f"""
                WITH retained AS (
                    SELECT
                        EXP(observed_log) AS observed,
                        EXP(predicted_log) AS predicted
                    FROM quantity_inference_fit
                    WHERE {condition}
                )
                SELECT
                    COUNT(*) AS n,
                    AVG(observed) AS mean_y,
                    SUM(POWER(observed, 2)) AS sum_y2,
                    SUM(POWER(observed - predicted, 2)) AS sse
                FROM retained
            """).fetchone()

            n, mean_y, sum_y2, sse = row

            if not n:
                raise RuntimeError(
                    "No production observations available "
                    f"for multiplicative factor {factor}"
                )

            sst = sum_y2 - n * mean_y * mean_y

            r2 = (
                1.0 - sse / sst
                if sst > 0
                else float("nan")
            )

            results.append({
                "factor": factor,
                "n": int(n),
                "r2": float(r2),
            })

        summary = pd.DataFrame(results)

        total = int(summary.iloc[0]["n"])

        summary["share_retained"] = (
            summary["n"] / total
        )

        summary["share_excluded"] = (
            1.0 - summary["share_retained"]
        )

        summary["log_cutoff"] = summary["factor"].map(
            lambda f: math.log(f) if math.isfinite(f) else float("nan")
        )

        summary["mad_equivalent"] = (
            summary["log_cutoff"] / residual_mad
        )


        # ----------------------------------------------------------
        # Sample only for plotting.
        # All statistics above use the complete population.
        # ----------------------------------------------------------

        points = con.execute("""
            SELECT
                observed_log,
                predicted_log
            FROM quantity_inference_fit
            USING SAMPLE 50000 ROWS (reservoir)
        """).fetchdf()

    finally:
        con.close()

    if points.empty:
        raise RuntimeError(
            "No production quantity pairs available for plotting."
        )

    # --------------------------------------------------------------
    # Convert natural logarithms to log10 for readable axes
    # --------------------------------------------------------------

    observed_log = points[
        "observed_log"
    ].to_numpy(dtype=float)

    predicted_log = points[
        "predicted_log"
    ].to_numpy(dtype=float)

    x = np.exp(predicted_log)
    y = np.exp(observed_log)

    all_r2 = float(
        summary.iloc[0]["r2"]
    )

    selected = summary.loc[
        summary["factor"].eq(display_factor)
    ].iloc[0]

    # Identical axis limits for fair visual comparison.
    lower = min(float(x.min()), float(y.min()))
    upper = max(float(x.max()), float(y.max()))

    # --------------------------------------------------------------
    # Plot: complete population versus selected disagreement band
    # --------------------------------------------------------------

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(13, 5.5)
    )

    mask = (
        np.abs(observed_log - predicted_log)
        <= math.log(display_factor)
    )

    panels = (
        (
            axes[0],
            np.ones(len(points), dtype=bool),
            "Full production-inference population",
            all_r2,
        ),
        (
            axes[1],
            mask,
            f"Within {display_factor:g}× disagreement",
            float(selected["r2"]),
        ),
    )

    hexbins = []
    for ax, keep, title, r2 in panels:

        hb = ax.hexbin(
            x[keep],
            y[keep],
            xscale="log",
            yscale="log",
            gridsize=55,
            mincnt=1,
            cmap="viridis",
            norm=matplotlib.colors.LogNorm(),
        )
        hexbins.append(hb)

        ax.plot(
            [lower, upper],
            [lower, upper],
            "r--",
            linewidth=1.5,
            label="1:1 reference",
        )

        ax.set_xlim(lower, upper)
        ax.set_ylim(lower, upper)

        ax.set_aspect(
            "equal",
            adjustable="box"
        )

        ax.set_title(title)
        ax.set_xscale("log")
        ax.set_yscale("log")

        ax.set_xlabel("Predicted quantity (kg)")
        ax.set_ylabel("Observed quantity (kg)")

        ax.text(
            0.04,
            0.96,
            f"R² = {r2:.4f}",
            transform=ax.transAxes,
            va="top",
            bbox=dict(
                facecolor="white",
                alpha=0.9,
            ),
        )

        ax.grid(alpha=0.2)

    # Same density normalization on both panels, for a fair comparison.
    max_count = max(float(hb.get_array().max()) for hb in hexbins)
    common_norm = matplotlib.colors.LogNorm(vmin=1, vmax=max(1.001, max_count))
    for hb in hexbins:
        hb.set_norm(common_norm)
    fig.colorbar(hexbins[0], ax=list(axes), label="Sample bin count", fraction=0.035, pad=0.035)
    fig.subplots_adjust(wspace=0.32, right=0.87)

    output_path = Path(output_path)
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    fig.savefig(
        output_path,
        dpi=180,
        bbox_inches="tight",
    )

    plt.close(fig)

    return summary



def _plot_oof_residual_quantiles(
    *,
    diagnostics: pd.DataFrame,
    output_path: Path,
) -> None:
    """Plot absolute OOF log-error quantiles for candidate models."""

    frame = _require_diagnostic_scope(
        diagnostics,
        "model_oof_residual_distribution",
    ).copy()

    frame = frame.loc[
        frame["variable"].eq("absolute_log_error")
    ].copy()

    frame["quantile"] = pd.to_numeric(
        frame["quantile"], errors="coerce"
    )
    frame["value"] = pd.to_numeric(
        frame["value"], errors="coerce"
    )

    frame = frame.dropna(
        subset=["model_name", "quantile", "value"]
    )

    if frame.empty:
        raise RuntimeError(
            "OOF absolute log-error quantiles are unavailable."
        )

    fig, ax = plt.subplots(figsize=(10, 6))

    for model_name, group in frame.groupby("model_name"):
        group = group.sort_values("quantile")

        ax.plot(
            100.0 * group["quantile"],
            group["value"],
            marker="o",
            label=_model_plot_label(str(model_name)),
        )

    ax.set_title("Out-of-fold absolute log-error distribution")
    ax.set_xlabel("Quantile (%)")
    ax.set_ylabel("Absolute log error")
    ax.set_xticks(
        sorted(100.0 * frame["quantile"].unique())
    )
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    ax.legend()
    fig.tight_layout()

    fig.savefig(
        output_path,
        dpi=180,
        bbox_inches="tight",
    )
    plt.close(fig)



def _plot_inference_residual_quantiles(
    *,
    diagnostics: pd.DataFrame,
    output_path: Path,
) -> None:
    """Plot signed and absolute production-inference residual quantiles."""

    frame = _require_diagnostic_scope(
        diagnostics,
        "inference_residual_distribution",
    ).copy()

    frame["quantile"] = pd.to_numeric(
        frame["quantile"],
        errors="coerce",
    )

    frame["value"] = pd.to_numeric(
        frame["value"],
        errors="coerce",
    )

    frame = frame.dropna(
        subset=[
            "quantile",
            "value",
            "variable",
        ]
    )

    signed = frame[
        frame["variable"].eq(
            "signed_log_residual"
        )
    ].sort_values(
        "quantile"
    )

    absolute = frame[
        frame["variable"].eq(
            "absolute_log_residual"
        )
    ].sort_values(
        "quantile"
    )

    if signed.empty or absolute.empty:
        raise RuntimeError(
            "Inference residual-quantile diagnostics are incomplete."
        )

    figure, axis = plt.subplots(
        figsize=(10, 6)
    )

    axis.plot(
        100.0 * signed["quantile"],
        signed["value"],
        marker="o",
       label=r"Signed residual $r_i$"
    )

    axis.plot(
        100.0 * absolute["quantile"],
        absolute["value"],
        marker="o",
        label=r"Absolute residual $|r_i|$"    
        )

    axis.axhline(
        0.0,
        linestyle="--",
        linewidth=1.0,
    )

    axis.set_title(
        "Observed trade quantity versus model prediction"
    )

    axis.set_xlabel(
        "Residual quantile (%)"
    )

    axis.set_ylabel(
        "Log residual"
    )

    axis.set_xticks(
        [
            100.0 * float(value)
            for value in sorted(
                frame[
                    "quantile"
                ].dropna().unique()
            )
        ]
    )

    axis.grid(
        axis="y",
        linestyle="--",
        alpha=0.5,
    )

    axis.set_axisbelow(
        True
    )

    axis.legend()

    figure.tight_layout()

    figure.savefig(
        output_path,
        dpi=180,
        bbox_inches="tight",
    )

    plt.close(
        figure
    )


def _plot_inference_product_bias(
    *,
    product_metrics: pd.DataFrame,
    output_path: Path,
) -> None:
    """Show systematic quantity discrepancy by HS6, with sample size."""
    data = product_metrics.dropna(
        subset=["median_signed", "n_rows"]
    ).copy()
    data = data[data["n_rows"] >= 30].copy()
    data["abs_bias"] = data["median_signed"].abs()
    data = data.nlargest(20, "abs_bias").sort_values("median_signed")

    if data.empty:
        raise RuntimeError("No HS6 groups meet the plotting support threshold.")

    fig, ax = plt.subplots(figsize=(10, 7))
    labels = [
        f"{row.target_cmd} (n={int(row.n_rows):,})"
        for row in data.itertuples(index=False)
    ]
    ax.barh(labels, data["median_signed"])
    ax.axvline(0, color="black", linewidth=1)
    ax.set_xlabel("Median log(observed kg / predicted kg)")
    ax.set_title("Largest systematic HS6 quantity discrepancies (n ≥ 30)")
    ax.grid(axis="x", alpha=0.25)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _plot_inference_residual_by_year(
    *,
    diagnostics: pd.DataFrame,
    output_path: Path,
) -> None:
    """Plot production-inference residual magnitude by year."""

    frame = _require_diagnostic_scope(
        diagnostics,
        "inference_residual_by_year",
    ).copy()

    frame["year"] = pd.to_numeric(
        frame["year"],
        errors="coerce",
    )

    frame["value"] = pd.to_numeric(
        frame["value"],
        errors="coerce",
    )

    frame = frame.dropna(
        subset=[
            "year",
            "value",
            "variable",
        ]
    )

    mean_frame = frame[
        frame["variable"].eq(
            "mean_absolute_log_residual"
        )
    ].sort_values(
        "year"
    )

    median_frame = frame[
        frame["variable"].eq(
            "median_absolute_log_residual"
        )
    ].sort_values(
        "year"
    )

    if mean_frame.empty or median_frame.empty:
        raise RuntimeError(
            "Inference residual-by-year diagnostics are incomplete."
        )

    figure, axis = plt.subplots(
        figsize=(10, 5.5)
    )

    axis.plot(
        mean_frame["year"],
        mean_frame["value"],
        marker="o",
        label=r"Mean $|r_i|$",
    )

    axis.plot(
        median_frame["year"],
        median_frame["value"],
        marker="o",
        label=r"Median $|r_i|$",
    )

    axis.set_title(
        "Observed trade quantity versus model prediction by year"
    )

    axis.set_xlabel(
        "Year"
    )

    axis.set_ylabel(
        "Absolute log residual"
    )

    axis.set_xticks(
        sorted(
            frame[
                "year"
            ]
            .dropna()
            .astype(int)
            .unique()
        )
    )

    axis.grid(
        axis="y",
        linestyle="--",
        alpha=0.5,
    )

    axis.set_axisbelow(
        True
    )

    axis.legend()

    figure.tight_layout()

    figure.savefig(
        output_path,
        dpi=180,
        bbox_inches="tight",
    )

    plt.close(
        figure
    )


def _plot_weighted_ensemble_curves(
    *,
    diagnostics: pd.DataFrame,
    output_path: Path,
) -> Path | None:

    curve = diagnostics.loc[
        diagnostics["scope"]
        == "model_weighted_ensemble_curve"
    ].copy()

    if curve.empty:
        return None

    curve = curve.loc[
        curve["variable"] == "mae_log"
    ].copy()

    if curve.empty:
        return None

    curve["weight"] = pd.to_numeric(
        curve["weight"],
        errors="coerce",
    )

    curve["value"] = pd.to_numeric(
        curve["value"],
        errors="coerce",
    )

    curve = curve.dropna(
        subset=["weight", "value"]
    )

    if curve.empty:
        return None

    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(
        figsize=(9, 5.5)
    )

    for (
        model_name,
        candidate,
    ), group in curve.groupby(
        ["model_name", "candidate"],
        sort=True,
    ):
        group = group.sort_values(
            "weight"
        )

        label = (
            f"{_model_plot_label(model_name)} + "
            f"{_model_plot_label(candidate)}"
        )

        ax.plot(
            group["weight"].to_numpy(dtype=float),
            group["value"].to_numpy(dtype=float),
            marker="o",
            label=label,
        )

    ax.set_xlabel(
        "Weight on Model A"
    )
    ax.set_ylabel(
        "Out-of-fold MAE (log scale)"
    )
    ax.set_title(
        "Weighted ensemble performance curves"
    )
    ax.grid(
        True,
        alpha=0.3,
    )
    ax.legend(
        loc="best",
        fontsize=8,
    )

    fig.tight_layout()
    fig.savefig(
        output_path,
        dpi=150,
        bbox_inches="tight",
    )
    plt.close(fig)

    return output_path

def _plot_reference_window_comparison(
    *,
    diagnostics: pd.DataFrame,
    output_path: Path,
) -> None:
    frame = _require_diagnostic_scope(
        diagnostics,
        "reference_window_summary",
    )

    frame = frame[
        frame["variable"].eq("groups_with_support")
    ].copy()

    order = ["0_0", "1_0", "2_0"]

    frame["order"] = frame["criterion"].map(
        {value: index for index, value in enumerate(order)}
    )
    frame = frame.sort_values("order")

    figure, axis = plt.subplots(figsize=(9, 5.5))

    x = range(len(frame))

    bars = axis.bar(
        x,
        100.0 * pd.to_numeric(
            frame["share_of_parent"],
            errors="coerce",
        ),
    )

    axis.set_xticks(list(x))
    axis.set_xticklabels(
        frame["criterion"].astype(str)
    )

    axis.bar_label(
        bars,
        labels=[
            _format_percent(value)
            for value in frame["share_of_parent"]
        ],
        padding=3,
        fontsize=8,
    )

    axis.set_title(
        "HS × year reference support by temporal window"
    )
    axis.set_xlabel("Reference window")
    axis.set_ylabel(
        "HS × year groups meeting support threshold (%)"
    )
    axis.set_ylim(0, 100)
    axis.grid(
        axis="y",
        linestyle="--",
        alpha=0.5,
    )
    axis.set_axisbelow(True)

    figure.tight_layout()
    figure.savefig(
        output_path,
        dpi=180,
        bbox_inches="tight",
    )
    plt.close(figure)

def _format_number(
    value: float | int | None,
    *,
    digits: int = 4,
) -> str:
    """Format a general numeric value."""

    if value is None or pd.isna(value):
        return "NA"

    return f"{float(value):,.{digits}f}"

def _model_definition(value:str) -> str:
    """Return a readable model definition for the report."""
    
    definitions = {
        "ridge": "Ridge regression",
        "mlp": "Multi-layer perceptron",
        "extra_trees": "Extra Trees",
        "random_forest": "Random Forest",
        "histogram_gradient_boosting": "Histogram Gradient Boosting",
        "emb_mlp_bs4096_lr0p001": (
            "Embedding MLP, batch size 4096, learning rate 0.001"
        ),
        "emb_mlp_bs8192_lr0p001": (
            "Embedding MLP, batch size 8192, learning rate 0.001"
        ),
        "emb_mlp_bs16384_lr0p001": (
            "Embedding MLP, batch size 16384, learning rate 0.001"
        ),
    }

    return definitions.get(str(value), str(value))

def _model_plot_label(value: str) -> str:
    """Return compact model labels for Validation figures."""

    labels = {
        "emb_mlp_bs4096_lr0p001": "Emb MLP 4096",
        "emb_mlp_bs8192_lr0p001": "Emb MLP 8192",
        "emb_mlp_bs16384_lr0p001": "Emb MLP 16384",
        "extra_trees": "Extra Trees",
        "random_forest": "Random Forest",
        "histogram_gradient_boosting": "HGB",
        "mlp": "MLP",
        "ridge": "Ridge",
    }

    return labels.get(
        str(value),
        str(value),
    )

def _model_plot_marker(
    model_name: str,
) -> str:
    """Return a distinct marker per model."""

    markers = {
        "ridge": "X",
        "mlp": "P",
        "extra_trees": "s",
        "random_forest": "D",
        "histogram_gradient_boosting": "^",
        "emb_mlp_bs4096_lr0p001": "o",
        "emb_mlp_bs8192_lr0p001": "v",
        "emb_mlp_bs16384_lr0p001": "*",
    }

    return markers.get(
        model_name,
        "o",
    )

def _markdown_table(
    dataframe: pd.DataFrame,
    *,
    index: bool = False,
) -> str:
    """Convert a DataFrame to Markdown."""

    if dataframe.empty:
        return "_No rows available._"

    return dataframe.to_markdown(
        index=index,
        floatfmt=".4f",
    )


def _metric_summary(
    diagnostics: pd.DataFrame,
    scope: str,
    group_column: str,
) -> pd.DataFrame:
    frame = _require_diagnostic_scope(diagnostics, scope)
    values = frame.pivot_table(
        index=group_column,
        columns="variable",
        values="value",
        aggfunc="first",
    ).reset_index()
    counts = frame.drop_duplicates(group_column)[[group_column, "n_rows"]]
    return values.merge(counts, on=group_column, validate="one_to_one")



def _scope_frame(
    diagnostics: pd.DataFrame,
    scope: str,
) -> pd.DataFrame:
    """Return one Validation diagnostic scope."""

    return diagnostics[
        diagnostics["scope"].eq(scope)
    ].copy()

def _deviation_score_summary(
    diagnostics: pd.DataFrame,
    label: str,
) -> pd.DataFrame:
    """Summarize continuous quantity or value deviation scores."""

    frame = _require_diagnostic_scope(
        diagnostics, f"{label}_deviation_score"
    )

    population = frame.loc[
        frame["criterion"].eq("scored_population")
    ]

    distribution = frame.loc[
        frame["criterion"].eq("score_distribution")
    ]

    if population.empty or distribution.empty:
        raise RuntimeError(
            f"Incomplete {label} deviation-score diagnostics"
        )

    values = dict(zip(distribution["variable"], distribution["value"]))
    row = population.iloc[0]

    return pd.DataFrame({
        "Metric": [
            "Scored observations",
            "Scored share",
            "Mean score",
            "Median score",
            "90th percentile",
            "95th percentile",
        ],
        "Value": [
            _format_integer(row["n_rows"]),
            _format_percent(row["share_of_all"]),
            _format_number(values.get("mean")),
            _format_number(values.get("median")),
            _format_number(values.get("p90")),
            _format_number(values.get("p95")),
        ],
    })

def _plot_model_residual_correlation(
    *,
    diagnostics: pd.DataFrame,
    output_path: Path,
) -> None:
    """Plot pairwise out-of-fold residual correlations."""

    frame = _require_diagnostic_scope(
        diagnostics,
        "model_residual_correlation",
    ).copy()

    frame = frame[
        frame["variable"].eq(
            "residual_correlation"
        )
    ].copy()

    if frame.empty:
        raise RuntimeError(
            "Model residual-correlation diagnostics are unavailable."
        )

    frame["value"] = pd.to_numeric(
        frame["value"],
        errors="coerce",
    )

    frame = frame.dropna(
        subset=[
            "model_name",
            "candidate",
            "value",
        ]
    )

    model_names = sorted(
        set(
            frame["model_name"].astype(str)
        )
        | set(
            frame["candidate"].astype(str)
        )
    )

    matrix = pd.DataFrame(
        1.0,
        index=model_names,
        columns=model_names,
        dtype=float,
    )

    for row in frame.itertuples(
        index=False
    ):
        model_a = str(
            row.model_name
        )
        model_b = str(
            row.candidate
        )
        correlation = float(
            row.value
        )

        matrix.loc[
            model_a,
            model_b,
        ] = correlation

        matrix.loc[
            model_b,
            model_a,
        ] = correlation

    labels = [
        _model_plot_label(
            model_name
        )
        for model_name in model_names
    ]

    figure, axis = plt.subplots(
        figsize=(9, 7)
    )

    image = axis.imshow(
        matrix.to_numpy(),
        vmin=0.0,
        vmax=1.0,
        aspect="auto",
    )

    axis.set_xticks(
        range(
            len(model_names)
        )
    )
    axis.set_yticks(
        range(
            len(model_names)
        )
    )

    axis.set_xticklabels(
        labels,
        rotation=45,
        ha="right",
    )

    axis.set_yticklabels(
        labels
    )

    for row_index in range(
        len(model_names)
    ):
        for column_index in range(
            len(model_names)
        ):
            axis.text(
                column_index,
                row_index,
                (
                    f"{matrix.iloc[row_index, column_index]:.2f}"
                ),
                ha="center",
                va="center",
                fontsize=8,
            )

    axis.set_title(
        "Correlation of out-of-fold model residuals"
    )

    colorbar = figure.colorbar(
        image,
        ax=axis,
    )

    colorbar.set_label(
        "Pearson residual correlation"
    )

    figure.tight_layout()

    figure.savefig(
        output_path,
        dpi=180,
        bbox_inches="tight",
    )

    plt.close(
        figure
    )

def _plot_model_ensemble_pair_diagnostic(
    *,
    diagnostics: pd.DataFrame,
    output_path: Path,
) -> None:
    """
    Plot ensemble-pair quality against residual diversity.

    Lower MAE and lower residual correlation are preferable.

    All candidate pairs are shown for context, while Pareto-efficient
    pairs are emphasized. Cross-family Pareto pairs are labelled;
    embedding-versus-embedding Pareto pairs remain visible but unlabelled.
    """

    frame = _require_diagnostic_scope(
        diagnostics,
        "model_ensemble_pair_diagnostic",
    ).copy()

    pivot = (
        frame.pivot_table(
            index=[
                "model_name",
                "candidate",
            ],
            columns="variable",
            values="value",
            aggfunc="first",
        )
        .reset_index()
    )

    required = {
        "residual_correlation",
        "mean_pair_mae_log",
    }

    missing = (
        required
        - set(
            pivot.columns
        )
    )

    if missing:
        raise RuntimeError(
            "Ensemble-pair diagnostics are missing: "
            + ", ".join(
                sorted(
                    missing
                )
            )
        )

    pivot["residual_correlation"] = pd.to_numeric(
        pivot[
            "residual_correlation"
        ],
        errors="coerce",
    )

    pivot["mean_pair_mae_log"] = pd.to_numeric(
        pivot[
            "mean_pair_mae_log"
        ],
        errors="coerce",
    )

    pivot = pivot.dropna(
        subset=[
            "residual_correlation",
            "mean_pair_mae_log",
        ]
    ).copy()

    # --------------------------------------------------------------
    # Identify Pareto-efficient pairs
    # --------------------------------------------------------------
    #
    # Both axes are minimized:
    #
    #   x: residual correlation
    #   y: mean standalone MAE
    #
    # After sorting from lowest residual correlation upward,
    # a pair enters the Pareto frontier only when it improves
    # upon the best mean MAE encountered so far.
    # --------------------------------------------------------------

    ordered = pivot.sort_values(
        [
            "residual_correlation",
            "mean_pair_mae_log",
        ],
        ascending=[
            True,
            True,
        ],
    ).copy()

    pareto_indices = []
    best_mae_so_far = math.inf

    for row in ordered.itertuples():

        mae = float(
            row.mean_pair_mae_log
        )

        if mae < best_mae_so_far:

            pareto_indices.append(
                row.Index
            )

            best_mae_so_far = mae

    pivot["pareto"] = (
        pivot.index.isin(
            pareto_indices
        )
    )

    background = pivot[
        ~pivot["pareto"]
    ].copy()

    frontier = (
        pivot[
            pivot["pareto"]
        ]
        .sort_values(
            "residual_correlation"
        )
        .copy()
    )

    # --------------------------------------------------------------
    # Figure
    # --------------------------------------------------------------

    figure, axis = plt.subplots(
        figsize=(10, 6.5)
    )

    # Dominated pairs remain visible as context.
    axis.scatter(
        background[
            "residual_correlation"
        ],
        background[
            "mean_pair_mae_log"
        ],
        alpha=0.35,
        s=45,
        label="Other candidate pairs",
    )

    # Pareto-efficient pairs are emphasized.
    axis.scatter(
        frontier[
            "residual_correlation"
        ],
        frontier[
            "mean_pair_mae_log"
        ],
        s=75,
        label="Pareto-efficient pairs",
    )

    # --------------------------------------------------------------
    # Connect Pareto-efficient pairs
    # --------------------------------------------------------------

    axis.plot(
        frontier[
            "residual_correlation"
        ],
        frontier[
            "mean_pair_mae_log"
        ],
        linestyle="--",
        linewidth=1.2,
        alpha=0.7,
    )

    # --------------------------------------------------------------
    # Label only cross-family Pareto pairs
    # --------------------------------------------------------------

    embedding_models = {
        "emb_mlp_bs4096_lr0p001",
        "emb_mlp_bs8192_lr0p001",
        "emb_mlp_bs16384_lr0p001",
    }

    frontier_to_label = frontier[
        ~(
            frontier["model_name"].isin(
                embedding_models
            )
            &
            frontier["candidate"].isin(
                embedding_models
            )
        )
    ].copy()

    offsets = [
        (6, 6),
        (6, -12),
        (6, 6),
        (6, -12),
        (6, 6),
        (6, -12),
    ]

    for index, row in enumerate(
        frontier_to_label.itertuples(
            index=False
        )
    ):

        label = (
            f"{_model_plot_label(row.model_name)} + "
            f"{_model_plot_label(row.candidate)}"
        )

        axis.annotate(
            label,
            (
                float(
                    row.residual_correlation
                ),
                float(
                    row.mean_pair_mae_log
                ),
            ),
            xytext=(
                offsets[
                    index % len(offsets)
                ]
            ),
            textcoords="offset points",
            fontsize=8,
        )

    axis.set_title(
        "Candidate ensemble pairs: quality versus residual diversity"
    )

    axis.set_xlabel(
        "Residual correlation — lower means more diverse"
    )

    axis.set_ylabel(
        "Mean standalone MAE of pair — lower means stronger"
    )

    axis.grid(
        axis="both",
        linestyle="--",
        alpha=0.5,
    )

    axis.set_axisbelow(
        True
    )

    axis.legend(
        loc="upper right"
    )

    figure.tight_layout()

    figure.savefig(
        output_path,
        dpi=180,
        bbox_inches="tight",
    )

    plt.close(
        figure
    )

def _plot_model_ensemble_pair_diagnostic_deprecated(
    *,
    diagnostics: pd.DataFrame,
    output_path: Path,
) -> None:
    """
    Plot ensemble-pair quality against residual diversity.

    Lower MAE and lower residual correlation are preferable,
    so potentially useful ensemble pairs lie toward the lower-left.
    """

    frame = _require_diagnostic_scope(
        diagnostics,
        "model_ensemble_pair_diagnostic",
    ).copy()

    pivot = (
        frame.pivot_table(
            index=[
                "model_name",
                "candidate",
            ],
            columns="variable",
            values="value",
            aggfunc="first",
        )
        .reset_index()
    )

    required = {
        "residual_correlation",
        "mean_pair_mae_log",
    }

    missing = (
        required
        - set(
            pivot.columns
        )
    )

    if missing:
        raise RuntimeError(
            "Ensemble-pair diagnostics are missing: "
            + ", ".join(
                sorted(
                    missing
                )
            )
        )

    pivot["residual_correlation"] = pd.to_numeric(
        pivot[
            "residual_correlation"
        ],
        errors="coerce",
    )

    pivot["mean_pair_mae_log"] = pd.to_numeric(
        pivot[
            "mean_pair_mae_log"
        ],
        errors="coerce",
    )

    pivot = pivot.dropna(
        subset=[
            "residual_correlation",
            "mean_pair_mae_log",
        ]
    )

    figure, axis = plt.subplots(
        figsize=(10, 6.5)
    )

    axis.scatter(
        pivot[
            "residual_correlation"
        ],
        pivot[
            "mean_pair_mae_log"
        ],
    )

    for row in pivot.itertuples(
        index=False
    ):

        label = (
            f"{_model_plot_label(row.model_name)} + "
            f"{_model_plot_label(row.candidate)}"
        )

        axis.annotate(
            label,
            (
                float(
                    row.residual_correlation
                ),
                float(
                    row.mean_pair_mae_log
                ),
            ),
            xytext=(
                5,
                4,
            ),
            textcoords="offset points",
            fontsize=7,
        )

    axis.set_title(
        "Candidate ensemble pairs: quality versus residual diversity"
    )

    axis.set_xlabel(
        "Residual correlation — lower means more diverse"
    )

    axis.set_ylabel(
        "Mean standalone MAE of pair — lower means stronger"
    )

    axis.grid(
        axis="both",
        linestyle="--",
        alpha=0.5,
    )

    axis.set_axisbelow(
        True
    )

    figure.tight_layout()

    figure.savefig(
        output_path,
        dpi=180,
        bbox_inches="tight",
    )

    plt.close(
        figure
    )

def _plot_training_uv_distance_distribution(
    *,
    diagnostics: pd.DataFrame,
    output_path: Path,
    use_factor: bool = False,
) -> None:
    """Plot selected UV-distance distribution on log or factor scale."""

    frame = _scope_frame(
        diagnostics,
        "training_uv_distance_distribution",
    ).copy()

    if frame.empty:
        raise RuntimeError(
            "Training UV-distance diagnostics are unavailable."
        )

    frame = frame.sort_values(
        "quantile"
    )

    values = pd.to_numeric(
        frame["value"],
        errors="coerce",
    )

    if use_factor:
        plot_values = values.map(math.exp)
        y_label = "Factor from HS × year UV reference"
    else:
        plot_values = values
        y_label = "Absolute log-distance from HS × year reference"

    figure, axis = plt.subplots(
        figsize=(10, 6)
    )

    axis.plot(
        100.0 * frame["quantile"],
        plot_values,
        marker="o",
    )

    axis.set_title(
        "Selected unit-value distance distribution"
    )

    axis.set_xlabel(
        "Quantile (%)"
    )

    axis.set_ylabel(
        y_label
    )

    if use_factor:
        axis.axhline(
            1.0,
            linestyle="--",
            linewidth=1.2,
            label="Exact reference (1×)",
        )
        axis.legend()

    axis.grid(
        axis="y",
        linestyle="--",
        alpha=0.5,
    )

    figure.tight_layout()

    figure.savefig(
        output_path,
        dpi=180,
        bbox_inches="tight",
    )

    plt.close(
        figure
    )

def _plot_training_reference_support_distribution(
    *,
    diagnostics: pd.DataFrame,
    output_path: Path,
) -> None:
    """Plot HS × year reference-support quantiles."""

    frame = _scope_frame(
        diagnostics,
        "training_reference_support_distribution",
    ).copy()

    if frame.empty:
        raise RuntimeError(
            "Training reference-support diagnostics are unavailable."
        )

    frame = frame.sort_values(
        "quantile"
    )

    figure, axis = plt.subplots(
        figsize=(10, 6)
    )

    axis.plot(
        100.0 * frame["quantile"],
        frame["value"],
        marker="o",
    )

    axis.set_title(
        "HS × year unit-value reference support"
    )

    axis.set_xlabel(
        "Quantile (%)"
    )

    axis.set_ylabel(
        "Reference observations"
    )

    axis.grid(
        axis="y",
        linestyle="--",
        alpha=0.5,
    )

    figure.tight_layout()

    figure.savefig(
        output_path,
        dpi=180,
        bbox_inches="tight",
    )

    plt.close(
        figure
    )

def _plot_training_uv_mad_distribution(
    *,
    diagnostics: pd.DataFrame,
    output_path: Path,
) -> None:
    """Plot HS × year log-UV MAD quantiles."""

    frame = _scope_frame(
        diagnostics,
        "training_uv_mad_distribution",
    ).copy()

    if frame.empty:
        raise RuntimeError(
            "Training UV-MAD diagnostics are unavailable."
        )

    frame = frame.sort_values(
        "quantile"
    )

    figure, axis = plt.subplots(
        figsize=(10, 6)
    )

    axis.plot(
        100.0 * frame["quantile"],
        frame["value"],
        marker="o",
    )

    axis.set_title(
        "HS × year unit-value dispersion"
    )

    axis.set_xlabel(
        "Quantile (%)"
    )

    axis.set_ylabel(
        "Log-unit-value MAD"
    )

    axis.grid(
        axis="y",
        linestyle="--",
        alpha=0.5,
    )

    figure.tight_layout()

    figure.savefig(
        output_path,
        dpi=180,
        bbox_inches="tight",
    )

    plt.close(
        figure
    )



def _plot_training_normalized_uv_distance_distribution(
    *,
    diagnostics: pd.DataFrame,
    output_path: Path,
) -> None:
    """Plot selected UV distance relative to HS × year log-UV MAD."""

    frame = _scope_frame(
        diagnostics,
        "training_normalized_uv_distance_distribution",
    ).copy()

    if frame.empty:
        raise RuntimeError(
            "Training normalized UV-distance diagnostics "
            "are unavailable."
        )

    frame = frame.sort_values(
        "quantile"
    )

    figure, axis = plt.subplots(
        figsize=(10, 6)
    )

    axis.plot(
        100.0 * frame["quantile"],
        frame["value"],
        marker="o",
    )

    axis.set_title(
        "Selected unit-value distance relative to HS × year dispersion"
    )

    axis.set_xlabel(
        "Quantile (%)"
    )

    axis.set_ylabel(
        "UV log distance / log-UV MAD"
    )

    axis.grid(
        axis="y",
        linestyle="--",
        alpha=0.5,
    )

    figure.tight_layout()

    figure.savefig(
        output_path,
        dpi=180,
        bbox_inches="tight",
    )

    plt.close(
        figure
    )

def _candidate_label(value: str) -> str:
    """Return a readable label for the selected quantity methodology."""

    labels = {
        "simple_mean": "Simple mean",
        "value_weighted": "Value-weighted",
        "quantity_reliability_weighted": "Quantity-reliability-weighted",
    }

    return labels.get(str(value), str(value))



def _require_diagnostic_scope(
    diagnostics: pd.DataFrame,
    scope: str,
) -> pd.DataFrame:
    """Return a required scope or raise a clear error."""

    frame = _scope_frame(
        diagnostics,
        scope,
    )

    if frame.empty:
        raise RuntimeError(
            f"Validation diagnostics do not contain required scope: {scope}"
        )

    return frame


# ======================================================================
# Figures
# ======================================================================
def _plot_training_coverage_by_product(
    *,
    diagnostics: pd.DataFrame,
    output_path: Path,
) -> None:
    frame = _require_diagnostic_scope(
        diagnostics,
        "training_coverage_by_product",
    ).copy()

    frame["training_share"] = pd.to_numeric(
        frame["share_of_all"],
        errors="coerce",
    )

    frame = frame.sort_values(
        ["training_share", "target_cmd"]
    ).reset_index(drop=True)

    figure, axis = plt.subplots(figsize=(10, 6))

    axis.plot(
        range(len(frame)),
        100.0 * frame["training_share"],
    )

    axis.set_title(
        "Training-sample coverage across HS products"
    )
    axis.set_xlabel(
        "HS products ranked by training coverage"
    )
    axis.set_ylabel(
        "Training-selected share of product rows (%)"
    )
    axis.grid(
        axis="y",
        linestyle="--",
        alpha=0.5,
    )
    axis.set_axisbelow(True)

    figure.tight_layout()
    figure.savefig(
        output_path,
        dpi=180,
        bbox_inches="tight",
    )
    plt.close(figure)

def _plot_source_quantity_availability(
    *,
    diagnostics: pd.DataFrame,
    output_path: Path,
) -> None:
    """Plot source-reporter quantity availability."""

    frame = _require_diagnostic_scope(
        diagnostics,
        "source_quantity_availability",
    )

    order = (
        "both",
        "export_only",
        "import_only",
        "neither",
    )

    labels = {
        "both": "Both sides",
        "export_only": "Exporter only",
        "import_only": "Importer only",
        "neither": "Neither side",
    }

    frame = frame[
        frame["criterion"].isin(order)
    ].copy()

    frame["order"] = frame["criterion"].map(
        {value: index for index, value in enumerate(order)}
    )

    frame = frame.sort_values("order")

    figure, axis = plt.subplots(
        figsize=(9, 5.5)
    )

    bars = axis.bar(
        [labels[value] for value in frame["criterion"]],
        100.0 * pd.to_numeric(frame["share_of_all"], errors="coerce"),
    )

    axis.bar_label(
        bars,
        labels=[
            _format_percent(value)
            for value in frame["share_of_all"]
        ],
        padding=3,
        fontsize=8,
    )

    axis.set_title(
        "Source-reporter quantity availability"
    )
    axis.set_ylabel(
        "Share of Validation bilateral rows (%)"
    )
    axis.grid(
        axis="y",
        linestyle="--",
        alpha=0.5,
    )
    axis.set_axisbelow(True)
    figure.tight_layout()
    figure.savefig(
        output_path,
        dpi=180,
        bbox_inches="tight",
    )
    plt.close(figure)



def _plot_source_disagreement_bands(
    *,
    diagnostics: pd.DataFrame,
    output_path: Path,
) -> None:
    """Plot descriptive exporter/importer quantity disagreement bands."""

    frame = _require_diagnostic_scope(
        diagnostics,
        "source_quantity_disagreement_band",
    )

    order = (
        "0-5%",
        "5-10%",
        "10-25%",
        "25-50%",
        "50-100%",
    )

    frame = frame[
        frame["disagreement_band"].isin(order)
    ].copy()

    frame["order"] = frame["disagreement_band"].map(
        {value: index for index, value in enumerate(order)}
    )

    frame = frame.sort_values("order")

    figure, axis = plt.subplots(
        figsize=(9, 5.5)
    )

    bars = axis.bar(
        frame["disagreement_band"],
        100.0 * pd.to_numeric(frame["share_of_parent"], errors="coerce"),
    )

    axis.bar_label(
        bars,
        labels=[
            _format_percent(value)
            for value in frame["share_of_parent"]
        ],
        padding=3,
        fontsize=8,
    )

    axis.set_title(
        "Exporter/importer quantity disagreement — source diagnostic"
    )
    axis.set_xlabel(
        "Relative disagreement band"
    )
    axis.set_ylabel(
        "Share of rows with both source quantities (%)"
    )
    axis.grid(
        axis="y",
        linestyle="--",
        alpha=0.5,
    )
    axis.set_axisbelow(True)
    figure.tight_layout()
    figure.savefig(
        output_path,
        dpi=180,
        bbox_inches="tight",
    )
    plt.close(figure)



def _plot_training_population_funnel(
    *,
    diagnostics: pd.DataFrame,
    output_path: Path,
) -> None:
    """Plot row retention through the configured training rule."""

    frame = _require_diagnostic_scope(
        diagnostics,
        "training_population_funnel",
    )

    order = (
        "all_rows",
        "training_eligible",
        "support",
        "positive_uv_mad",
        "uv_distance_available",
        "training_selected",
    )

    labels = {
        "all_rows": "All validation rows",
        "training_eligible": "Usable quantity + value",
        "support": "HS×year support threshold",
        "positive_uv_mad": "Positive UV MAD",
        "uv_distance_available": "Normalized UV evaluable",
        "training_selected": "Final training sample",
    }

    frame = frame[
        frame["criterion"].isin(order)
    ].copy()

    frame["order"] = frame["criterion"].map(
        {value: index for index, value in enumerate(order)}
    )

    frame = frame.sort_values("order")

    figure, axis = plt.subplots(
        figsize=(10, 6)
    )

    bars = axis.barh(
        [labels[value] for value in frame["criterion"]],
        pd.to_numeric(frame["n_rows"], errors="coerce"),
    )

    axis.bar_label(
        bars,
        labels=[
            _format_integer(value)
            for value in frame["n_rows"]
        ],
        padding=4,
        fontsize=8,
    )

    axis.invert_yaxis()
    axis.set_title(
        "Configured model-training population"
    )
    axis.set_xlabel(
        "Number of validation bilateral observations"
    )
    axis.grid(
        axis="x",
        linestyle="--",
        alpha=0.5,
    )
    axis.set_axisbelow(True)
    axis.margins(x=0.12)
    figure.tight_layout()
    figure.savefig(
        output_path,
        dpi=180,
        bbox_inches="tight",
    )
    plt.close(figure)



def _plot_normalized_uv_cutoff_sensitivity(
    *,
    diagnostics: pd.DataFrame,
    output_path: Path,
    configured_cutoff: float,
) -> None:
    """Plot training retention across normalized-UV cutoffs."""

    frame = _require_diagnostic_scope(
        diagnostics,
        "training_normalized_uv_cutoff_sensitivity",
    ).sort_values(
        "uv_distance_threshold"
    )

    x = pd.to_numeric(
        frame["uv_distance_threshold"],
        errors="coerce",
    )

    y = 100.0 * pd.to_numeric(
        frame["share_of_parent"],
        errors="coerce",
    )

    figure, axis = plt.subplots(
        figsize=(9, 5.5)
    )

    axis.plot(
        x,
        y,
        marker="o",
    )

    axis.axvline(
        float(configured_cutoff),
        linestyle="--",
        linewidth=1.4,
        label=f"Configured cutoff = {configured_cutoff:g} MAD",
    )

    axis.set_title(
        "Normalized unit-value cutoff sensitivity"
    )
    axis.set_xlabel(
        "Maximum normalized UV distance (MAD units)"
    )
    axis.set_ylabel(
        "Retained share of UV-evaluable rows (%)"
    )
    axis.grid(
        axis="y",
        linestyle="--",
        alpha=0.5,
    )
    axis.set_axisbelow(True)
    axis.legend()
    figure.tight_layout()
    figure.savefig(
        output_path,
        dpi=180,
        bbox_inches="tight",
    )
    plt.close(figure)



def _plot_training_coverage_by_year(
    *,
    diagnostics: pd.DataFrame,
    output_path: Path,
) -> None:
    """Plot final training-sample coverage by year."""

    frame = _require_diagnostic_scope(
        diagnostics,
        "training_coverage_by_year",
    ).sort_values("year")

    figure, axis = plt.subplots(
        figsize=(10, 5.5)
    )

    axis.plot(
        pd.to_numeric(frame["year"], errors="coerce"),
        100.0 * pd.to_numeric(frame["share_of_all"], errors="coerce"),
        marker="o",
    )

    axis.set_title(
        "Final training-sample coverage by year"
    )
    axis.set_xlabel("Year")
    axis.set_ylabel(
        "Training-selected share of annual Validation rows (%)"
    )
    axis.set_xticks(
        sorted(
            frame["year"].dropna().astype(int).unique()
        )
    )
    axis.grid(
        axis="y",
        linestyle="--",
        alpha=0.5,
    )
    axis.set_axisbelow(True)
    figure.tight_layout()
    figure.savefig(
        output_path,
        dpi=180,
        bbox_inches="tight",
    )
    plt.close(figure)



def _plot_model_performance_by_year(
    *,
    diagnostics: pd.DataFrame,
    output_path: Path,
) -> None:
    """Plot expanding-window MAE by candidate model and validation year."""

    frame = _require_diagnostic_scope(
        diagnostics,
        "model_performance_by_year",
    )

    frame = frame[
        frame["variable"].eq("mae_log")
    ].copy()

    if frame.empty:
        raise RuntimeError(
            "Model performance-by-year diagnostics contain no mae_log rows."
        )

    figure, axis = plt.subplots(
        figsize=(10, 5.5)
    )

    for model_name, group in frame.groupby(
        "model_name",
        sort=False,
    ):
        group = group.sort_values("year")
        axis.plot(
            pd.to_numeric(group["year"], errors="coerce"),
            pd.to_numeric(group["value"], errors="coerce"),
            marker="o",
            label=_model_plot_label(model_name),
        )

    axis.set_title(
        "Expanding-window model performance by validation year"
    )
    axis.set_xlabel(
        "Validation year"
    )
    axis.set_ylabel(
        "MAE on log quantity"
    )
    axis.set_xticks(
        sorted(
            frame["year"].dropna().astype(int).unique()
        )
    )
    axis.grid(
        axis="y",
        linestyle="--",
        alpha=0.5,
    )
    axis.set_axisbelow(True)
    axis.legend()
    figure.tight_layout()
    figure.savefig(
        output_path,
        dpi=180,
        bbox_inches="tight",
    )
    plt.close(figure)



def _plot_quantity_error_and_mirror_disagreement(
    *,
    con: duckdb.DuckDBPyConnection,
    prepared_input_path: Path,
    model_predictions_path: Path,
    selected_model_name: str,
    quantity_output_path: Path,
    mirror_output_path: Path,
) -> dict[str, float]:
    """Descriptive selected-model OOF diagnostics, with no refitting.

    Quantity deciles use every valid selected-model OOF prediction. Mirror
    quintiles use only rows with two positive synchronized reporter quantities.
    """
    predictions_sql = sql_literal(model_predictions_path)
    prepared_sql = sql_literal(prepared_input_path)

    # Match the same valid-positive target/prediction population as the notebook.
    # SQL joining avoids loading all columns of the multi-million-row H5 file.
    observations = con.execute(f"""
        WITH oof AS (
            SELECT year, exporter_iso, importer_iso, target_cmd,
                   prediction_quantity_kg,
                   ABS(LN(target_quantity_kg) - LN(prediction_quantity_kg))
                       AS absolute_log_error
            FROM read_parquet({predictions_sql})
            WHERE model_name = ?
              AND isfinite(target_quantity_kg) AND target_quantity_kg > 0
              AND isfinite(prediction_quantity_kg) AND prediction_quantity_kg > 0
        ), prepared AS (
            SELECT year, exporter_iso, importer_iso, target_cmd,
                   export_synchronized_quantity_kg,
                   import_synchronized_quantity_kg
            FROM read_parquet({prepared_sql})
        )
        SELECT oof.prediction_quantity_kg, oof.absolute_log_error,
               prepared.export_synchronized_quantity_kg AS export_kg,
               prepared.import_synchronized_quantity_kg AS import_kg,
               CASE WHEN prepared.year IS NULL THEN FALSE ELSE TRUE END AS matched
        FROM oof
        LEFT JOIN prepared USING (year, exporter_iso, importer_iso, target_cmd)
    """, [selected_model_name]).fetchdf()

    if observations.empty:
        raise RuntimeError("No valid selected-model held-out quantity predictions")
    if not observations["matched"].all():
        raise RuntimeError("Selected-model held-out rows failed to match prepared H5 data")

    # Guard one-to-one joins; avoid silently weighting duplicated prepared rows.
    n_keys = con.execute(f"""
        SELECT COUNT(*) FROM (
            SELECT year, exporter_iso, importer_iso, target_cmd
            FROM read_parquet({prepared_sql})
            GROUP BY 1,2,3,4 HAVING COUNT(*) > 1
        )
    """).fetchone()[0]
    if n_keys:
        raise RuntimeError("Prepared H5 contains duplicate join keys")

    observations["quantity_decile"] = pd.qcut(
        observations["prediction_quantity_kg"], 10,
        labels=False, duplicates="drop"
    ) + 1
    by_quantity = observations.groupby("quantity_decile", observed=True).agg(
        observations=("absolute_log_error", "size"),
        mae_log=("absolute_log_error", "mean"),
    )

    quantity_output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(9, 4.7))
    ax.plot(by_quantity.index, by_quantity["mae_log"], marker="o", linewidth=2)
    ax.set(xlabel="Predicted quantity (Q1: lowest 10% → Q10: highest 10%)",
           ylabel="Held-out MAE (log quantity)",
           title="Held-out quantity-model error by trade-flow magnitude")
    ax.set_xticks(by_quantity.index)
    ax.set_xticklabels([f"Q{i}" for i in by_quantity.index])
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(quantity_output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)

    valid_mirror = (
        np.isfinite(observations["export_kg"])
        & np.isfinite(observations["import_kg"])
        & (observations["export_kg"] > 0)
        & (observations["import_kg"] > 0)
    )
    mirror = observations.loc[valid_mirror].copy()
    if mirror.empty:
        raise RuntimeError("No held-out rows with two valid mirror quantities")
    mirror["mirror_disagreement"] = np.abs(
        np.log(mirror["export_kg"]) - np.log(mirror["import_kg"])
    )
    mirror["disagreement_group"] = pd.qcut(
        mirror["mirror_disagreement"], 5, labels=False, duplicates="drop"
    ) + 1
    by_both = mirror.groupby(
        ["quantity_decile", "disagreement_group"], observed=True
    ).agg(observations=("absolute_log_error", "size"),
          mae_log=("absolute_log_error", "mean")).reset_index()
    # Do not draw a statistically thin combination as a reliable-looking line.
    by_both.loc[by_both["observations"] < 100, "mae_log"] = np.nan

    mirror_output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(9, 5.2))
    for group, part in by_both.groupby("disagreement_group", observed=True):
        ax.plot(part["quantity_decile"], part["mae_log"],
                marker="o", linewidth=1.7,
                label=f"G{int(group)}")
    ax.set(xlabel="Predicted-quantity decile (smallest to largest)",
           ylabel="Held-out MAE (log quantity)",
           title="Held-out error by quantity and mirror disagreement")
    ax.set_xticks(by_quantity.index)
    ax.set_xticklabels([f"Q{i}" for i in by_quantity.index])
    ax.grid(alpha=0.25)
    ax.legend(
        title="Exporter/importer disagreement (G1: lowest 20% → G5: highest 20%)",
        ncol=5,
        fontsize=9,
        title_fontsize=9,
    )
    fig.tight_layout()
    fig.savefig(mirror_output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)

    return {
        "heldout_rows": len(observations),
        "mirror_rows": len(mirror),
        "coverage_pct": 100 * len(mirror) / len(observations),
        "min_cell_rows": int(by_both["observations"].min()),
    }


def _build_validation_figure_paths(
    *,
    figure_dir: Path,
    target_hs: str,
) -> dict[str, Path]:
    """Return figure paths used by the streamlined Validation report."""

    target_hs = str(target_hs).lower()
    prefix = f"target_{target_hs}_validation_"

    return {

        "model_oof_quantity_deciles": (
            figure_dir / f"{prefix}model_oof_quantity_deciles.png"
        ),
        "model_oof_quantity_mirror": (
            figure_dir / f"{prefix}model_oof_quantity_mirror.png"
        ),
        "model_oof_residual_quantiles": (
            figure_dir / f"{prefix}model_oof_residual_quantiles.png"
        ),

        "training_coverage_by_product": (
            figure_dir / f"{prefix}training_coverage_by_product.png"
        ),
        "reference_window_comparison": (
            figure_dir / f"{prefix}reference_window_comparison.png"
        ),
        "training_uv_dispersion_distribution": (
            figure_dir / f"{prefix}training_uv_dispersion_distribution.png"
        ),
        "training_uv_distance_distribution": (
            figure_dir / f"{prefix}training_uv_distance_distribution.png"
        ),

        "training_reference_support_distribution": (
            figure_dir / f"{prefix}training_reference_support_distribution.png"
        ),

        "training_uv_mad_distribution": (
            figure_dir / f"{prefix}training_uv_mad_distribution.png"
        ),

        "training_normalized_uv_distance_distribution": (
            figure_dir / f"{prefix}training_normalized_uv_distance_distribution.png"
        ),
        "source_quantity_availability": (
            figure_dir / f"{prefix}source_quantity_availability.png"
        ),
        "source_quantity_disagreement": (
            figure_dir / f"{prefix}source_quantity_disagreement.png"
        ),
        "training_population_funnel": (
            figure_dir / f"{prefix}training_population_funnel.png"
        ),
        "normalized_uv_cutoff_sensitivity": (
            figure_dir / f"{prefix}normalized_uv_cutoff_sensitivity.png"
        ),
        "training_coverage_by_year": (
            figure_dir / f"{prefix}training_coverage_by_year.png"
        ),
        "model_performance_by_year": (
            figure_dir
            / f"{prefix}model_performance_by_year.png"
        ),
        "model_residual_correlation": (
            figure_dir
            / f"{prefix}model_residual_correlation.png"
        ),

        "model_ensemble_pair_diagnostic": (
            figure_dir
            / f"{prefix}model_ensemble_pair_diagnostic.png"
        ),
        "weighted_ensemble_curves": (
            figure_dir
            / f"{prefix}weighted_ensemble_curves.png"
        ),
        "inference_residual_quantiles": (
            figure_dir
            / f"{prefix}inference_residual_quantiles.png"
        ),
        "quantity_band_sensitivity": (
            figure_dir / f"{prefix}quantity_band_sensitivity.png"
        ),
        "quantity_training_history": (
            figure_dir / f"{prefix}quantity_training_history.png"
        ),
        "value_training_history": (
            figure_dir / f"{prefix}value_training_history.png"
        ),
        "heldout_quantity_by_year": (
            figure_dir / f"{prefix}heldout_quantity_by_year.png"
        ),
        "heldout_value_selection": (
            figure_dir / f"{prefix}heldout_value_selection.png"
        ),

        "inference_residual_by_year": (
            figure_dir
            / f"{prefix}inference_residual_by_year.png"
        ),
        "inference_product_bias": (
            figure_dir / f"{prefix}inference_product_bias.png"
        ),
    }



def _plot_embedding_training_history(
    *,
    history_path: Path,
    output_path: Path,
    title: str,
) -> dict[str, Any]:
    """Plot the internal epoch-selection losses; Phase B is a separate fit."""
    with duckdb.connect() as con:
        history = con.execute(
            "SELECT phase, epoch, train_loss, internal_validation_loss, "
            "loss_function, selected_final_epoch "
            "FROM read_parquet(?) ORDER BY epoch",
            [str(history_path)],
        ).df()

    phase_a = history.loc[history["phase"].eq("epoch_selection")].copy()
    if phase_a.empty:
        raise RuntimeError(f"No Phase A epoch-selection history in {history_path}")
    if phase_a["epoch"].duplicated().any():
        raise RuntimeError(f"Duplicated Phase A epochs in {history_path}")
    for column in ("epoch", "train_loss", "internal_validation_loss", "selected_final_epoch"):
        phase_a[column] = pd.to_numeric(phase_a[column], errors="coerce")
    if phase_a[["epoch", "train_loss", "internal_validation_loss", "selected_final_epoch"]].isna().any().any():
        raise RuntimeError(f"Incomplete epoch-selection history in {history_path}")
    if not np.isfinite(phase_a[["train_loss", "internal_validation_loss"]].to_numpy(dtype=float)).all():
        raise RuntimeError(f"Non-finite training losses in {history_path}")
    selected = phase_a["selected_final_epoch"].unique()
    loss_names = phase_a["loss_function"].dropna().unique()
    if len(selected) != 1 or len(loss_names) != 1:
        raise RuntimeError(f"Inconsistent epoch-selection metadata in {history_path}")
    best_epoch = int(selected[0])
    matches = phase_a.loc[phase_a["epoch"].eq(best_epoch)]
    if len(matches) != 1:
        raise RuntimeError(f"Selected epoch {best_epoch} missing from {history_path}")
    best_validation_loss = float(matches.iloc[0]["internal_validation_loss"])
    observed_min = float(phase_a["internal_validation_loss"].min())
    if not np.isclose(best_validation_loss, observed_min, rtol=0, atol=1e-8):
        raise RuntimeError(f"Stored selected epoch does not minimize validation loss in {history_path}")

    phase_a = phase_a.sort_values("epoch")
    metric = str(loss_names[0]).upper()
    fig, ax = plt.subplots(figsize=(10, 5.5))
    ax.plot(phase_a["epoch"], phase_a["train_loss"], marker="o", markersize=3,
            linewidth=1.5, label=f"Training {metric}")
    ax.plot(phase_a["epoch"], phase_a["internal_validation_loss"], marker="o", markersize=3,
            linewidth=1.5, label=f"Internal-validation {metric}")
    ax.axvline(best_epoch, linestyle="--", linewidth=1.3, color="gray",
               label=f"Selected epoch {best_epoch}")
    ax.scatter([best_epoch], [best_validation_loss], s=85, marker="*", zorder=5)
    ax.annotate(f"Best: epoch {best_epoch}\nValidation {metric} = {best_validation_loss:.6f}",
                xy=(best_epoch, best_validation_loss), xytext=(12, 14),
                textcoords="offset points", fontsize=9,
                bbox={"facecolor": "white", "alpha": 0.9, "edgecolor": "gray"})
    ax.set_xlabel("Epoch (Phase A)")
    ax.set_ylabel(f"{metric} (log-target scale)")
    ax.set_title(title)
    ax.grid(alpha=0.25)
    ax.legend(loc="best")
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return {"selected_epoch": best_epoch, "validation_loss": best_validation_loss,
            "epochs_evaluated": len(phase_a), "metric": metric}


# ======================================================================
# Main reporting function
# ======================================================================


def build_validation_report(
    *,
    cfg: ValidationConfig,
    prepared_input_path: Path,
    structural_audit_path: Path,
    quantity_plausibility_result: dict[str, Any] | None = None,
    diagnostics_path: Path,
    release_readiness_path: Path,
    model_predictions_path: Path,
    value_model_predictions_path: Path,
    quantity_history_path: Path | None,
    value_history_path: Path | None,
    inference_path: Path, 
    run_id: str,
    force: bool = False,
    logger,
) -> dict[str, Any]:
    """
    Create the VACODA Validation Markdown model-development report.

    The report documents the important diagnostics in the validation step.
    """

    prepared_input_path = Path(prepared_input_path)
    structural_audit_path = Path(structural_audit_path)
    diagnostics_path = Path(diagnostics_path)
    release_readiness_path = Path(release_readiness_path)
    inference_path = Path(inference_path)
    value_model_predictions_path = Path(value_model_predictions_path)
    model_predictions_path = Path(model_predictions_path)
    quantity_history_path = Path(quantity_history_path) if quantity_history_path is not None else None
    value_history_path = Path(value_history_path) if value_history_path is not None else None

    for label, path in (
        ("prepared Validation input", prepared_input_path),
        ("Validation structural audit", structural_audit_path),
        ("Validation diagnostics", diagnostics_path),
        ("Validation release readiness", release_readiness_path),
        ("Validation inference", inference_path),
        ("Quantity held-out predictions", model_predictions_path),
        ("Value held-out predictions", value_model_predictions_path),
    ):
        if not path.is_file():
            raise FileNotFoundError(
                f"{label} not found: {path}"
            )

    for label, path in (
        ("Quantity training history", quantity_history_path),
        ("Value training history", value_history_path),
    ):
        if path is not None and not path.is_file():
            raise FileNotFoundError(
                f"{label} not found: {path}"
            )

    if not cfg.artifacts.enable:
        return {
            "status": "disabled",
            "output_path": None,
            "report_path": None,
            "latest_report_path": None,
            "ready_for_training_decision": False,
        }

    report_path = cfg.artifacts_path(run_id)
    latest_path = cfg.artifacts_latest_path()

    figure_dir = (
        get_figure_dir()
        / "validation"
        / f"target_{cfg.scope.target_hs.lower()}"
    )

    report_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )
    figure_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    structural_sql = sql_literal(
        structural_audit_path
    )
    diagnostics_sql = sql_literal(
        diagnostics_path
    )

    info = get_symbols("info")
    ok = get_symbols("check")

    logger.info(
        "%s Building Validation model-development report.",
        info,
    )
    logger.info(
        "  Prepared input: %s",
        prepared_input_path,
    )
    logger.info(
        "  Structural audit: %s",
        structural_audit_path,
    )
    logger.info(
        "  Diagnostics: %s",
        diagnostics_path,
    )

    con = duckdb.connect()

    try:
        con.execute(
            f"SET threads = {int(cfg.engine.threads)}"
        )

        structural_audit = con.execute(
            f"""
            SELECT *
            FROM read_parquet({structural_sql})
            """
        ).fetchdf()

        diagnostics = con.execute(
            f"""
            SELECT *
            FROM read_parquet({diagnostics_sql})
            """
        ).fetchdf()

        if len(structural_audit) != 1:
            raise RuntimeError(
                "Validation structural audit must contain exactly one row."
            )

        if diagnostics.empty:
            raise RuntimeError(
                "Validation diagnostics contain no rows."
            )

        required_diagnostic_columns = {
            "scope",
            "criterion",
            "n_rows",
            "share_of_all",
            "share_of_parent",
            "value",
        }

        missing = (
            required_diagnostic_columns
            - set(diagnostics.columns)
        )

        if missing:
            raise RuntimeError(
                "Validation diagnostics are missing required columns: "
                + ", ".join(sorted(missing))
            )

        ## ready for release 
        release_frame = con.execute(
            "SELECT * FROM read_parquet(?)", [str(release_readiness_path)]
        ).fetchdf()
        if len(release_frame) != 1:
            raise RuntimeError("Release-readiness artifact must contain exactly one decision.")
        release_decision = release_frame.iloc[0]
        ready_for_release = bool(release_decision["ready_for_release"])
        failure_reasons = json.loads(release_decision["failure_reasons"] or "[]")
        selected_model_name = str(release_decision["model_name"])
        release_summary_lines = _release_readiness_summary(release_decision)
        selected_model_display = _model_definition(
            selected_model_name
        )

        # ============================================================== 
        # Structural integrity
        # ============================================================== 
        audit_row = structural_audit.iloc[0]

        if "audit_passed" not in structural_audit.columns:
            raise RuntimeError(
                "Validation structural audit is missing audit_passed."
            )

        audit_passed = bool(
            audit_row["audit_passed"]
        )

        structural_fields = (
            ("n_rows", "Rows"),
            ("n_duplicate_rows", "Duplicate rows"),
            ("n_null_key_rows", "Null validation-key rows"),
            ("n_invalid_year_rows", "Invalid year rows"),
            ("n_invalid_hs_rows", "Invalid HS rows"),
            ("n_invalid_nominal_value_rows", "Invalid nominal-value rows"),
            (
                "n_invalid_constant_value_rows",
                "Invalid constant-USD value rows",
            ),
            (
                "n_invalid_value_weighted_rows",
                "Invalid value-weighted quantity rows",
            ),
            ("n_missing_quantity_rows", "Rows without quantity"),
            ("n_available_quantity_rows", "Rows with quantity"),
        )

        structural_rows = []

        for column, label in structural_fields:
            if column in structural_audit.columns:
                structural_rows.append(
                    {
                        "Check": label,
                        "Result": _format_integer(
                            audit_row[column]
                        ),
                    }
                )

        structural_rows.append(
            {
                "Check": "Structural audit passed",
                "Result": str(audit_passed),
            }
        )

        structural_summary = pd.DataFrame(
            structural_rows
        )

        # ============================================================== 
        # Trade quantity methodology
        # ============================================================== 
        methodology = _require_diagnostic_scope(
            diagnostics,
            "quantity_methodology",
        )

        selected_candidates = (
            methodology["candidate"]
            .dropna()
            .astype(str)
            .unique()
        )

        if len(selected_candidates) != 1:
            raise RuntimeError(
                "Validation report requires exactly one trade "
                "quantity methodology."
            )

        selected_candidate = str(
            selected_candidates[0]
        )
        selected_candidate_label = _candidate_label(
            selected_candidate
        )

        # ============================================================== 
        # Source diagnostics
        # ============================================================== 
        source_availability = _require_diagnostic_scope(
            diagnostics,
            "source_quantity_availability",
        )

        source_labels = {
            "both": "Both exporter and importer quantities available",
            "export_only": "Exporter quantity only",
            "import_only": "Importer quantity only",
            "neither": "Neither source quantity available",
            "both_non_estimated": "Both source quantities non-estimated",
        }

        source_availability_display = pd.DataFrame(
            [
                {
                    "Source evidence": source_labels.get(
                        str(row.criterion),
                        str(row.criterion),
                    ),
                    "Rows": _format_integer(row.n_rows),
                    "Share of Validation population": _format_percent(
                        row.share_of_all
                    ),
                }
                for row in source_availability.itertuples(
                    index=False
                )
            ]
        )

        source_disagreement = _require_diagnostic_scope(
            diagnostics,
            "source_quantity_disagreement_distribution",
        ).sort_values("quantile")

        source_disagreement_display = pd.DataFrame(
            {
                "Quantile": [
                    f"P{100.0 * float(value):g}"
                    for value in source_disagreement["quantile"]
                ],
                "Relative exporter/importer disagreement": [
                    _format_percent(value)
                    for value in source_disagreement["value"]
                ],
            }
        )

        # ============================================================== 
        # Training rule and coverage
        # ============================================================== 
        training_funnel = _require_diagnostic_scope(
            diagnostics,
            "training_population_funnel",
        )

        funnel_labels = {
            "all_rows": "All validation rows",
            "training_eligible": "Technically usable quantity/value",
            "support": "HS×year UV support threshold satisfied",
            "positive_uv_mad": "Positive finite HS×year UV MAD",
            "uv_distance_available": "Normalized UV distance evaluable",
            "training_selected": "Final training sample",
        }

        training_funnel_display = pd.DataFrame(
            [
                {
                    "Stage": funnel_labels.get(
                        str(row.criterion),
                        str(row.criterion),
                    ),
                    "Rows": _format_integer(row.n_rows),
                    "Share of Validation population": _format_percent(
                        row.share_of_all
                    ),
                    "Retention from previous stage": _format_percent(
                        row.share_of_parent
                    ),
                }
                for row in training_funnel.itertuples(
                    index=False
                )
            ]
        )

        training_definition = _require_diagnostic_scope(
            diagnostics,
            "training_definition",
        )

        if len(training_definition) != 1:
            raise RuntimeError(
                "Validation diagnostics must contain exactly one "
                "training_definition row."
            )

        training_definition_row = training_definition.iloc[0]
        min_reference_observations = int(
            round(
                float(
                    training_definition_row[
                        "uv_support_threshold"
                    ]
                )
            )
        )
        max_normalized_uv_distance_mad = float(
            training_definition_row[
                "uv_distance_threshold"
            ]
        )
        n_training_selected = int(
            training_definition_row["n_rows"]
        )
        training_selected_share = float(
            training_definition_row["share_of_all"]
        )

        training_rule_display = pd.DataFrame(
            [
                {
                    "Criterion": "Minimum HS×year UV reference support",
                    "Configured value": (
                        f"≥ {min_reference_observations:,} observations"
                    ),
                },
                {
                    "Criterion": "HS×year log-UV dispersion",
                    "Configured value": "> 0 MAD",
                },
                {
                    "Criterion": "Maximum normalized UV distance",
                    "Configured value": (
                        f"≤ {max_normalized_uv_distance_mad:g} MAD"
                    ),
                },
            ]
        )

        training_by_year = _require_diagnostic_scope(
            diagnostics,
            "training_coverage_by_year",
        ).sort_values("year")

        training_year_display = pd.DataFrame(
            {
                "Year": training_by_year["year"].astype(int),
                "Training rows": [
                    _format_integer(value)
                    for value in training_by_year["n_rows"]
                ],
                "Share of annual rows": [
                    _format_percent(value)
                    for value in training_by_year["share_of_all"]
                ],
                "Share of technically eligible rows": [
                    _format_percent(value)
                    for value in training_by_year["share_of_parent"]
                ],
                "Products represented": [
                    _format_integer(value)
                    for value in training_by_year["value"]
                ],
            }
        )

        training_by_product = _require_diagnostic_scope(
            diagnostics,
            "training_coverage_by_product",
        )

        n_products = int(
            training_by_product["target_cmd"]
            .dropna()
            .astype(str)
            .nunique()
        )
        n_unseen_products = int(
            training_by_product["criterion"]
            .eq("unseen")
            .sum()
        )

        training_product_display = (
            training_by_product
            .sort_values(
                ["n_rows", "target_cmd"],
                ascending=[True, True],
            )
            .head(20)
            .copy()
        )

        training_product_display = pd.DataFrame(
            {
                "HS product": training_product_display["target_cmd"].astype(str),
                "Training rows": [
                    _format_integer(value)
                    for value in training_product_display["n_rows"]
                ],
                "Technically eligible rows": [
                    _format_integer(value)
                    for value in training_product_display["eligible_rows"]
                ],
                "Training share": [
                    _format_percent(value)
                    for value in training_product_display["share_of_all"]
                ],
                "Training-year coverage": [
                    _format_percent(value)
                    for value in training_product_display[
                        "training_year_coverage"
                    ]
                ],
            }
        )

        rejection = _scope_frame(
            diagnostics,
            "training_rejection_by_product",
        )

        if rejection.empty:
            rejection_display = pd.DataFrame()
        else:
            rejection_display = (
                rejection.pivot_table(
                    index="target_cmd",
                    columns="criterion",
                    values="n_rows",
                    aggfunc="first",
                )
                .reset_index()
            )

            rejection_columns = [
                column
                for column in (
                    "target_cmd",
                    "training_eligible",
                    "reference_support",
                    "positive_uv_mad",
                    "uv_distance_available",
                    "normalized_uv_distance",
                )
                if column in rejection_display.columns
            ]

            rejection_display = rejection_display[
                rejection_columns
            ].rename(
                columns={
                    "target_cmd": "HS product",
                    "training_eligible": "Eligible",
                    "reference_support": "After support",
                    "positive_uv_mad": "After positive MAD",
                    "uv_distance_available": "UV evaluable",
                    "normalized_uv_distance": "After ≤ cutoff",
                }
            )


        ## Model weighted ensembling
        weighted_best = _scope_frame(
            diagnostics,
            "model_weighted_ensemble_best",
        ).copy()

        # ============================================================== 
        # Reference-window and UV evidence
        # ============================================================== 
        reference_window = _require_diagnostic_scope(
            diagnostics,
            "reference_window_summary",
        )

        support_rows = reference_window[
            reference_window["variable"].eq(
                "groups_with_support"
            )
        ].copy()
        mad_rows = reference_window[
            reference_window["variable"].eq(
                "median_log_mad"
            )
        ].copy()

        reference_display_rows = []

        for criterion in (
            "0_0",
            "1_0",
            "2_0",
        ):
            support = support_rows[
                support_rows["criterion"].eq(criterion)
            ]
            mad = mad_rows[
                mad_rows["criterion"].eq(criterion)
            ]

            if support.empty:
                continue

            support_row = support.iloc[0]
            mad_row = (
                mad.iloc[0]
                if not mad.empty
                else None
            )

            reference_display_rows.append(
                {
                    "Window": criterion,
                    "Groups meeting support": _format_integer(
                        support_row["n_rows"]
                    ),
                    "Share of HS×year groups": _format_percent(
                        support_row["share_of_parent"]
                    ),
                    "Median reference support": _format_number(
                        support_row["value"],
                        digits=1,
                    ),
                    "Median log-UV MAD": _format_number(
                        mad_row["value"]
                        if mad_row is not None
                        else None,
                        digits=4,
                    ),
                }
            )

        reference_window_display = pd.DataFrame(
            reference_display_rows
        )

        support_distribution = _require_diagnostic_scope(
            diagnostics,
            "training_reference_support_distribution",
        ).sort_values("quantile")

        support_distribution_display = pd.DataFrame(
            {
                "Quantile": [
                    f"P{100.0 * float(value):g}"
                    for value in support_distribution["quantile"]
                ],
                "HS×year reference observations": [
                    _format_number(value, digits=1)
                    for value in support_distribution["value"]
                ],
            }
        )

        mad_distribution = _require_diagnostic_scope(
            diagnostics,
            "training_uv_mad_distribution",
        ).sort_values("quantile")

        normalized_distribution = _require_diagnostic_scope(
            diagnostics,
            "training_normalized_uv_distance_distribution",
        ).sort_values("quantile")

        uv_distribution_display = pd.DataFrame(
            {
                "Quantile": [
                    f"P{100.0 * float(value):g}"
                    for value in normalized_distribution["quantile"]
                ],
                "Normalized UV distance (MAD)": [
                    _format_number(value, digits=3)
                    for value in normalized_distribution["value"]
                ],
                "HS×year log-UV MAD": [
                    _format_number(value, digits=4)
                    for value in mad_distribution["value"]
                ],
            }
        )

        cutoff_sensitivity = _require_diagnostic_scope(
            diagnostics,
            "training_normalized_uv_cutoff_sensitivity",
        ).sort_values("uv_distance_threshold")

        cutoff_sensitivity_display = pd.DataFrame(
            {
                "Maximum normalized UV distance": [
                    f"≤ {float(value):g} MAD"
                    for value in cutoff_sensitivity[
                        "uv_distance_threshold"
                    ]
                ],
                "Rows retained": [
                    _format_integer(value)
                    for value in cutoff_sensitivity["n_rows"]
                ],
                "Share of UV-evaluable rows": [
                    _format_percent(value)
                    for value in cutoff_sensitivity[
                        "share_of_parent"
                    ]
                ],
                "Share of all Validation rows": [
                    _format_percent(value)
                    for value in cutoff_sensitivity[
                        "share_of_all"
                    ]
                ],
            }
        )

        mad_distribution_display = pd.DataFrame(
            {
                "Quantile": [
                    f"P{100.0 * float(value):g}"
                    for value in mad_distribution["quantile"]
                ],
                "HS×year log-UV MAD": [
                    _format_number(value, digits=4)
                    for value in mad_distribution["value"]
                ],
            }
        )
        # ============================================================== 
        # Model evaluation
        # ============================================================== 
        model_overall = _require_diagnostic_scope(
            diagnostics,
            "model_performance_overall",
        )

        model_pivot = model_overall.pivot_table(
            index="model_name",
            columns="variable",
            values="value",
            aggfunc="first",
        ).reset_index()

        for required_metric in (
            "mae_log",
            "rmse_log",
            "median_absolute_log_error",
        ):
            if required_metric not in model_pivot.columns:
                model_pivot[required_metric] = math.nan

        model_performance_display = pd.DataFrame(
            {
                "Model": model_pivot["model_name"].map(_model_plot_label).astype(str),
                "Model definition": model_pivot['model_name'].map(_model_definition).astype(str),
                "MAE log": model_pivot["mae_log"],
                "Median absolute log error": (model_pivot["median_absolute_log_error"]),
                "RMSE log": model_pivot["rmse_log"],
            }
        ).sort_values("MAE log")


        # --------------------------------------------------------------
        # Out-of-fold residual distribution
        # --------------------------------------------------------------

        oof_residuals = _require_diagnostic_scope(
            diagnostics,
            "model_oof_residual_distribution",
        )

        # Absolute log errors for every candidate model.
        oof_absolute = oof_residuals.loc[
            oof_residuals["variable"].eq("absolute_log_error")
        ].copy()

        oof_absolute["quantile"] = pd.to_numeric(
            oof_absolute["quantile"],
            errors="coerce",
        )

        oof_absolute_pivot = oof_absolute.pivot_table(
            index="model_name",
            columns="quantile",
            values="value",
            aggfunc="first",
        )

        oof_residual_display = pd.DataFrame(
            {
                "Model": [
                    _model_plot_label(name)
                    for name in oof_absolute_pivot.index
                ],
                **{
                    f"P{100 * q:g}": oof_absolute_pivot[q].values
                    for q in sorted(oof_absolute_pivot.columns)
                },
            }
        )


        # --------------------------------------------------------------
        # Multiplicative interpretation of selected model OOF errors
        # --------------------------------------------------------------

        selected_oof = oof_absolute.loc[
            oof_absolute["model_name"].eq(selected_model_name)
        ].copy()

        selected_oof["value"] = pd.to_numeric(
            selected_oof["value"],
            errors="coerce",
        )

        selected_oof = selected_oof.loc[
            selected_oof["quantile"].isin(
                [0.25, 0.50, 0.75, 0.90, 0.95, 0.99]
            )
        ].sort_values("quantile")

        if len(selected_oof) != 6:
            raise RuntimeError(
                "Selected model OOF quantiles are incomplete."
            )

        oof_interpretation_display = pd.DataFrame(
            [
                {
                    "Quantile": f"P{100 * float(row.quantile):g}",
                    "Absolute log error": _format_number(
                        row.value, digits=4
                    ),
                    "Multiplicative factor": (
                        f"{math.exp(float(row.value)):.2f}×"
                    ),
                    "Interpretation": (
                        f"{100 * float(row.quantile):g}% of held-out "
                        "predictions differ by no more than "
                        f"{math.exp(float(row.value)):.2f}×"
                    ),
                }
                for row in selected_oof.itertuples(index=False)
            ]
        )


        # --------------------------------------------------------------
        # Residual-correlation diagnostic
        # --------------------------------------------------------------

        model_residual_correlation = _require_diagnostic_scope(
            diagnostics,
            "model_residual_correlation",
        )

        paired_oof_rows = pd.to_numeric(
            model_residual_correlation["n_rows"],
            errors="coerce",
        ).dropna().unique()

        model_residual_correlation_display = pd.DataFrame(
            {
                "Model A": (
                    model_residual_correlation[
                        "model_name"
                    ].map(_model_plot_label).astype(str)
                ),
                "Model B": (
                    model_residual_correlation[
                        "candidate"
                    ].map(_model_plot_label).astype(str)
                ),
                "Residual correlation": pd.to_numeric(
                    model_residual_correlation[
                        "value"
                    ],
                    errors="coerce",
                ),
            }
        ).sort_values(
            [
                "Residual correlation",
                "Model A",
                "Model B",
            ]
        )


        # --------------------------------------------------------------
        # Ensemble-pair diagnostic
        # --------------------------------------------------------------

        ensemble_pair = _require_diagnostic_scope(
            diagnostics,
            "model_ensemble_pair_diagnostic",
        )

        ensemble_pair_pivot = ensemble_pair.pivot_table(
            index=[
                "model_name",
                "candidate",
            ],
            columns="variable",
            values="value",
            aggfunc="first",
        ).reset_index()

        for required_metric in (
            "residual_correlation",
            "model_mae_log",
            "candidate_mae_log",
            "mae_difference",
            "mean_pair_mae_log",):
            if required_metric not in ensemble_pair_pivot.columns:
                ensemble_pair_pivot[
                    required_metric
                ] = math.nan


        ensemble_pair_display = pd.DataFrame(
            {
                "Model A": (
                    ensemble_pair_pivot[
                        "model_name"
                    ].map(_model_plot_label).astype(str)
                ),
                "Model B": (
                    ensemble_pair_pivot[
                        "candidate"
                    ].map(_model_plot_label).astype(str)
                ),
                "MAE A": (
                    ensemble_pair_pivot[
                        "model_mae_log"
                    ]
                ),
                "MAE B": (
                    ensemble_pair_pivot[
                        "candidate_mae_log"
                    ]
                ),
                "Residual correlation": (
                    ensemble_pair_pivot[
                        "residual_correlation"
                    ]
                ),
                "MAE difference": (
                    ensemble_pair_pivot[
                        "mae_difference"
                    ]
                ),
                "Mean pair MAE": (
                    ensemble_pair_pivot[
                        "mean_pair_mae_log"
                    ]
                ),
            }
        ).sort_values(
            [
                "Residual correlation",
                "Mean pair MAE",
            ]
        )

        uv_distance_distribution = _require_diagnostic_scope(
            diagnostics,
            "training_uv_distance_distribution",
        ).sort_values("quantile")

        uv_distance_display = pd.DataFrame(
            {
                "Quantile": [
                    f"P{100.0 * float(value):g}"
                    for value in uv_distance_distribution["quantile"]
                ],
                "Absolute UV log distance": [
                    _format_number(value, digits=4)
                    for value in uv_distance_distribution["value"]
                ],
                "Equivalent factor": [
                    _format_number(
                        math.exp(float(value)),
                        digits=2,
                    )
                    for value in uv_distance_distribution["value"]
                ],
            }
        )

        normalized_uv_distance_display = pd.DataFrame(
            {
                "Quantile": [
                    f"P{100.0 * float(value):g}"
                    for value in normalized_distribution["quantile"]
                ],
                "Normalized UV distance (MAD)": [
                    _format_number(value, digits=3)
                    for value in normalized_distribution["value"]
                ],
            }
        )


        ## Model weighted ensembling
        # --------------------------------------------------------------
        # Weighted-ensemble best results
        # --------------------------------------------------------------

        weighted_ensemble_best = _scope_frame(
            diagnostics,
            "model_weighted_ensemble_best",
        )
        weighted_ensemble_best_display = pd.DataFrame()

        if not weighted_ensemble_best.empty:

            weighted_ensemble_best_pivot = (
                weighted_ensemble_best.pivot_table(
                    index=[
                        "model_name",
                        "candidate",
                    ],
                    columns="variable",
                    values="value",
                    aggfunc="first",
                )
                .reset_index()
            )

            for required_metric in (
                "best_weight_model_a",
                "best_ensemble_mae_log",
                "model_a_mae_log",
                "model_b_mae_log",
                "better_single_mae_log",
                "improvement_vs_best_single",
            ):
                if (
                    required_metric
                    not in weighted_ensemble_best_pivot.columns
                ):
                    weighted_ensemble_best_pivot[
                        required_metric
                    ] = math.nan

            weighted_ensemble_best_display = pd.DataFrame(
                {
                    "Model A": (
                        weighted_ensemble_best_pivot[
                            "model_name"
                        ].map(_model_plot_label).astype(str)
                    ),

                    "Model B": (
                        weighted_ensemble_best_pivot[
                            "candidate"
                        ].map(_model_plot_label).astype(str)
                    ),

                    "Best weight on A": (
                        weighted_ensemble_best_pivot[
                            "best_weight_model_a"
                        ]
                    ),

                    "Weight on B": (
                        1.0
                        - pd.to_numeric(
                            weighted_ensemble_best_pivot[
                                "best_weight_model_a"
                            ],
                            errors="coerce",
                        )
                    ),

                    "Best ensemble MAE": (
                        weighted_ensemble_best_pivot[
                            "best_ensemble_mae_log"
                        ]
                    ),

                    "Best single-model MAE": (
                        weighted_ensemble_best_pivot[
                            "better_single_mae_log"
                        ]
                    ),

                    "MAE improvement": (
                        weighted_ensemble_best_pivot[
                            "improvement_vs_best_single"
                        ]
                    ),
                }
            ).sort_values(
                "Best ensemble MAE"
            )


        # ==============================================================
        # Production inference diagnostics
        # ==============================================================

        inference_models = _require_diagnostic_scope(
            diagnostics, "inference_model"
        )

        inference_models_display = pd.DataFrame([
            {
                "Role": (
                    "Primary" if row.model_name == selected_model_name
                    else "Fallback"
                ),
                "Model": _model_definition(row.model_name),
                "Predictions": _format_integer(row.n_rows),
            }
            for row in inference_models.itertuples(index=False)
            if row.n_rows is not None and not pd.isna(row.n_rows)
        ])

        inference_population = _require_diagnostic_scope(
            diagnostics,
            "inference_population",
        ).copy()

        population_labels = {
            "all_rows": "All Validation rows",
            "model_input_valid": "Rows with valid model inputs",
            "prediction_available": "Rows with model prediction",
            "observed_quantity_available": "Rows with observed trade quantity",
            "missing_quantity": "Rows with missing observed trade quantity",
            "residual_evaluable": (
                "Rows with observed trade quantity and model prediction"
            ),
        }

        inference_population_display = (
            inference_population[
                [
                    "criterion",
                    "n_rows",
                    "share_of_all",
                ]
            ]
            .copy()
        )

        inference_population_display[
            "Population"
        ] = (
            inference_population_display[
                "criterion"
            ]
            .map(population_labels)
            .fillna(
                inference_population_display[
                    "criterion"
                ]
            )
        )

        inference_population_display[
            "Rows"
        ] = (
            inference_population_display[
                "n_rows"
            ].map(
                _format_integer
            )
        )

        inference_population_display[
            "Share of Validation population"
        ] = (
            inference_population_display[
                "share_of_all"
            ].map(
                _format_percent
            )
        )

        inference_population_display = (
            inference_population_display[
                [
                    "Population",
                    "Rows",
                    "Share of Validation population",
                ]
            ]
        )


        # --------------------------------------------------------------
        # Joint HS6 / HS4 support
        # --------------------------------------------------------------

        inference_support = _require_diagnostic_scope(
            diagnostics,
            "inference_support",
        ).copy()

        support_labels = {
            "hs6_seen_hs4_seen": (
                "HS6 and HS4 both represented in fitting"
            ),
            "hs6_unseen_hs4_seen": (
                "HS6 unseen; HS4 represented in fitting"
            ),
            "hs6_unseen_hs4_unseen": (
                "Neither HS6 nor HS4 represented in fitting"
            ),
            "hs6_seen_hs4_unseen": (
                "HS6 represented; HS4 unseen"
            ),
        }

        inference_support_display = (
            inference_support[
                [
                    "criterion",
                    "n_rows",
                    "share_of_parent",
                ]
            ]
            .copy()
        )

        inference_support_display[
            "Support state"
        ] = (
            inference_support_display[
                "criterion"
            ]
            .map(support_labels)
            .fillna(
                inference_support_display[
                    "criterion"
                ]
            )
        )

        inference_support_display[
            "Rows"
        ] = (
            inference_support_display[
                "n_rows"
            ].map(
                _format_integer
            )
        )

        inference_support_display[
            "Share of predicted rows"
        ] = (
            inference_support_display[
                "share_of_parent"
            ].map(
                lambda value: (
                    _format_percent(
                        value,
                        digits=4,
                    )
                )
            )
        )

        inference_support_display = (
            inference_support_display[
                [
                    "Support state",
                    "Rows",
                    "Share of predicted rows",
                ]
            ]
        )


        # --------------------------------------------------------------
        # Exporter / importer support
        # --------------------------------------------------------------

        inference_categorical_support = (
            _require_diagnostic_scope(
                diagnostics,
                "inference_categorical_support",
            )
            .copy()
        )

        inference_categorical_support_display = (
            inference_categorical_support[
                [
                    "variable",
                    "criterion",
                    "n_rows",
                    "share_of_parent",
                ]
            ]
            .copy()
        )

        inference_categorical_support_display[
            "Feature"
        ] = (
            inference_categorical_support_display[
                "variable"
            ]
            .replace(
                {
                    "exporter_seen": "Exporter",
                    "importer_seen": "Importer",
                }
            )
        )

        inference_categorical_support_display[
            "Support"
        ] = (
            inference_categorical_support_display[
                "criterion"
            ]
            .replace(
                {
                    "seen": "Seen",
                    "unseen": "Unseen",
                }
            )
        )

        inference_categorical_support_display[
            "Rows"
        ] = (
            inference_categorical_support_display[
                "n_rows"
            ].map(
                _format_integer
            )
        )

        inference_categorical_support_display[
            "Share"
        ] = (
            inference_categorical_support_display[
                "share_of_parent"
            ].map(
                _format_percent
            )
        )

        inference_categorical_support_display = (
            inference_categorical_support_display[
                [
                    "Feature",
                    "Support",
                    "Rows",
                    "Share",
                ]
            ]
        )


        # --------------------------------------------------------------
        # Residual quantiles
        # --------------------------------------------------------------

        inference_residual_distribution = (
            _require_diagnostic_scope(
                diagnostics,
                "inference_residual_distribution",
            )
            .copy()
        )

        inference_residual_distribution[
            "quantile"
        ] = pd.to_numeric(
            inference_residual_distribution[
                "quantile"
            ],
            errors="coerce",
        )

        inference_residual_distribution[
            "value"
        ] = pd.to_numeric(
            inference_residual_distribution[
                "value"
            ],
            errors="coerce",
        )

        signed_residuals = (
            inference_residual_distribution[
                inference_residual_distribution[
                    "variable"
                ].eq(
                    "signed_log_residual"
                )
            ]
            .copy()
        )

        absolute_residuals = (
            inference_residual_distribution[
                inference_residual_distribution[
                    "variable"
                ].eq(
                    "absolute_log_residual"
                )
            ]
            .copy()
        )

        residual_quantiles = (
            signed_residuals[
                [
                    "quantile",
                    "value",
                ]
            ]
            .rename(
                columns={
                    "value": (
                        "Signed log residual"
                    )
                }
            )
            .merge(
                absolute_residuals[
                    [
                        "quantile",
                        "value",
                    ]
                ].rename(
                    columns={
                        "value": (
                            "Absolute log residual"
                        )
                    }
                ),
                on="quantile",
                how="outer",
            )
            .sort_values(
                "quantile"
            )
        )

        inference_residual_display = pd.DataFrame(
            {
                "Quantile": residual_quantiles[
                    "quantile"
                ].map(
                    lambda value: _format_percent(
                        value,
                        digits=0,
                    )
                ),

                r"Signed residual \(r_i\)": (
                    residual_quantiles[
                        "Signed log residual"
                    ]
                ),

                r"Absolute residual \(|r_i|\)": (
                    residual_quantiles[
                        "Absolute log residual"
                    ]
                ),
                "Multiplicative disagreement": (
                    residual_quantiles["Absolute log residual"]
                    .map(lambda value: f"{math.exp(value):.2f}×")
                ),
            }
        )

        # --------------------------------------------------------------
        # Residuals by year
        # --------------------------------------------------------------

        inference_residual_by_year = (
            _require_diagnostic_scope(
                diagnostics,
                "inference_residual_by_year",
            )
            .copy()
        )

        inference_residual_year_pivot = (
            inference_residual_by_year
            .pivot_table(
                index=[
                    "year",
                    "n_rows",
                ],
                columns="variable",
                values="value",
                aggfunc="first",
            )
            .reset_index()
        )

        for column in (
            "mean_absolute_log_residual",
            "median_absolute_log_residual",
        ):

            if column not in (
                inference_residual_year_pivot.columns
            ):
                inference_residual_year_pivot[
                    column
                ] = math.nan


        inference_residual_by_year[
            "year"
        ] = pd.to_numeric(
            inference_residual_by_year[
                "year"
            ],
            errors="coerce",
        )

        inference_residual_by_year[
            "value"
        ] = pd.to_numeric(
            inference_residual_by_year[
                "value"
            ],
            errors="coerce",
        )

        inference_residual_by_year = (
            inference_residual_by_year.dropna(
                subset=[
                    "year",
                    "value",
                    "variable",
                ]
            )
        )

        inference_residual_by_year_display = pd.DataFrame(
            {
                "Year": (
                    inference_residual_year_pivot[
                        "year"
                    ].astype(int)
                ),

                "Rows": (
                    inference_residual_year_pivot[
                        "n_rows"
                    ].map(
                        _format_integer
                    )
                ),

                "Mean |r_i|": (
                    inference_residual_year_pivot[
                        "mean_absolute_log_residual"
                    ]
                ),

                "Median |r_i|": (
                    inference_residual_year_pivot[
                        "median_absolute_log_residual"
                    ]
                ),
            }
        )


        # --------------------------------------------------------------
        # HS6 codes unseen by the fitted model
        # --------------------------------------------------------------


        product_scope = _scope_frame(
            diagnostics, "inference_residual_by_product"
        )
        if product_scope.empty:
            raise RuntimeError("HS6 model-behavior diagnostics are missing.")

        product_metrics = product_scope.pivot_table(
            index="target_cmd",
            columns="variable",
            values="value",
            aggfunc="first",
        ).reset_index()

        product_counts = product_scope.drop_duplicates("target_cmd")[
            ["target_cmd", "n_rows", "total_rows"]
        ].rename(columns={"total_rows": "training_rows"})

        product_metrics = product_metrics.merge(
            product_counts, on="target_cmd", validate="one_to_one"
        )
        product_metrics["target_cmd"] = product_metrics["target_cmd"].astype(str)
        supported = product_metrics[
            product_metrics["training_rows"] > 0
        ].copy()

        worst_supported = (
            supported[supported["n_rows"] >= 30]
            .sort_values(
                ["share_over_10x", "n_rows"],
                ascending=[False, False],
            )
            .head(15)
        )

        unsupported = product_metrics[
            product_metrics["training_rows"] == 0
        ].copy()

        product_metrics_selected = pd.concat(
            [unsupported, worst_supported],
            ignore_index=True,
        )
        inference_product_display = product_metrics.copy()
        inference_product_display["Median factor"] = inference_product_display["median_absolute"].map(
            lambda value: f"{math.exp(value):.2f}×"
        )
        inference_product_display["Median bias"] = inference_product_display["median_signed"].map(
            lambda value: f"{value:+.3f}"
        )
        for column in ("share_over_2x", "share_over_5x", "share_over_10x"):
            inference_product_display[column] = inference_product_display[column].map(
                lambda value: f"{100 * value:.1f}%"
            )
        inference_product_display = inference_product_display.rename(columns={
            "target_cmd": "HS6",
            "n_rows": "Comparable rows",
            "training_rows": "Training rows",
            "share_over_2x": ">2×",
            "share_over_5x": ">5×",
            "share_over_10x": ">10×",
        })
        inference_product_display = inference_product_display[
            ["HS6", "Comparable rows", "Training rows",
             "Median bias", "Median factor", ">2×", ">5×", ">10×"]
        ]
        product_metrics = product_metrics.sort_values(
            ["share_over_10x", "n_rows"],
            ascending=[False, False],
        )


        inference_unseen_product = _scope_frame(
            diagnostics,
            "inference_unseen_product",
        ).copy()

        if inference_unseen_product.empty:

            inference_unseen_product_display = (
                pd.DataFrame(
                    columns=[
                        "HS6",
                        "HS4",
                        "HS4 support",
                        "Rows",
                        "First year",
                        "Last year",
                        "Years represented",
                    ]
                )
            )

        else:

            inference_unseen_product_display = (
                pd.DataFrame(
                    {
                        "HS6": (
                            inference_unseen_product[
                                "target_cmd"
                            ].astype(str)
                        ),

                        "HS4": (
                            inference_unseen_product[
                                "target_hs4"
                            ].astype(str)
                        ),

                        "HS4 support": (
                            inference_unseen_product[
                                "criterion"
                            ].replace(
                                {
                                    "hs4_seen": "Seen",
                                    "hs4_unseen": "Unseen",
                                }
                            )
                        ),

                        "Rows": (
                            inference_unseen_product[
                                "n_rows"
                            ].map(
                                _format_integer
                            )
                        ),

                        "First year": (
                            inference_unseen_product[
                                "first_year"
                            ].map(
                                _format_integer
                            )
                        ),

                        "Last year": (
                            inference_unseen_product[
                                "last_year"
                            ].map(
                                _format_integer
                            )
                        ),

                        "Years represented": (
                            inference_unseen_product[
                                "n_years"
                            ].map(
                                _format_integer
                            )
                        ),
                    }
                )
            )

        if not inference_unseen_product_display.empty:
            unseen_metrics = product_metrics[
                ["target_cmd", "median_signed", "median_absolute", "share_over_10x"]
            ].rename(columns={
                "target_cmd": "HS6",
                "median_signed": "Median signed log residual",
                "median_absolute": "Median absolute log residual",
                "share_over_10x": "Share above 10x",
            })
            inference_unseen_product_display = inference_unseen_product_display.merge(
                unseen_metrics, on="HS6", how="left", validate="one_to_one"
            )
            inference_unseen_product_display["Median kg discrepancy"] = (
                inference_unseen_product_display["Median absolute log residual"]
                .map(lambda x: f"{math.exp(x):.1f}×" if pd.notna(x) else "NA")
            )
            inference_unseen_product_display["Direction"] = (
                inference_unseen_product_display["Median signed log residual"]
                .map(lambda x: "Underpredicts kg" if x > 0
                     else "Overpredicts kg" if x < 0 else "Neutral")
            )
            inference_unseen_product_display["Above 10×"] = (
                inference_unseen_product_display["Share above 10x"]
                .map(lambda x: f"{100*x:.1f}%" if pd.notna(x) else "NA")
            )
            inference_unseen_product_display = inference_unseen_product_display.drop(
                columns=[
                    "Median signed log residual",
                    "Median absolute log residual",
                    "Share above 10x",
                ]
            )


        # ============================================================== 
        # Figures
        # ============================================================== 
        figure_paths = _build_validation_figure_paths(
            figure_dir=figure_dir,
            target_hs=cfg.scope.target_hs,
        )

        ## Training history plots only when training history files are provided
        quantity_history_summary = None
        value_history_summary = None

        if quantity_history_path is not None:
            quantity_history_summary = _plot_embedding_training_history(
                history_path=quantity_history_path,
                output_path=figure_paths["quantity_training_history"],
                title="Quantity model — training and internal-validation loss",
            )
        else:
            figure_paths.pop("quantity_training_history")

        if value_history_path is not None:
            value_history_summary = _plot_embedding_training_history(
                history_path=value_history_path,
                output_path=figure_paths["value_training_history"],
                title="Value model — training and internal-validation loss",
            )
        else:
            figure_paths.pop("value_training_history")
        oof_error_summary = _plot_quantity_error_and_mirror_disagreement(
            con=con,
            prepared_input_path=prepared_input_path,
            model_predictions_path=model_predictions_path,
            selected_model_name=selected_model_name,
            quantity_output_path=figure_paths["model_oof_quantity_deciles"],
            mirror_output_path=figure_paths["model_oof_quantity_mirror"],
        )

        _plot_heldout_quantity_by_year(
            predictions_path=model_predictions_path,
            selected_model_name=selected_model_name,
            output_path=figure_paths["heldout_quantity_by_year"],
            threads=cfg.engine.threads,
        )

        _plot_training_uv_distance_distribution(
            diagnostics=diagnostics,
            output_path=figure_paths[
                "training_uv_distance_distribution"
            ],
        )
        _plot_training_reference_support_distribution(
            diagnostics=diagnostics,
            output_path=figure_paths[
                "training_reference_support_distribution"
            ],
        )

        _plot_training_uv_mad_distribution(
            diagnostics=diagnostics,
            output_path=figure_paths[
                "training_uv_mad_distribution"
            ],
        )

        _plot_training_normalized_uv_distance_distribution(
            diagnostics=diagnostics,
            output_path=figure_paths[
                "training_normalized_uv_distance_distribution"
            ],
        )

        _plot_reference_window_comparison(
            diagnostics=diagnostics,
            output_path=figure_paths[
                "reference_window_comparison"
            ],
        )
        _plot_training_coverage_by_product(
            diagnostics=diagnostics,
            output_path=figure_paths[
                "training_coverage_by_product"
            ],
        )
        _plot_source_quantity_availability(
            diagnostics=diagnostics,
            output_path=figure_paths[
                "source_quantity_availability"
            ],
        )
        _plot_source_disagreement_bands(
            diagnostics=diagnostics,
            output_path=figure_paths[
                "source_quantity_disagreement"
            ],
        )
        _plot_training_population_funnel(
            diagnostics=diagnostics,
            output_path=figure_paths[
                "training_population_funnel"
            ],
        )
        _plot_normalized_uv_cutoff_sensitivity(
            diagnostics=diagnostics,
            output_path=figure_paths[
                "normalized_uv_cutoff_sensitivity"
            ],
            configured_cutoff=max_normalized_uv_distance_mad,
        )
        _plot_training_coverage_by_year(
            diagnostics=diagnostics,
            output_path=figure_paths[
                "training_coverage_by_year"
            ],
        )
        _plot_model_performance_by_year(
            diagnostics=diagnostics,
            output_path=figure_paths[
                "model_performance_by_year"
            ],
        )


        _plot_oof_residual_quantiles(
            diagnostics=diagnostics,
            output_path=figure_paths[
                "model_oof_residual_quantiles"
            ],
        )

        _plot_inference_residual_quantiles(
            diagnostics=diagnostics,
            output_path=figure_paths[
                "inference_residual_quantiles"
            ],
        )

        _plot_inference_residual_by_year(
            diagnostics=diagnostics,
            output_path=figure_paths[
                "inference_residual_by_year"
            ],
        )

        _plot_model_residual_correlation(
            diagnostics=diagnostics,
            output_path=figure_paths[
                "model_residual_correlation"
            ],
        )

        _plot_model_ensemble_pair_diagnostic(
            diagnostics=diagnostics,
            output_path=figure_paths[
                "model_ensemble_pair_diagnostic"
            ],
        )

        weighted_ensemble_curve_path = _plot_weighted_ensemble_curves(
            diagnostics=diagnostics,
            output_path=figure_paths["weighted_ensemble_curves"],
        )
        if weighted_ensemble_curve_path is None:
            figure_paths.pop("weighted_ensemble_curves")

        _plot_inference_product_bias(
            product_metrics=product_metrics,
            output_path=figure_paths["inference_product_bias"],
        )


        band_summary = _plot_quantity_band_sensitivity(
            inference_path=inference_path,
            output_path=figure_paths["quantity_band_sensitivity"],
            threads=cfg.engine.threads,
            display_factor=3.0,
        )

        band_display = band_summary.copy()

        band_display["Band"] = band_display["factor"].map(
            lambda x: "All observations" if math.isinf(x) else f"Within {x:g}×"
        )

        band_display["Retained"] = band_display["share_retained"].map(
            lambda x: f"{x:.2%}"
        )

        band_display["Excluded"] = band_display["share_excluded"].map(
            lambda x: f"{x:.2%}"
        )

        band_display["R²"] = band_display["r2"].map(
            lambda x: f"{x:.4f}"
        )

        band_display["Log cutoff"] = band_display["log_cutoff"].map(
            lambda x: f"{x:.3f}" if pd.notna(x) else "—"
        )
        
        band_display["Residual MAD equivalent"] = (
            band_display["mad_equivalent"].map(
                lambda x: f"{x:.2f} MAD" if pd.notna(x) else "—"
            )
        )

        band_display = band_display[
            [
                "Band",
                "Residual MAD equivalent",
                "Retained",
                "Excluded",
                "R²",
            ]
        ]

        # ============================================================== 
        # Report narrative
        # ============================================================== 
        training_cfg = cfg.model.training_sample
        validation_cfg = cfg.model.validation

        enabled_model_names = list(
            cfg.model.models.enabled().keys()
        )
        reference_before = int(
            training_cfg.reference_year_window.before
        )

        reference_after = int(
            training_cfg.reference_year_window.after
        )

        min_reference_n = int(
            training_cfg.min_hs_year_reference_observations
        )

        max_uv_distance = float(
            training_cfg.max_normalized_uv_distance_mad
        )

        validation_strategy = str(
            validation_cfg.strategy
        )
        minimum_training_years = int(
            validation_cfg.minimum_training_years
        )
        configured_years = list(
            range(
                int(cfg.scope.min_year),
                int(cfg.scope.max_year) + 1,
            )
        )

        if validation_strategy == "expanding_window":
            configured_validation_years = (
                configured_years[
                    minimum_training_years:
                ]
            )
            validation_description = (
                "Candidate models are evaluated using expanding-window "
                "validation. Each validation year is predicted using only "
                "earlier training years, with at least "
                f"{minimum_training_years} preceding training years required "
                "before the first validation fold."
            )
            performance_image_alt = (
                "Expanding-window model performance"
            )
        else:
            configured_validation_years = []
            validation_description = (
                "Candidate models are evaluated using the configured "
                f"`{validation_strategy}` validation strategy."
            )
            performance_image_alt = (
                "Model performance by validation year"
            )


        coherence = _metric_summary(
            diagnostics, "inference_uv_coherence", "criterion"
        ).set_index("criterion")

        coherence_display = pd.DataFrame({
            "Measure": [
                "Comparable rows",
                "Median absolute log quantity discrepancy",
                "Quantity discrepancy >5×",
                "Quantity discrepancy >10×",
                "Median UV distance before",
                "Median UV distance after",
                "UV moved closer to reference",
                "UV moved farther from reference",
                "Outside 2.5 MAD before",
                "Outside 2.5 MAD after",
            ],
            **{
                label: [
                    _format_integer(coherence.loc[group, "n_rows"]),
                    _format_number(coherence.loc[group, "median_absolute_residual"], digits=3),
                    _format_percent(coherence.loc[group, "share_discrepancy_over_5x"]),
                    _format_percent(coherence.loc[group, "share_discrepancy_over_10x"]),
                    _format_number(coherence.loc[group, "median_uv_distance_before"], digits=3),
                    _format_number(coherence.loc[group, "median_uv_distance_after"], digits=3),
                    _format_percent(coherence.loc[group, "share_uv_improved"]),
                    _format_percent(coherence.loc[group, "share_uv_worsened"]),
                    _format_percent(coherence.loc[group, "share_before_above_2p5_mad"]),
                    _format_percent(coherence.loc[group, "share_after_above_2p5_mad"]),
                ]
                for label, group in (
                    ("Training-selected", "selected"),
                    ("Excluded", "excluded"),
                )
            },
        })

        oof_hs4 = _metric_summary(
            diagnostics, "model_oof_by_hs4", "target_cmd"
        )
        oof_hs4 = oof_hs4[oof_hs4["n_rows"] >= 100].copy()
        oof_hs4 = oof_hs4.nlargest(12, "mae_log")

        oof_hs4_display = pd.DataFrame({
            "HS4": oof_hs4["target_cmd"].astype(str),
            "Held-out rows": oof_hs4["n_rows"].map(_format_integer),
            "MAE log": oof_hs4["mae_log"].map(
                lambda x: f"{x:.3f}"
            ),
            "Median discrepancy": oof_hs4["median_absolute_log_error"].map(
                lambda x: f"{math.exp(x):.2f}×"
            ),
            ">5×": oof_hs4["share_over_5x"].map(_format_percent),
            ">10×": oof_hs4["share_over_10x"].map(_format_percent),
        })

        weighted_ensemble_lines = []
        if (
            not weighted_ensemble_best_display.empty
            or weighted_ensemble_curve_path is not None
        ):
            weighted_ensemble_lines.extend([
                "### 6.6. Weighted ensemble performance",
                "",
                "The blends are evaluated on matched out-of-fold predictions "
                "on the log scale. Model A receives weight `w` and Model B "
                "receives weight `1 - w`.",
                "",
            ])

            if not weighted_ensemble_best_display.empty:
                weighted_ensemble_lines.extend([
                    "A positive MAE improvement means the blend outperformed "
                    "the stronger of its two constituent models.",
                    "",
                    _markdown_table(weighted_ensemble_best_display),
                    "",
                ])

            if weighted_ensemble_curve_path is not None:
                weighted_ensemble_lines.extend([
                    markdown_image(
                        "Weighted ensemble performance curves",
                        weighted_ensemble_curve_path,
                        document_path=report_path,
                        width=850,
                    ),
                    "",
                ])

        # Value model: obtain all numbers from the diagnostics artifact,
        # never from hard-coded selection results or production training losses.
        value_comparison = _scope_frame(diagnostics, "value_model_comparison")
        value_selection = _scope_frame(diagnostics, "value_model_selection")
        value_fit = _scope_frame(diagnostics, "value_model_fit")
        value_coverage = _scope_frame(diagnostics, "value_inference_population")
        if value_comparison.empty or len(value_selection) != 1 or value_fit.empty or value_coverage.empty:
            raise RuntimeError("Value-model diagnostics are incomplete for reporting")
        selected_value_name = str(value_selection.iloc[0]["model_name"])
        selected_value_type = str(value_selection.iloc[0]["variable"])
        _plot_heldout_value_selection(
            predictions_path=value_model_predictions_path,
            selected_model_name=selected_value_name,
            output_path=figure_paths["heldout_value_selection"],
            threads=cfg.engine.threads,
        )
        value_comparison_pivot = value_comparison.pivot_table(
            index=["model_name", "n_rows"], columns="variable", values="value",
            aggfunc="first",
        ).reset_index().sort_values("mae_log")
        value_comparison_display = pd.DataFrame({
            "Candidate": value_comparison_pivot["model_name"].map(_model_definition),
            "Selection rows": value_comparison_pivot["n_rows"].map(_format_integer),
            "MAE (log)": value_comparison_pivot["mae_log"].map(lambda x: _format_number(x, digits=4)),
            "Signed log bias": value_comparison_pivot["signed_log_bias"].map(lambda x: _format_number(x, digits=4)),
        })
        fit_values = dict(zip(value_fit["variable"], value_fit["value"]))
        coverage_values = dict(zip(value_coverage["variable"], value_coverage["n_rows"]))
        value_deviation_display = _deviation_score_summary( diagnostics, "value")

        value_report_lines = [
            "## 8. Value-model development, inference and plausibility", "",
            "### 8.1. Methodological approach", "",
            "Trade-value modelling extends the quantity Validation framework. "
            "The selected quantity-model architecture is reused as a candidate "
            "architecture, but the value predictor has its own fitted weights "
            "and predicts reconciled constant-USD trade value using the "
            "configured input features, including reconciled quantity. "
            "The quantity-trained model weights are not transferred.", "",
            "### 8.2. Model comparison and selection", "",
            "Embedding MLP and Histogram Gradient Boosting were compared "
            "on the reserved year selection partition (example: 2024 in case of max_year:2025). These are held-out "
            "model-selection results, not production-fit accuracy measures.", "",
            _markdown_table(value_comparison_display), "",
            f"**Selected value model:** {_model_definition(selected_value_name)} "
            f"(`{selected_value_type}`); held-out selection MAE (log): "
            f"**{_format_number(float(value_selection.iloc[0]['value']), digits=4)}**.", "",
            "**Held-out value-model fit (selection partition only).** "
            "The hexbin plot displays valid observed and predicted trade values "
            "in constant USD. Statistics cover the full selection partition, "
            "not the model-fitting population.", "",
            markdown_image(
                "Held-out value observed versus predicted",
                figure_paths["heldout_value_selection"],
                document_path=report_path,
                width=850,
                height=None,
            ), "",
            "### 8.3. Production model fitting", "",
            *(
                [
                    "**Internal epoch-selection history (Phase A).** Training and "
                    "internal-validation losses are shown across epochs. The selected "
                    "epoch minimizes internal-validation loss; Phase B refits a fresh "
                    "network on the full selected training population for that many epochs.", "",

                    f"Selected epoch: **{value_history_summary['selected_epoch']}**; "
                    f"minimum internal-validation {value_history_summary['metric']} "
                    f"(log-target scale): **{value_history_summary['validation_loss']:.6f}**.", "",

                    markdown_image(
                        "Value model epoch-selection history",
                        figure_paths["value_training_history"],
                        document_path=report_path,
                        width=850,
                    ), "",
                ]
                if value_history_summary is not None
                else [
                    "Internal epoch-selection history is not available "
                    "for the selected value model.", "",
                ]
            ),
            f"The selected architecture was separately fitted to "
            f"**{_format_integer(fit_values.get('training_rows'))}** "
            f"training-selected observations "
            f"({int(fit_values['first_training_year'])}–"
            f"{int(fit_values['last_training_year'])}).", "",

            *(
                [
                    f"Recorded final training epochs: "
                    f"{_format_integer(fit_values.get('final_epochs'))}.", "",
                ]
                if value_history_summary is not None
                else []
            ),
            "",
            "### 8.4. Value prediction and diagnostics", "",
            f"Value predictions are available for "
            f"**{_format_integer(coverage_values.get('prediction_available'))}** "
            f"of **{_format_integer(coverage_values.get('all_rows'))}** observations. "
            f"Evaluable observed-versus-predicted log residuals: "
            f"**{_format_integer(coverage_values.get('residual_evaluable'))}**. "
            "These are full-production inference coverage counts; residuals "
            "on fitting observations are not independent predictive accuracy evidence.", "",
            "### 8.5. Value plausibility — deviation scores", "",
            "The selected value model was independently calibrated using "
            "a reserved held-out population, separate from model selection. "
            "Logarithmic observed-to-predicted residuals were grouped by "
            "predicted value and used to construct empirical reference "
            "distributions.", "",
            "Each eligible observation receives a continuous deviation "
            "score between 0 and 1, measuring its two-sided residual "
            "extremeness relative to the calibration distribution.", "",
            _markdown_table(value_deviation_display), "",
            "Scores close to 0 indicate residuals near the centre of their "
            "reference distribution; scores close to 1 indicate more "
            "extreme residuals. These are relative statistical measures, "
            "not probabilities of reporting error or classifications "
            "of trade values as correct or incorrect.", "",
            "### 8.6. Methodological interpretation", "",
            "The value comparison establishes held-out model-selection performance, "
            "while production inference characterizes coverage and agreement with "
            "reported trade values. Independent calibration estimates expected "
            "prediction variability; it does not validate individual observations "
            "or independently establish reporting accuracy.", "",
        ]

        quantity_deviation_display = _deviation_score_summary(
            diagnostics, "quantity"
        )

        lines = [
            (
                "# VACODA Validation Model-Development Report — "
                f"{str(cfg.scope.target_hs).upper()}"
            ),
            "",
            "",
            f"- **Run ID:** `{run_id}`",
            f"- **Target HS:** `{cfg.scope.target_hs.upper()}`",
            (
                f"- **Configured year range:** "
                f"{cfg.scope.min_year}–{cfg.scope.max_year}"
            ),
                "- **Training Sample Criteria:**",
                (
                    f"  - Reference-year window: `before={reference_before}, "
                    f"after={reference_after}`"
                ),
                (
                    f"  - Minimum HS × year reference observations: "
                    f"`{min_reference_n}`"
                ),
                (
                    f"  - Maximum normalized UV distance: "
                    f"`{max_uv_distance:g} MAD`"
                ),
            "- **Validation Criteria:**",
            (
                    f"  - Validation Strategy: `{validation_strategy}`"
            ),
            (
                    f"  - Minimum training years: `{minimum_training_years}`"
            ),
            (
                "  - Validation years: "
                f"`{', '.join(str(year) for year in configured_validation_years)}`"
            ),
            "- **Enabled candidate models:**",
            *[
                f"  - `{name}`"
                for name in enabled_model_names
            ],
            "- **Artifacts:**",
                f"  - Prepared input: `{prepared_input_path}`",
                f"  - Structural audit: `{structural_audit_path}`",
                f"  - Diagnostics: `{diagnostics_path}`",
                f"  - Figure directory: `{figure_dir}`",
                f"  - Report: `{report_path}`",
            "",
            "## Release readiness",
            "",
            *release_summary_lines,
            *(
                ["", "**Reasons for rejection:**", ""]
                + [f"- {reason}" for reason in failure_reasons]
                if not ready_for_release else []
            ),
            "",
            f"Audit artifact: `{release_readiness_path}`",
            "",
            "__TOC__",
            "",
            "",
            "",
            "## 1. Structural integrity",
            "",
            _markdown_table(structural_summary),
            "",
            "## 2. Trade bilateral quantity methodology",
            "",
            (
                "The quantity-selection stage has fixed one trade bilateral "
                "quantity methodology for downstream Validation. The current "
                f"methodology is `{selected_candidate_label}`."
            ),
            "",
            (
                "All subsequent unit-value, training-sample, and model-evaluation "
                "diagnostics refer to this selected trade quantity rather than "
                "treating exporter or importer quantities as separate truth labels."
            ),
            "",
            "## 3. Source-reporter diagnostics",
            "",
            (
                "The following diagnostics describe the quantity evidence supplied "
                "by the two reporting sides before reconciliation. They are retained "
                "to characterize source-data quality and provenance only. **No "
                "reporter-availability or mirror-disagreement threshold is used in "
                "the model-training sample.**"
            ),
            "",
            "### 3.1. Quantity availability by reporting side",
            "",
            get_table_figure_layout(
                source_availability_display,
                markdown_image(
                    "Source-reporter quantity availability",
                    figure_paths["source_quantity_availability"],
                    document_path=report_path,
                    width=800,
                ),
            ),
            "",
            "### 3.2. Exporter/importer disagreement",
            "",
            (
                "Where both source quantities are available, the distribution below "
                "shows how strongly they disagree. This is a diagnostic of the raw "
                "reporting evidence, not a training-selection criterion."
            ),
            "",
            get_table_figure_layout(
                source_disagreement_display,
                markdown_image(
                    "Exporter/importer quantity disagreement bands",
                    figure_paths["source_quantity_disagreement"],
                    document_path=report_path,
                    width=800,
                ),
            ),
            "",
            "## 4. HS × year unit-value evidence",
            "",
            (
                "For technically usable trade bilateral observations, Validation "
                "forms a robust HS × focal-year unit-value reference in log space. "
                "The configured reference window pools the focal year with preceding "
                "years only; the reference centre is the median log unit value and "
                "dispersion is the median absolute deviation (MAD)."
            ),
            "",

            "### 4.1. Reference-window comparison",
            "",
            (
                "The table compares same-year, one-year-back, and two-year-back "
                "causal reference windows."
            ),
            "",
            get_table_figure_layout(
                reference_window_display,
                markdown_image(
                    "HS × year reference support by temporal window",
                    figure_paths["reference_window_comparison"],
                    document_path=report_path,
                    #width=800,
                ),
            ),
            "",

            "### 4.2. HS × year reference support",
            "",
            (
                "Reference support is the number of trade-eligible observations "
                "contributing to each HS × year unit-value reference."
            ),
            "",
            get_table_figure_layout(
                support_distribution_display,
                markdown_image(
                    "HS × year unit-value reference support",
                    figure_paths["training_reference_support_distribution"],
                    document_path=report_path,
                    #width=800,
                ),
            ),
            "",

            "### 4.3. HS × year unit-value dispersion",
            "",
            (
                "The log-UV MAD describes the natural within-group dispersion around "
                "the robust HS × year reference."
            ),
            "",
            get_table_figure_layout(
                mad_distribution_display,
                markdown_image(
                    "HS × year unit-value dispersion",
                    figure_paths["training_uv_dispersion_distribution"],
                    document_path=report_path,
                    #width=800,
                ),
            ),
            "",
            "### 4.4. Trade unit-value distance",
            "",
            (
                "For each technically eligible trade observation, Validation "
                "measures the absolute log-distance between its implied unit value "
                "and the corresponding HS × year reference."
            ),
            "",
            get_table_figure_layout(
                uv_distance_display,
                markdown_image(
                    "Trade unit-value distance distribution",
                    figure_paths["training_uv_distance_distribution"],
                    document_path=report_path,
                    #width=800,
                ),
            ),
            "",

            "### 4.5. Dispersion-normalized unit-value distance",
            "",
            (
                "Because natural unit-value dispersion differs across HS × year "
                "groups, the absolute log-distance is also divided by the group MAD. "
                "A value of 1 means that the observation lies one within-group MAD "
                "from the reference."
            ),
            "",
            get_table_figure_layout(
                normalized_uv_distance_display,
                markdown_image(
                    "Unit-value distance relative to HS × year dispersion",
                    figure_paths["training_normalized_uv_distance_distribution"],
                    document_path=report_path,
                    #width=800,
                ),
            ),
            "",
            "## 5. Training sample selection and coverage",
            "",
            (
                "The model-training sample is defined only from trade bilateral "
                "unit-value evidence. Reporter-side quantity agreement is not part "
                "of this rule."
            ),
            "",
            "### 5.1. Configured training rule",
            "",
            _markdown_table(training_rule_display),
            "",
            (
                f"The resulting training sample contains **{_format_integer(n_training_selected)}** "
                f"rows, or **{_format_percent(training_selected_share)}** of all "
                "Validation rows."
            ),
            "",
            "### 5.2. Population funnel",
            "",
            get_table_figure_layout(training_funnel_display,
                markdown_image(
                    "Training-sample population funnel",
                    figure_paths["training_population_funnel"],
                    document_path=report_path,
                    width=850,
                ),
            ),
            "",
            "### 5.3. Normalized-UV cutoff sensitivity",
            "",
            (
                "The cutoff sensitivity is retained to show how the final tail "
                "restriction changes sample size. It does not reopen reporter-side "
                "truth assumptions."
            ),
            "",
            get_table_figure_layout(
                cutoff_sensitivity_display,
                markdown_image(
                    "Normalized unit-value cutoff sensitivity",
                    figure_paths["normalized_uv_cutoff_sensitivity"],
                    document_path=report_path,
                    width=800,
                ),
            ),
            "",
            "### 5.4. Training coverage by year",
            "",
            get_table_figure_layout(
                training_year_display,
                markdown_image(
                    "Final training-sample coverage by year",
                    figure_paths["training_coverage_by_year"],
                    document_path=report_path,
                    width=850,
                ),
            ),
            "",
            "### 5.5. Product coverage",
            "",
            (
                f"The Validation population contains **{_format_integer(n_products)}** "
                f"HS products; **{_format_integer(n_unseen_products)}** have no "
                "training-selected observations under the configured UV-based rule."
            ),
            "",
            (
                "The table below shows the 20 products with the smallest final "
                "training populations."
            ),
            "",
            get_table_figure_layout(
                training_product_display,
                markdown_image(
                    "Training-sample coverage across HS products",
                    figure_paths["training_coverage_by_product"],
                    document_path=report_path,
                    width=850,
                ),
            ),
            "",
            "### 5.6. Rejection path for products unseen in training",
            "",
            (
                "For products with no final training observations, the cumulative "
                "table shows whether rows disappear because of insufficient "
                "reference support, non-positive/undefined MAD, unavailable UV "
                "distance, or the configured normalized-UV tail cutoff."
            ),
            "",
            _markdown_table(rejection_display),
            "",
            "## 6. Model evaluation",
            "",
            validation_description,
            "",
            "### 6.1. Overall out-of-fold performance",
            "",
            _markdown_table(model_performance_display),
            "",
            *(
                [
                    "**Production model epoch selection (Phase A).** Training and "
                    "internal-validation losses are measured on the internal split "
                    "of the selected training population; these are not the temporally "
                    "held-out out-of-fold metrics shown below. Phase B refits a fresh "
                    "network for the selected number of epochs.", "",

                    f"Selected epoch: **{quantity_history_summary['selected_epoch']}**; "
                    f"minimum internal-validation {quantity_history_summary['metric']} "
                    f"(log-target scale): **{quantity_history_summary['validation_loss']:.6f}**.", "",

                    markdown_image(
                        "Quantity model epoch-selection history",
                        figure_paths["quantity_training_history"],
                        document_path=report_path,
                        width=850,
                    ), "",
                ]
                if quantity_history_summary is not None
                else [
                    "Internal epoch-selection history is not available "
                    "for the selected quantity model.", "",
                ]
            ),
            "### 6.2. Performance by validation year",
            "",
            markdown_image(
                performance_image_alt,
                figure_paths["model_performance_by_year"],
                document_path=report_path,
                width=850,
            ),
            "",
            "**Held-out observed versus predicted quantities by validation year.** "
            "Each panel uses the selected model's temporally held-out observations; "
            "performance metrics are computed on all valid held-out observations "
            "and the hexbin display uses a sample.",
            "",
            markdown_image(
                "Held-out quantity observed versus predicted by year",
                figure_paths["heldout_quantity_by_year"],
                document_path=report_path,
                width=1000,
                height=None,
            ),
            "",
            "### 6.3. Out-of-fold residual distribution",
            "",
            (
                "The table and figure show the distribution of absolute "
                "out-of-fold log errors for each candidate model, calculated "
                "from predictions on held-out validation observations."
            ),
            "",
            _markdown_table(oof_residual_display),
            "",
            markdown_image(
                "Out-of-fold absolute log-error quantiles by model",
                figure_paths["model_oof_residual_quantiles"],
                document_path=report_path,
                width=850,
            ),
            "",
            (
                "**Multiplicative interpretation — selected model**"
            ),
            "",
            (
                "The multiplicative factor is calculated as exp(absolute log "
                "error). A factor of 2× means that the predicted and "
                "Trade-Sync quantities differ by a factor of two, "
                "regardless of direction."
            ),
            "",
            _markdown_table(oof_interpretation_display),
            "",


            "### 6.4. Residual correlation between candidate models",
            "",
            (
                "Ensemble usefulness depends not only on standalone predictive "
                "accuracy but also on whether candidate models make different "
                "out-of-fold errors. The table below reports the Pearson "
                "correlation between signed log-scale residuals for identical "
                "held-out trade observations."
            ),
            "",
            (
                "Lower residual correlation indicates greater predictive "
                "diversity. High correlation indicates that two models tend to "
                "over- or under-predict the same observations in similar ways."
            ),
            "",
            (
                "Paired OOF rows: "
                f"{_format_integer(int(paired_oof_rows[0]))}"
                if len(paired_oof_rows) == 1
                else "Paired OOF rows: varies across model pairs"
            ),
            "",
            get_table_figure_layout(
                model_residual_correlation_display,
                markdown_image(
                    "Correlation of out-of-fold model residuals",
                    figure_paths[
                        "model_residual_correlation"
                    ],
                    document_path=report_path,
                    width=800,
                ),
            ),
            "",

            "### 6.5. Ensemble-pair diagnostic",
            "",
            (
                "Residual diversity must be interpreted together with standalone "
                "model quality. A weak model is not automatically a useful "
                "ensemble member merely because its residuals are weakly "
                "correlated with those of another model."
            ),
            "",
            (
                "The following table therefore combines paired out-of-fold MAE "
                "with residual correlation. Promising ensemble pairs are those "
                "that combine comparatively low MAE with comparatively low "
                "residual correlation."
            ),
            "",
            get_table_figure_layout(
                ensemble_pair_display,
                markdown_image(
                    "Candidate ensemble pairs: quality versus residual diversity",
                    figure_paths[
                        "model_ensemble_pair_diagnostic"
                    ],
                    document_path=report_path,
                    width=800,
                ),
            ),
            "",
            *weighted_ensemble_lines,
            *value_report_lines,
            "## 8. Current methodological status",
            "",
            (
                f"- Trade bilateral quantity methodology: **{selected_candidate_label}**."
            ),
            (
                "- Training sample: fixed by HS×year support, positive MAD, and "
                f"normalized UV distance ≤ {max_normalized_uv_distance_mad:g} MAD."
            ),
            (
                "- Exporter/importer disagreement is retained only as descriptive "
                "source-data evidence and does not determine training eligibility."
            ),
            (
                f"- Model validation strategy: `{validation_strategy}`."
            ),
            "",
            "## 9. Production inference",
            "",
            (
                f"Production inference uses the selected primary model "
                f"({selected_model_display}). The table below lists all "
                "models that supplied production predictions and the number "
                "of rows each model served. Observations with invalid model "
                "inputs receive no prediction. This stage produces model "
                "evidence, not quantity corrections."
            ),
            "",
            _markdown_table(inference_models_display),

            "### 9.1. Inference population and prediction coverage",
            "",
            (
                "Rows can receive a model prediction only when all required numeric "
                "predictors are usable. Rows without usable model inputs remain in the "
                "Validation population but have no production-model quantity estimate."
            ),
            "",
            _markdown_table(
                inference_population_display
            ),
            "",

            "### 9.2. Categorical support",
            "",
            (
                "Categorical support is assessed against the production-fitting "
                "population for each categorical feature used by the selected "
                "model. A row may have support for some categorical features "
                "and not others, and support can differ across models that "
                "contributed predictions."
            ),
            "",
            get_table_pair(
                inference_categorical_support_display,
                inference_support_display,
            ),
            "",

            "### 9.3. Products unseen during production fitting",
            "",
            (
                "The following table lists HS6 products not represented "
                "during production fitting. Prediction availability for these "
                "products depends on model input validity and on whether a "
                "contributing inference model can generalize to the observed "
                "feature pattern."
            ),
            "",
            _markdown_table(
                inference_unseen_product_display
            ),
            "",
            "### 9.4. Observed versus predicted quantity — R² and band sensitivity",
            "",
            (
                "The figure compares observed trade quantities with predictions "
                "from the final production model over the complete assessable "
                "inference population. The left panel shows the full population; "
                "the right panel illustrates a 3× multiplicative disagreement "
                "threshold. R² is calculated on quantities in kg."
            ),
            "",
            markdown_image(
                "Production quantity fit and multiplicative-band sensitivity",
                figure_paths["quantity_band_sensitivity"],
                document_path=report_path,
                width=1000,
                height=None,
            ),
            "",
            _markdown_table(band_display),
            "",
            (
                "The table compares the proportions of observations retained "
                "and excluded under alternative multiplicative thresholds. "
                "All statistics use the complete assessable population, "
                "while the scatterplots display a sample for readability."
            ),
            "",
            (
                "Higher R² after excluding observations reflects the "
                "smaller, selected population rather than improved model "
                "performance. Production predictions include observations "
                "used to fit the final model, so these results are descriptive "
                "rather than independent estimates of generalization. "
                "The thresholds are exploratory and do not affect "
                "the continuous deviation scores."
            ),
            "",
            (
                "The robust residual scale is estimated as "
                "MAD of production log residuals around their median. "
                "The equivalent raw-MAD threshold is ln(factor) divided "
                "by this scale. Multiplicative bands are centred on zero "
                "log residual (perfect prediction), whereas MAD is calculated "
                "around the residual median. These are descriptive scale "
                "equivalents, not Gaussian confidence intervals."
            ),
            "",
            "### 9.5. Observed-versus-model residual distribution",
            "",
            (
                "For every row with a positive observed trade quantity and an "
                "available model prediction:"
            ),
            "",
            r"$$r_i = \log\left(Q_i^{\mathrm{obs}}\right) - \log\left(\hat{Q}_i\right)$$",
            "",
            r"$$|r_i| = \left|\log\left(Q_i^{\mathrm{obs}}\right) - \log\left(\hat{Q}_i\right)\right|$$",
            "",
            (
                "No preserve/replace threshold is imposed at this stage."
            ),
            "",
            get_table_figure_layout(
                inference_residual_display,
                markdown_image(
                    "Distribution of observed-versus-model log residuals",
                    figure_paths[
                        "inference_residual_quantiles"
                    ],
                    document_path=report_path,
                    width=850,
                )
            ),
            "",
            "",
            "### 9.6. Residual evidence by year",
            "",
            (
                "Year-level summaries show whether disagreement between the observed "
                "trade quantity and the fitted-model reference changes materially "
                "over time."
            ),
            get_table_figure_layout(
                inference_residual_by_year_display,
                markdown_image(
                    "Absolute log residual by year",
                    figure_paths[
                        "inference_residual_by_year"
                    ],
                    document_path=report_path,
                    width=850,
                )
            ),
            "",
            "### 9.7. Model behavior by HS6",
            "",
            "Signed residuals reveal systematic quantity underprediction "
            "(positive) and overprediction (negative). "
            "Results compare production predictions with synchronized quantities; "
            "they are not held-out accuracy estimates.",
            "",
            markdown_image(
                "HS6 systematic quantity discrepancy",
                figure_paths["inference_product_bias"],
                document_path=report_path,
                width=850,
            ),
            "",
            "**HS6-level diagnostic summary**",
            "",
            _markdown_table(inference_product_display),
            "",
            "_The figure includes only products with at least 30 comparable "
            "observations. The table retains all HS6 products, including "
            "unsupported categories._",
            "",
            "### 9.8. Quantity plausibility — deviation scores",
            "",
            "Quantity plausibility is assessed using an independently "
            "calibrated residual reference distribution. Observed-to-predicted "
            "log residuals are evaluated within predicted-quantity size groups.",
            "",
            "Each eligible observation receives a continuous deviation score "
            "between 0 and 1. Larger scores indicate increasingly extreme "
            "deviations relative to the corresponding reference distribution.",
            "",
            _markdown_table(quantity_deviation_display),
            "",
            "These scores provide a relative measure of statistical deviation. "
            "They do not establish whether an observed quantity is incorrect, "
            "and no automatic classification or correction is applied.",
            "",
            "### 9.9. Training selection and UV coherence", 
            "",
            "Matched observations are compared against the same HS×year UV "
            "reference before and after substituting model-predicted quantity. "
            "The comparison is restricted to supported products with valid "
            "reference evidence.", 
            "",
            _markdown_table(coherence_display), 
            "",
            "_Closer UV agreement demonstrates statistical coherence, not verified "
            "quantity accuracy. Training-selected production observations may have "
            "been used to fit the model._", 
            "",

            "### 9.10. Held-out performance by product family", "",
            "The following HS4 families have the largest out-of-fold MAE among "
            "groups with at least 100 held-out predictions. These evaluations "
            "use temporally held-out training-eligible observations.", "",
            _markdown_table(oof_hs4_display),
            "",
            "### 9.11. Held-out error by quantity magnitude and mirror disagreement",
            "",
            "- These diagnostics use temporally held-out predictions from the "
            "selected quantity model. Predicted quantities are ranked and divided "
            "into ten equally populated groups (deciles): Q1 contains the lowest "
            "10% of predicted quantities, while Q10 contains the highest 10%. "
            "These deciles are defined using all valid held-out predictions.",
            "",
            "- For observations with positive, finite synchronized quantities from "
            "both reporters, mirror disagreement is measured as the absolute "
            "logarithmic ratio of exporter and importer quantities. These "
            "observations are divided into five equally populated disagreement "
            "groups (quintiles): G1 represents the lowest 20% disagreement and "
            "G5 the highest 20%. The same quantity-decile boundaries are retained "
            "for both figures.",
            markdown_image(
                "Held-out MAE by predicted-quantity decile",
                figure_paths["model_oof_quantity_deciles"],
                document_path=report_path,
                width=850,
            ),
            "",
            markdown_image(
                "Held-out MAE by quantity decile and mirror disagreement",
                figure_paths["model_oof_quantity_mirror"],
                document_path=report_path,
                width=850,
            ),
            "",
            (
                f"Two-reporter coverage: {oof_error_summary['mirror_rows']:,} / "
                f"{oof_error_summary['heldout_rows']:,} "
                f"({oof_error_summary['coverage_pct']:.2f}%). "
                f"Minimum cell support: {oof_error_summary['min_cell_rows']:,} "
                "observations; cells with fewer than 100 observations are "
                "omitted from the plotted lines."
            ),
            "",
            "Held-out error generally decreases with predicted quantity. "
            "Greater exporter/importer disagreement is associated with larger "
            "model residuals, particularly among medium-to-large trade flows. "
            "These are descriptive associations relative to reconciled "
            "quantities, not independent measures of true trade quantities.",
            "",
            "## 10. Scientific interpretation",
            "",
            "- Validation distinguishes predictive accuracy, statistical unit-value "
            "coherence, and reliability of reported trade quantities.",
            "",
            "- Expanding-window out-of-fold evaluation assesses predictive performance "
            "on held-out training-eligible observations. Production comparisons "
            "describe agreement with synchronized quantities and are not independent "
            "accuracy estimates.",
            "",
            "- Changes in unit-value distance from an HS×year reference measure "
            "statistical coherence, not necessarily corrections to erroneous data. "
            "When multiple inference models are active, prediction coverage is "
            "governed by the selected primary model, model-input validity, and "
            "the model-routing outcomes reported in the quantity inference section.",
            "",
        ]

        lines = _organize_validation_report_sections(lines)

        insert_markdown_toc(
            lines,
            min_level=2,
            max_level=4,
            flat_sublevels=True,
        )

        report_path.write_text(
            "\n".join(lines),
            encoding="utf-8",
        )

        if not valid_output(report_path):
            raise RuntimeError(
                "Validation report was not written correctly."
            )

        latest_report_path: Path | None = None

        if cfg.artifacts.write_latest:
            latest_path.parent.mkdir(
                parents=True,
                exist_ok=True,
            )
            shutil.copyfile(
                report_path,
                latest_path,
            )
            latest_report_path = latest_path

        logger.info(
            "%s Validation model-development report created.",
            ok,
        )
        logger.info(
            "  Structural audit passed: %s",
            audit_passed,
        )
        logger.info(
            "  Selected training rows: %s",
            f"{n_training_selected:,}",
        )
        logger.info(
            "  Report: %s",
            report_path,
        )

        if latest_report_path is not None:
            logger.info(
                "  Latest report: %s",
                latest_report_path,
            )

        logger.info(
            "  Figures written: %d",
            len(figure_paths),
        )

        return {
            "status": "completed",
            "run_id": run_id,
            "output_path": report_path,
            "report_path": report_path,
            "latest_report_path": latest_report_path,
            "figure_paths": figure_paths,
            "audit_passed": audit_passed,
            "training_population_selected": True,
            "ready_for_training_decision": True,
            "duration_seconds": None,
        }

    finally:
        con.close()
